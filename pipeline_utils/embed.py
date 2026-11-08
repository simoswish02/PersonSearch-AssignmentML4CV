"""Stage two: turning every kept box into an embedding, once.

Three things decide whether the second stage produces anything meaningful, and
all three are about agreeing with how the model was trained.

The preprocessing has to be identical. The Re-ID study resized every crop to
256 by 128 with a plain resize, no aspect-preserving padding, normalised with
the ImageNet statistics, took the feature after the batch normalisation neck
and left the L2 normalisation to the caller. Any deviation and the embeddings
are simply a different function. The transform is therefore not rewritten here,
it is the one reid_utils.dataset.build_transforms returns for evaluation.

The geometry has to agree too, and this is where the pipeline differs from the
study. The model was trained on ground truth boxes; at inference it is fed
detector boxes, which are tighter around the silhouette and clipped at the
frame edge. A padding ratio around each detection is the knob that closes that
gap, and it is small enough to be selected on the validation split rather than
argued about. The query crops are left alone: the official ones are hand drawn
and the validation ones are ground truth, so both already have the geometry the
model was trained on.

The work has to be batched across frames. Detections average a handful of boxes
per frame, so batching within a frame, as the previous pipeline did, leaves the
accelerator idle. Frames are grouped into chunks of roughly one batch of boxes,
each frame is decoded exactly once, and each chunk is one forward pass.

Embeddings are stored in half precision. The check that this costs nothing is
run in the notebook rather than assumed: the same evaluation is repeated from
the half and the single precision copies and the difference is printed.
"""

import os

import numpy as np
from PIL import Image
from tqdm.auto import tqdm


# --- Crops ------------------------------------------------------------------

def pad_box(box, padding, width, height):
    """Grow a box by a fraction of its size, clipped to the frame."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    if padding:
        dx = 0.5 * padding * (x2 - x1)
        dy = 0.5 * padding * (y2 - y1)
        x1, y1, x2, y2 = x1 - dx, y1 - dy, x2 + dx, y2 + dy
    x1 = int(max(0, min(width - 1, round(x1))))
    y1 = int(max(0, min(height - 1, round(y1))))
    x2 = int(max(x1 + 1, min(width, round(x2))))
    y2 = int(max(y1 + 1, min(height, round(y2))))
    return x1, y1, x2, y2


def crop_boxes(image, boxes, padding=0.0):
    """Cut every box out of one already decoded frame."""
    width, height = image.size
    crops = []
    for box in boxes:
        x1, y1, x2, y2 = pad_box(box, padding, width, height)
        crops.append(np.asarray(image.crop((x1, y1, x2, y2)).convert('RGB')))
    return crops


def plan_chunks(counts, batch_size):
    """Group consecutive frames into chunks holding about batch_size boxes.

    Returns a list of (first frame, last frame exclusive) pairs. A frame with
    more boxes than a whole batch still forms its own chunk, which is correct
    and rare.
    """
    chunks, start, running = [], 0, 0
    for i, count in enumerate(counts):
        running += int(count)
        if running >= batch_size:
            chunks.append((start, i + 1))
            start, running = i + 1, 0
    if start < len(counts):
        chunks.append((start, len(counts)))
    return chunks


class _FrameChunks(object):
    """One item per chunk of frames, returning that chunk's transformed crops."""

    def __init__(self, prw_root, frame_names, boxes, transform, chunks,
                 padding):
        self.prw_root = prw_root
        self.frame_names = frame_names
        self.boxes = boxes
        self.transform = transform
        self.chunks = chunks
        self.padding = padding

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, i):
        import torch
        first, last = self.chunks[i]
        tensors = []
        for f in range(first, last):
            if not len(self.boxes[f]):
                continue
            path = os.path.join(self.prw_root, 'frames',
                                self.frame_names[f] + '.jpg')
            with Image.open(path) as im:
                im.load()
                crops = crop_boxes(im, self.boxes[f], self.padding)
            for crop in crops:
                tensors.append(self.transform(image=crop)['image'])
        if not tensors:
            return torch.zeros(0, 3, 1, 1)
        return torch.stack(tensors)


def _identity(batch):
    """Collate a single already stacked chunk."""
    return batch[0]


# --- Embedding --------------------------------------------------------------

def _forward(model, batch, device, flip, use_amp):
    """One forward pass, optionally averaged with its mirror, L2-normalised."""
    import torch
    import torch.nn.functional as F
    with torch.autocast('cuda', enabled=use_amp and torch.cuda.is_available()):
        out = model(batch)
        if flip:
            out = out.float() + model(torch.flip(batch, dims=[3])).float()
    return F.normalize(out.float(), p=2, dim=1)


def embed_detections(model, prw_root, frame_names, dets, transform,
                     batch_size=128, padding=0.0, flip=False, device='cpu',
                     workers=2, use_amp=True, dtype=np.float16,
                     desc='embedding'):
    """Embed every stored detection, frame by frame, and return them flat.

    Returns the per-frame counts and one (total boxes, dimension) array in half
    precision, in the same order the detections were given, so that any later
    selection of boxes is an indexing operation and never another forward pass.
    """
    import torch
    from torch.utils.data import DataLoader

    counts = np.asarray([len(d) for d in dets], dtype=np.int32)
    boxes = [np.asarray(d, dtype=np.float32) for d in dets]
    chunks = plan_chunks(counts, batch_size)
    dataset = _FrameChunks(prw_root, frame_names, boxes, transform, chunks,
                           padding)
    loader = DataLoader(dataset, batch_size=1, shuffle=False,
                        num_workers=workers, collate_fn=_identity,
                        pin_memory=torch.cuda.is_available(),
                        persistent_workers=workers > 0)

    model.eval()
    gathered = []
    with torch.no_grad():
        for batch in tqdm(loader, desc=desc, total=len(chunks)):
            if not len(batch):
                continue
            feats = _forward(model, batch.to(device, non_blocking=True),
                             device, flip, use_amp)
            gathered.append(feats.cpu().numpy().astype(dtype))

    width = gathered[0].shape[1] if gathered else 0
    values = (np.concatenate(gathered, axis=0) if gathered
              else np.zeros((0, width), dtype=dtype))
    assert len(values) == int(counts.sum()), (
        'embedded %d crops for %d boxes' % (len(values), int(counts.sum())))
    return counts, values


class _CropList(object):
    """Query crops, either read from query_box or cut from their frame."""

    def __init__(self, queries, transform, padding=0.0):
        self.queries = queries
        self.transform = transform
        self.padding = padding

    def __len__(self):
        return len(self.queries.index)

    def __getitem__(self, i):
        row = self.queries.index.iloc[i]
        if self.queries.crop_dir is not None:
            path = os.path.join(self.queries.crop_dir, row['crop'])
            with Image.open(path) as im:
                image = np.asarray(im.convert('RGB'))
        else:
            path = os.path.join(self.queries.prw_root, 'frames',
                                row['frame'] + '.jpg')
            with Image.open(path) as im:
                im.load()
                image = crop_boxes(im, [[row['x1'], row['y1'], row['x2'],
                                         row['y2']]], self.padding)[0]
        return self.transform(image=image)['image']


def embed_queries(model, queries, transform, batch_size=128, flip=False,
                  device='cpu', workers=2, use_amp=True, dtype=np.float16,
                  desc='queries'):
    """Embed the query crops. One row per query, in the query set's order."""
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(_CropList(queries, transform), batch_size=batch_size,
                        shuffle=False, num_workers=workers,
                        pin_memory=torch.cuda.is_available(),
                        persistent_workers=workers > 0)
    model.eval()
    gathered = []
    with torch.no_grad():
        for batch in tqdm(loader, desc=desc):
            feats = _forward(model, batch.to(device, non_blocking=True),
                             device, flip, use_amp)
            gathered.append(feats.cpu().numpy().astype(dtype))
    return (np.concatenate(gathered, axis=0) if gathered
            else np.zeros((0, 0), dtype=dtype))


def renormalise(values):
    """Read half precision embeddings back as unit vectors in single precision.

    Rounding to half breaks the unit norm in the fourth decimal, and the
    evaluator asserts nothing about it, so the norm is restored on the way in
    rather than trusted on the way out.
    """
    values = np.asarray(values, dtype=np.float32)
    if not len(values):
        return values
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)
