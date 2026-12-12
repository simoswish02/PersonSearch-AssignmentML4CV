"""Preparing the PRW crops, the identity splits and the loaders.

Person re-identification consumes crops, not frames, so everything here turns
the frame-level PRW annotations into a crop-level index and then slices that
index three ways: training, validation and test.

Two decisions are worth reading before the code.

The first is the validation protocol. PRW ships no validation index, and
frame_train.mat merges the official train and validation splits, so a
validation set has to be reconstructed. It is reconstructed exactly as the
detector study reconstructs it, by holding out the last tenth of every camera
and segment as one contiguous block, because identity tracks run for up to
twenty-eight consecutive annotated frames and a random draw would scatter
near-duplicate frames on both sides of the split. Re-identification then adds a
requirement detection does not have: the validation identities must be unseen,
because the test protocol is open set. Identities that appear only in the
held-out tail are too few to select on, so the identities that appear in the
tail and contribute at most a handful of crops to the training frames are held
out as well, and their training crops are deleted rather than relabelled.

The second is the crop cache. Reading a crop out of its 1920x1080 frame costs
a full JPEG decode, and an identity-balanced sampler deliberately draws crops
from unrelated frames, so nothing can be amortised within a batch. Decoding the
training set once per epoch dominates the runtime of the whole study. The crops
are therefore written out once, and the datasets read those small files.
"""

import glob
import json
import os

import numpy as np
import pandas as pd
import scipy.io
from PIL import Image
from tqdm.auto import tqdm

# The PRW annotation files do not all use the same variable name for the box
# matrix: 11,792 of the 11,816 files use box_new, 23 use anno_file and one uses
# anno_previous. A reader that only knows box_new treats those 24 frames as
# empty and silently loses 181 boxes, 164 of them in the test frames.
ANNOTATION_KEYS = ('box_new', 'anno_file', 'anno_previous')

# Kept to match the evaluation pipeline, which filters detections below this
# area. On PRW it removes nothing: the smallest annotated box covers 1,224
# square pixels. It is applied anyway so the training crops are drawn from the
# same population as the crops the deployed pipeline will see.
MIN_BOX_AREA = 100


# --- Locating the dataset ---------------------------------------------------

def find_dir(markers, extra_roots=(), max_depth=5):
    """Find a directory containing every name in markers, breadth first.

    The datasets are attached to the Kaggle session as inputs, but the exact
    mount path depends on how they were added, so it is searched for rather
    than hardcoded.
    """
    roots = list(extra_roots) + sorted(glob.glob('/kaggle/input/*')) + ['.']
    queue = [(os.path.abspath(r), 0) for r in roots if os.path.isdir(r)]
    seen = set()
    while queue:
        current, depth = queue.pop(0)
        if current in seen:
            continue
        seen.add(current)
        try:
            entries = os.listdir(current)
        except OSError:
            continue
        if all(m in entries for m in markers):
            return current
        if depth < max_depth:
            for name in sorted(entries):
                child = os.path.join(current, name)
                if os.path.isdir(child):
                    queue.append((child, depth + 1))
    return None


# --- Reading the PRW annotations --------------------------------------------

def load_annotation(prw_root, frame_name):
    """Return the boxes of one frame as an (N, 5) array of pid, x, y, w, h."""
    path = os.path.join(prw_root, 'annotations', frame_name + '.jpg.mat')
    raw = scipy.io.loadmat(path)
    for key in ANNOTATION_KEYS:
        if key in raw:
            boxes = np.atleast_2d(np.asarray(raw[key], dtype=float))
            return boxes if boxes.size else np.zeros((0, 5))
    return np.zeros((0, 5))


def load_split_frames(prw_root, split):
    """Return the frame names of the train or test split, without extension."""
    raw = scipy.io.loadmat(os.path.join(prw_root, 'frame_' + split + '.mat'))
    key = next(k for k in raw if not k.startswith('__'))
    names = [str(np.squeeze(v)).strip() for v in np.asarray(raw[key]).ravel()]
    return sorted(n[:-4] if n.endswith('.jpg') else n for n in names)


def parse_frame_name(name):
    """Decode c{cam}s{seq}_{index} into its three integers."""
    cam, _, rest = name[1:].partition('s')
    seq, _, idx = rest.partition('_')
    return int(cam), int(seq), int(idx)


# --- Validation split -------------------------------------------------------

def build_validation_split(frame_names, val_fraction):
    """Split frames into train and validation by holding out segment tails.

    The frames are grouped by camera and segment, each group is sorted by its
    position in the original video, and the final val_fraction of each group is
    held out. Because the held-out frames form one contiguous block per
    segment, at most one person can be in view across the boundary, whereas a
    random draw would scatter near-duplicate frames on both sides.

    This is the same function the detector study uses, reproduced here so that
    the two notebooks can be uploaded separately and still agree on the split.

    Returns two lists of frame names. Deterministic, no random draw.
    """
    groups = {}
    for name in frame_names:
        cam, seq, idx = parse_frame_name(name)
        groups.setdefault((cam, seq), []).append((idx, name))

    train_names, val_names = [], []
    for key in sorted(groups):
        ordered = [n for _, n in sorted(groups[key])]
        n_val = int(round(len(ordered) * val_fraction))
        train_names.extend(ordered[:len(ordered) - n_val])
        val_names.extend(ordered[len(ordered) - n_val:])
    return train_names, val_names


# --- The crop index ---------------------------------------------------------

def build_crop_index(prw_root, frame_names, desc='frames'):
    """Turn frame annotations into one row per crop.

    Frame sizes are read from the JPEG header rather than by decoding, which is
    the difference between a few seconds and a few minutes over 11,816 frames.
    Boxes are clipped to the image, and the crop file name is derived from the
    frame and the box position within it, so it is stable across runs.
    """
    rows = []
    for name in tqdm(frame_names, desc=desc):
        with Image.open(os.path.join(prw_root, 'frames', name + '.jpg')) as im:
            width, height = im.size
        cam, seq, fidx = parse_frame_name(name)
        for k, box in enumerate(load_annotation(prw_root, name)):
            pid = int(box[0])
            # The far corner is computed from the raw corner, before clipping:
            # clipping the near corner first would shift a box that starts
            # outside the frame instead of cutting it.
            x, y, w, h = (float(v) for v in box[1:5])
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(float(width), x + w), min(float(height), y + h)
            area = (x2 - x1) * (y2 - y1)
            if x2 - x1 < 2 or y2 - y1 < 2 or area < MIN_BOX_AREA:
                continue
            rows.append({'frame': name, 'cam': cam, 'seq': seq, 'fidx': fidx,
                         'pid': pid, 'x1': int(x1), 'y1': int(y1),
                         'x2': int(x2), 'y2': int(y2), 'area': area,
                         'crop': '%s_%02d.jpg' % (name, k)})
    return pd.DataFrame(rows)


def holdout_tradeoff(index, train_frames, val_frames, thresholds=(0, 10, 15, 20, 30, 50)):
    """Show what each hold-out threshold costs and buys.

    The threshold is the largest number of training crops an identity may
    contribute and still be held out for validation. Zero means holding out
    only the identities that never appear in a training frame, which costs no
    training data at all but yields very few queries.
    """
    rows = []
    for t in thresholds:
        split = build_reid_split(index, train_frames, val_frames,
                                 max_train_crops=t)
        rows.append({'max train crops': t,
                     'query identities': len(split.query_ids),
                     'queries': len(split.query_index),
                     'train crops lost': split.train_crops_lost,
                     'train crops kept': len(split.train_index),
                     'train identities': len(split.label_of_pid)})
    return pd.DataFrame(rows).set_index('max train crops')


def build_reid_split(index, train_frames, val_frames, max_train_crops=20):
    """Carve training, validation gallery and validation query sets.

    Identities are held out for validation when they appear in the validation
    frames and contribute at most max_train_crops crops to the training frames.
    Their training crops are dropped outright rather than relabelled: masking
    them out of the loss happens to work today, but it would let them back in
    the moment unlabelled crops were ever promoted to their own identities.

    The validation gallery is every crop of the validation frames, ambiguous
    crops included, so that the identities which were not held out act as
    distractors exactly as PRW's own training identities do inside its test
    frames. One query is taken per identity and camera, the largest box, which
    is the rule PRW follows for its 2,057 queries.
    """
    train_set, val_set = set(train_frames), set(val_frames)
    in_train = index[index['frame'].isin(train_set)]
    in_val = index[index['frame'].isin(val_set)]

    labelled_train = in_train[in_train['pid'] > 0]
    train_counts = labelled_train['pid'].value_counts()
    val_pids = set(in_val[in_val['pid'] > 0]['pid'].unique())
    held_out = sorted(p for p in val_pids
                      if train_counts.get(p, 0) <= max_train_crops)

    train_index = labelled_train[~labelled_train['pid'].isin(held_out)]
    train_crops_lost = len(labelled_train) - len(train_index)
    kept_pids = sorted(train_index['pid'].unique())
    label_of_pid = dict((pid, i) for i, pid in enumerate(kept_pids))

    gallery_index = in_val
    candidates = in_val[in_val['pid'].isin(held_out)]
    picks = (candidates.sort_values('area', ascending=False)
             .groupby(['pid', 'cam'], as_index=False).head(1))

    # A query is only usable if a positive survives once its own frame is
    # excluded from its own ranking, which is the PRW convention.
    positives = candidates.groupby('pid')['frame'].nunique()
    usable = [row.Index for row in picks.itertuples()
              if positives.get(row.pid, 0) > 1]
    query_index = picks.loc[usable].sort_values(['pid', 'cam'])

    return _Split(train_index=train_index.reset_index(drop=True),
                  gallery_index=gallery_index.reset_index(drop=True),
                  query_index=query_index.reset_index(drop=True),
                  query_ids=sorted(query_index['pid'].unique()),
                  held_out_ids=held_out,
                  label_of_pid=label_of_pid,
                  train_crops_lost=train_crops_lost)


class _Split(object):
    """The four index slices plus the label map, as one returned object."""

    def __init__(self, **fields):
        self.__dict__.update(fields)

    def __repr__(self):
        return ('Split(train=%d crops over %d identities, gallery=%d crops, '
                'query=%d over %d identities)'
                % (len(self.train_index), len(self.label_of_pid),
                   len(self.gallery_index), len(self.query_index),
                   len(self.query_ids)))


def split_report(split, test_index=None):
    """Summarise the splits as one table, for the notebook to display."""
    rows = [{'split': 'train', 'frames': split.train_index['frame'].nunique(),
             'crops': len(split.train_index), 'ambiguous': 0,
             'identities': len(split.label_of_pid), 'queries': 0},
            {'split': 'val gallery',
             'frames': split.gallery_index['frame'].nunique(),
             'crops': len(split.gallery_index),
             'ambiguous': int((split.gallery_index['pid'] == -2).sum()),
             'identities': int((split.gallery_index['pid'] > 0).sum() and
                               split.gallery_index[
                                   split.gallery_index['pid'] > 0]
                               ['pid'].nunique()),
             'queries': len(split.query_index)}]
    if test_index is not None:
        rows.append({'split': 'test gallery',
                     'frames': test_index['frame'].nunique(),
                     'crops': len(test_index),
                     'ambiguous': int((test_index['pid'] == -2).sum()),
                     'identities': int(test_index[test_index['pid'] > 0]
                                       ['pid'].nunique()),
                     'queries': 0})
    return pd.DataFrame(rows).set_index('split')


# --- The crop cache ---------------------------------------------------------

def _cache_marker(out_dir):
    return os.path.join(out_dir, '.crops_complete')


def crops_are_complete(out_dir, expected):
    """Return the recorded count only when every crop is still on disk."""
    marker = _cache_marker(out_dir)
    if not os.path.exists(marker):
        return None
    with open(marker) as fh:
        recorded = json.load(fh)
    if recorded.get('count') != expected:
        return None
    if len(glob.glob(os.path.join(out_dir, '*.jpg'))) != expected:
        return None
    return recorded


def extract_crops(prw_root, index, out_dir, quality=95):
    """Write every crop of the index once, grouped by frame.

    The rows are visited frame by frame so each frame is decoded exactly once,
    whatever order the index happens to be in. Re-running is free: a completion
    marker recording the expected count short-circuits the whole pass, and the
    marker is only trusted when the files are still there.
    """
    os.makedirs(out_dir, exist_ok=True)
    done = crops_are_complete(out_dir, len(index))
    if done:
        print('  crop cache already complete: %d crops in %s'
              % (len(index), out_dir))
        return out_dir

    for frame, rows in tqdm(index.groupby('frame'), desc='crops'):
        with Image.open(os.path.join(prw_root, 'frames', frame + '.jpg')) as im:
            im = im.convert('RGB')
            for row in rows.itertuples():
                dest = os.path.join(out_dir, row.crop)
                if os.path.exists(dest):
                    continue
                im.crop((row.x1, row.y1, row.x2, row.y2)).save(
                    dest, 'JPEG', quality=quality)

    with open(_cache_marker(out_dir), 'w') as fh:
        json.dump({'count': len(index)}, fh)
    print('  wrote %d crops to %s' % (len(index), out_dir))
    return out_dir


# --- Datasets and loaders ---------------------------------------------------

def build_transforms(height, width, aggressive=True):
    """Return the training and evaluation transforms.

    The aggressive pipeline adds to the horizontal flip a colour jitter, coarse
    dropout and a light dose of noise, blur, shadow and fog; the light one
    keeps only the flip and a mild colour jitter. Evaluation only resizes and
    normalises.
    """
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    norm = A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    if aggressive:
        train_tf = A.Compose([
            A.Resize(height, width),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3,
                          hue=0.15, p=0.6),
            A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
            A.HueSaturationValue(15, 30, 20, p=0.5),
            A.CoarseDropout(num_holes_range=(1, 5),
                            hole_height_range=(8, 32),
                            hole_width_range=(8, 16), p=0.5),
            A.OneOf([A.GaussNoise(std_range=(0.04, 0.2), p=1),
                     A.ISONoise(color_shift=(0.01, 0.05),
                                intensity=(0.1, 0.5), p=1)], p=0.4),
            A.OneOf([A.MotionBlur(blur_limit=5, p=1),
                     A.GaussianBlur(blur_limit=(3, 7), p=1)], p=0.3),
            A.RandomShadow(shadow_roi=(0, 0, 1, 1),
                           num_shadows_limit=(1, 2), p=0.3),
            A.RandomFog(fog_coef_range=(0.1, 0.3), alpha_coef=0.1, p=0.2),
            norm, ToTensorV2(),
        ])
    else:
        train_tf = A.Compose([
            A.Resize(height, width), A.HorizontalFlip(p=0.5),
            A.ColorJitter(0.2, 0.2, 0.2, 0.1, p=0.5), norm, ToTensorV2(),
        ])
    test_tf = A.Compose([A.Resize(height, width), norm, ToTensorV2()])
    return train_tf, test_tf


class _WithErasing(object):
    """An albumentations pipeline followed by random erasing on the tensor."""

    def __init__(self, transform, p):
        from torchvision.transforms import RandomErasing
        self.transform = transform
        # Erased pixels take the value 0 of the normalised image, which is the
        # ImageNet mean colour, with the area and aspect ranges of the method.
        self.erase = RandomErasing(p=p, scale=(0.02, 0.4), ratio=(0.3, 3.3),
                                   value=0)

    def __call__(self, image):
        out = self.transform(image=image)
        out['image'] = self.erase(out['image'])
        return out


def build_reference_transforms(height, width, pad=10, erasing=0.5):
    """The training transform of the published re-identification recipes.

    A horizontal flip, a padding of pad pixels followed by a random crop back
    to the input size, and random erasing (Zhong et al., 2020), as in the
    strong baseline of Luo et al. (2019) and in TransReID. The generic
    baselines train with it because it belongs to the recipe their
    initialisation was published with. Evaluation uses the transform of
    build_transforms.
    """
    import albumentations as A
    import cv2
    from albumentations.pytorch import ToTensorV2

    norm = A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    base = A.Compose([
        A.Resize(height, width),
        A.HorizontalFlip(p=0.5),
        A.PadIfNeeded(min_height=height + 2 * pad, min_width=width + 2 * pad,
                      border_mode=cv2.BORDER_CONSTANT, fill=0),
        A.RandomCrop(height, width),
        norm, ToTensorV2(),
    ])
    return _WithErasing(base, erasing)


class CropDataset(object):
    """Crops read from the cache, with their identity, camera and frame.

    label is the contiguous training label, or -1 for a crop whose identity is
    not part of the training label space, which covers both the ambiguous
    crops and the held-out validation identities.
    """

    def __init__(self, index, crop_dir, transform, label_of_pid=None):
        self.index = index.reset_index(drop=True)
        self.crop_dir = crop_dir
        self.transform = transform
        self.label_of_pid = label_of_pid or {}
        self.labels = [self.label_of_pid.get(int(p), -1)
                       for p in self.index['pid']]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        row = self.index.iloc[i]
        with Image.open(os.path.join(self.crop_dir, row['crop'])) as im:
            image = np.asarray(im.convert('RGB'))
        image = self.transform(image=image)['image']
        return (image, self.labels[i], int(row['pid']), int(row['cam']),
                row['frame'], row['crop'])


class QueryBoxDataset(object):
    """The 2,057 hand-drawn query crops PRW ships in query_box.

    These are the official test queries and are used only for the final
    evaluation. They are hand-drawn rather than taken from the annotations,
    which is a difference from the validation queries worth remembering when
    the two numbers are compared.
    """

    def __init__(self, prw_root, transform):
        self.root = os.path.join(prw_root, 'query_box')
        self.transform = transform
        rows = []
        with open(os.path.join(prw_root, 'query_info.txt')) as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 6:
                    continue
                pid, frame = int(parts[0]), parts[5]
                if pid <= 0:
                    continue
                name = '%d_%s.jpg' % (pid, frame)
                if os.path.exists(os.path.join(self.root, name)):
                    cam, _, _ = parse_frame_name(frame)
                    rows.append({'crop': name, 'pid': pid, 'cam': cam,
                                 'frame': frame})
        self.index = pd.DataFrame(rows)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        row = self.index.iloc[i]
        with Image.open(os.path.join(self.root, row['crop'])) as im:
            image = np.asarray(im.convert('RGB'))
        image = self.transform(image=image)['image']
        return (image, -1, int(row['pid']), int(row['cam']), row['frame'],
                row['crop'])


def make_pk_sampler(labels, m=4, batch_size=128):
    """Draw batches holding m crops of each of batch_size / m identities.

    Without this the loader shuffles uniformly, and with hundreds of identities
    in a long-tailed distribution most of them arrive as singletons: a triplet
    miner sees no positive pair for them and they contribute nothing. The
    identities that need the signal most are exactly the ones that lose it.
    """
    from pytorch_metric_learning.samplers import MPerClassSampler
    return MPerClassSampler(labels, m=m, batch_size=batch_size,
                            length_before_new_iter=len(labels))


def make_loader(dataset, batch_size, workers=4, sampler=None, shuffle=False):
    """Wrap a dataset in a DataLoader with the settings shared by every run.

    Workers are kept alive between passes. Without that, every epoch and every
    evaluation builds a fresh iterator, forks a new set of worker processes and
    tears the old ones down, and the teardown races with the interpreter often
    enough to print a page of harmless multiprocessing tracebacks into the
    notebook. The work is correct either way, but the output is unreadable.

    Passing workers=0 turns multiprocessing off altogether, which is the right
    choice for the small validation loaders: forking four processes to read a
    couple of thousand small crops costs more than it saves.
    """
    from torch.utils.data import DataLoader
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                      shuffle=shuffle and sampler is None,
                      num_workers=workers, pin_memory=True,
                      persistent_workers=workers > 0,
                      drop_last=sampler is not None)
