"""The search protocol: the objects the evaluator expects, and how it is used.

The provided evaluator, eval_search_prw, is the contract this whole notebook is
graded against, and the assignment forbids changing its internals. Everything
here therefore adapts to it rather than around it.

What it actually requires is narrow and undocumented, so it is written down
once. A gallery is any object with a length, an annotations list and an
img_prefix attribute; each annotation is a dictionary carrying img_name, boxes
as an (N, 4) array of x1, y1, x2, y2, pids as an (N,) integer array, and
cam_id. A query set is the same object with one box per entry. Detections and
features arrive as lists aligned index for index with the gallery annotations.

Two decisions in this module deserve their reasons.

The annotations are read through reid_utils.dataset.load_annotation, which
tries all three variable names PRW uses in its .mat files. Twenty-three frames
store their boxes under anno_file and one under anno_previous; a reader that
knows only box_new treats those as empty and silently loses 181 boxes, 164 of
them in the test split, so only a reader that knows all three recovers the
25,062 test boxes the dataset ships.

Boxes are clipped to the frame. PRW annotates people who are partly outside
the image, and a detector never returns a box that leaves the image, so an
unclipped ground truth box is systematically harder to match than the same
person clipped. Clipping is also what the Re-ID study did when it cut its
crops, so the two stages agree on what a box is.
"""

import contextlib
import io
import os

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from reid_utils import dataset as prep


# --- The gallery and the queries --------------------------------------------

class Gallery(object):
    """The frames a query is searched in, in the shape the evaluator wants.

    img_prefix is an attribute and not a method. The evaluator reads it as an
    attribute, so defining it as a method would hand the evaluator a bound
    method rather than a path.
    """

    def __init__(self, prw_root, frame_names, name='', desc=None):
        self.prw_root = prw_root
        self.img_prefix = os.path.join(prw_root, 'frames')
        self.name = name
        self.frame_names = list(frame_names)
        self.annotations = []
        iterator = tqdm(self.frame_names, desc=desc) if desc else self.frame_names
        for frame in iterator:
            self.annotations.append(_annotate(prw_root, frame))

        # Where every frame is, and the frames and box of every identity.
        self.position, self.occurrences = {}, {}
        for f, anno in enumerate(self.annotations):
            self.position[anno['img_name']] = f
            for box, pid in zip(anno['boxes'], anno['pids']):
                self.occurrences.setdefault(int(pid), {}).setdefault(f, box)

    def __len__(self):
        return len(self.annotations)


class QuerySet(object):
    """One person per entry, with the box that defines them.

    crops says where the pixels of a query come from. The official queries are
    the hand-drawn images in query_box, so they are read from file; the
    validation queries have no such folder and are cut from their frame.
    """

    def __init__(self, prw_root, index, name='', crop_dir=None):
        self.prw_root = prw_root
        self.img_prefix = os.path.join(prw_root, 'frames')
        self.crop_dir = crop_dir
        self.name = name
        self.index = index.reset_index(drop=True)
        self.annotations = []
        for row in self.index.itertuples():
            self.annotations.append({
                'img_name': row.frame + '.jpg',
                'boxes': np.array([[row.x1, row.y1, row.x2, row.y2]],
                                  dtype=np.float32),
                'pids': np.array([row.pid], dtype=np.int32),
                'cam_id': int(row.cam)})

    def __len__(self):
        return len(self.annotations)


def _annotate(prw_root, frame):
    """One frame's annotation dictionary, clipped to the image."""
    path = os.path.join(prw_root, 'frames', frame + '.jpg')
    with Image.open(path) as im:
        width, height = im.size
    raw = prep.load_annotation(prw_root, frame)
    boxes, pids = [], []
    for row in raw:
        x1 = float(np.clip(row[1], 0, width))
        y1 = float(np.clip(row[2], 0, height))
        x2 = float(np.clip(row[1] + row[3], 0, width))
        y2 = float(np.clip(row[2] + row[4], 0, height))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        boxes.append([x1, y1, x2, y2])
        pids.append(int(row[0]))
    cam, _, _ = prep.parse_frame_name(frame)
    return {'img_name': frame + '.jpg',
            'boxes': np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            'pids': np.asarray(pids, dtype=np.int32),
            'cam_id': int(cam), 'width': width, 'height': height}


# --- The official query set -------------------------------------------------

def official_query_index(prw_root):
    """The 2,057 queries PRW ships, from query_info.txt and query_box.

    query_info.txt gives the identity, the box in the coordinates of the source
    frame, and the frame it was drawn on. The pixels the model sees are the
    hand-drawn crop in query_box, not that box re-cut from the frame, and the
    two do not always agree; the box is what the evaluator uses to exclude the
    query's own frame, the crop is what is embedded.
    """
    crop_dir = os.path.join(prw_root, 'query_box')
    rows = []
    with open(os.path.join(prw_root, 'query_info.txt')) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 6:
                continue
            pid, frame = int(parts[0]), parts[5]
            if pid <= 0:
                continue
            crop = '%d_%s.jpg' % (pid, frame)
            if not os.path.exists(os.path.join(crop_dir, crop)):
                continue
            x, y, w, h = (float(v) for v in parts[1:5])
            cam, _, _ = prep.parse_frame_name(frame)
            rows.append({'pid': pid, 'frame': frame, 'cam': cam, 'crop': crop,
                         'x1': x, 'y1': y, 'x2': x + w, 'y2': y + h,
                         'width': w, 'height': h, 'area': w * h})
    return pd.DataFrame(rows)


def official_queries(prw_root):
    """The official query set, ready to hand to the evaluator."""
    index = official_query_index(prw_root)
    return QuerySet(prw_root, index, name='official',
                    crop_dir=os.path.join(prw_root, 'query_box'))


# --- Validation queries -----------------------------------------------------

def validation_query_index(gallery, min_frames=2):
    """Build a query set out of the ground truth of a gallery.

    The validation half of PRW ships no query folder, so the queries have to be
    constructed. The rule mirrors the one the Re-ID study used: one query per
    identity and camera, taking the largest box that identity has under that
    camera, and only for identities that appear in more than one frame, since a
    query whose person is nowhere else in the gallery cannot be scored at all
    and would make the evaluator divide by zero.
    """
    rows = []
    for anno in gallery.annotations:
        frame = anno['img_name'][:-4]
        for box, pid in zip(anno['boxes'], anno['pids']):
            if pid <= 0:
                continue
            rows.append({'pid': int(pid), 'frame': frame,
                         'cam': anno['cam_id'],
                         'x1': float(box[0]), 'y1': float(box[1]),
                         'x2': float(box[2]), 'y2': float(box[3]),
                         'width': float(box[2] - box[0]),
                         'height': float(box[3] - box[1]),
                         'area': float((box[2] - box[0]) * (box[3] - box[1]))})
    if not rows:
        return pd.DataFrame(columns=['pid', 'frame', 'cam', 'x1', 'y1', 'x2',
                                     'y2', 'width', 'height', 'area'])
    table = pd.DataFrame(rows)
    frames_per_pid = table.groupby('pid')['frame'].nunique()
    table = table[table['pid'].map(frames_per_pid) >= min_frames]
    chosen = table.sort_values('area', ascending=False)
    chosen = chosen.groupby(['pid', 'cam'], as_index=False).first()
    return chosen.sort_values(['pid', 'cam']).reset_index(drop=True)


def validation_queries(prw_root, gallery, name='validation'):
    """The validation query set, cut from the frames rather than read from disk."""
    index = validation_query_index(gallery)
    return QuerySet(prw_root, index, name=name, crop_dir=None)


# --- Calling the evaluation function ----------------------------------------

def _quiet(fn, *args, **kwargs):
    """Run the evaluator without its three lines of printing."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def evaluate(evaluator, gallery, queries, dets, feats, query_feats,
             det_thresh, ignore_cam_id=True, quiet=False):
    """Call the provided evaluator, unchanged, and return what it returns.

    The features are checked for unit norm first. The evaluator's comment says
    it expects L2-normalised features and it neither normalises nor asserts,
    so the assertion lives here instead.
    """
    assert_normalised(query_feats)
    assert_normalised([f for f in feats if len(f)][:64])
    call = (_quiet if quiet else lambda fn, *a, **k: fn(*a, **k))
    return call(evaluator, gallery, queries, dets, feats, query_feats,
                det_thresh, ignore_cam_id)


def assert_normalised(features, tolerance=2e-3):
    """Refuse features whose rows are not unit vectors.

    A query feature arrives as one vector and a gallery block as a matrix, so
    both shapes are accepted.
    """
    for block in features:
        block = np.asarray(block, dtype=np.float32)
        if block.ndim == 1:
            block = block.reshape(1, -1)
        if not block.size:
            continue
        norms = np.linalg.norm(block, axis=1)
        worst = float(np.abs(norms - 1).max())
        if worst > tolerance:
            raise ValueError('features are not L2-normalised, worst norm '
                             'deviates by %.4f' % worst)
