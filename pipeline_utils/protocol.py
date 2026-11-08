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
them in the test split. That is the difference between the 24,898 test boxes
the previous pipeline measured and the 25,062 the dataset ships.

Boxes are clipped to the frame. PRW annotates people who are partly outside
the image, and a detector never returns a box that leaves the image, so an
unclipped ground truth box is systematically harder to match than the same
person clipped. Clipping is also what the Re-ID study did when it cut its
crops, so the two stages agree on what a box is.

The last section implements a small identity that turns out to matter a great
deal: eval_search_prw computes similarity as feat_g.dot(feat_p) and never
constrains the feature dimension. Handing it one-dimensional features whose
value is the similarity therefore reproduces any similarity function at all,
under the official matching, the official recall scaling and the official
ranking, without touching a line of it. Called with a one-query query set it
returns that query's average precision, which is what every per-query figure
below is built from, and it is how re-ranking is scored without being allowed
to rewrite the evaluator.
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
    attribute, and the previous pipeline defined it as a method, so its return
    value was a bound object rather than a path.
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

    def __len__(self):
        return len(self.annotations)

    def index_of(self):
        """Map each frame name, with its extension, to its position."""
        return dict((a['img_name'], i) for i, a in enumerate(self.annotations))

    def box_table(self):
        """Every ground truth box as one row, for the statistics and figures."""
        rows = []
        for anno in self.annotations:
            for box, pid in zip(anno['boxes'], anno['pids']):
                rows.append({'frame': anno['img_name'], 'cam': anno['cam_id'],
                             'pid': int(pid), 'x1': box[0], 'y1': box[1],
                             'x2': box[2], 'y2': box[3],
                             'width': box[2] - box[0],
                             'height': box[3] - box[1]})
        return pd.DataFrame(rows)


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


class SingleQuery(object):
    """A view of one entry of a query set, for the per-query calls below."""

    def __init__(self, queries, position):
        self.img_prefix = queries.img_prefix
        self.annotations = [queries.annotations[position]]

    def __len__(self):
        return 1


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

def validation_query_index(gallery, keep_pids=None, min_frames=2):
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
            if pid <= 0 or (keep_pids is not None and int(pid) not in keep_pids):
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


def validation_queries(prw_root, gallery, keep_pids=None, name='validation'):
    """The validation query set, cut from the frames rather than read from disk."""
    index = validation_query_index(gallery, keep_pids=keep_pids)
    return QuerySet(prw_root, index, name=name, crop_dir=None)


def annotate_queries(queries, gallery):
    """Add, to a query index, what the gallery says about each query.

    n_gt_frames is the number of gallery frames other than the query's own that
    contain the identity. It is the denominator of the recall the evaluator
    scales every average precision by, so it is the single most informative
    attribute a query has, and it is what the stratified figures group on.
    """
    per_pid = {}
    for anno in gallery.annotations:
        for pid in set(int(p) for p in anno['pids']):
            per_pid.setdefault(pid, set()).add(anno['img_name'])
    index = queries.index.copy()
    index['n_gt_frames'] = [
        len(per_pid.get(int(row.pid), set()) - {row.frame + '.jpg'})
        for row in index.itertuples()]
    crowding = dict((a['img_name'], len(a['pids'])) for a in gallery.annotations)
    index['frame_crowding'] = [crowding.get(row.frame + '.jpg', 0)
                               for row in index.itertuples()]
    queries.index = index
    return index


# --- Reading the evaluator before trusting it -------------------------------

def effective_iou_thresholds(gallery, queries):
    """The IoU threshold the evaluator will actually apply, box by box.

    The assignment states a match needs IoU above 0.5. The evaluator relaxes
    that for small boxes, to min(0.5, wh / ((w + 10)(h + 10))), so a short
    person is matched at a lower bar than a tall one. It is a deviation from
    the stated protocol, it is in the provided code, and it is left alone; what
    can be done is to measure how often it bites.
    """
    wanted = set(int(a['pids'][0]) for a in queries.annotations)
    values = []
    for anno in gallery.annotations:
        for box, pid in zip(anno['boxes'], anno['pids']):
            if int(pid) not in wanted:
                continue
            w, h = box[2] - box[0], box[3] - box[1]
            values.append(min(0.5, (w * h) / ((w + 10) * (h + 10))))
    return np.asarray(values)


def preflight(gallery, queries, dets=None, det_thresh=None):
    """Count, on this data, the conditions the evaluator does not guard against.

    Three of the findings in docs/CODE_REVIEW.md are crashes waiting for the
    right input rather than wrong arithmetic. None of them can be repaired,
    because the evaluator may not be edited, so instead the input is measured
    and the verdict is printed. Returns one row per finding.
    """
    per_pid = {}
    for anno in gallery.annotations:
        for pid in set(int(p) for p in anno['pids']):
            per_pid.setdefault(pid, set()).add(anno['img_name'])

    zero_gt = 0
    for anno in queries.annotations:
        pid = int(anno['pids'][0])
        if not (per_pid.get(pid, set()) - {anno['img_name']}):
            zero_gt += 1

    duplicated = 0
    wanted = set(int(a['pids'][0]) for a in queries.annotations)
    for anno in gallery.annotations:
        pids = [int(p) for p in anno['pids'] if int(p) in wanted]
        duplicated += len(pids) - len(set(pids))

    thin = None
    if dets is not None and det_thresh is not None:
        total = sum(int((d[:, 4] >= det_thresh).sum()) for d in dets)
        thin = int(total < 10)

    thresholds = effective_iou_thresholds(gallery, queries)
    relaxed = float((thresholds < 0.5).mean() * 100) if len(thresholds) else 0.0

    rows = [
        {'Finding': 'A1 division by zero',
         'Condition': 'a query whose identity is in no other gallery frame',
         'Occurrences': zero_gt,
         'Verdict': 'dormant' if zero_gt == 0 else 'LIVE, the run would crash'},
        {'Finding': 'A2 index error',
         'Condition': 'fewer than ten scored detections in the whole gallery',
         'Occurrences': '-' if thin is None else thin,
         'Verdict': 'not applicable' if thin is None else
                    ('dormant' if thin == 0 else 'LIVE')},
        {'Finding': 'A6 first box only',
         'Condition': 'a query identity annotated twice in one gallery frame',
         'Occurrences': duplicated,
         'Verdict': 'dormant' if duplicated == 0 else
                    'live, one box per frame is scored'},
        {'Finding': 'adaptive IoU threshold',
         'Condition': 'ground truth boxes matched below the stated IoU 0.5',
         'Occurrences': '%.2f%% of boxes' % relaxed,
         'Verdict': 'dormant, no PRW box is small enough' if relaxed == 0 else
                    'live, %.2f%% of boxes are matched at a lower bar' % relaxed},
    ]
    return pd.DataFrame(rows).set_index('Finding')


# --- Scoring one query at a time --------------------------------------------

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
    both shapes are accepted. A single-column block is a similarity handed over
    through the one-dimensional identity of this module rather than an
    embedding, and is skipped.
    """
    for block in features:
        block = np.asarray(block, dtype=np.float32)
        if block.ndim == 1:
            block = block.reshape(1, -1)
        if not block.size or block.shape[1] == 1:
            continue
        norms = np.linalg.norm(block, axis=1)
        worst = float(np.abs(norms - 1).max())
        if worst > tolerance:
            raise ValueError('features are not L2-normalised, worst norm '
                             'deviates by %.4f' % worst)


def score_one(evaluator, gallery, queries, position, similarities, dets,
              det_thresh, ignore_cam_id=True):
    """The average precision of a single query, under any similarity at all.

    similarities is one array per gallery frame, aligned with the annotations,
    holding this query's similarity to each detection in that frame. It is
    handed to the evaluator as a one-column feature matrix against a query
    feature of one, so that feat_g.dot(feat_p) reproduces it exactly. Nothing
    else about the call differs from the batched one, so the number that comes
    back is this query's average precision under the official protocol.
    """
    feats = [np.asarray(s, dtype=np.float32).reshape(-1, 1)
             for s in similarities]
    one = SingleQuery(queries, position)
    try:
        ret = _quiet(evaluator, gallery, one, dets, feats,
                     [np.ones(1, dtype=np.float32)], det_thresh, ignore_cam_id)
    except (ZeroDivisionError, IndexError) as e:
        # The two unguarded paths of the evaluator. They are dormant on PRW,
        # measured by preflight(), but one bad query must not lose the run.
        return {'ap': float('nan'), 'top1': float('nan'), 'error': type(e).__name__,
                'results': None}
    return {'ap': float(ret['mAP']), 'top1': float(ret['accs'][0]),
            'error': None, 'results': ret['results'][0]}


def per_query(evaluator, gallery, queries, similarity_of, dets, det_thresh,
              ignore_cam_id=True, desc='queries'):
    """Score every query one at a time and collect the ranked results.

    similarity_of(position) returns the per-frame similarity arrays for one
    query. Returns a frame of average precisions and top-1 flags, plus the
    evaluator's own top-ten record for each query, which is what the
    qualitative figures are drawn from.
    """
    aps, top1, errors, records = [], [], [], []
    for position in tqdm(range(len(queries)), desc=desc):
        out = score_one(evaluator, gallery, queries, position,
                        similarity_of(position), dets, det_thresh,
                        ignore_cam_id)
        aps.append(out['ap'])
        top1.append(out['top1'])
        errors.append(out['error'])
        records.append(out['results'])
    table = queries.index.copy()
    table['ap'] = aps
    table['top1'] = top1
    table['error'] = errors
    return table, records
