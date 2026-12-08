"""Composing the two stages, and measuring where the error comes from.

The Bank holds every embedded box of a split, flat, in frame order, together
with the per-frame counts that cut it back into frames. A confidence threshold
selects a subset of it by indexing, so no crop is embedded twice.

mAP and top-1 always come from the provided evaluation function, called on the
whole query set or on one query at a time (see protocol.py). The ranked lists
behind the qualitative figures come from rank_query, which reproduces its
matching rule, because the function does not return the rank of the first
correct match; the notebook checks that the two agree.
"""

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from . import detect
from . import protocol


# --- The bank ---------------------------------------------------------------

class Bank(object):
    """Every embedded box of one split, flat, plus how to cut it into frames."""

    def __init__(self, frames, counts, boxes, feats):
        self.frames = list(frames)
        self.counts = np.asarray(counts, dtype=np.int64)
        self.boxes = np.asarray(boxes, dtype=np.float32)
        self.feats = np.asarray(feats, dtype=np.float32)
        self.offsets = np.concatenate([[0], np.cumsum(self.counts)])
        assert len(self.boxes) == self.offsets[-1]
        assert len(self.feats) == self.offsets[-1]

    def frame_boxes(self, f):
        return self.boxes[self.offsets[f]:self.offsets[f + 1]]

    def select(self, conf=0.0):
        """The boxes above a confidence threshold, over the same storage."""
        blocks, index = [], []
        for f in range(len(self.counts)):
            boxes = self.frame_boxes(f)
            kept = np.where(boxes[:, 4] >= conf)[0]
            blocks.append(boxes[kept])
            index.append(kept + self.offsets[f])
        return Selection(self, np.concatenate(index).astype(np.int64), blocks)


class Selection(object):
    """The boxes one confidence threshold keeps, and where their features are."""

    def __init__(self, bank, global_index, blocks):
        self.bank = bank
        self.global_index = global_index
        self.blocks = blocks
        self.counts = np.asarray([len(b) for b in blocks], dtype=np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.counts)])

    @property
    def feats(self):
        return self.bank.feats[self.global_index]

    def dets(self):
        """The detections in the shape the evaluator wants, one array a frame."""
        return self.blocks

    def feature_blocks(self):
        """The features in the shape the evaluator wants, one array a frame."""
        feats = self.feats
        return [feats[self.offsets[f]:self.offsets[f + 1]]
                for f in range(len(self.counts))]

    def similarity(self, query_feats, chunk=256):
        """The full query by box similarity matrix, in one matrix product."""
        feats = self.feats
        query_feats = np.asarray(query_feats, dtype=np.float32)
        out = np.empty((len(query_feats), len(feats)), dtype=np.float32)
        for start in range(0, len(query_feats), chunk):
            stop = min(start + chunk, len(query_feats))
            out[start:stop] = query_feats[start:stop] @ feats.T
        return out

    def split_row(self, row):
        """Cut one similarity row back into one array per gallery frame."""
        return [row[self.offsets[f]:self.offsets[f + 1]]
                for f in range(len(self.counts))]


def build_bank(frames, counts, boxes, feats):
    """A bank from the flat arrays the cache stores."""
    from .embed import renormalise
    return Bank(frames, counts, boxes, renormalise(feats))


# --- Running the evaluation function ----------------------------------------

def evaluate_point(evaluator, gallery, queries, bank, query_feats, conf,
                   ignore_cam_id=True, quiet=True):
    """One call to the provided evaluation function at one confidence."""
    selection = bank.select(conf)
    ret = protocol.evaluate(evaluator, gallery, queries, selection.dets(),
                            selection.feature_blocks(), list(query_feats),
                            det_thresh=conf, ignore_cam_id=ignore_cam_id,
                            quiet=quiet)
    boxes = int(selection.counts.sum())
    entry = {'conf': conf, 'boxes': boxes,
             'boxes_per_frame': boxes / max(1, len(selection.counts)),
             'mAP': float(ret['mAP']), 'top1': float(ret['accs'][0])}
    return entry, selection


def conf_sweep(evaluator, gallery, queries, bank, query_feats, confs,
               ignore_cam_id=True, desc='confidence sweep'):
    """End-to-end mAP and top-1 at every confidence threshold."""
    return pd.DataFrame([
        evaluate_point(evaluator, gallery, queries, bank, query_feats, conf,
                       ignore_cam_id=ignore_cam_id)[0]
        for conf in tqdm(confs, desc=desc)])


def per_query_point(evaluator, gallery, queries, selection, similarity, conf,
                    ignore_cam_id=True, desc='queries'):
    """The average precision of every query, given any similarity matrix."""
    return protocol.per_query(
        evaluator, gallery, queries,
        lambda i: selection.split_row(similarity[i]), selection.dets(),
        det_thresh=conf, ignore_cam_id=ignore_cam_id, desc=desc)


def best_of(sweep, metric='mAP'):
    """The row of a sweep with the highest value of a metric."""
    return sweep.loc[sweep[metric].idxmax()]


# --- Ranked lists -----------------------------------------------------------

def rank_query(gallery, selection, similarity_row, query_anno,
               ignore_cam_id=True):
    """Rank every selected box for one query, the way the evaluator would.

    The evaluator's rule, reproduced exactly: a gallery frame other than the
    query's own contributes all of its detections; inside a frame that holds
    the query's identity, the detections are sorted by similarity and the first
    one whose overlap with the ground truth clears the adaptive threshold is
    the single true positive, every other box being wrong. Returns the ranking
    over the whole gallery, the number of ground truth occurrences and the
    number of them that were recovered.
    """
    query_name = query_anno['img_name']
    query_pid = int(np.asarray(query_anno['pids']).ravel()[0])
    query_cam = int(query_anno['cam_id'])

    frames, boxes, scores, labels = [], [], [], []
    count_gt, count_tp = 0, 0
    for f, anno in enumerate(gallery.annotations):
        if anno['img_name'] == query_name:
            continue
        if not ignore_cam_id and anno['cam_id'] == query_cam:
            continue
        gt = anno['boxes'][anno['pids'] == query_pid]
        count_gt += int(len(gt) > 0)
        det = selection.blocks[f]
        if not len(det):
            continue
        sim = similarity_row[selection.offsets[f]:selection.offsets[f + 1]]
        order = np.argsort(-sim)
        det, sim = det[order], sim[order]
        label = np.zeros(len(sim), dtype=np.int32)
        if len(gt):
            reference = gt.ravel()[:4]
            threshold = float(detect.evaluator_thresholds(
                reference.reshape(1, 4))[0])
            overlaps = detect.iou_matrix(det[:, :4], reference.reshape(1, 4))
            hit = np.where(overlaps[:, 0] >= threshold)[0]
            if len(hit):
                label[hit[0]] = 1
                count_tp += 1
        frames.extend([anno['img_name']] * len(sim))
        boxes.append(det)
        scores.append(sim)
        labels.append(label)

    if not scores:
        return {'order': np.zeros(0, int), 'frames': [],
                'boxes': np.zeros((0, 5), np.float32),
                'scores': np.zeros(0), 'labels': np.zeros(0, int),
                'count_gt': count_gt, 'count_tp': count_tp,
                'first_correct': -1, 'ap': 0.0}

    scores = np.concatenate(scores)
    labels = np.concatenate(labels)
    boxes = np.concatenate(boxes, axis=0)
    frames = np.asarray(frames)
    order = np.argsort(-scores)
    scores, labels, boxes, frames = (scores[order], labels[order],
                                     boxes[order], frames[order])
    found = np.where(labels == 1)[0]
    return {'frames': frames, 'boxes': boxes, 'scores': scores,
            'labels': labels, 'count_gt': count_gt, 'count_tp': count_tp,
            'first_correct': int(found[0]) if len(found) else -1,
            'ap': _scaled_ap(labels, scores, count_gt, count_tp)}


def _scaled_ap(labels, scores, count_gt, count_tp):
    """The evaluator's average precision: scikit-learn's, scaled by recall."""
    from sklearn.metrics import average_precision_score
    if count_tp == 0 or count_gt == 0:
        return 0.0
    return float(average_precision_score(labels, scores) * count_tp / count_gt)


def rank_all(gallery, selection, similarity, queries, ignore_cam_id=True,
             keep_top=10, desc='ranking'):
    """Rank every query once, and keep what the tables and figures need."""
    rows, records = [], []
    for position in tqdm(range(len(queries)), desc=desc):
        ranked = rank_query(gallery, selection, similarity[position],
                            queries.annotations[position], ignore_cam_id)
        rows.append({'count_gt': ranked['count_gt'],
                     'count_tp': ranked['count_tp'],
                     'first_correct': ranked['first_correct'],
                     'ranked_ap': ranked['ap']})
        records.append({key: ranked[key][:keep_top]
                        for key in ('frames', 'boxes', 'scores', 'labels')})
    return pd.DataFrame(rows), records


def taxonomy(table):
    """Classify each query by where its first correct match falls."""
    def classify(row):
        if row['count_gt'] == 0:
            return 'unscorable'
        if row['count_tp'] == 0:
            return 'never detected'
        if row['first_correct'] == 0:
            return 'correct at rank 1'
        if 0 < row['first_correct'] < 10:
            return 'correct within top 10'
        return 'outranked by distractors'
    return table.apply(classify, axis=1)


# --- Oracles ----------------------------------------------------------------

def ground_truth_dets(gallery):
    """The gallery as a perfect detector would return it: the boxes, at score 1."""
    return [np.concatenate(
        [anno['boxes'], np.ones((len(anno['boxes']), 1), dtype=np.float32)],
        axis=1).astype(np.float32) if len(anno['boxes'])
        else np.zeros((0, 5), dtype=np.float32)
        for anno in gallery.annotations]


def oracle_similarity_row(gallery, selection, query_anno):
    """A perfect Re-ID: one for the box the evaluator would call a match.

    Every box that overlaps a ground truth box of the query's identity above
    the evaluator's threshold scores one, ranked by overlap so the ordering is
    determinate; everything else scores zero. What comes back from the
    evaluator under this similarity is the ceiling the detector imposes: no
    re-identification model, however good, can beat it.
    """
    query_pid = int(np.asarray(query_anno['pids']).ravel()[0])
    row = np.zeros(int(selection.counts.sum()), dtype=np.float32)
    for f, anno in enumerate(gallery.annotations):
        if not selection.counts[f]:
            continue
        gt = anno['boxes'][anno['pids'] == query_pid]
        if not len(gt):
            continue
        det = selection.blocks[f]
        thresholds = detect.evaluator_thresholds(gt)
        overlaps = detect.iou_matrix(det[:, :4], gt)
        good = overlaps >= thresholds[None, :]
        value = np.where(good, overlaps, 0.0).max(axis=1)
        row[selection.offsets[f]:selection.offsets[f + 1]] = value
    return row
