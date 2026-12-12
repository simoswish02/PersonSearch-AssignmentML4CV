"""Composing the two stages, and measuring where the error comes from.

The Bank holds every embedded box of a split, flat, in frame order, together
with the per-frame counts that cut it back into frames. A confidence threshold
selects a subset of it by indexing, so no crop is embedded twice.

The scores of a pipeline come from the provided evaluation function. What it
does not return, the ranking of each query and the score of a ranking that no
feature produces, comes from rank_query, which applies the same rules.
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

    def select(self, conf=0.0):
        """The boxes above a confidence threshold, over the same storage."""
        return Selection(self, np.flatnonzero(self.boxes[:, 4] >= conf))


class Selection(object):
    """The boxes one confidence threshold keeps, with their features."""

    def __init__(self, bank, index):
        self.frames = bank.frames
        self.boxes = bank.boxes[index]
        self.feats = bank.feats[index]
        edges = np.searchsorted(index, bank.offsets)
        self.offsets = edges
        self.counts = np.diff(edges)

    def blocks(self, values):
        """Cut a flat array into one block per frame, as the evaluator wants."""
        return [values[self.offsets[f]:self.offsets[f + 1]]
                for f in range(len(self.counts))]

    def similarity(self, query_feats):
        """The similarity of every query to every box."""
        return np.asarray(query_feats, dtype=np.float32) @ self.feats.T


def build_bank(frames, counts, boxes, feats):
    """A bank from the flat arrays the store holds."""
    from .embed import renormalise
    return Bank(frames, counts, boxes, renormalise(feats))


# --- Running the evaluation function ----------------------------------------

def evaluate_point(evaluator, gallery, queries, bank, query_feats, conf,
                   ignore_cam_id=True, quiet=True):
    """One call to the provided evaluation function at one confidence."""
    selection = bank.select(conf)
    ret = protocol.evaluate(evaluator, gallery, queries,
                            selection.blocks(selection.boxes),
                            selection.blocks(selection.feats),
                            list(query_feats), det_thresh=conf,
                            ignore_cam_id=ignore_cam_id, quiet=quiet)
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


def padding_sweep(evaluator, gallery, queries, banks, query_feats, conf,
                  ignore_cam_id=True):
    """End-to-end mAP and top-1 of several paddings, at one confidence.

    banks maps every padding to the bank built with it.
    """
    return pd.DataFrame([
        dict(padding=padding, **evaluate_point(
            evaluator, gallery, queries, bank, query_feats, conf,
            ignore_cam_id=ignore_cam_id)[0])
        for padding, bank in banks.items()])


def best_of(sweep, metric='mAP'):
    """The row of a sweep with the highest value of a metric."""
    return sweep.loc[sweep[metric].idxmax()]


# --- Ranked lists -----------------------------------------------------------

def rank_query(gallery, selection, similarity, query_anno, keep_top=10):
    """Rank every selected box for one query, with the rules of the evaluator.

    The frame of the query is left out. In every other frame that holds the
    query identity, the most similar of the boxes that overlap its annotation
    enough is the only correct one. The average precision is scaled by the
    fraction of those frames where there is one.
    """
    from sklearn.metrics import average_precision_score

    keep = np.ones(len(selection.boxes), dtype=bool)
    own = gallery.position.get(query_anno['img_name'])
    if own is not None:
        keep[selection.offsets[own]:selection.offsets[own + 1]] = False

    labels = np.zeros(len(selection.boxes), dtype=np.int32)
    count_gt, count_tp = 0, 0
    pid = int(np.asarray(query_anno['pids']).ravel()[0])
    for frame, annotated in gallery.occurrences.get(pid, {}).items():
        if frame == own:
            continue
        count_gt += 1
        first, last = selection.offsets[frame], selection.offsets[frame + 1]
        hit = first + matching_boxes(selection.boxes[first:last], annotated)
        if len(hit):
            labels[hit[np.argmax(similarity[hit])]] = 1
            count_tp += 1

    kept = np.flatnonzero(keep)
    order = kept[np.argsort(-similarity[kept], kind='stable')]
    found = np.flatnonzero(labels[order])
    ap = 0.0
    if count_tp:
        ap = float(average_precision_score(labels[kept], similarity[kept])
                   * count_tp / count_gt)

    top = order[:keep_top]
    frames = np.searchsorted(selection.offsets, top, side='right') - 1
    score = {'count_gt': count_gt, 'count_tp': count_tp, 'ap': ap,
             'first_correct': int(found[0]) if len(found) else -1,
             'top1': int(len(found) > 0 and found[0] == 0)}
    record = {'frames': [gallery.annotations[f]['img_name'] for f in frames],
              'boxes': selection.boxes[top], 'scores': similarity[top],
              'labels': labels[top]}
    return score, record


def matching_boxes(boxes, annotated):
    """The positions of the boxes that overlap an annotated one enough."""
    annotated = np.asarray(annotated, dtype=np.float32).reshape(1, 4)
    if not len(boxes):
        return np.zeros(0, dtype=np.int64)
    overlaps = detect.iou_matrix(boxes[:, :4], annotated)[:, 0]
    return np.flatnonzero(overlaps >= detect.evaluator_thresholds(annotated)[0])


def rank_all(gallery, selection, similarities, queries, desc='ranking'):
    """Rank every query. similarities yields one row per query.

    Returns the query index with the score of each query, and the first
    entries of each ranking.
    """
    scores, records = [], []
    for row, anno in tqdm(zip(similarities, queries.annotations), desc=desc,
                          total=len(queries)):
        score, record = rank_query(gallery, selection, row, anno)
        scores.append(score)
        records.append(record)
    return queries.index.join(pd.DataFrame(scores)), records


def first_match(table):
    """Classify each query by where its first correct match falls."""
    def classify(row):
        if row['first_correct'] < 0:
            return 'never detected'
        if row['first_correct'] == 0:
            return 'first'
        return 'among the first ten' if row['first_correct'] < 10 else 'later'
    return table.apply(classify, axis=1)


# --- Perfect stages ---------------------------------------------------------

def ground_truth_dets(gallery):
    """The gallery as a perfect detector would return it: the boxes, at score 1."""
    return [np.concatenate(
        [anno['boxes'], np.ones((len(anno['boxes']), 1), dtype=np.float32)],
        axis=1).astype(np.float32) if len(anno['boxes'])
        else np.zeros((0, 5), dtype=np.float32)
        for anno in gallery.annotations]


def perfect_similarity(gallery, selection, query_anno):
    """The similarities a perfect Re-ID model would give to one query.

    The boxes that match the query identity score one, the others zero, so the
    score of the resulting ranking is the highest the detector allows.
    """
    pid = int(np.asarray(query_anno['pids']).ravel()[0])
    row = np.zeros(len(selection.boxes), dtype=np.float32)
    for frame, annotated in gallery.occurrences.get(pid, {}).items():
        first, last = selection.offsets[frame], selection.offsets[frame + 1]
        hit = matching_boxes(selection.boxes[first:last], annotated)
        # Only one box per frame can be correct, so only one scores.
        row[first + hit[:1]] = 1.0
    return row


# --- Why a first result is wrong --------------------------------------------

FAILURE_CAUSES = (
    ('re-identification',
     'wrong with the annotated boxes too: another person ranked first'),
    ('spurious box first',
     'right with the annotated boxes; a box on no annotated person ranked first'),
    ('person missed',
     'right with the annotated boxes; no box covers the occurrence ranked first'),
    ('box cut differently',
     'right with the annotated boxes; the box on that occurrence ranked lower'),
)


def _covers_annotation(box, annotated):
    """Whether a box overlaps any annotated box enough for the evaluator."""
    if not len(annotated):
        return False
    annotated = np.asarray(annotated, dtype=np.float32)
    overlaps = detect.iou_matrix(np.asarray(box, dtype=np.float32)[None, :4],
                                 annotated)[0]
    return bool((overlaps >= detect.evaluator_thresholds(annotated)).any())


def failure_split(gallery, selection, table, records, gt_table, gt_records):
    """Assign every query whose first result is wrong to one cause.

    table and records come from rank_all on the boxes of the detector,
    gt_table and gt_records from rank_all on the annotated boxes, with the same
    model and queries. A query wrong in both rankings is an error of
    re-identification. A query wrong only with the boxes of the detector is
    an error of detection, of one of three kinds, checked in this order: the
    first result is a box on no annotated person; the occurrence that the
    annotated ranking puts first is covered by no box of the detector; that
    occurrence is covered, but its box is ranked lower than the first result.

    Returns one row per wrong query, with its cause.
    """
    rows = []
    for i in np.flatnonzero(table['top1'].to_numpy() == 0):
        record, gt_record = records[i], gt_records[i]
        if gt_table['top1'].iloc[i] == 0:
            cause = 're-identification'
        else:
            frame = gallery.position[record['frames'][0]]
            annotated = gallery.annotations[frame]['boxes']
            target = gallery.position[gt_record['frames'][0]]
            first, last = selection.offsets[target], selection.offsets[target + 1]
            if not _covers_annotation(record['boxes'][0], annotated):
                cause = 'spurious box first'
            elif not len(matching_boxes(selection.boxes[first:last],
                                        gt_record['boxes'][0][:4])):
                cause = 'person missed'
            else:
                cause = 'box cut differently'
        rows.append({'query': int(table.index[i]), 'cause': cause})
    return pd.DataFrame(rows, columns=['query', 'cause'])


def failure_summary(failures, total):
    """The number of wrong first results of each cause, out of total queries."""
    counts = failures['cause'].value_counts()
    meaning = dict(FAILURE_CAUSES)
    return pd.DataFrame([
        {'Cause': cause, 'Queries': int(counts.get(cause, 0)),
         'Share of all queries (%)': round(100 * counts.get(cause, 0) / total, 2),
         'Meaning': meaning[cause]}
        for cause, _ in FAILURE_CAUSES]).set_index('Cause')
