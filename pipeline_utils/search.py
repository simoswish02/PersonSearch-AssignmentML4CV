"""Composing the two stages, and taking the composition apart again.

Everything above this module produces two things: a set of boxes per frame and
one embedding per box. This module turns them into the arguments the evaluator
wants, sweeps the operating point on validation, and then, once the operating
point is frozen, decomposes the error.

The bank is the central object. It holds every box that was embedded, flat, in
the order the frames were given, together with the per-frame counts that cut it
back into frames. Selecting an operating point out of it is an indexing
operation: suppression at any threshold no greater than the one it was stored
at keeps a subset of the stored boxes, and the confidence filter keeps a subset
of that, so no forward pass is ever repeated. Similarity is one matrix product
against the whole bank.

Two families of numbers come out of here and they must not be confused.

The reported numbers, mAP and top-1, come from the provided evaluator and only
from it, either batched over the whole query set or one query at a time through
the identity described in protocol.py. Nothing here recomputes them.

The diagnostic numbers, the ranked lists behind the qualitative figures, the
cumulative matching characteristic and the failure taxonomy, come from
rank_query, which mirrors the evaluator's matching rule rather than calling it,
because the evaluator returns only its top ten and no rank at all.
mirror_check() puts the two side by side and prints how far apart they are; on
this data they agree to floating point noise, which is the licence for using
the mirror in the figures.
"""

import time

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

    def select(self, conf=0.0, iou=None, min_side=2.0):
        """One operating point, as a Selection over the same flat storage."""
        blocks = [self.frame_boxes(f) for f in range(len(self.counts))]
        kept, index = detect.operating_point(blocks, conf=conf, iou=iou,
                                             min_side=min_side,
                                             return_index=True)
        global_index = np.concatenate(
            [idx + self.offsets[f] for f, idx in enumerate(index)]
            + [np.zeros(0, dtype=np.int64)]).astype(np.int64)
        counts = np.asarray([len(k) for k in kept], dtype=np.int64)
        return Selection(self, global_index, counts, kept, conf, iou)


class Selection(object):
    """One operating point: the boxes it keeps and where their features are."""

    def __init__(self, bank, global_index, counts, blocks, conf, iou):
        self.bank = bank
        self.global_index = global_index
        self.counts = counts
        self.offsets = np.concatenate([[0], np.cumsum(counts)])
        self.blocks = blocks
        self.conf = conf
        self.iou = iou

    @property
    def feats(self):
        return self.bank.feats[self.global_index]

    @property
    def boxes(self):
        return self.bank.boxes[self.global_index]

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

    def summary(self):
        total = int(self.counts.sum())
        return {'boxes': total,
                'boxes_per_frame': total / max(1, len(self.counts)),
                'frames_with_boxes': int((self.counts > 0).sum())}


def build_bank(frames, counts, boxes, feats):
    """A bank from the flat arrays the cache stores."""
    from .embed import renormalise
    return Bank(frames, counts, boxes, renormalise(feats))


# --- Running the evaluator on an operating point ----------------------------

def evaluate_point(evaluator, gallery, queries, bank, query_feats, conf, iou,
                   ignore_cam_id=True, quiet=True):
    """One call to the provided evaluator at one operating point."""
    selection = bank.select(conf=conf, iou=iou)
    began = time.time()
    ret = protocol.evaluate(evaluator, gallery, queries, selection.dets(),
                            selection.feature_blocks(), list(query_feats),
                            det_thresh=conf, ignore_cam_id=ignore_cam_id,
                            quiet=quiet)
    entry = dict(selection.summary())
    entry.update({'conf': conf, 'nms_iou': iou,
                  'mAP': float(ret['mAP']), 'top1': float(ret['accs'][0]),
                  'seconds': round(time.time() - began, 1)})
    return entry, ret, selection


def grid_search(evaluator, gallery, queries, bank, query_feats, confs, ious,
                ignore_cam_id=True, desc='operating points'):
    """End-to-end mAP and top-1 at every point of the grid, on validation."""
    rows = []
    total = len(confs) * len(ious)
    with tqdm(total=total, desc=desc) as bar:
        for iou in ious:
            selection = bank.select(conf=0.0, iou=iou)
            dets, feats = selection.dets(), selection.feature_blocks()
            for conf in confs:
                began = time.time()
                ret = protocol.evaluate(evaluator, gallery, queries, dets,
                                        feats, list(query_feats),
                                        det_thresh=conf,
                                        ignore_cam_id=ignore_cam_id, quiet=True)
                kept = [int((d[:, 4] >= conf).sum()) for d in dets]
                rows.append({'conf': conf, 'nms_iou': iou,
                             'mAP': float(ret['mAP']),
                             'top1': float(ret['accs'][0]),
                             'boxes': int(np.sum(kept)),
                             'boxes_per_frame': float(np.mean(kept)),
                             'seconds': round(time.time() - began, 1)})
                bar.update(1)
    return pd.DataFrame(rows)


def best_of(grid, metric='mAP'):
    """The row of the grid with the highest value of a metric."""
    return grid.loc[grid[metric].idxmax()]


# --- The mirror, for ranks the evaluator does not return --------------------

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


def mirror_check(gallery, selection, similarity, queries, official_aps,
                 ignore_cam_id=True, sample=200, seed=42):
    """Confirm the mirror reproduces the evaluator before any figure trusts it."""
    rng = np.random.default_rng(seed)
    take = rng.choice(len(queries), size=min(sample, len(queries)),
                      replace=False)
    deltas = []
    for position in tqdm(take, desc='mirror check'):
        ranked = rank_query(gallery, selection, similarity[position],
                            queries.annotations[position], ignore_cam_id)
        deltas.append(abs(ranked['ap'] - float(official_aps[position])))
    deltas = np.asarray(deltas)
    return {'queries': len(take), 'max_difference': float(deltas.max()),
            'mean_difference': float(deltas.mean()),
            'agrees': bool(deltas.max() < 1e-6)}


def rank_all(gallery, selection, similarity, queries, ignore_cam_id=True,
             max_rank=20, keep_top=10, desc='ranking'):
    """Rank every query once, and keep what the figures and the curves need."""
    cmc = np.zeros(max_rank)
    rows, records = [], []
    scored = 0
    for position in tqdm(range(len(queries)), desc=desc):
        ranked = rank_query(gallery, selection, similarity[position],
                            queries.annotations[position], ignore_cam_id)
        first = ranked['first_correct']
        if ranked['count_gt']:
            scored += 1
            if 0 <= first < max_rank:
                cmc[first:] += 1
        rows.append({'count_gt': ranked['count_gt'],
                     'count_tp': ranked['count_tp'],
                     'first_correct': first,
                     'mirror_ap': ranked['ap'],
                     'detected': int(ranked['count_tp'] > 0)})
        records.append({
            'frames': list(ranked['frames'][:keep_top]),
            'boxes': ranked['boxes'][:keep_top],
            'scores': ranked['scores'][:keep_top],
            'labels': ranked['labels'][:keep_top]})
    return pd.DataFrame(rows), records, cmc / max(1, scored)


def taxonomy(table):
    """Classify each query into why it scored what it scored."""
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


# --- Re-ranking -------------------------------------------------------------

def rerank_distances(query_feats, gallery_feats, k1=20, k2=6,
                     lambda_value=0.3, verbose=True):
    """k-reciprocal encoding re-ranking, after Zhong et al., CVPR 2017.

    A true match is not merely close to the query, it also has the query among
    its own nearest neighbours. Each image is described by the weighted set of
    its k-reciprocal neighbours and the final distance mixes the original one
    with the Jaccard distance between those sets. It is training free and needs
    only the features that already exist.

    This is the same algorithm as reid_utils.experiment.rerank_kreciprocal,
    written against numpy instead of torch so that a cached run needs no deep
    learning framework at all. verify_rerank() puts the two side by side
    wherever torch happens to be installed, rather than asserting they agree.
    """
    query_num = len(query_feats)
    all_num = query_num + len(gallery_feats)
    if verbose:
        print('  re-ranking %d queries against %d gallery boxes, about %.1f GB'
              % (query_num, len(gallery_feats),
                 2 * all_num * all_num * 2 / 1e9))

    feat = np.concatenate([np.asarray(query_feats, dtype=np.float32),
                           np.asarray(gallery_feats, dtype=np.float32)])
    original_dist = (1.0 - feat @ feat.T).astype(np.float32)
    original_dist = np.transpose(original_dist / np.max(original_dist, axis=0))
    initial_rank = np.argsort(original_dist).astype(np.int32)
    V = np.zeros_like(original_dist, dtype=np.float16)

    half = int(round(k1 / 2.0)) + 1
    for i in range(all_num):
        forward = initial_rank[i, :k1 + 1]
        backward = initial_rank[forward, :k1 + 1]
        reciprocal = forward[np.where(backward == i)[0]]
        expansion = reciprocal
        for candidate in reciprocal:
            c_forward = initial_rank[candidate, :half]
            c_backward = initial_rank[c_forward, :half]
            c_reciprocal = c_forward[np.where(c_backward == candidate)[0]]
            if (len(np.intersect1d(c_reciprocal, reciprocal)) >
                    2.0 / 3 * len(c_reciprocal)):
                expansion = np.append(expansion, c_reciprocal)
        expansion = np.unique(expansion)
        weight = np.exp(-original_dist[i, expansion])
        V[i, expansion] = weight / np.sum(weight)

    if k2 != 1:
        expanded = np.zeros_like(V, dtype=np.float16)
        for i in range(all_num):
            expanded[i, :] = np.mean(V[initial_rank[i, :k2], :], axis=0)
        V = expanded

    original_dist = original_dist[:query_num, ]
    inverted = [np.where(V[:, i] != 0)[0] for i in range(all_num)]
    jaccard = np.zeros_like(original_dist, dtype=np.float16)
    for i in range(query_num):
        accumulated = np.zeros((1, all_num), dtype=np.float16)
        for column in np.where(V[i, :] != 0)[0]:
            rows = inverted[column]
            accumulated[0, rows] += np.minimum(V[i, column], V[rows, column])
        jaccard[i] = 1 - accumulated / (2.0 - accumulated)

    final = jaccard * (1 - lambda_value) + original_dist * lambda_value
    return final[:query_num, query_num:].astype(np.float32)


def rerank_similarity(query_feats, gallery_feats, k1=20, k2=6,
                      lambda_value=0.3, budget_gb=6.0, verbose=True):
    """Re-ranking with a bound on what it is allowed to allocate.

    The working matrices are square in the number of queries plus gallery
    boxes, so at pipeline scale the operating point has to be chosen before
    re-ranking rather than after: at a permissive confidence the gallery runs
    to six figures and the allocation to tens of gigabytes. Returns a
    similarity, not a distance, so that it can be handed straight to the
    evaluator through the one-dimensional feature identity.
    """
    gigabytes = rerank_memory(len(query_feats), len(gallery_feats))
    if gigabytes > budget_gb:
        raise MemoryError(
            're-ranking %d queries against %d gallery boxes would allocate '
            'about %.1f GB, over the %.1f GB budget. Raise the confidence '
            'threshold first, or raise the budget deliberately.'
            % (len(query_feats), len(gallery_feats), gigabytes, budget_gb))
    return -rerank_distances(query_feats, gallery_feats, k1=k1, k2=k2,
                             lambda_value=lambda_value, verbose=verbose)


def verify_rerank(query_feats, gallery_feats, k1=20, k2=6, lambda_value=0.3):
    """Compare this re-ranking against the Re-ID study's, where torch exists.

    Returns None when torch is not installed, which is the cached case and not
    a failure: the numpy implementation is the one that runs either way, and
    this only confirms it did not drift from the version that produced the
    Re-ID study's published +5.01 pp.
    """
    try:
        import torch
        from reid_utils.experiment import rerank_kreciprocal
    except Exception:
        return None
    mine = rerank_distances(query_feats, gallery_feats, k1, k2, lambda_value,
                            verbose=False)
    theirs = rerank_kreciprocal(
        torch.from_numpy(np.asarray(query_feats, dtype=np.float32)),
        torch.from_numpy(np.asarray(gallery_feats, dtype=np.float32)),
        k1=k1, k2=k2, lambda_value=lambda_value, verbose=False)
    difference = float(np.abs(mine - theirs).max())
    return {'max_difference': difference, 'agrees': difference < 1e-5}


def rerank_memory(n_queries, n_gallery):
    """The working memory k-reciprocal re-ranking needs, in gigabytes."""
    total = n_queries + n_gallery
    return 2 * total * total * 2 / 1e9


# --- Sweeps -----------------------------------------------------------------

def gallery_size_sweep(evaluator, gallery, queries, bank, query_feats, conf,
                       iou, fractions=(0.25, 0.5, 0.75, 1.0), seeds=(0, 1, 2),
                       ignore_cam_id=True, desc='gallery size'):
    """How the task hardens as the gallery grows, by sub-sampling its frames.

    Frames are drawn uniformly at random, distractors and occurrences alike.
    That is deliberate and it is what "a smaller archive" means: the alternative,
    keeping every frame that holds a query identity, is degenerate on PRW, where
    almost every frame holds one, and a curve drawn that way would not move at
    all.

    Both effects therefore travel together. Fewer distractors make each query
    easier; fewer occurrences of the query's own identity make the recall the
    evaluator divides by harder to satisfy. The curve is the net of the two, and
    it is the net that describes how the system would behave on a larger archive.

    The query set is restricted, once, to the queries that keep at least one
    occurrence in **every** draw. Without that the evaluator would divide by zero
    on the smallest gallery, and the mAP would be averaged over a different set
    of queries at every point of the curve.
    """
    names = [a['img_name'] for a in gallery.annotations]
    per_pid = {}
    for anno in gallery.annotations:
        for pid in set(int(p) for p in anno['pids']):
            per_pid.setdefault(pid, set()).add(anno['img_name'])

    draws = []
    for fraction in fractions:
        for seed in (seeds if fraction < 1.0 else seeds[:1]):
            rng = np.random.default_rng(seed)
            take = int(round(fraction * len(names)))
            chosen = sorted(rng.choice(len(names), size=take, replace=False))
            draws.append((fraction, seed, chosen))

    survivors = None
    for _, _, chosen in draws:
        present = set(names[i] for i in chosen)
        scorable = set()
        for position, anno in enumerate(queries.annotations):
            pid = int(np.asarray(anno['pids']).ravel()[0])
            if (per_pid.get(pid, set()) & present) - {anno['img_name']}:
                scorable.add(position)
        survivors = scorable if survivors is None else (survivors & scorable)
    survivors = sorted(survivors or [])
    subset_queries = _SubQueries(queries, survivors)
    subset_feats = [query_feats[i] for i in survivors]

    selection = bank.select(conf=conf, iou=iou)
    dets, feats = selection.dets(), selection.feature_blocks()
    rows = []
    for fraction, seed, chosen in tqdm(draws, desc=desc):
        subset = _SubGallery(gallery, chosen)
        ret = protocol.evaluate(evaluator, subset, subset_queries,
                                [dets[i] for i in chosen],
                                [feats[i] for i in chosen], subset_feats,
                                det_thresh=conf, ignore_cam_id=ignore_cam_id,
                                quiet=True)
        rows.append({'fraction': fraction, 'seed': seed, 'frames': len(chosen),
                     'queries': len(survivors), 'mAP': float(ret['mAP']),
                     'top1': float(ret['accs'][0])})
    return pd.DataFrame(rows)


class _SubQueries(object):
    """A query set restricted to the queries scorable at every gallery size."""

    def __init__(self, queries, positions):
        self.img_prefix = queries.img_prefix
        self.prw_root = queries.prw_root
        self.crop_dir = queries.crop_dir
        self.name = queries.name + ' subset'
        self.index = queries.index.iloc[positions].reset_index(drop=True)
        self.annotations = [queries.annotations[i] for i in positions]

    def __len__(self):
        return len(self.annotations)


class _SubGallery(object):
    """A gallery restricted to a subset of its frames."""

    def __init__(self, gallery, positions):
        self.img_prefix = gallery.img_prefix
        self.prw_root = gallery.prw_root
        self.name = gallery.name + ' subset'
        self.annotations = [gallery.annotations[i] for i in positions]

    def __len__(self):
        return len(self.annotations)
