"""Stage one: running the detector once, then reading every operating point.

A person search pipeline has two detector knobs that matter, and they pull in
opposite directions. The confidence threshold trades recall against a gallery
full of noise: the evaluator scales each average precision by the fraction of
the ground truth that was detected at all, so a missed person is paid for
directly, while a spurious box only costs when it happens to outrank a true
match. The non-maximum suppression threshold trades duplicates against merged
neighbours, and duplicates are not free either, because the evaluator marks
only the highest-scoring box on a person as a true positive and every other box
covering the same person becomes a false positive.

Both deserve a grid search, and a naive grid search would mean re-running the
detector once per cell. It does not have to.

Greedy non-maximum suppression is nested. Take two thresholds t2 <= t1. A box
dropped at t1 overlaps some kept, higher-scoring box by more than t1, hence by
more than t2, so it is dropped at t2 as well; by induction over the boxes in
descending score order the set kept at t2 is contained in the set kept at t1.
Therefore NMS at t2 applied to the output of NMS at t1 gives exactly NMS at t2
applied to the raw boxes. Running the detector once at a permissive t1, and a
confidence floor below every threshold of interest, stores a box set from which
every operating point in the grid can be reconstructed exactly, offline, on a
processor. verify_nesting() checks the claim against a fresh detector run
rather than asking anyone to take it on faith.

The confidence axis needs no reconstruction at all: it is the det_thresh
argument of the evaluator, which does that filtering itself.
"""

import time

import numpy as np
import pandas as pd
from tqdm.auto import tqdm


# --- Running the detector ---------------------------------------------------

def load_detector(weights_path):
    """Load one ultralytics checkpoint.

    Imported here rather than at module scope so that a cached run on a machine
    without ultralytics installed can still use everything else in this file.
    """
    from ultralytics import YOLO
    return YOLO(weights_path)


def run_detection(weights_path, prw_root, frame_names, imgsz=640, conf=0.01,
                  iou=0.90, max_det=300, batch=16, device=None,
                  desc='detecting'):
    """Detect over a list of frames and return one (n, 5) array per frame.

    The columns are x1, y1, x2, y2, score, which is the order _compute_iou in
    the evaluator uses. Its docstring says x1, x2, y1, y2; the docstring is
    wrong and the code is right.
    """
    import os
    import torch

    model = load_detector(weights_path)
    if device is None:
        device = 0 if torch.cuda.is_available() else 'cpu'
    paths = [os.path.join(prw_root, 'frames', f + '.jpg') for f in frame_names]

    out, elapsed = [], 0.0
    for start in tqdm(range(0, len(paths), batch), desc=desc):
        chunk = paths[start:start + batch]
        began = time.time()
        results = model.predict(source=chunk, imgsz=imgsz, conf=conf, iou=iou,
                                max_det=max_det, device=device, classes=[0],
                                verbose=False)
        elapsed += time.time() - began
        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                out.append(np.zeros((0, 5), dtype=np.float32))
                continue
            xyxy = boxes.xyxy.cpu().numpy().astype(np.float32)
            score = boxes.conf.cpu().numpy().astype(np.float32)[:, None]
            out.append(np.concatenate([xyxy, score], axis=1))
    return out, 1000.0 * elapsed / max(1, len(paths))


# --- Reading an operating point out of the stored boxes ---------------------

def nms_indices(boxes, iou_threshold):
    """The indices greedy non-maximum suppression keeps, in score order.

    Written out rather than borrowed from torchvision, because re-deriving an
    operating point is the one piece of the pipeline a cached run still has to
    do, and requiring a deep learning framework to do it would defeat the point
    of caching the predictions in the first place. The algorithm is the
    standard one and agrees with torchvision box for box.
    """
    if not len(boxes):
        return np.zeros(0, dtype=np.int64)
    x1, y1, x2, y2 = (boxes[:, i].astype(np.float64) for i in range(4))
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = np.argsort(-boxes[:, 4], kind='stable')
    kept = []
    while len(order):
        current = order[0]
        kept.append(current)
        if len(order) == 1:
            break
        rest = order[1:]
        width = np.clip(np.minimum(x2[current], x2[rest]) -
                        np.maximum(x1[current], x1[rest]), 0, None)
        height = np.clip(np.minimum(y2[current], y2[rest]) -
                         np.maximum(y1[current], y1[rest]), 0, None)
        inter = width * height
        overlap = inter / np.maximum(areas[current] + areas[rest] - inter, 1e-9)
        order = rest[overlap <= iou_threshold]
    return np.asarray(kept, dtype=np.int64)


def operating_point(dets, conf=0.0, iou=None, min_side=2.0, return_index=False):
    """Re-derive one operating point from the stored, permissive detections.

    Suppression comes first and the confidence filter second, which is the
    order the detector itself applies them, and the only order under which the
    nesting argument holds. Degenerate boxes under min_side pixels are dropped;
    on PRW there are none, and the count is reported rather than assumed.
    """
    kept_boxes, kept_index = [], []
    for det in dets:
        if not len(det):
            kept_boxes.append(np.zeros((0, 5), dtype=np.float32))
            kept_index.append(np.zeros(0, dtype=np.int64))
            continue
        order = (nms_indices(det, iou) if iou is not None
                 else np.argsort(-det[:, 4]))
        selected = det[order]
        good = ((selected[:, 4] >= conf) &
                (selected[:, 2] - selected[:, 0] >= min_side) &
                (selected[:, 3] - selected[:, 1] >= min_side))
        kept_boxes.append(selected[good])
        kept_index.append(np.asarray(order)[good])
    if return_index:
        return kept_boxes, kept_index
    return kept_boxes


def count_degenerate(dets, min_side=2.0):
    """How many stored boxes are thinner than min_side pixels."""
    total = 0
    for det in dets:
        if len(det):
            total += int(((det[:, 2] - det[:, 0] < min_side) |
                          (det[:, 3] - det[:, 1] < min_side)).sum())
    return total


# --- Matching detections against the ground truth ---------------------------

def iou_matrix(a, b):
    """Pairwise intersection over union between two sets of x1 y1 x2 y2 boxes."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return (inter / np.maximum(union, 1e-9)).astype(np.float32)


def evaluator_thresholds(gt_boxes):
    """The per-box IoU threshold the evaluator applies, for one frame."""
    if not len(gt_boxes):
        return np.zeros(0, dtype=np.float32)
    w = gt_boxes[:, 2] - gt_boxes[:, 0]
    h = gt_boxes[:, 3] - gt_boxes[:, 1]
    return np.minimum(0.5, (w * h) / ((w + 10) * (h + 10))).astype(np.float32)


def match_frame(det_boxes, gt_boxes, thresholds):
    """Greedily match detections to ground truth, best score first.

    Returns, for each detection, the index of the ground truth box it claims or
    -1, and for each ground truth box whether anything claimed it. A second
    detection on an already claimed person is left unmatched, which is what
    makes duplicates visible as false positives, exactly as the evaluator sees
    them.
    """
    claim = np.full(len(det_boxes), -1, dtype=np.int64)
    taken = np.zeros(len(gt_boxes), dtype=bool)
    if not len(det_boxes) or not len(gt_boxes):
        return claim, taken
    overlaps = iou_matrix(det_boxes[:, :4], gt_boxes)
    for d in np.argsort(-det_boxes[:, 4]):
        candidates = np.where((~taken) & (overlaps[d] >= thresholds))[0]
        if not len(candidates):
            continue
        best = candidates[np.argmax(overlaps[d, candidates])]
        claim[d] = best
        taken[best] = True
    return claim, taken


def detection_report(gallery, dets, adaptive=True, fixed_iou=0.5):
    """Recall, precision and average precision over a whole split.

    With adaptive set, the matching threshold is the evaluator's own, which is
    the number that predicts what the search will do. With it clear, the
    threshold is a flat 0.5, which is the number the assignment states and the
    one that can be compared with the detector study.
    """
    scores, hits, n_gt, n_det = [], [], 0, 0
    per_frame_dupes = 0
    for anno, det in zip(gallery.annotations, dets):
        gt = anno['boxes']
        thresholds = (evaluator_thresholds(gt) if adaptive
                      else np.full(len(gt), fixed_iou, dtype=np.float32))
        claim, taken = match_frame(det, gt, thresholds)
        n_gt += len(gt)
        n_det += len(det)
        scores.append(det[:, 4] if len(det) else np.zeros(0, np.float32))
        hits.append((claim >= 0).astype(np.int32))
        if len(det) and len(gt):
            overlaps = iou_matrix(det[:, :4], gt)
            per_frame_dupes += int(((claim < 0) &
                                    (overlaps.max(axis=1) >= 0.5)).sum())

    scores = np.concatenate(scores) if scores else np.zeros(0)
    hits = np.concatenate(hits) if hits else np.zeros(0, np.int32)
    matched = int(hits.sum())
    order = np.argsort(-scores)
    cumulative_tp = np.cumsum(hits[order])
    cumulative_fp = np.cumsum(1 - hits[order])
    recall_curve = cumulative_tp / max(1, n_gt)
    precision_curve = cumulative_tp / np.maximum(1, cumulative_tp + cumulative_fp)
    average_precision = _area_under(recall_curve, precision_curve)

    return {'recall': matched / max(1, n_gt),
            'precision': matched / max(1, n_det),
            'average_precision': average_precision,
            'boxes_per_frame': n_det / max(1, len(dets)),
            'duplicates': per_frame_dupes,
            'detections': n_det, 'ground_truth': n_gt, 'matched': matched}


def _area_under(recall, precision):
    """Area under the precision-recall curve, with precision made monotone."""
    if not len(recall):
        return 0.0
    recall = np.concatenate([[0.0], recall, [recall[-1]]])
    precision = np.concatenate([[1.0], precision, [0.0]])
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    steps = np.where(recall[1:] != recall[:-1])[0]
    return float(((recall[steps + 1] - recall[steps]) *
                  precision[steps + 1]).sum())


def detection_grid(gallery, dets, confs, ious, adaptive=True, desc='grid'):
    """Detection quality at every point of the confidence by NMS IoU grid.

    Suppression is applied once per IoU and the confidence filter is then swept
    over the result, so the expensive half of the work happens len(ious) times
    rather than len(ious) * len(confs) times.
    """
    rows = []
    for iou in tqdm(ious, desc=desc):
        suppressed = operating_point(dets, conf=0.0, iou=iou)
        for conf in confs:
            filtered = [d[d[:, 4] >= conf] for d in suppressed]
            report = detection_report(gallery, filtered, adaptive=adaptive)
            rows.append(dict(report, conf=conf, nms_iou=iou))
    return pd.DataFrame(rows)


# --- Checking the nesting claim ---------------------------------------------

def verify_nesting(weights_path, prw_root, frame_names, stored_dets, imgsz,
                   conf_store, iou_store, iou_test, max_det=300, sample=50,
                   seed=42, tolerance=1e-3):
    """Compare offline suppression against a fresh detector run at iou_test.

    If the nesting argument holds, suppressing the stored boxes at iou_test
    gives, box for box, what the detector returns when it is asked for
    iou_test directly. Returns the comparison so the notebook can print it.
    """
    rng = np.random.default_rng(seed)
    take = rng.choice(len(frame_names), size=min(sample, len(frame_names)),
                      replace=False)
    subset = [frame_names[i] for i in take]
    fresh, _ = run_detection(weights_path, prw_root, subset, imgsz=imgsz,
                             conf=conf_store, iou=iou_test, max_det=max_det,
                             desc='verification run')
    offline = operating_point([stored_dets[i] for i in take], conf=conf_store,
                              iou=iou_test)

    same_count = 0
    worst = 0.0
    for a, b in zip(fresh, offline):
        a = a[np.argsort(-a[:, 4])]
        b = b[np.argsort(-b[:, 4])]
        if a.shape != b.shape:
            continue
        same_count += 1
        if len(a):
            worst = max(worst, float(np.abs(a - b).max()))
    return {'frames': len(subset), 'identical_shape': same_count,
            'max_absolute_difference': worst,
            'agrees': same_count == len(subset) and worst <= tolerance,
            'iou_tested': iou_test}


# --- Per-frame error breakdown for the qualitative figures ------------------

def frame_errors(anno, det, adaptive=True, fixed_iou=0.5, duplicate_iou=0.5):
    """Split one frame's boxes into hits, misses, duplicates and spurious ones."""
    gt = anno['boxes']
    thresholds = (evaluator_thresholds(gt) if adaptive
                  else np.full(len(gt), fixed_iou, dtype=np.float32))
    claim, taken = match_frame(det, gt, thresholds)
    overlaps = iou_matrix(det[:, :4], gt) if len(det) and len(gt) else None
    duplicate = np.zeros(len(det), dtype=bool)
    if overlaps is not None:
        duplicate = (claim < 0) & (overlaps.max(axis=1) >= duplicate_iou)
    return {'hit': np.where(claim >= 0)[0],
            'duplicate': np.where(duplicate)[0],
            'spurious': np.where((claim < 0) & (~duplicate))[0],
            'missed': np.where(~taken)[0],
            'claim': claim}


def error_summary(gallery, dets, adaptive=True):
    """Counts of the four error kinds over a split, as one table."""
    totals = {'hit': 0, 'duplicate': 0, 'spurious': 0, 'missed': 0}
    for anno, det in zip(gallery.annotations, dets):
        parts = frame_errors(anno, det, adaptive=adaptive)
        for key in totals:
            totals[key] += len(parts[key])
    frame_count = max(1, len(dets))
    return pd.DataFrame([
        {'Kind': 'detected', 'Boxes': totals['hit'],
         'Per frame': round(totals['hit'] / frame_count, 2),
         'Meaning': 'a ground truth person claimed by its best box'},
        {'Kind': 'missed', 'Boxes': totals['missed'],
         'Per frame': round(totals['missed'] / frame_count, 2),
         'Meaning': 'a person no box reached, the recall the AP is scaled by'},
        {'Kind': 'duplicate', 'Boxes': totals['duplicate'],
         'Per frame': round(totals['duplicate'] / frame_count, 2),
         'Meaning': 'a second box on an already claimed person, scored wrong'},
        {'Kind': 'spurious', 'Boxes': totals['spurious'],
         'Per frame': round(totals['spurious'] / frame_count, 2),
         'Meaning': 'a box on nobody, a distractor in the gallery'},
    ]).set_index('Kind')
