"""Stage one: running the detector once and measuring what it returns.

The detector runs once per split, at a confidence below every threshold of
interest, and its boxes are stored. A higher confidence threshold is then a
filter on the stored boxes, so sweeping it needs no further detector run.

YOLO26 is end-to-end and applies no non-maximum suppression, so there is no
suppression threshold to choose. A few pairs of almost coincident boxes remain
in its output; drop_duplicates removes the lower-scoring box of each pair.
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


# --- Filtering the stored boxes ---------------------------------------------

def nms_indices(boxes, iou_threshold):
    """The indices greedy non-maximum suppression keeps, in score order.

    Written in numpy so that reading the stored predictions needs no deep
    learning framework.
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


def drop_duplicates(dets, conf, iou):
    """Keep, in every frame, the boxes above conf that are not duplicates.

    A box is a duplicate when it overlaps a higher-scoring one by more than
    iou. The boxes of each frame are returned in descending score order.
    """
    out = []
    for det in dets:
        kept = det[nms_indices(det, iou)]
        out.append(kept[kept[:, 4] >= conf])
    return out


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


def detection_report(gallery, dets):
    """Recall, precision and gallery size over a split.

    Boxes are matched with the IoU threshold of the evaluation function, so the
    recall is the one that will scale the average precisions.
    """
    matched, n_gt, n_det = 0, 0, 0
    for anno, det in zip(gallery.annotations, dets):
        claim, _ = match_frame(det, anno['boxes'],
                               evaluator_thresholds(anno['boxes']))
        matched += int((claim >= 0).sum())
        n_gt += len(anno['boxes'])
        n_det += len(det)
    return {'recall': matched / max(1, n_gt),
            'precision': matched / max(1, n_det),
            'boxes_per_frame': n_det / max(1, len(dets))}


def detection_sweep(gallery, dets, confs):
    """Detection quality at every confidence threshold."""
    return pd.DataFrame([
        dict(conf=conf, **detection_report(
            gallery, [d[d[:, 4] >= conf] for d in dets]))
        for conf in confs])


# --- Per-frame error breakdown for the qualitative figures ------------------

def frame_errors(anno, det, duplicate_iou=0.5):
    """Split one frame's boxes into hits, misses, duplicates and spurious ones."""
    gt = anno['boxes']
    claim, taken = match_frame(det, gt, evaluator_thresholds(gt))
    overlaps = iou_matrix(det[:, :4], gt) if len(det) and len(gt) else None
    duplicate = np.zeros(len(det), dtype=bool)
    if overlaps is not None:
        duplicate = (claim < 0) & (overlaps.max(axis=1) >= duplicate_iou)
    return {'hit': np.where(claim >= 0)[0],
            'duplicate': np.where(duplicate)[0],
            'spurious': np.where((claim < 0) & (~duplicate))[0],
            'missed': np.where(~taken)[0],
            'claim': claim}


def error_summary(gallery, dets):
    """Counts of the four error kinds over a split, as one table."""
    totals = {'hit': 0, 'duplicate': 0, 'spurious': 0, 'missed': 0}
    for anno, det in zip(gallery.annotations, dets):
        parts = frame_errors(anno, det)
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
