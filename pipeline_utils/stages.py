"""The two expensive stages, wrapped so the notebook asks for results, not work.

Every function here has the same shape: describe the artefact with a manifest,
ask the store for it, and run a model only if the store has never seen it. That
is what makes the notebook read the same way in both execution modes and what
makes a re-run free.

It is also where the guard lives. If an artefact is missing and the machine has
no accelerator, or no ultralytics, or no checkpoint, the failure should say so
in one sentence rather than as a stack trace three frames deep in a data
loader.
"""

import numpy as np

from . import cache


class NotCached(RuntimeError):
    """Raised when work is needed and the machine cannot do it."""


def _require(condition, what):
    if not condition:
        raise NotCached(
            '%s is not in the cache and cannot be computed here. Run this '
            'notebook once on a machine with a GPU and a HuggingFace token so '
            'that it is published, or attach the published cache.' % what)


# --- Stage one --------------------------------------------------------------

def detection_manifest(cfg, detector, split, frames):
    return {'detector': detector['key'], 'weights': detector['remote'],
            'imgsz': detector['imgsz'], 'split': split,
            'conf': cfg.conf_store, 'iou': cfg.iou_store,
            'max_det': cfg.max_det, 'frames': len(frames)}


def detections(cfg, prw_root, detector, split, frames, weights_path=None,
               can_run=True):
    """The permissive detection pass over one split, cached.

    Everything downstream reads its operating point out of this one artefact,
    so it is stored at a confidence below every threshold of interest and a
    suppression threshold above every threshold of interest.
    """
    manifest = detection_manifest(cfg, detector, split, frames)

    def compute():
        from . import detect
        _require(can_run and weights_path, 'the detection pass for ' + split)
        dets, ms_per_frame = detect.run_detection(
            weights_path, prw_root, frames, imgsz=detector['imgsz'],
            conf=cfg.conf_store, iou=cfg.iou_store, max_det=cfg.max_det,
            batch=cfg.det_batch, desc='%s on %s' % (detector['key'], split))
        counts, boxes = cache.pack_ragged(dets, dtype=np.float32, width=5)
        return {'counts': counts, 'boxes': boxes,
                'ms_per_frame': np.asarray([ms_per_frame], dtype=np.float32)}

    arrays = cache.get_or_compute('detections', manifest, compute)
    return (cache.unpack_ragged(arrays['counts'], arrays['boxes']),
            float(arrays['ms_per_frame'][0]))


# --- Stage two --------------------------------------------------------------

def embedding_manifest(cfg, detector, split, padding, flip, box_key):
    return {'reid': cfg.reid_run, 'detector': detector['key'], 'split': split,
            'imgsz': detector['imgsz'], 'padding': padding, 'flip': bool(flip),
            'crop': [cfg.crop_height, cfg.crop_width], 'dim': cfg.embed_dim,
            'conf_embed': cfg.conf_embed, 'iou': cfg.iou_store,
            'boxes': box_key}


def box_fingerprint(boxes):
    """A hash of the exact box set an embedding artefact was computed from.

    Embeddings are only meaningful against the boxes they were cut from, and
    the two are stored separately, so the boxes are fingerprinted and the
    fingerprint goes in the embedding's manifest. A detection artefact that
    changed for any reason at all therefore addresses different embeddings.
    """
    import hashlib
    flat = np.ascontiguousarray(np.asarray(boxes, dtype=np.float32))
    return hashlib.sha1(flat.tobytes()).hexdigest()[:12]


def embeddings(cfg, prw_root, detector, split, frames, boxes_per_frame,
               model=None, transform=None, device='cpu', padding=0.0,
               flip=False, can_run=True):
    """Embed one box set, cached. Returns the flat counts and half-precision rows."""
    counts = np.asarray([len(b) for b in boxes_per_frame], dtype=np.int32)
    _, flat = cache.pack_ragged(boxes_per_frame, dtype=np.float32, width=5)
    manifest = embedding_manifest(cfg, detector, split, padding, flip,
                                  box_fingerprint(flat))

    def compute():
        from . import embed
        _require(can_run and model is not None,
                 'the embeddings for %s at padding %.2f' % (split, padding))
        got_counts, values = embed.embed_detections(
            model, prw_root, frames, boxes_per_frame, transform,
            batch_size=cfg.reid_batch, padding=padding, flip=flip,
            device=device, workers=cfg.workers, use_amp=cfg.use_amp,
            desc='%s crops on %s' % (cfg.reid_run, split))
        return {'counts': got_counts, 'feats': values}

    arrays = cache.get_or_compute(
        'embeddings_%s_%s' % (detector['key'], split), manifest, compute)
    return arrays['counts'], arrays['feats']


def query_manifest(cfg, queries, padding, flip):
    return {'reid': cfg.reid_run, 'queries': queries.name,
            'count': len(queries), 'padding': padding, 'flip': bool(flip),
            'crop': [cfg.crop_height, cfg.crop_width], 'dim': cfg.embed_dim,
            'from_files': queries.crop_dir is not None}


def query_features(cfg, queries, model=None, transform=None, device='cpu',
                   padding=0.0, flip=False, can_run=True):
    """Embed a query set, cached.

    The queries are left unpadded whatever the gallery does: the official ones
    are hand drawn and the validation ones are ground truth, so both already
    have the geometry the Re-ID model was trained on. Padding exists to make a
    detector box look like a ground truth box, and a ground truth box needs no
    help.
    """
    manifest = query_manifest(cfg, queries, padding, flip)

    def compute():
        from . import embed
        _require(can_run and model is not None,
                 'the query features for ' + queries.name)
        values = embed.embed_queries(model, queries, transform,
                                     batch_size=cfg.reid_batch, flip=flip,
                                     device=device, workers=cfg.workers,
                                     use_amp=cfg.use_amp,
                                     desc='%s queries' % queries.name)
        return {'feats': values}

    values = cache.get_or_compute('queryfeats_%s' % queries.name, manifest,
                                  compute)['feats']
    # Read back as unit vectors in single precision: rounding to half breaks
    # the norm in the fourth decimal and the evaluator checks nothing.
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


# --- Deciding which mode the notebook is in ---------------------------------

def detections_cached(cfg, detectors, splits):
    """Whether every detection pass the notebook needs is already stored."""
    return all(cache.is_cached('detections',
                               detection_manifest(cfg, detector, split, frames))
               for detector in detectors
               for split, frames in splits.items())


# --- Assembling a bank ------------------------------------------------------

def bank(cfg, prw_root, detector, split, frames, raw_dets, model=None,
         transform=None, device='cpu', padding=0.0, flip=False, can_run=True):
    """The embedded box set of one split, ready for any operating point.

    The boxes embedded are the ones that survive suppression at the stored
    threshold and clear the embedding confidence floor. Every operating point
    the grid asks for keeps a subset of them, so a grid point is an index and
    never a forward pass.
    """
    from . import detect
    from . import search

    selected = detect.operating_point(raw_dets, conf=cfg.conf_embed,
                                      iou=cfg.iou_store)
    counts, feats = embeddings(cfg, prw_root, detector, split, frames,
                               selected, model=model, transform=transform,
                               device=device, padding=padding, flip=flip,
                               can_run=can_run)
    _, boxes = cache.pack_ragged(selected, dtype=np.float32, width=5)
    return search.build_bank([f + '.jpg' for f in frames], counts, boxes,
                             feats)
