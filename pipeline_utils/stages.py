"""The stages of a pipeline, read from the store or computed.

Every function here has the same shape: describe the result with a manifest,
ask the store for it, and run a model only if the store does not have it. That
is what lets the notebook run without an accelerator once the predictions have
been published. A result that is missing and cannot be computed on the current
machine raises NotCached, which says so in one sentence.

A detector is described by a dictionary with key, remote and imgsz, a Re-ID
model by one with run, remote and arch. The notebook keeps one of each for
every pipeline in its configuration.
"""

import hashlib

import numpy as np

from . import cache
from . import detect
from . import experiment
from . import search


class NotCached(RuntimeError):
    """Raised when work is needed and the machine cannot do it."""


def _require(condition, what):
    if not condition:
        raise NotCached(
            '%s is not in the store and cannot be computed here. Run the '
            'notebook once on a machine with a GPU and a HuggingFace token, so '
            'that it is published.' % what)


def _installed(package):
    import importlib.util
    return importlib.util.find_spec(package) is not None


# --- Stage one --------------------------------------------------------------

def detections(cfg, prw_root, detector, split, frames):
    """The boxes of one detector over one split, without the duplicates.

    The boxes are stored above a confidence lower than every threshold of
    interest. The checkpoint is downloaded only if the detector has to run.
    """
    manifest = {'detector': detector['key'], 'weights': detector['remote'],
                'imgsz': detector['imgsz'], 'split': split,
                'conf': cfg.conf_store, 'iou': cfg.iou_store,
                'max_det': cfg.max_det, 'frames': len(frames)}

    def compute():
        _require(_installed('ultralytics'), 'the detection pass for ' + split)
        weights = experiment.fetch_weights(detector['remote'],
                                           str(cfg.weights_dir))
        dets = detect.run_detection(
            weights, prw_root, frames, imgsz=detector['imgsz'],
            conf=cfg.conf_store, iou=cfg.iou_store, max_det=cfg.max_det,
            batch=cfg.det_batch, desc='%s on %s' % (detector['key'], split))
        counts, boxes = cache.pack_ragged(dets, dtype=np.float32, width=5)
        return {'counts': counts, 'boxes': boxes}

    arrays = cache.get_or_compute('detections_%s_%s' % (detector['key'], split),
                                  manifest, compute)
    raw = cache.unpack_ragged(arrays['counts'], arrays['boxes'])
    return detect.drop_duplicates(raw, cfg.conf_store, cfg.iou_store)


# --- Stage two --------------------------------------------------------------

def load_reid(cfg, spec, device):
    """One Re-ID model with its preprocessing, as the functions below take it.

    The model is not needed when the stored embeddings are used, so a missing
    framework is not an error.
    """
    model, transform = None, None
    try:
        from reid_utils import dataset
        from reid_utils import model as arch
        weights = experiment.fetch_weights(spec['remote'], str(cfg.weights_dir))
        model = arch.build_model(spec['arch'], pretrain_path=weights,
                                 device=device,
                                 img_size=(cfg.crop_height, cfg.crop_width))
        model.eval()
        _, transform = dataset.build_transforms(cfg.crop_height, cfg.crop_width)
        print('%s: %.1f M parameters, embedding dimension %d'
              % (spec['display'], arch.param_stats(model)[0] / 1e6,
                 model.in_planes))
    except ImportError as e:
        print('%s is not loaded (%s): the stored embeddings are used.'
              % (spec['display'], e))
    return {'spec': spec, 'model': model, 'transform': transform,
            'device': device}


def _reid_manifest(cfg, reid):
    return {'reid': reid['spec']['run'], 'weights': reid['spec']['remote'],
            'crop': [cfg.crop_height, cfg.crop_width]}


def _fingerprint(boxes):
    """A hash of the exact boxes a set of embeddings was computed from.

    The embeddings and the boxes are stored separately, so the hash goes in the
    manifest: boxes that changed for any reason ask for other embeddings.
    """
    flat = np.ascontiguousarray(np.asarray(boxes, dtype=np.float32))
    return hashlib.sha1(flat.tobytes()).hexdigest()[:12]


def query_features(cfg, queries, reid):
    """The embeddings of a query set, one unit vector per query.

    The queries are never padded: they are not detected, so they already have
    the geometry the model was trained on.
    """
    manifest = dict(_reid_manifest(cfg, reid), queries=queries.name,
                    count=len(queries))

    def compute():
        from . import embed
        _require(reid['model'] is not None, 'the features of ' + queries.name)
        return {'feats': embed.embed_queries(
            reid['model'], queries, reid['transform'],
            batch_size=cfg.reid_batch, device=reid['device'],
            workers=cfg.workers, use_amp=cfg.use_amp,
            desc='%s queries' % queries.name)}

    from .embed import renormalise
    stage = 'queries_%s_%s' % (reid['spec']['run'], queries.name)
    return renormalise(cache.get_or_compute(stage, manifest, compute)['feats'])


def bank(cfg, prw_root, source, reid, split, frames, dets, padding=0.0):
    """Every box of one split with its embedding, ready for any confidence.

    source names where the boxes come from, a detector or the annotations.
    """
    _, boxes = cache.pack_ragged(dets, dtype=np.float32, width=5)
    manifest = dict(_reid_manifest(cfg, reid), source=source, split=split,
                    padding=padding, boxes=_fingerprint(boxes))

    def compute():
        from . import embed
        _require(reid['model'] is not None,
                 'the embeddings of %s on %s' % (source, split))
        counts, feats = embed.embed_detections(
            reid['model'], prw_root, frames, dets, reid['transform'],
            batch_size=cfg.reid_batch, padding=padding, device=reid['device'],
            workers=cfg.workers, use_amp=cfg.use_amp,
            desc='%s on %s' % (reid['spec']['run'], split))
        return {'counts': counts, 'feats': feats}

    stage = 'embeddings_%s_%s_%s' % (reid['spec']['run'], source, split)
    arrays = cache.get_or_compute(stage, manifest, compute)
    return search.build_bank(frames, arrays['counts'], boxes, arrays['feats'])


# --- Cost -------------------------------------------------------------------

def benchmark(cfg, prw_root, detector, reid, frames, conf, padding):
    """Size, operations and time per frame of a pipeline, stored once measured.

    The times are those of a GPU, so without one only a stored measurement can
    be returned.
    """
    manifest = dict(_reid_manifest(cfg, reid), detector=detector['key'],
                    imgsz=detector['imgsz'], frames=len(frames), conf=conf,
                    padding=padding)

    def compute():
        _require(reid['model'] is not None and str(reid['device']) != 'cpu',
                 'the benchmark of ' + detector['key'])
        from . import cost
        weights = experiment.fetch_weights(detector['remote'],
                                           str(cfg.weights_dir))
        measured = cost.measure(cfg, prw_root, weights, detector['imgsz'], reid,
                                frames, conf, padding)
        return dict((k, np.asarray(v, dtype=np.float64))
                    for k, v in measured.items())

    stage = 'benchmark_%s_%s' % (detector['key'], reid['spec']['run'])
    arrays = cache.get_or_compute(stage, manifest, compute)
    return dict((k, float(v)) for k, v in arrays.items())
