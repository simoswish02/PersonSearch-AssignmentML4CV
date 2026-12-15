"""The stages of a pipeline, read from the store or computed.

Every function here has the same shape: describe the result with a manifest,
ask the store for it, and run a model only if the store does not have it. That
is what lets the notebook run without an accelerator once the predictions have
been published. A result that is missing and cannot be computed on the current
machine raises NotCached, which says so in one sentence.

A detector is described by a dictionary with key, imgsz and its weights, a
Re-ID model by one with run, arch and its weights. The weights are a file of
the HuggingFace repository (remote), or, for the two models that were never
fine-tuned on PRW, a checkpoint fetched by ultralytics (hub) or a file of the
PersonViT release attached to the session (local). The notebook keeps every
model in its configuration, and detector_spec and reid_spec turn an entry into
the dictionary the functions below take.
"""

import hashlib
import os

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


# --- The models -------------------------------------------------------------

def detector_spec(cfg, key):
    """The description of one detector of the configuration."""
    return dict(cfg.detectors[key], key=key)


def reid_spec(cfg, run):
    """The description of one Re-ID model of the configuration."""
    return dict(cfg.reid_models[run], run=run)


def _weights_name(spec):
    """What identifies the weights of a model in a manifest."""
    for field in ('remote', 'hub', 'local'):
        if field in spec:
            return spec[field]
    raise KeyError('no weights given for %s' % spec)


def _detector_weights(cfg, detector):
    """A local path to the weights of a detector, or the name ultralytics fetches."""
    if 'hub' in detector:
        return detector['hub']
    return experiment.fetch_weights(detector['remote'], str(cfg.weights_dir))


def _reid_weights(cfg, spec):
    """A local path to the weights of a Re-ID model."""
    if 'local' not in spec:
        return experiment.fetch_weights(spec['remote'], str(cfg.weights_dir))
    from reid_utils.dataset import find_dir
    root = getattr(cfg, 'personvit_root', None) or find_dir([spec['local']])
    if root is None:
        raise NotCached('%s needs %s, from the PersonViT release, which is not '
                        'attached to the session.' % (spec['display'],
                                                      spec['local']))
    return os.path.join(root, spec['local'])


# --- Stage one --------------------------------------------------------------

def detections(cfg, prw_root, detector, split, frames):
    """The boxes of one detector over one split, without the duplicates.

    The boxes are stored above a confidence lower than every threshold of
    interest. The checkpoint is downloaded only if the detector has to run.
    """
    manifest = {'detector': detector['key'], 'weights': _weights_name(detector),
                'imgsz': detector['imgsz'], 'split': split,
                'conf': cfg.conf_store, 'iou': cfg.iou_store,
                'max_det': cfg.max_det, 'frames': len(frames)}

    def compute():
        _require(_installed('ultralytics'), 'the detection pass for ' + split)
        weights = _detector_weights(cfg, detector)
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

def load_reid(cfg, spec, device, lazy=False):
    """One Re-ID model with its preprocessing, as the functions below take it.

    The model is not needed when the stored embeddings are used, so a missing
    framework is not an error. With lazy set, the model is loaded only when a
    function below has to run it, so a variant whose results are all stored
    downloads nothing.
    """
    reid = {'spec': spec, 'model': None, 'transform': None, 'device': device}
    if lazy:
        reid['pending'] = cfg
    else:
        _load(cfg, reid)
    return reid


def _load(cfg, reid):
    spec = reid['spec']
    try:
        from reid_utils import dataset
        from reid_utils import model as arch
        model = arch.build_model(spec['arch'],
                                 pretrain_path=_reid_weights(cfg, spec),
                                 device=reid['device'],
                                 img_size=(cfg.crop_height, cfg.crop_width))
        model.eval()
        _, reid['transform'] = dataset.build_transforms(cfg.crop_height,
                                                        cfg.crop_width)
        reid['model'] = model
        print('%s: %.1f M parameters, embedding dimension %d'
              % (spec['display'], arch.param_stats(model)[0] / 1e6,
                 model.in_planes))
    except ImportError as e:
        print('%s is not loaded (%s): the stored embeddings are used.'
              % (spec['display'], e))


def _model(reid):
    """The model of a Re-ID description, loaded now if it was left pending."""
    if reid['model'] is None and 'pending' in reid:
        _load(reid.pop('pending'), reid)
    return reid['model']


def _reid_manifest(cfg, reid):
    return {'reid': reid['spec']['run'], 'weights': _weights_name(reid['spec']),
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
        _require(_model(reid) is not None, 'the features of ' + queries.name)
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
        _require(_model(reid) is not None,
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

def benchmark(cfg, prw_root, systems, frames, device):
    """Size, operations and time per frame of several systems, stored together.

    Two sessions do not give the same time for the same model, so the systems
    to compare are measured in one session and kept in one artefact. The times
    are those of a GPU, so without one only a stored measurement can be
    returned. Returns one dictionary of figures per system.
    """
    manifest = {'frames': len(frames), 'systems': [
        dict(_reid_manifest(cfg, system['reid']),
             detector=system['detector']['key'],
             detector_weights=_weights_name(system['detector']),
             imgsz=system['detector']['imgsz'], conf=system['conf'],
             padding=system['padding']) for system in systems]}

    def compute():
        _require(str(device) != 'cpu', 'the benchmark of the systems')
        from . import cost
        measured = []
        for system in systems:
            _require(_model(system['reid']) is not None,
                     'the benchmark of ' + system['detector']['key'])
            measured.append(cost.measure(
                cfg, prw_root, _detector_weights(cfg, system['detector']),
                system['detector']['imgsz'], system['reid'], frames,
                system['conf'], system['padding']))
        return dict((k, np.asarray([m[k] for m in measured], dtype=np.float64))
                    for k in measured[0])

    arrays = cache.get_or_compute('benchmark_systems', manifest, compute)
    return [dict((k, float(v[i])) for k, v in arrays.items())
            for i in range(len(systems))]
