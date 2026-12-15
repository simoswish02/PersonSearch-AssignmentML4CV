"""The ablation study: the system with one of its stages replaced.

A variant is a pair of a detector and a Re-ID model from the configuration,
each named after its training run. The study is built around the reference
system, the pair of small models the two studies made their choices on, and
ends with the delivered one, the same configuration with larger models.

An operating point is a confidence threshold and a padding of the boxes. Each
of the two systems has its own, chosen on validation by operating_point. The
variants are scored at the point of the reference system, so that a row changes
the model and nothing else; the delivered system is scored at its own too.

Every score comes from the provided evaluation function, on the validation
queries and on the official test queries. The per-query average precision of
the test ranking comes from search.rank_all, which applies the same rules, and
serves for the paired intervals.

The outcome of a variant is stored like any other artefact, with a manifest
that names both models and the operating point, so a variant is computed once
and read back on every later run, also on a machine without a GPU. It is also
recorded in the results registry of the notebook under the name variant_key
gives it.

Every test figure here is computed after the operating points were frozen and
selects nothing, so it is post hoc in the sense of the two studies.
"""

import contextlib
import io

import numpy as np
import pandas as pd

from . import cache
from . import experiment
from . import registries
from . import search
from . import stages


def variant_key(det_key, reid_run, point='reference'):
    """The name of a variant in the registry.

    point names the system whose operating point the variant is scored at.
    """
    suffix = '' if point == 'reference' else '_%s_point' % point
    return 'ablation_%s_%s%s' % (det_key, reid_run, suffix)


def operating_point(cfg, prw_root, evaluator, split, det_key, reid_run, device):
    """Choose the padding and the confidence of one system on validation.

    The paddings are compared at one confidence, then the confidences at the
    best padding, always by mAP. split is the validation gallery, its queries
    and its frame names. Returns the chosen point, with the boxes of the
    detector and the two sweeps behind the choice.
    """
    gallery, queries, frames = split
    detector = stages.detector_spec(cfg, det_key)
    reid = stages.load_reid(cfg, stages.reid_spec(cfg, reid_run), device,
                            lazy=True)
    dets = stages.detections(cfg, prw_root, detector, 'validation', frames)
    feats = stages.query_features(cfg, queries, reid)
    banks = dict((padding, stages.bank(cfg, prw_root, det_key, reid,
                                       'validation', frames, dets, padding))
                 for padding in cfg.padding_grid)
    paddings = search.padding_sweep(evaluator, gallery, queries, banks, feats,
                                    cfg.padding_conf, cfg.ignore_cam_id)
    padding = float(search.best_of(paddings)['padding'])
    sweep = search.conf_sweep(evaluator, gallery, queries, banks[padding],
                              feats, cfg.conf_grid, cfg.ignore_cam_id)
    best = search.best_of(sweep)
    return {'conf': float(best['conf']), 'padding': padding,
            'mAP': float(best['mAP']), 'top1': float(best['top1']),
            'boxes_per_frame': float(best['boxes_per_frame']),
            'dets': dets, 'paddings': paddings, 'sweep': sweep}


def evaluate(cfg, prw_root, evaluator, splits, det_key, reid_run, conf,
             padding, device, point='reference'):
    """Score one variant on every split, or read its stored outcome.

    splits maps the name of a split, validation or test, to its gallery, its
    query set and its frame names. The models are loaded only if something has
    to be computed. Returns the registry entry of the variant.
    """
    detector = stages.detector_spec(cfg, det_key)
    reid = stages.load_reid(cfg, stages.reid_spec(cfg, reid_run), device,
                            lazy=True)
    key = 'ablation_%s_%s' % (det_key, reid_run)
    manifest = {'detector': det_key, 'detector_weights':
                stages._weights_name(detector), 'imgsz': detector['imgsz'],
                'reid': reid_run, 'reid_weights':
                stages._weights_name(reid['spec']),
                'crop': [cfg.crop_height, cfg.crop_width], 'conf': conf,
                'padding': padding, 'ignore_cam_id': cfg.ignore_cam_id,
                'queries': dict((name, len(split[1]))
                                for name, split in splits.items())}

    def compute():
        out = {}
        for name, (gallery, queries, frames) in splits.items():
            dets = stages.detections(cfg, prw_root, detector, name, frames)
            bank = stages.bank(cfg, prw_root, det_key, reid, name, frames,
                               dets, padding)
            feats = stages.query_features(cfg, queries, reid)
            entry, selection = search.evaluate_point(
                evaluator, gallery, queries, bank, feats, conf,
                cfg.ignore_cam_id)
            out[name] = np.asarray([entry['mAP'], entry['top1'],
                                    entry['boxes_per_frame']])
            if name == 'test':
                table, _ = search.rank_all(gallery, selection,
                                           selection.similarity(feats),
                                           queries, desc=key)
                out['test_aps'] = table['ap'].to_numpy(dtype=np.float64)
        return out

    arrays = cache.get_or_compute(key, manifest, compute)
    entry = {'description': '%s + %s' % (det_key, reid_run),
             'detector': det_key, 'reid': reid_run, 'conf': conf,
             'padding': padding}
    if 'validation' in arrays:
        entry.update(val_mAP=float(arrays['validation'][0]),
                     val_top1=float(arrays['validation'][1]))
    if 'test' in arrays:
        entry.update(mAP=float(arrays['test'][0]),
                     top1=float(arrays['test'][1]),
                     boxes_per_frame=float(arrays['test'][2]),
                     aps=arrays['test_aps'].tolist())
    experiment.record(variant_key(det_key, reid_run, point), **entry)
    return entry


def rankings(cfg, prw_root, split, det_key, reid_run, conf, padding, device,
             name='test'):
    """The table and the first entries of every ranking of one variant.

    Built from the stored boxes and embeddings, for the figures and the
    viewers that compare two variants query by query.
    """
    gallery, queries, frames = split
    detector = stages.detector_spec(cfg, det_key)
    reid = stages.load_reid(cfg, stages.reid_spec(cfg, reid_run), device,
                            lazy=True)
    dets = stages.detections(cfg, prw_root, detector, name, frames)
    bank = stages.bank(cfg, prw_root, det_key, reid, name, frames, dets,
                       padding)
    feats = stages.query_features(cfg, queries, reid)
    selection = bank.select(conf)
    return search.rank_all(gallery, selection, selection.similarity(feats),
                           queries, desc=variant_key(det_key, reid_run))


def costs(cfg, prw_root, variants, points, frames, device):
    """Accuracy and cost of several variants, as cost.comparison takes them.

    variants lists (detector, Re-ID model, operating point) triples. They are
    all timed in the same session and stored together, so that their times can
    be compared; the models are loaded only if they were never measured.
    """
    systems = []
    for det_key, reid_run, point in variants:
        conf, padding = points[point]
        systems.append({
            'detector': stages.detector_spec(cfg, det_key),
            'reid': stages.load_reid(cfg, stages.reid_spec(cfg, reid_run),
                                     device, lazy=True),
            'conf': conf, 'padding': padding})
    measured = stages.benchmark(cfg, prw_root, systems, frames, device)
    return dict(
        ('%s + %s' % (cfg.detectors[det_key]['short'],
                      cfg.reid_models[reid_run]['short']),
         (experiment.RESULTS[variant_key(det_key, reid_run, point)], bench))
        for (det_key, reid_run, point), bench in zip(variants, measured))


def evaluate_all(cfg, prw_root, evaluator, splits, variants, points, device):
    """Score a list of (detector, Re-ID model, operating point), each once.

    points maps the name of an operating point to its confidence and padding.
    One line is printed per variant. The messages of the store and of the
    models are kept back, except those that report a failure.
    """
    done = {}
    for variant in variants:
        if variant in done:
            continue
        det_key, reid_run, point = variant
        conf, padding = points[point]
        log = io.StringIO()
        try:
            with contextlib.redirect_stdout(log):
                done[variant] = evaluate(
                    cfg, prw_root, evaluator, splits, det_key, reid_run, conf,
                    padding, device, point)
        except Exception:
            print(log.getvalue())
            raise
        for line in log.getvalue().splitlines():
            if 'failed' in line:
                print(line)
        print('  %-58s %-19s test mAP %.2f'
              % (variant_key(*variant),
                 'computed' if 'computing' in log.getvalue()
                 else 'read from the store', 100 * done[variant]['mAP']))
    return done


# --- Comparing variants -----------------------------------------------------

def paired_interval(aps_a, aps_b, samples=2000, seed=42):
    """The 95% interval of the mAP difference of two variants, paired.

    The two variants are scored on the same queries, so the queries are
    resampled once and both are re-scored on each resample, as in the Re-ID
    study. Returns the difference and the interval, in points of mAP.
    """
    aps_a, aps_b = np.asarray(aps_a), np.asarray(aps_b)
    rng = np.random.default_rng(seed)
    n = len(aps_a)
    draws = [aps_a[idx].mean() - aps_b[idx].mean()
             for idx in (rng.integers(0, n, n) for _ in range(samples))]
    low, high = np.percentile(draws, [2.5, 97.5])
    return {'difference': 100 * float(aps_a.mean() - aps_b.mean()),
            'low': 100 * float(low), 'high': 100 * float(high),
            'separated': bool(low > 0 or high < 0)}


def _gap(entry, other):
    """The difference of two entries with its interval, as table cells."""
    if entry is other:
        return {'Delta mAP (pp)': '-', '95% interval (pp)': '-',
                'Separated': '-'}
    test = paired_interval(entry['aps'], other['aps'])
    return {'Delta mAP (pp)': '%+.2f' % test['difference'],
            '95% interval (pp)': '[%+.2f, %+.2f]' % (test['low'],
                                                     test['high']),
            'Separated': 'yes' if test['separated'] else 'no'}


def _scores(entry):
    return {'Val mAP (%)': round(100 * entry['val_mAP'], 2),
            'Test mAP (%)': round(100 * entry['mAP'], 2),
            'Test top-1 (%)': round(100 * entry['top1'], 2)}


def table(cfg, stage, rows, registry=None):
    """The table of one block: one stage varies, the other is the reference one.

    stage is 'detector' or 'reid'. rows is a list of (model, change, parent)
    triples: each variant differs from its parent, another row, in the one
    change named, and its difference is measured against that parent; the
    reference row has no parent. With the registry of the corresponding study,
    a column adds the test figure the study measured on the stage alone.
    """
    results = experiment.RESULTS
    det_fixed, reid_fixed = cfg.reference

    def entry_of(model):
        pair = (model, reid_fixed) if stage == 'detector' else (det_fixed, model)
        return results[variant_key(*pair)]

    models = cfg.detectors if stage == 'detector' else cfg.reid_models
    out = []
    for model, change, parent in rows:
        entry = entry_of(model)
        row = {'Change': change, 'Model': models[model]['display'],
               'Against': models[parent]['short'] if parent else '-'}
        row.update(_scores(entry))
        row.update(_gap(entry, entry_of(parent) if parent else entry))
        if registry is not None:
            score = registries.stage_score(registry, stage,
                                           models[model].get('study'))
            row[registries.STAGE_METRIC[stage][1]] = (
                '%.2f' % score if score is not None else '-')
        out.append(row)
    return pd.DataFrame(out).set_index('Change')


def variants_of(cfg, stage, rows):
    """The variants a block needs, all at the point of the reference system."""
    det_fixed, reid_fixed = cfg.reference
    return [(model, reid_fixed, 'reference') if stage == 'detector'
            else (det_fixed, model, 'reference') for model, _, _ in rows]


def chain(cfg, steps):
    """A sequence of variants, each compared with the one before it.

    steps is a list of (label, detector, Re-ID model, operating point). Used to
    break the distance between two systems down into single changes.
    """
    results = experiment.RESULTS
    out, previous = [], None
    for label, det_key, reid_run, point in steps:
        entry = results[variant_key(det_key, reid_run, point)]
        row = {'Step': label,
               'Detector': cfg.detectors[det_key]['display'],
               'Re-ID model': cfg.reid_models[reid_run]['display']}
        row.update(_scores(entry))
        row.update(_gap(entry, previous if previous is not None else entry))
        out.append(row)
        previous = entry
    return pd.DataFrame(out).set_index('Step')
