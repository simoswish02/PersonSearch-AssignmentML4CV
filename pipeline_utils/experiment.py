"""Credentials, the two trained checkpoints, and the results registry.

The pipeline trains nothing, so this module is much smaller than its
counterparts in the two training packages. What it still has to do is find the
two selected checkpoints, hold the numbers every section produces, and make the
distinction between the two execution modes explicit.

The distinction matters. On an accelerator with a token the notebook runs both
stages and publishes what they produced. On a laptop with neither, it reads the
same artefacts back from the public repository and reproduces every number and
every figure below the inference sections, because nothing there needs a model.
mode() reports which of the two is in force, and the notebook prints it rather
than leaving the reader to infer it from how long a cell took.

One rule is inherited unchanged from the two training studies. Selection
happens on the validation split and nowhere else. The test split is read once,
after the operating point has been frozen and printed.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

# Registry, populated incrementally and always mutated in place, so that a
# notebook which binds a name to it early keeps seeing every later update.
RESULTS = {}

# Shared state, filled by configure().
CFG = None
DEVICE = 'cpu'
RESULTS_PATH = Path('pipeline_results.json')
HF = SimpleNamespace(enabled=False, token=None, repo_id=None)


# --- Credentials and shared state -------------------------------------------

def get_secret(name):
    """Read a secret from the Kaggle secret store, then from the environment."""
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return os.environ.get(name)


def configure(cfg, device, hf_token=None):
    """Wire the module to the notebook configuration and to the Hub.

    A token is optional. Without one the repository is still readable, because
    it is public, so everything that has already been published can be pulled;
    only writing new artefacts is disabled. Returns what was actually enabled.
    """
    global CFG, DEVICE, RESULTS_PATH, HF
    CFG = cfg
    DEVICE = str(device)
    RESULTS_PATH = Path(cfg.results_dir) / 'pipeline_results.json'
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    repo_id = cfg.hf_repo_id
    if hf_token:
        try:
            from huggingface_hub import HfApi
            user = HfApi(token=hf_token).whoami()['name']
            repo_id = '%s/%s' % (user, cfg.hf_repo_name)
        except Exception as e:
            print('HuggingFace token rejected (%s); publishing disabled.' % e)
            hf_token = None
    HF = SimpleNamespace(enabled=bool(hf_token), token=hf_token,
                         repo_id=repo_id)
    return SimpleNamespace(can_write=HF.enabled, repo_id=repo_id)


def mode(has_gpu, cached):
    """Name the execution mode, so the notebook can say which one it is in."""
    if cached:
        return ('cached', 'every prediction is already stored, so no model is '
                          'loaded and the run is reproducible on a processor')
    if has_gpu:
        return ('inference', 'the two stages run and publish what they produce')
    return ('inference on a processor',
            'nothing is cached and there is no accelerator, so the two stages '
            'will run but slowly')


# --- The trained checkpoints ------------------------------------------------

def fetch_weights(remote_path, dest_dir='weights', token=None, repo_id=None):
    """Download one published checkpoint, and return where it landed.

    The repository is public, so this works with no credentials at all, which
    is what a local run needs. The two checkpoints are the ones the detector
    and the Re-ID studies selected on their own validation splits; nothing here
    reconsiders that choice.
    """
    from huggingface_hub import hf_hub_download
    repo_id = repo_id or (CFG.hf_repo_id if CFG else None)
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, os.path.basename(remote_path))
    if os.path.exists(dest):
        print('  %-34s already present' % (os.path.basename(remote_path) + ':'))
        return dest
    path = hf_hub_download(repo_id=repo_id, repo_type='model',
                           filename=remote_path,
                           token=token or (HF.token if HF.enabled else None))
    import shutil
    shutil.copyfile(path, dest)
    print('  %-34s downloaded from %s' % (os.path.basename(remote_path) + ':',
                                          repo_id))
    return dest


# --- Registry ---------------------------------------------------------------

def _json_safe(value):
    """Recursively convert numpy scalars and arrays to native Python types."""
    if isinstance(value, dict):
        return dict((k, _json_safe(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def record(key, **fields):
    """Add or update one entry of the registry and persist it."""
    RESULTS.setdefault(key, {}).update(fields)
    save_results()
    return RESULTS[key]


def save_results():
    """Write the registry to disk and mirror it to the Hub."""
    with open(RESULTS_PATH, 'w') as fh:
        json.dump(_json_safe(RESULTS), fh, indent=2)
    if HF.enabled:
        from huggingface_hub import upload_file
        try:
            upload_file(path_or_fileobj=str(RESULTS_PATH),
                        path_in_repo='%s/results.json' % CFG.hf_folder,
                        repo_id=HF.repo_id, repo_type='model', token=HF.token)
        except Exception as e:
            print('  upload of the registry failed: %s' % e)


def load_results():
    """Reload the registry, from disk or from the Hub.

    The Hub copy matters for the cached execution mode. Some of what this
    notebook records can only be measured with a model in hand, and a run that
    loads no model would otherwise have nothing to say about it. Publishing the
    registry alongside the artefacts means the measurement travels with them.
    """
    if RESULTS_PATH.exists():
        with open(RESULTS_PATH) as fh:
            RESULTS.update(json.load(fh))
        print('Loaded %d runs from %s' % (len(RESULTS), RESULTS_PATH))
        return RESULTS
    if CFG is not None:
        from huggingface_hub import hf_hub_download
        try:
            path = hf_hub_download(repo_id=HF.repo_id, repo_type='model',
                                   filename='%s/results.json' % CFG.hf_folder,
                                   token=HF.token)
            with open(path) as fh:
                RESULTS.update(json.load(fh))
            print('Loaded %d runs published by an earlier run' % len(RESULTS))
            return RESULTS
        except Exception:
            pass
    print('No saved results found, starting from an empty registry.')
    return RESULTS


def results_table(keys=None, results=None):
    """The summary table of a set of runs, sorted by mAP."""
    results = results if results is not None else RESULTS
    keys = keys if keys is not None else list(results)
    rows = []
    for key in keys:
        entry = results.get(key)
        if not entry:
            continue
        rows.append({
            'Run': key,
            'Description': entry.get('description', ''),
            'Split': entry.get('split', '-'),
            'Detector': entry.get('detector', '-'),
            'conf': entry.get('conf', float('nan')),
            'NMS IoU': entry.get('nms_iou', float('nan')),
            'Gallery boxes': entry.get('boxes', 0),
            'mAP (%)': round(entry.get('mAP', 0) * 100, 2),
            'Top-1 (%)': round(entry.get('top1', 0) * 100, 2),
        })
    return (pd.DataFrame(rows).set_index('Run')
            .sort_values('mAP (%)', ascending=False))


def paired_bootstrap(aps_a, aps_b, samples=2000, seed=42):
    """A confidence interval on the mAP difference between two runs.

    The queries are resampled once and both runs are re-scored on that
    resample, because the two were scored on the same queries and pairing is
    what makes the interval narrow enough to say anything. The procedure is the
    one the Re-ID study used, repeated here rather than imported so that this
    package stays free of torch and a cached run needs no framework at all.
    """
    aps_a, aps_b = np.asarray(aps_a, float), np.asarray(aps_b, float)
    if len(aps_a) != len(aps_b) or not len(aps_a):
        return None
    rng = np.random.default_rng(seed)
    n = len(aps_a)
    draws = [float(aps_a[idx].mean() - aps_b[idx].mean())
             for idx in (rng.integers(0, n, n) for _ in range(samples))]
    low, high = np.percentile(draws, [2.5, 97.5])
    return {'difference': float(aps_a.mean() - aps_b.mean()),
            'low': float(low), 'high': float(high),
            'separated': bool(low > 0 or high < 0)}


def describe_gap(name_a, name_b, results=None):
    """State whether the gap between two runs survives a paired bootstrap.

    The per-query average precisions come from the provided evaluator, one
    query at a time, so the two runs are scored on exactly the same queries and
    the interval can be paired. With a few hundred queries an unpaired interval
    would be too wide to say anything at all.
    """
    results = results if results is not None else RESULTS
    a, b = results.get(name_a), results.get(name_b)
    if not (a and b and a.get('aps') and b.get('aps')):
        return '  no per-query scores stored, the gap is not tested'
    test = paired_bootstrap(*_aligned(a['aps'], b['aps']))
    verdict = ('outside the noise' if test['separated']
               else 'within the noise, treat the two as tied')
    return ('  %s minus %s: %+.2f pp mAP, 95%% interval [%+.2f, %+.2f] pp, %s'
            % (name_a, name_b, test['difference'] * 100, test['low'] * 100,
               test['high'] * 100, verdict))


def choose_on_quality_then_cost(run_keys, costs, results=None, verbose=True):
    """Return the run that ships: the best one, unless a cheaper one ties it.

    Ranking by validation score alone would hand the pipeline to whichever
    configuration won by a tenth of a point, however much it cost to run. When
    the paired interval over the per-query scores straddles zero the two are not
    distinguishable on this data, and spending several times the latency to buy
    a difference that is indistinguishable from noise is not a trade worth
    making. So a tie is broken on cost, and the reasoning is printed rather than
    applied silently.
    """
    results = results if results is not None else RESULTS
    ordered = sorted(run_keys, key=lambda k: -results[k].get('mAP', 0))
    winner = ordered[0]
    for challenger in ordered[1:]:
        if costs[challenger] >= costs[winner]:
            continue
        gap = paired_bootstrap(*_aligned(results[winner].get('aps'),
                                         results[challenger].get('aps')))
        if gap is None or gap['separated']:
            continue
        if verbose:
            print('  %s leads %s by %+.2f pp, 95%% interval [%+.2f, %+.2f], '
                  'which straddles zero'
                  % (winner, challenger, gap['difference'] * 100,
                     gap['low'] * 100, gap['high'] * 100))
            print('  the two are tied, so the cheaper one ships: %s at %.0f ms '
                  'per frame against %.0f' % (challenger, costs[challenger],
                                              costs[winner]))
        winner = challenger
    if verbose and winner == ordered[0]:
        print('  %s wins outright, no tie to break' % winner)
    return winner


def _aligned(aps_a, aps_b):
    """Two per-query score lists as arrays, with the unscored positions gone."""
    a = np.asarray(aps_a, dtype=float)
    b = np.asarray(aps_b, dtype=float)
    keep = ~(np.isnan(a) | np.isnan(b))
    return a[keep], b[keep]


# --- Cost -------------------------------------------------------------------

def cost_table(rows):
    """Assemble the runtime budget, one row per stage.

    Each row gives the cost of one unit, how many units the test split holds,
    and therefore how long that stage takes end to end. Written as a table
    rather than as prose because the interesting comparison is between the
    rows.
    """
    table = pd.DataFrame(rows).set_index('Stage')
    table['total_minutes'] = (table['ms'] * table['units'] / 60000.0).round(2)
    table['ms'] = table['ms'].round(3)
    return table
