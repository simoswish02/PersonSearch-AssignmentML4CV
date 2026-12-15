"""Credentials, the trained checkpoints, and the results registry.

The pipeline trains nothing, so this module is much smaller than its
counterparts in the two training packages. It finds the selected checkpoints
and holds the numbers every section produces.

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


# --- The trained checkpoints ------------------------------------------------

def fetch_weights(remote_path, dest_dir='weights', token=None, repo_id=None):
    """Download one published checkpoint, and return where it landed.

    The repository is public, so this works with no credentials at all, which
    is what a local run needs. The checkpoints are those selected on validation
    by the detector and the Re-ID studies. A copy already in dest_dir is used
    as it is, under its published name or with the .pt extension.
    """
    from huggingface_hub import hf_hub_download
    repo_id = repo_id or (CFG.hf_repo_id if CFG else None)
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, os.path.basename(remote_path))
    for local in (dest, os.path.splitext(dest)[0] + '.pt'):
        if os.path.exists(local):
            print('  %-34s already present' % (os.path.basename(local) + ':'))
            return local
    path = hf_hub_download(repo_id=repo_id, repo_type='model',
                           filename=remote_path,
                           token=token or HF.token or False)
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
    """Set one entry of the registry and persist it."""
    RESULTS[key] = fields
    save_results()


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


def results_table(keys):
    """The summary table of a set of runs, in the order given."""
    return pd.DataFrame([
        {'System': RESULTS[key]['description'],
         'Boxes': RESULTS[key]['boxes'],
         'mAP (%)': round(RESULTS[key]['mAP'] * 100, 2),
         'Top-1 (%)': round(RESULTS[key]['top1'] * 100, 2)}
        for key in keys]).set_index('System')
