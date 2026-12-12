"""Running, measuring and publishing the detector experiments.

The module holds the state that every phase of the ablation shares: the
configuration object, the device string, the optional HuggingFace and Weights
and Biases integrations, and the two registries that accumulate the results.

`configure` is called once by the notebook and wires all of that up. The two
registries, RESULTS and SWEEP, are module level dictionaries that are always
mutated in place, never rebound, so a notebook that binds a name to them at
the start keeps seeing every later update.

The HuggingFace helpers are what let the study span more than one Kaggle
session: each phase looks for its checkpoint locally, then on the Hub, and
trains only if neither has it. They are inert when no token was found, so the
notebook still runs end to end and simply retrains everything in the session.
"""

import contextlib
import io
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_save_dir
from ultralytics.utils.torch_utils import model_info

# Registries, populated incrementally and always mutated in place.
RESULTS = {}
SWEEP = {}

# Shared state, filled by configure().
CFG = None
DEVICE = 'cpu'
RESULTS_PATH = Path('all_results.json')
SWEEP_PATH = Path('resolution_sweep.json')
HF = SimpleNamespace(enabled=False, token=None, repo_id=None)


# --- Credentials and shared state -------------------------------------------

def get_secret(name):
    """Read a secret from Kaggle secrets, then from the environment."""
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return os.environ.get(name)


def configure(cfg, device_str, hf_token=None, wandb_key=None):
    """Wire the module to the notebook configuration and the two integrations.

    The Weights and Biases key is exported into the environment rather than
    passed to a login call, because ultralytics launches multi-GPU training in
    a subprocess and only the environment survives that boundary. When no key
    is available the ultralytics TensorBoard logger is turned on instead.

    Returns a namespace with what was actually enabled, so the notebook can
    report it. Nothing is printed here except the reason an integration had to
    be disabled.
    """
    global CFG, DEVICE, RESULTS_PATH, SWEEP_PATH, HF
    CFG = cfg
    DEVICE = device_str
    RESULTS_PATH = Path(cfg.results_dir) / 'all_results.json'
    SWEEP_PATH = Path(cfg.results_dir) / 'resolution_sweep.json'

    use_wandb = bool(wandb_key)
    if use_wandb:
        os.environ['WANDB_API_KEY'] = wandb_key
        os.environ['WANDB_SILENT'] = 'true'
    try:
        from ultralytics import settings as ul_settings
        ul_settings.update({'wandb': use_wandb, 'tensorboard': not use_wandb})
    except Exception as e:
        print(f'Could not update ultralytics settings: {e}')

    repo_id = None
    use_hf = bool(hf_token)
    if use_hf:
        from huggingface_hub import HfApi, create_repo
        try:
            user = HfApi(token=hf_token).whoami()['name']
            repo_id = f'{user}/{cfg.hf_repo_name}'
            create_repo(repo_id, repo_type='model', exist_ok=True,
                        private=False, token=hf_token)
        except Exception as e:
            print(f'HuggingFace unavailable ({e}); publishing disabled.')
            use_hf, repo_id = False, None
    HF = SimpleNamespace(enabled=use_hf, token=hf_token if use_hf else None,
                         repo_id=repo_id)
    return SimpleNamespace(use_wandb=use_wandb, use_hf=use_hf, repo_id=repo_id)


# --- Results registry and persistence ---------------------------------------

def _json_safe(v):
    """Recursively convert numpy scalars to Python native types."""
    if isinstance(v, (float, np.floating)):
        return round(float(v), 6)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, dict):
        return {kk: _json_safe(vv) for kk, vv in v.items()}
    if isinstance(v, list):
        return [_json_safe(x) for x in v]
    return v


def save_results():
    """Persist both registries to disk, after every evaluation."""
    with open(RESULTS_PATH, 'w') as f:
        json.dump(_json_safe(RESULTS), f, indent=2)
    with open(SWEEP_PATH, 'w') as f:
        json.dump(_json_safe(SWEEP), f, indent=2)


def load_results():
    """Reload the registries from disk, so a kernel restart loses nothing."""
    if RESULTS_PATH.exists():
        RESULTS.clear()
        RESULTS.update(json.load(open(RESULTS_PATH)))
        print(f'Loaded {len(RESULTS)} runs from {RESULTS_PATH}')
    if SWEEP_PATH.exists():
        SWEEP.clear()
        SWEEP.update(json.load(open(SWEEP_PATH)))
        print(f'Loaded {len(SWEEP)} sweep entries from {SWEEP_PATH}')
    if not RESULTS and not SWEEP:
        print('No saved results found, starting from an empty registry.')


# --- Run locations ----------------------------------------------------------

def run_dir(name):
    """Resolve the directory ultralytics uses for a run.

    A relative project name is resolved against the ultralytics runs
    directory, not against the working directory, so the path is asked of
    ultralytics itself rather than reconstructed here.
    """
    return get_save_dir(SimpleNamespace(project=CFG.project, name=name,
                                        task='detect', mode='train',
                                        exist_ok=True, save_dir=None))


def best_weights_path(name):
    """Return the path to best.pt for a given run name."""
    return str(run_dir(name) / 'weights' / 'best.pt')


def run_history(name):
    """Read the per-epoch history ultralytics writes for one run."""
    path = run_dir(name) / 'results.csv'
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


# --- Publishing to and restoring from HuggingFace ---------------------------

def hf_upload_weights(local_path, run_name):
    """Upload one checkpoint to the model repository."""
    if not (HF.enabled and os.path.exists(local_path)):
        return None
    from huggingface_hub import HfApi
    remote = f'{CFG.hf_folder}/{run_name}.pt'
    try:
        HfApi(token=HF.token).upload_file(
            path_or_fileobj=local_path, path_in_repo=remote,
            repo_id=HF.repo_id, repo_type='model', token=HF.token)
        print(f'  uploaded to {HF.repo_id}/{remote}')
        return remote
    except Exception as e:
        print(f'  upload of {run_name} failed: {e}')
        return None


def hf_upload_file(local_path, remote_name):
    """Upload any other file, such as the results registry, to the repository."""
    if not (HF.enabled and os.path.exists(local_path)):
        return None
    from huggingface_hub import HfApi
    remote = f'{CFG.hf_folder}/{remote_name}'
    try:
        HfApi(token=HF.token).upload_file(
            path_or_fileobj=str(local_path), path_in_repo=remote,
            repo_id=HF.repo_id, repo_type='model', token=HF.token)
        return remote
    except Exception as e:
        print(f'  upload of {remote_name} failed: {e}')
        return None


def hf_fetch_weights(run_name, dest, attempts=3):
    """Download a checkpoint from the model repository, if it is there.

    None means the run is not on the Hub, and the caller trains it. A checkpoint
    that is on the Hub but cannot be downloaded raises instead: retraining it
    would replace a published run with a different one.
    """
    if not HF.enabled:
        return None
    from huggingface_hub import HfApi, hf_hub_download
    remote = f'{CFG.hf_folder}/{run_name}.pt'
    if not HfApi(token=HF.token).file_exists(HF.repo_id, remote,
                                             repo_type='model'):
        return None
    for attempt in range(1, attempts + 1):
        try:
            path = hf_hub_download(repo_id=HF.repo_id, repo_type='model',
                                   filename=remote, token=HF.token)
            break
        except Exception as e:
            print(f'  download of {remote} failed (attempt {attempt}): {e}')
    else:
        raise RuntimeError(f'{remote} is on the Hub but could not be downloaded; '
                           'the run is not retrained.')
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.copy2(path, dest)
    print(f'  restored {run_name} from the Hub')
    return dest


def hf_upload_history(run_name):
    """Upload the per-epoch history so training curves survive a new session."""
    csv = run_dir(run_name) / 'results.csv'
    if not (HF.enabled and csv.exists()):
        return
    from huggingface_hub import HfApi
    try:
        HfApi(token=HF.token).upload_file(
            path_or_fileobj=str(csv),
            path_in_repo=f'{CFG.hf_folder}/history/{run_name}.csv',
            repo_id=HF.repo_id, repo_type='model', token=HF.token)
    except Exception as e:
        print(f'  history upload for {run_name} failed: {e}')


def hf_fetch_history(run_name):
    """Restore the per-epoch history of a run from the Hub, if it is there."""
    if not HF.enabled:
        return
    from huggingface_hub import hf_hub_download
    dest = run_dir(run_name) / 'results.csv'
    if dest.exists():
        return
    try:
        path = hf_hub_download(repo_id=HF.repo_id, repo_type='model',
                               filename=f'{CFG.hf_folder}/history/{run_name}.csv',
                               token=HF.token)
    except Exception:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest)


def ensure_weights(run_name, verbose=True):
    """Return the checkpoint of a run if it exists locally or on the Hub, else None.

    This is the function every phase calls before training: a return value
    means the run is already available and can be skipped. verbose=False keeps
    it quiet, for the callers that probe several runs in a row.
    """
    local = best_weights_path(run_name)
    if os.path.exists(local):
        if verbose:
            print(f'  {run_name}: local checkpoint found')
        return local
    restored = hf_fetch_weights(run_name, local)
    if restored:
        hf_fetch_history(run_name)
    return restored


# --- Training ---------------------------------------------------------------

def load_model(weights_path):
    """Load a YOLO model from a weights path or model-name string."""
    return YOLO(weights_path)


def _train_kwargs(extra=None):
    """Common augmentation and optimiser kwargs shared across all runs."""
    cfg = CFG
    base = dict(
        optimizer       = cfg.optimizer,
        momentum        = cfg.momentum,
        weight_decay    = cfg.weight_decay,
        warmup_momentum = cfg.warmup_momentum,
        warmup_bias_lr  = cfg.warmup_bias_lr,
        box             = cfg.box_loss_gain,
        cls             = cfg.cls_loss_gain,
        dfl             = cfg.dfl_loss_gain,
        close_mosaic    = cfg.close_mosaic,
        hsv_h=cfg.hsv_h, hsv_s=cfg.hsv_s, hsv_v=cfg.hsv_v,
        degrees=cfg.degrees, translate=cfg.translate, scale=cfg.scale,
        shear=cfg.shear, perspective=cfg.perspective,
        flipud=cfg.flipud, fliplr=cfg.fliplr,
        mosaic=cfg.mosaic, mixup=cfg.mixup, copy_paste=cfg.copy_paste,
        seed=cfg.seed, workers=cfg.workers,
        project=cfg.project,
        plots=False, val=True, verbose=True,
        device=DEVICE,
    )
    if extra:
        base.update(extra)
    return base


def run_training(weights, data_yaml, name, epochs, batch, lr0, lrf,
                 warmup_epochs, patience, freeze=None, imgsz=None, phase=''):
    """Unified training entry point, used by every phase.

    The run-specific arguments are merged onto the shared ones, the tracking
    group is set from the phase name so that runs of the same phase land
    together in the dashboard, and the resulting checkpoint and history are
    published on completion. Setting freeze to an integer n keeps the first n
    backbone layers frozen, which is the partial fine-tuning strategy.
    """
    os.environ['WANDB_RUN_GROUP'] = phase or name

    model = load_model(weights)
    kw = _train_kwargs()
    kw.update(dict(
        data          = data_yaml,
        epochs        = epochs,
        batch         = batch,
        imgsz         = imgsz or CFG.img_size,
        lr0           = lr0,
        lrf           = lrf,
        warmup_epochs = warmup_epochs,
        patience      = patience,
        name          = name,
        exist_ok      = True,
    ))
    if freeze is not None:
        kw['freeze'] = freeze

    result = model.train(**kw)
    hf_upload_weights(best_weights_path(name), name)
    hf_upload_history(name)
    return result


# --- Evaluation and profiling -----------------------------------------------

def evaluate_model(model, data_yaml, split='val', imgsz=None, classes=None,
                   plots=False):
    """Run YOLO .val() on one split and return detection metrics and speed.

    The classes argument restricts the model to a subset of its outputs, which
    the COCO baseline needs: that checkpoint predicts eighty classes while the
    dataset declares one, so without the restriction its non-person
    predictions would pollute the comparison.
    """
    kw = dict(data=data_yaml, split=split, batch=CFG.eval_batch,
              imgsz=imgsz or CFG.img_size, conf=CFG.eval_conf,
              iou=CFG.eval_nms_iou, device=DEVICE,
              save_json=False, plots=plots, verbose=False)
    if classes is not None:
        kw['classes'] = classes
    res = model.val(**kw)
    inference_ms = float(res.speed['inference'])
    return {
        'mAP50':        float(res.box.map50),
        'mAP50_95':     float(res.box.map),
        'precision':    float(res.box.mp),
        'recall':       float(res.box.mr),
        'inference_ms': inference_ms,
        'throughput':   round(1000 / inference_ms, 1) if inference_ms > 0 else 0.0,
    }


@torch.no_grad()
def profile_model(model, img_size=640):
    """Measure parameters and GFLOPs with the ultralytics model_info().

    Must be called before evaluate_model() on the same instance: val()
    internally fuses Conv and BatchNorm layers, which changes both figures.
    model_info needs verbose=True to return its values in this version, so its
    output is redirected instead of printed.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        nlayers, nparams, ngrads, flops_giga = model_info(model.model, verbose=True,
                                                         imgsz=img_size)
    trainable_params = sum(p.numel() for p in model.model.parameters()
                           if p.requires_grad)
    return {
        'total_params':     nparams,
        'trainable_params': trainable_params,
        'flops_giga':       flops_giga,
    }


def full_eval_and_profile(model_or_path, data_yaml, run_key, display_name='',
                          strategy='', note='', split='val', imgsz=None,
                          classes=None):
    """Evaluate and profile a model, store it in RESULTS and persist.

    The same model instance is shared by the two measurements, so the summary
    line is printed once. A key already in the registry is skipped entirely,
    which makes the cell safe to re-run after an interruption.
    """
    if run_key in RESULTS:
        print(f'[SKIP] {run_key} already in RESULTS.')
        return RESULTS[run_key]

    print(f'\n{"="*65}')
    print(f'  Evaluating : {run_key}  ({display_name})  on split={split}')
    print(f'{"="*65}')

    model = model_or_path if isinstance(model_or_path, YOLO) else YOLO(model_or_path)

    hw      = profile_model(model, img_size=imgsz or CFG.img_size)
    metrics = evaluate_model(model, data_yaml, split=split, imgsz=imgsz,
                             classes=classes)

    entry = {**hw, **metrics, 'display_name': display_name,
             'strategy': strategy, 'note': note, 'split': split,
             'imgsz': imgsz or CFG.img_size}
    RESULTS[run_key] = entry
    save_results()

    print(f"  mAP@50={metrics['mAP50']:.4f}  mAP@50-95={metrics['mAP50_95']:.4f}")
    print(f"  Precision={metrics['precision']:.4f}  Recall={metrics['recall']:.4f}")
    print(f"  Params: {hw['total_params']/1e6:.1f}M  FLOPs: {hw['flops_giga']:.1f}G")
    print(f"  Latency: {metrics['inference_ms']:.1f} ms  "
          f"Throughput: {metrics['throughput']:.0f} img/s")
    return entry


def resolution_sweep(run_keys, sizes, data_yaml, zero_shot_key=None,
                     zero_shot_weights=None):
    """Evaluate several checkpoints on the validation split at several input sizes.

    Nothing is retrained: this measures how far each model generalises beyond
    the scale it was trained at, which is a lower bound on what a matched
    retrain could achieve. The zero-shot COCO entry has no checkpoint of its
    own, so its weights and its class restriction are passed separately.
    """
    for run in run_keys:
        if run not in RESULTS:
            continue
        is_zero_shot = (run == zero_shot_key)
        weights = zero_shot_weights if is_zero_shot else best_weights_path(run)
        if not (is_zero_shot or os.path.exists(weights)):
            continue
        for size in sizes:
            key = f'{run}@{size}'
            if key in SWEEP:
                continue
            print(f'{run} at {size} px ...')
            metrics = evaluate_model(YOLO(weights), data_yaml, split='val',
                                     imgsz=size,
                                     classes=[0] if is_zero_shot else None)
            SWEEP[key] = {'run': run, 'imgsz': size,
                          'display_name': RESULTS[run].get('display_name', run),
                          **metrics}
            save_results()
    return SWEEP


def sweep_table(sweep):
    """Pivot the resolution sweep into one row per model and one column per size."""
    df = pd.DataFrame(sweep).T
    if df.empty:
        return df
    return (df.pivot_table(index='display_name', columns='imgsz',
                           values=['mAP50', 'recall'])
            .mul(100).round(2))


def select_highres_source(results):
    """Pick the run to fine-tune at high resolution, and check it is available.

    Only a fine-tuned run can seed that phase, since the zero-shot entries
    have no checkpoint of their own, and availability is decided by
    ensure_weights rather than by a bare local check, so a run trained in an
    earlier session is pulled back from the Hub instead of being treated as
    missing. Runs already trained at a higher resolution are the output of
    that phase, not its input, so a re-run of the notebook does not seed a
    second high-resolution run from the first one; control runs, which take no
    part in the selection, are excluded as well.
    """
    candidates = {}
    for key, entry in results.items():
        if entry.get('split') != 'val' or entry.get('strategy') == 'zero-shot':
            continue
        if entry.get('imgsz', CFG.img_size) != CFG.img_size:
            continue
        if entry.get('note', '').startswith('Control'):
            continue
        if ensure_weights(key, verbose=False):
            candidates[key] = entry
    if not candidates:
        raise RuntimeError(
            'No fine-tuned checkpoint is available, so there is nothing to '
            'fine-tune at a higher resolution. Run phases 1 to 3 first, and '
            'check that the dataset conversion in section 3 completed.')
    best = max(candidates, key=lambda k: candidates[k].get('mAP50', 0))
    return best, candidates[best]


def results_table(results):
    """Build the summary table of a set of runs, sorted by mAP@0.5."""
    rows = []
    for rk, v in results.items():
        rows.append({
            'Run':              rk,
            'Display Name':     v.get('display_name', rk),
            'Strategy':         v.get('strategy', '-'),
            'Input (px)':       v.get('imgsz', CFG.img_size),
            'mAP@50 (%)':       round(v.get('mAP50',    0) * 100, 2),
            'mAP@50-95 (%)':    round(v.get('mAP50_95', 0) * 100, 2),
            'Precision (%)':    round(v.get('precision', 0) * 100, 2),
            'Recall (%)':       round(v.get('recall',   0) * 100, 2),
            'Params (M)':       round(v.get('total_params', 0) / 1e6, 1),
            'GFLOPs':           round(v.get('flops_giga', 0), 2),
            'Latency (ms)':     round(v.get('inference_ms', 0), 2),
            'Throughput (i/s)': round(v.get('throughput', 0), 1),
            'Note':             v.get('note', ''),
        })
    return (pd.DataFrame(rows).set_index('Run')
            .sort_values('mAP@50 (%)', ascending=False))


def val_test_comparison(run_keys):
    """Put the validation and test figures of each run side by side."""
    rows = []
    for run in run_keys:
        if run in RESULTS and f'{run}__test' in RESULTS:
            v, t = RESULTS[run], RESULTS[f'{run}__test']
            rows.append({
                'Run': run,
                'val mAP@50':   round(v['mAP50'] * 100, 2),
                'test mAP@50':  round(t['mAP50'] * 100, 2),
                'delta mAP':    round((t['mAP50'] - v['mAP50']) * 100, 2),
                'val recall':   round(v['recall'] * 100, 2),
                'test recall':  round(t['recall'] * 100, 2),
                'delta recall': round((t['recall'] - v['recall']) * 100, 2),
            })
    return pd.DataFrame(rows).set_index('Run')
