"""Running, measuring and publishing the Re-ID experiments.

The module holds the state that every phase of the ablation shares: the
configuration object, the device, the optional HuggingFace and Weights and
Biases integrations, and the registry that accumulates the results.

configure is called once by the notebook and wires all of that up. The
registry, RESULTS, is a module level dictionary that is always mutated in
place, never rebound, so a notebook that binds a name to it at the start keeps
seeing every later update.

The HuggingFace helpers are what let the study span more than one Kaggle
session: each phase looks for its checkpoint locally, then on the Hub, and
trains only if neither has it. They are inert when no token was found, so the
notebook still runs end to end and simply retrains everything in the session.

One rule governs everything below. Selection happens on the validation split
and nowhere else: train_model checkpoints on validation mAP, and every phase
winner is an argmax over validation. The test split is read once, by the
notebook, after the last selection has been made. A previous version of this
study evaluated on the test set every five epochs and kept the best checkpoint
by test mAP, which quietly turned the reported numbers into training results.
"""

import contextlib
import io
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from . import model as arch

# Registry, populated incrementally and always mutated in place.
RESULTS = {}

# Shared state, filled by configure().
CFG = None
DEVICE = 'cpu'
RESULTS_PATH = Path('all_results.json')
HF = SimpleNamespace(enabled=False, token=None, repo_id=None)
WANDB = SimpleNamespace(enabled=False, module=None)


# --- Credentials and shared state -------------------------------------------

def get_secret(name):
    """Read a secret from Kaggle secrets, then from the environment."""
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return os.environ.get(name)


def configure(cfg, device, hf_token=None, wandb_key=None):
    """Wire the module to the notebook configuration and the integrations.

    Training here runs in a single process on one GPU, so Weights and Biases is
    driven through its own API rather than through an environment variable, and
    each run opens its own tracked run inside a group named after the phase.
    When no key is available the tracking calls become no-ops and the notebook
    keeps its own history instead, which is what the figures are drawn from
    anyway.

    Returns a namespace with what was actually enabled, so the notebook can
    report it. Nothing is printed here except the reason an integration had to
    be disabled.
    """
    global CFG, DEVICE, RESULTS_PATH, HF, WANDB
    CFG = cfg
    DEVICE = device
    RESULTS_PATH = Path(cfg.results_dir) / 'all_results.json'

    wandb_module = None
    if wandb_key:
        try:
            import wandb
            os.environ['WANDB_API_KEY'] = wandb_key
            os.environ['WANDB_SILENT'] = 'true'
            wandb.login(key=wandb_key)
            wandb_module = wandb
        except Exception as e:
            print('Weights and Biases unavailable (%s); tracking disabled.' % e)
    WANDB = SimpleNamespace(enabled=wandb_module is not None,
                            module=wandb_module)

    repo_id = None
    use_hf = bool(hf_token)
    if use_hf:
        from huggingface_hub import HfApi, create_repo
        try:
            user = HfApi(token=hf_token).whoami()['name']
            repo_id = '%s/%s' % (user, cfg.hf_repo_name)
            create_repo(repo_id, repo_type='model', exist_ok=True,
                        private=False, token=hf_token)
        except Exception as e:
            print('HuggingFace unavailable (%s); publishing disabled.' % e)
            use_hf, repo_id = False, None
    HF = SimpleNamespace(enabled=use_hf, token=hf_token if use_hf else None,
                         repo_id=repo_id)
    return SimpleNamespace(use_wandb=WANDB.enabled, use_hf=use_hf,
                           repo_id=repo_id)


# --- Results registry and persistence ---------------------------------------

def _json_safe(v):
    """Recursively convert numpy scalars and arrays to Python native types."""
    if isinstance(v, dict):
        return dict((k, _json_safe(x)) for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def save_results():
    """Persist the registry to disk, after every evaluation."""
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, 'w') as fh:
        json.dump(_json_safe(RESULTS), fh, indent=2)
    hf_upload_file(str(RESULTS_PATH), RESULTS_PATH.name)


def load_results():
    """Reload the registry from disk, so a kernel restart loses nothing."""
    if RESULTS_PATH.exists():
        with open(RESULTS_PATH) as fh:
            RESULTS.update(json.load(fh))
        print('Loaded %d runs from %s' % (len(RESULTS), RESULTS_PATH))
    else:
        print('No saved results found, starting from an empty registry.')
    return RESULTS


# --- Run locations ----------------------------------------------------------

def checkpoint_path(run_name):
    """Where a run's best checkpoint lives."""
    return os.path.join(CFG.save_dir, 'best_%s.pth' % run_name)


def history_path(run_name):
    """Where a run's per-epoch history lives."""
    return os.path.join(CFG.save_dir, 'history_%s.csv' % run_name)


def run_history(run_name):
    """Return the per-epoch history of a run, or None when there is none."""
    path = history_path(run_name)
    return pd.read_csv(path) if os.path.exists(path) else None


# --- Publishing to and restoring from HuggingFace ---------------------------

def hf_upload_weights(local_path, run_name):
    """Upload one checkpoint to the model repository."""
    if not (HF.enabled and os.path.exists(local_path)):
        return None
    from huggingface_hub import upload_file
    try:
        return upload_file(path_or_fileobj=local_path,
                           path_in_repo='%s/%s.pth' % (CFG.hf_folder, run_name),
                           repo_id=HF.repo_id, repo_type='model',
                           token=HF.token)
    except Exception as e:
        print('  upload of %s failed: %s' % (run_name, e))
        return None


def hf_upload_file(local_path, remote_name):
    """Upload any other file, such as the registry, to the repository."""
    if not (HF.enabled and os.path.exists(local_path)):
        return None
    from huggingface_hub import upload_file
    try:
        return upload_file(path_or_fileobj=local_path,
                           path_in_repo='%s/%s' % (CFG.hf_folder, remote_name),
                           repo_id=HF.repo_id, repo_type='model',
                           token=HF.token)
    except Exception as e:
        print('  upload of %s failed: %s' % (remote_name, e))
        return None


def hf_fetch_weights(run_name, dest):
    """Download a checkpoint from the model repository, if it is there."""
    if not HF.enabled:
        return None
    from huggingface_hub import hf_hub_download
    try:
        path = hf_hub_download(repo_id=HF.repo_id,
                               filename='%s/%s.pth' % (CFG.hf_folder, run_name),
                               repo_type='model', token=HF.token)
    except Exception:
        return None
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    import shutil
    shutil.copyfile(path, dest)
    print('  %s: checkpoint restored from the Hub' % run_name)
    return dest


def hf_upload_history(run_name):
    """Upload the per-epoch history so training curves survive a new session."""
    path = history_path(run_name)
    if not (HF.enabled and os.path.exists(path)):
        return None
    from huggingface_hub import upload_file
    try:
        return upload_file(
            path_or_fileobj=path,
            path_in_repo='%s/history/%s.csv' % (CFG.hf_folder, run_name),
            repo_id=HF.repo_id, repo_type='model', token=HF.token)
    except Exception as e:
        print('  upload of the history of %s failed: %s' % (run_name, e))
        return None


def hf_fetch_history(run_name):
    """Restore the per-epoch history of a run from the Hub, if it is there."""
    if not HF.enabled:
        return None
    from huggingface_hub import hf_hub_download
    try:
        path = hf_hub_download(
            repo_id=HF.repo_id,
            filename='%s/history/%s.csv' % (CFG.hf_folder, run_name),
            repo_type='model', token=HF.token)
    except Exception:
        return None
    import shutil
    shutil.copyfile(path, history_path(run_name))
    return history_path(run_name)


def ensure_weights(run_name, verbose=True):
    """Return the checkpoint of a run if it exists locally or on the Hub.

    This is the function every phase calls before training: a return value
    means the run is already available and can be skipped. verbose=False keeps
    it quiet, for the callers that probe several runs in a row.
    """
    local = checkpoint_path(run_name)
    if os.path.exists(local):
        if verbose:
            print('  %s: local checkpoint found' % run_name)
        return local
    restored = hf_fetch_weights(run_name, local)
    if restored:
        hf_fetch_history(run_name)
    return restored


# --- Losses and optimisation ------------------------------------------------

def build_loss_and_miner(loss_type, num_classes, embedding_dim):
    """Return the loss, its optional miner and its optional own optimiser.

    Every loss the phases can ask for is implemented here. A previous version
    of this study called for a loss that its own build function did not know
    about, so a clean run raised on the last phase and one published result
    could not be reproduced by the code that shipped with it.

    ArcFace is the odd one out: it owns a weight matrix over the training
    identities, so it needs an optimiser of its own. That optimiser is stepped
    through the same gradient scaler as the model, and the loss state travels
    with the checkpoint.
    """
    from pytorch_metric_learning import losses as pml_losses
    from pytorch_metric_learning import miners as pml_miners

    if loss_type == 'triplet':
        loss = pml_losses.TripletMarginLoss(margin=CFG.triplet_margin)
        return loss, pml_miners.BatchHardMiner(), None
    if loss_type == 'ntxent':
        return pml_losses.NTXentLoss(temperature=CFG.ntxent_temperature), None, None
    if loss_type == 'arcface':
        loss = pml_losses.ArcFaceLoss(num_classes=num_classes,
                                      embedding_size=embedding_dim,
                                      margin=CFG.arcface_margin,
                                      scale=CFG.arcface_scale).to(DEVICE)
        optimiser = torch.optim.AdamW(loss.parameters(),
                                      lr=CFG.arcface_lr,
                                      weight_decay=CFG.arcface_wd)
        return loss, None, optimiser
    raise ValueError('unknown loss %s, expected one of triplet, ntxent, '
                     'arcface' % loss_type)


def build_optimiser_and_scheduler(model, lr, wd, steps_per_epoch, epochs,
                                  warmup_epochs, warmup_factor):
    """AdamW over the trainable parameters, warm up then cosine, per step.

    The schedule is stepped once per batch rather than once per epoch: with
    twenty epochs over a few hundred batches, a per-epoch cosine is a coarse
    staircase and the warm-up finishes before the model has seen enough
    batches to benefit from it.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    total = max(1, steps_per_epoch * epochs)
    warmup = steps_per_epoch * warmup_epochs

    def factor(step):
        if step < warmup and warmup > 0:
            return warmup_factor + (1 - warmup_factor) * step / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return optimiser, torch.optim.lr_scheduler.LambdaLR(optimiser, factor)


# --- Training ---------------------------------------------------------------

def train_one_epoch(model, loader, loss_fn, miner, optimiser, scheduler,
                    scaler, loss_optimiser=None, desc='train'):
    """One pass over the training crops, in mixed precision.

    Crops whose identity is not part of the training label space carry the
    label -1 and are dropped from the batch. On PRW those are the ambiguous
    boxes, which no metric loss can use: a loss that compares embeddings needs
    to know which pairs are positive, and an unknown identity provides no such
    information. An earlier version of this study claimed these crops were kept
    as negatives; they never were, and the claim has been removed rather than
    the behaviour changed.
    """
    model.train()
    running, seen = 0.0, 0
    for batch in tqdm(loader, desc=desc, leave=False):
        images, labels = batch[0].to(DEVICE, non_blocking=True), batch[1]
        labels = torch.as_tensor(labels).to(DEVICE, non_blocking=True)
        keep = labels >= 0
        if keep.sum() < 2:
            continue
        images, labels = images[keep], labels[keep]

        optimiser.zero_grad(set_to_none=True)
        if loss_optimiser is not None:
            loss_optimiser.zero_grad(set_to_none=True)

        with torch.autocast('cuda', enabled=scaler.is_enabled()):
            embeddings = model(images)
            pairs = miner(embeddings, labels) if miner is not None else None
            loss = (loss_fn(embeddings, labels, pairs) if pairs is not None
                    else loss_fn(embeddings, labels))

        scaler.scale(loss).backward()
        scaler.step(optimiser)
        if loss_optimiser is not None:
            scaler.step(loss_optimiser)
        scaler.update()
        scheduler.step()

        running += float(loss.detach()) * len(labels)
        seen += len(labels)
    return running / max(1, seen)


def train_model(model, train_loader, val_query_loader, val_gallery_loader,
                run_name, loss_type, epochs, lr, wd, warmup_epochs,
                warmup_factor, phase=''):
    """Fine-tune one configuration, checkpointing on validation mAP.

    Validation runs every epoch. It can afford to: the validation gallery holds
    under two thousand crops against the test gallery's twenty-five thousand,
    so a full retrieval pass is cheap enough to give a real curve rather than
    four points, and early stopping becomes meaningful.
    """
    num_classes = len(getattr(train_loader.dataset, 'label_of_pid', {})) or \
        (max(train_loader.dataset.labels) + 1)
    loss_fn, miner, loss_optimiser = build_loss_and_miner(
        loss_type, num_classes, model.in_planes)
    optimiser, scheduler = build_optimiser_and_scheduler(
        model, lr, wd, len(train_loader), epochs, warmup_epochs, warmup_factor)
    scaler = torch.amp.GradScaler('cuda', enabled=CFG.use_amp and
                                  torch.cuda.is_available())

    tracker = _start_tracking(run_name, phase, dict(
        loss=loss_type, epochs=epochs, lr=lr, weight_decay=wd,
        warmup_epochs=warmup_epochs, num_classes=num_classes,
        architecture=model.arch))

    history, best = [], {'mAP': -1.0}
    for epoch in range(epochs):
        started = time.time()
        train_loss = train_one_epoch(
            model, train_loader, loss_fn, miner, optimiser, scheduler, scaler,
            loss_optimiser, desc='%s epoch %d/%d' % (run_name, epoch + 1, epochs))
        metrics = evaluate_split(model, val_query_loader, val_gallery_loader)
        row = {'epoch': epoch + 1, 'train_loss': train_loss,
               'lr': optimiser.param_groups[0]['lr'],
               'val_mAP': metrics['mAP'], 'val_rank1': metrics['rank1'],
               'val_mAP_cross_camera': metrics['mAP_cross_camera'],
               'seconds': time.time() - started}
        history.append(row)
        _log_tracking(tracker, row)
        print('  epoch %2d/%d  loss %.4f  val mAP %.4f  val Rank-1 %.4f'
              % (epoch + 1, epochs, train_loss, metrics['mAP'],
                 metrics['rank1']))

        if metrics['mAP'] > best['mAP']:
            best = dict(metrics)
            best['epoch'] = epoch + 1
            loss_state = (loss_fn.state_dict()
                          if loss_optimiser is not None else None)
            arch.save_checkpoint(checkpoint_path(run_name), model, epoch + 1,
                                 best, loss_state)

    pd.DataFrame(history).to_csv(history_path(run_name), index=False)
    _finish_tracking(tracker, best)
    hf_upload_weights(checkpoint_path(run_name), run_name)
    hf_upload_history(run_name)
    print('  best validation mAP %.4f at epoch %d'
          % (best['mAP'], best.get('epoch', 0)))
    return best, pd.DataFrame(history)


def _start_tracking(run_name, phase, config):
    if not WANDB.enabled:
        return None
    try:
        return WANDB.module.init(project=CFG.wandb_project, name=run_name,
                                 group=phase or run_name, config=config,
                                 reinit=True)
    except Exception as e:
        print('  tracking for %s could not start: %s' % (run_name, e))
        return None


def _log_tracking(tracker, row):
    if tracker is not None:
        try:
            WANDB.module.log(row)
        except Exception:
            pass


def _finish_tracking(tracker, best):
    if tracker is not None:
        try:
            WANDB.module.summary.update(
                dict(('best_' + k, v) for k, v in best.items()
                     if isinstance(v, (int, float))))
            WANDB.module.finish()
        except Exception:
            pass


# --- Evaluation -------------------------------------------------------------

@torch.no_grad()
def extract_features(model, loader, desc='features'):
    """Return L2-normalised embeddings and the metadata that ranks them.

    The crop file names travel with the features so that a retrieval figure can
    show the images behind a ranking without re-reading the index.
    """
    model.eval()
    feats, pids, cams, frames, names = [], [], [], [], []
    for batch in tqdm(loader, desc=desc, leave=False):
        images = batch[0].to(DEVICE, non_blocking=True)
        with torch.autocast('cuda', enabled=CFG.use_amp and
                            torch.cuda.is_available()):
            out = model(images)
        feats.append(F.normalize(out.float(), p=2, dim=1).cpu())
        pids.extend(int(p) for p in batch[2])
        cams.extend(int(c) for c in batch[3])
        frames.extend(list(batch[4]))
        names.extend(list(batch[5]))
    return (torch.cat(feats), np.asarray(pids), np.asarray(cams),
            np.asarray(frames), np.asarray(names))


def rank_and_score(distmat, q_pids, g_pids, q_frames, g_frames,
                   q_cams=None, g_cams=None, cross_camera=False,
                   max_rank=50):
    """Score a distance matrix and return mAP, CMC and the per-query APs.

    Two gallery entries are always discarded from a query's own ranking: the
    crops that came from the query's own frame, which is PRW's convention and
    would otherwise reward a model for recognising the identical pixels.

    With cross_camera set, gallery crops that share both the identity and the
    camera of the query are discarded as well. That is the standard
    Market-1501 protocol and it is the number that can be compared with
    published re-identification results. Without it, adjacent frames of the
    same track count as easy positives, which is what the person search
    protocol does, because there ignore_cam_id is true. Both are reported, and
    the difference between them is a property of the data, not a bug.

    A query with no positive left in the gallery cannot be scored and is
    dropped. The positions of the queries that were scored come back as
    'scored', because the per-query scores are otherwise silently misaligned
    with the query set the moment anything is dropped.
    """
    aps, scored, cmc_sum = [], [], np.zeros(max_rank)
    for i in range(len(q_pids)):
        order = np.argsort(distmat[i])
        keep = g_frames[order] != q_frames[i]
        if cross_camera and q_cams is not None:
            same_identity_and_camera = ((g_pids[order] == q_pids[i]) &
                                        (g_cams[order] == q_cams[i]))
            keep &= ~same_identity_and_camera
        matches = (g_pids[order][keep] == q_pids[i]).astype(np.int32)
        if not matches.any():
            continue
        scored.append(i)

        cmc = matches.cumsum().clip(max=1)
        cmc_sum += cmc[:max_rank] if len(cmc) >= max_rank else np.pad(
            cmc, (0, max_rank - len(cmc)), constant_values=cmc[-1])
        precision = matches.cumsum() / (np.arange(len(matches)) + 1)
        aps.append(float((precision * matches).sum() / matches.sum()))

    if not scored:
        return {'mAP': 0.0, 'rank1': 0.0, 'rank5': 0.0, 'rank10': 0.0,
                'queries': 0, 'aps': np.zeros(0), 'scored': np.zeros(0, int)}
    cmc = cmc_sum / len(scored)
    return {'mAP': float(np.mean(aps)), 'rank1': float(cmc[0]),
            'rank5': float(cmc[4]), 'rank10': float(cmc[9]),
            'queries': len(scored), 'aps': np.asarray(aps),
            'scored': np.asarray(scored), 'cmc': cmc}


def cosine_distance(qf, gf):
    """Cosine distance between L2-normalised features, as a numpy matrix."""
    return (1.0 - torch.mm(qf, gf.t())).numpy()


def evaluate_split(model, query_loader, gallery_loader, cross_camera=False,
                   rerank=False, return_features=False):
    """Extract, rank and score one query and gallery pair."""
    qf, q_pids, q_cams, q_frames, q_names = extract_features(
        model, query_loader, desc='query features')
    gf, g_pids, g_cams, g_frames, g_names = extract_features(
        model, gallery_loader, desc='gallery features')
    distmat = (rerank_kreciprocal(qf, gf) if rerank
               else cosine_distance(qf, gf))
    metrics = rank_and_score(distmat, q_pids, g_pids, q_frames, g_frames,
                             q_cams, g_cams, cross_camera=cross_camera)
    if not cross_camera:
        cross = rank_and_score(distmat, q_pids, g_pids, q_frames, g_frames,
                               q_cams, g_cams, cross_camera=True)
        metrics['mAP_cross_camera'] = cross['mAP']
        metrics['rank1_cross_camera'] = cross['rank1']
    else:
        metrics['mAP_cross_camera'] = metrics['mAP']
        metrics['rank1_cross_camera'] = metrics['rank1']
    if return_features:
        metrics['features'] = SimpleNamespace(
            qf=qf, gf=gf, q_pids=q_pids, g_pids=g_pids, q_cams=q_cams,
            g_cams=g_cams, q_frames=q_frames, g_frames=g_frames,
            q_names=q_names, g_names=g_names, distmat=distmat)
    return metrics


# --- Re-ranking -------------------------------------------------------------

def rerank_kreciprocal(qf, gf, k1=20, k2=6, lambda_value=0.3, verbose=True):
    """k-reciprocal encoding re-ranking, after Zhong et al., CVPR 2017.

    The idea is that a true match is not merely close to the query, it also has
    the query among its own nearest neighbours. Each image is described by the
    weighted set of its k-reciprocal neighbours, and the final distance mixes
    the original one with the Jaccard distance between those sets. It is
    training-free and needs only the features that have already been extracted.

    Implemented here rather than borrowed, both because the algorithm is short
    and fully specified in the paper and because vendoring a second file for it
    would not be worth the citation.

    The working matrices are square in the number of query plus gallery
    crops, which is why they are held in half precision; the size is reported
    before they are allocated.
    """
    query_num, all_num = qf.shape[0], qf.shape[0] + gf.shape[0]
    if verbose:
        gigabytes = 2 * all_num * all_num * 2 / 1e9
        print('  re-ranking %d queries against %d gallery crops, about '
              '%.1f GB of working memory' % (query_num, gf.shape[0], gigabytes))

    feat = torch.cat([qf, gf])
    original_dist = (1.0 - torch.mm(feat, feat.t())).numpy().astype(np.float32)
    original_dist = np.transpose(original_dist /
                                 np.max(original_dist, axis=0))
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
        V_expanded = np.zeros_like(V, dtype=np.float16)
        for i in range(all_num):
            V_expanded[i, :] = np.mean(V[initial_rank[i, :k2], :], axis=0)
        V = V_expanded

    original_dist = original_dist[:query_num, ]
    inverted = [np.where(V[:, i] != 0)[0] for i in range(all_num)]
    jaccard = np.zeros_like(original_dist, dtype=np.float16)
    for i in range(query_num):
        accumulated = np.zeros((1, all_num), dtype=np.float16)
        non_zero = np.where(V[i, :] != 0)[0]
        for j, column in enumerate(non_zero):
            rows = inverted[column]
            accumulated[0, rows] += np.minimum(V[i, column], V[rows, column])
        jaccard[i] = 1 - accumulated / (2.0 - accumulated)

    final = jaccard * (1 - lambda_value) + original_dist * lambda_value
    return final[:query_num, query_num:].astype(np.float32)


# --- Profiling --------------------------------------------------------------

def _strip_thop_buffers(model):
    """Remove the counters thop registers on every submodule.

    thop counts operations by registering a total_ops and a total_params
    buffer on each module and never takes them off again. Buffers are part of
    the state dictionary, so a model that has been profiled saves a checkpoint
    carrying a few hundred keys that no fresh model expects, and reloading it
    reports them all as unexpected. They are stripped here so that profiling
    leaves the model exactly as it found it.
    """
    for module in model.modules():
        for name in ('total_ops', 'total_params'):
            if name in getattr(module, '_buffers', {}):
                del module._buffers[name]


@torch.no_grad()
def profile_model(model, height=256, width=128, batch_size=64):
    """Measure parameters, GFLOPs, single-crop latency and batched throughput.

    Latency and throughput are measured separately on purpose. A batch of one
    is what the number of milliseconds per crop means, and dividing one by it
    does not give the rate at which crops can actually be pushed through the
    model, which is what a person search pipeline cares about when a frame
    yields twenty detections at once.
    """
    model.eval()
    total, trainable = arch.param_stats(model)
    stats = {'total_params': total, 'trainable_params': trainable}

    try:
        from thop import profile as thop_profile
        dummy = torch.randn(1, 3, height, width, device=DEVICE)
        with contextlib.redirect_stdout(io.StringIO()):
            flops, _ = thop_profile(model, inputs=(dummy,), verbose=False)
        stats['flops_giga'] = flops / 1e9
    except Exception:
        stats['flops_giga'] = float('nan')
    finally:
        _strip_thop_buffers(model)

    if not torch.cuda.is_available():
        stats.update(inference_ms=float('nan'), throughput=float('nan'))
        return stats

    def timed(batch, repeats):
        sample = torch.randn(batch, 3, height, width, device=DEVICE)
        for _ in range(10):
            model(sample)
        torch.cuda.synchronize()
        start, end = (torch.cuda.Event(enable_timing=True),
                      torch.cuda.Event(enable_timing=True))
        start.record()
        for _ in range(repeats):
            model(sample)
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / repeats

    stats['inference_ms'] = timed(1, 100)
    stats['throughput'] = batch_size / (timed(batch_size, 20) / 1000.0)
    return stats


def full_eval_and_profile(model_or_path, query_loader, gallery_loader,
                          run_key, display_name='', strategy='', loss='',
                          note='', split='val', arch_name=None,
                          cross_camera=False, rerank=False):
    """Evaluate and profile a model, store it in RESULTS and persist.

    Idempotent: a key already in the registry is left alone, so re-running the
    notebook after a kernel restart costs nothing.
    """
    if run_key in RESULTS:
        print('[SKIP] %s already in RESULTS.' % run_key)
        return RESULTS[run_key]

    if isinstance(model_or_path, str):
        model = arch.build_model(arch_name or CFG.small_arch,
                                 pretrain_path=model_or_path, device=DEVICE,
                                 img_size=(CFG.img_height, CFG.img_width))
    else:
        model = model_or_path

    print('\n%s' % ('=' * 65))
    print('  Evaluating : %s  (%s)  on split=%s' % (run_key, display_name,
                                                    split))
    print('%s' % ('=' * 65))

    hardware = profile_model(model, CFG.img_height, CFG.img_width)
    metrics = evaluate_split(model, query_loader, gallery_loader,
                             cross_camera=cross_camera, rerank=rerank)
    aps = metrics.pop('aps', np.zeros(0))
    scored = metrics.pop('scored', np.zeros(0, int))
    cmc = metrics.pop('cmc', None)

    entry = dict(metrics)
    entry.update(hardware)
    entry.update({'display_name': display_name or run_key,
                  'strategy': strategy, 'loss': loss, 'note': note,
                  'split': split, 'rerank': rerank,
                  'cross_camera': cross_camera,
                  'aps': aps.tolist(), 'scored': scored.tolist(),
                  'cmc': cmc.tolist() if cmc is not None else None})
    RESULTS[run_key] = entry
    save_results()

    print('  mAP=%.4f  Rank-1=%.4f  Rank-5=%.4f  Rank-10=%.4f  (%d queries)'
          % (entry['mAP'], entry['rank1'], entry['rank5'], entry['rank10'],
             entry['queries']))
    print('  cross-camera mAP=%.4f' % entry['mAP_cross_camera'])
    print('  Params: %.1fM  FLOPs: %.1fG'
          % (entry['total_params'] / 1e6, entry['flops_giga']))
    print('  Latency: %.2f ms per crop  Throughput: %.0f crops/s'
          % (entry['inference_ms'], entry['throughput']))
    return entry


# --- Tables -----------------------------------------------------------------

def results_table(results):
    """Build the summary table of a set of runs, sorted by mAP."""
    rows = []
    for key, v in results.items():
        rows.append({
            'Run':               key,
            'Display Name':      v.get('display_name', key),
            'Strategy':          v.get('strategy', '-'),
            'Loss':              v.get('loss', '-'),
            'mAP (%)':           round(v.get('mAP', 0) * 100, 2),
            'Rank-1 (%)':        round(v.get('rank1', 0) * 100, 2),
            'Rank-5 (%)':        round(v.get('rank5', 0) * 100, 2),
            'Cross-cam mAP (%)': round(v.get('mAP_cross_camera', 0) * 100, 2),
            'Params (M)':        round(v.get('total_params', 0) / 1e6, 1),
            'GFLOPs':            round(v.get('flops_giga', 0), 2),
            'Latency (ms)':      round(v.get('inference_ms', 0), 2),
            'Throughput (i/s)':  round(v.get('throughput', 0), 1),
            'Note':              v.get('note', ''),
        })
    return (pd.DataFrame(rows).set_index('Run')
            .sort_values('mAP (%)', ascending=False))


def val_test_comparison(run_keys, val_suffix='', test_suffix='_test'):
    """Put the validation and test figures of each run side by side."""
    rows = []
    for key in run_keys:
        val = RESULTS.get(key + val_suffix)
        test = RESULTS.get(key + test_suffix)
        if not (val and test):
            continue
        rows.append({
            'Run': key,
            'val mAP (%)': round(val['mAP'] * 100, 2),
            'test mAP (%)': round(test['mAP'] * 100, 2),
            'delta mAP (pp)': round((test['mAP'] - val['mAP']) * 100, 2),
            'val Rank-1 (%)': round(val['rank1'] * 100, 2),
            'test Rank-1 (%)': round(test['rank1'] * 100, 2),
        })
    return pd.DataFrame(rows).set_index('Run')


def paired_bootstrap(aps_a, aps_b, samples=2000, seed=42):
    """Confidence interval on the mAP difference between two runs.

    The two runs are scored on the same queries, so the queries are resampled
    once and both runs are re-scored on that resample. With under two hundred
    validation queries an unpaired interval would be far too wide to say
    anything; the paired one is what tells a real effect from a coin flip.
    """
    aps_a, aps_b = np.asarray(aps_a), np.asarray(aps_b)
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
    """State whether the gap between two runs survives a paired bootstrap."""
    results = results if results is not None else RESULTS
    a, b = results.get(name_a), results.get(name_b)
    if not (a and b and a.get('aps') and b.get('aps')):
        return '  no per-query scores stored, gap not tested'
    test = paired_bootstrap(a['aps'], b['aps'])
    verdict = ('outside the noise' if test['separated']
               else 'within the noise, treat the two as tied')
    return ('  %s minus %s: %+.2f pp mAP, 95%% interval [%+.2f, %+.2f] pp, %s'
            % (name_a, name_b, test['difference'] * 100, test['low'] * 100,
               test['high'] * 100, verdict))
