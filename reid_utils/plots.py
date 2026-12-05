"""Matplotlib figures for the Re-ID ablation, one per function.

Conventions
-----------
- Every figure is built for direct comparison: when two or more
  configurations are being weighed against each other their curves go on the
  same axes, because a difference of one percentage point is invisible across
  two separate plots.
- The palette is the one used by the dataset analysis and the detector
  notebooks, so that the three deliverables read as one piece of work.
- Discreet chrome: thin grid behind the marks, no top and right spines.
- Every function returns the matplotlib Figure, already laid out, so the
  notebook only has to call plt.show().
- Retrieval galleries are the exception to the palette rule: a correct match
  is green and a wrong one is red, because that is the only encoding a reader
  does not have to look up.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

PALETTE = ['#2a78d6', '#1baf7a', '#eda100', '#e34948',
           '#4a3aa7', '#e87ba4', '#eb6834', '#008300']
_INK, _GRID = '#0b0b0b', '#e1e0d9'
_RIGHT, _WRONG = '#1baf7a', '#e34948'

plt.style.use('seaborn-v0_8-whitegrid')
rcParams.update({'font.size': 10, 'axes.titlesize': 11, 'figure.titlesize': 13,
                 'axes.edgecolor': '#898781', 'axes.labelcolor': _INK})


def _style(ax):
    """Discreet chrome: thin grid, no top and right spines."""
    ax.grid(True, color=_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    return ax


def _label_bars(ax, positions, values, fmt='%.2f'):
    for x, v in zip(positions, values):
        ax.text(x, v, fmt % v, ha='center', va='bottom', fontsize=8,
                color=_INK)


# --- Dataset and split ------------------------------------------------------

def show_crops(index, crop_dir, n=10, title='Training crops'):
    """A strip of cached crops, to confirm the cache holds what it should."""
    from PIL import Image
    import os

    sample = index.sample(min(n, len(index)), random_state=42)
    fig, axes = plt.subplots(1, len(sample), figsize=(1.3 * len(sample), 3.4))
    axes = np.atleast_1d(axes)
    for ax, row in zip(axes, sample.itertuples()):
        with Image.open(os.path.join(crop_dir, row.crop)) as im:
            ax.imshow(im.convert('RGB'))
        ax.set_title('id %d\ncam %d' % (row.pid, row.cam), fontsize=8,
                     color=_INK)
        ax.axis('off')
    fig.suptitle(title)
    fig.tight_layout()
    return fig


# --- Experiment figures -----------------------------------------------------

def plot_training_curves(run_names, labels=None, title='Training'):
    """Loss, validation mAP and validation Rank-1, all runs on shared axes."""
    from . import experiment as exp   # imported here: needs torch, plots does not

    labels = labels or list(run_names)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    panels = [('train_loss', 'training loss'),
              ('val_mAP', 'validation mAP'),
              ('val_rank1', 'validation Rank-1')]

    drawn = False
    for i, run in enumerate(run_names):
        history = exp.run_history(run)
        if history is None:
            print('  no history for %s' % run)
            continue
        drawn = True
        colour = PALETTE[i % len(PALETTE)]
        for ax, (column, _) in zip(axes, panels):
            if column in history:
                ax.plot(history['epoch'], history[column], color=colour,
                        linewidth=2, label=labels[i])

    if not drawn:
        plt.close(fig)
        return None

    for ax, (_, name) in zip(axes, panels):
        ax.set_xlabel('epoch')
        ax.set_ylabel(name)
        _style(ax)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_metric_bars(results, metrics=('mAP', 'rank1'),
                     labels=('mAP', 'Rank-1'), title='Comparison'):
    """Grouped bars over a set of runs, one group per metric."""
    names = list(results)
    display = [results[n].get('display_name', n) for n in names]
    positions = np.arange(len(names))
    width = 0.8 / len(metrics)

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.9), 4.8))
    for i, (metric, label) in enumerate(zip(metrics, labels)):
        values = [results[n].get(metric, 0) * 100 for n in names]
        offset = positions + (i - (len(metrics) - 1) / 2) * width
        ax.bar(offset, values, width, label=label,
               color=PALETTE[i % len(PALETTE)], zorder=3)
        _label_bars(ax, offset, values)

    ax.set_xticks(positions, display, rotation=20, ha='right')
    ax.set_ylabel('score [%]')
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_cmc(results, max_rank=20, title='Cumulative matching characteristic'):
    """CMC curves, which show where in the list the correct match arrives."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (name, entry) in enumerate(results.items()):
        cmc = entry.get('cmc')
        if not cmc:
            continue
        ranks = np.arange(1, min(max_rank, len(cmc)) + 1)
        ax.plot(ranks, np.asarray(cmc[:len(ranks)]) * 100,
                color=PALETTE[i % len(PALETTE)], linewidth=2,
                label=entry.get('display_name', name))
    ax.set_xlabel('rank')
    ax.set_ylabel('matching rate [%]')
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_quality_vs_cost(results, metric='mAP', label='mAP [%]'):
    """Retrieval quality against inference latency, one point per run."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for i, (name, entry) in enumerate(results.items()):
        x, y = entry.get('inference_ms', 0), entry.get(metric, 0) * 100
        ax.scatter(x, y, s=60 + entry.get('total_params', 0) / 4e5,
                   color=PALETTE[i % len(PALETTE)], zorder=3)
        ax.annotate(entry.get('display_name', name), (x, y),
                    textcoords='offset points', xytext=(6, 4), fontsize=8,
                    color=_INK)
    ax.set_xlabel('latency [ms per crop]')
    ax.set_ylabel(label)
    _style(ax)
    ax.set_title('Quality against cost, marker area follows parameter count')
    fig.tight_layout()
    return fig


def plot_val_test(comparison, title='Validation against test'):
    """Validation and test mAP of each run, side by side.

    comparison is the table experiment.val_test_comparison returns. The bars
    show at a glance whether the ordering found on validation survives on the
    much larger test gallery, and how much easier validation is.
    """
    names = list(comparison.index)
    positions = np.arange(len(names))
    width = 0.4

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.3), 4.8))
    for i, (column, label) in enumerate((('val mAP (%)', 'validation mAP'),
                                         ('test mAP (%)', 'test mAP'))):
        values = comparison[column].values
        offset = positions + (i - 0.5) * width
        ax.bar(offset, values, width, label=label, color=PALETTE[i], zorder=3)
        _label_bars(ax, offset, values, '%.1f')

    ax.set_xticks(positions, names, rotation=20, ha='right')
    ax.set_ylabel('mAP [%]')
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig


# --- Qualitative results and failure analysis -------------------------------

def plot_retrieval_gallery(features, crop_dirs, query_rows, top_k=8,
                           title='Retrieval results'):
    """Query crops beside their top matches, framed by whether they are right.

    features is the namespace evaluate_split returns with return_features set;
    crop_dirs maps 'query' and 'gallery' to the directories their crops live
    in. query_rows selects which queries to show, by position in the query set.
    """
    from PIL import Image
    import os

    fig, axes = plt.subplots(len(query_rows), top_k + 1,
                             figsize=(1.35 * (top_k + 1),
                                      2.9 * len(query_rows)))
    axes = np.atleast_2d(axes)

    for r, q in enumerate(query_rows):
        order = np.argsort(features.distmat[q])
        order = [g for g in order
                 if features.g_frames[g] != features.q_frames[q]][:top_k]

        with Image.open(os.path.join(crop_dirs['query'],
                                     features.q_names[q])) as im:
            axes[r, 0].imshow(im.convert('RGB'))
        axes[r, 0].set_title('query\nid %d cam %d'
                             % (features.q_pids[q], features.q_cams[q]),
                             fontsize=8, color=_INK)
        axes[r, 0].axis('off')

        for c, g in enumerate(order):
            ax = axes[r, c + 1]
            with Image.open(os.path.join(crop_dirs['gallery'],
                                         features.g_names[g])) as im:
                ax.imshow(im.convert('RGB'))
            correct = features.g_pids[g] == features.q_pids[q]
            colour = _RIGHT if correct else _WRONG
            for side in ax.spines.values():
                side.set_visible(True)
                side.set_color(colour)
                side.set_linewidth(3)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title('%d  cam %d' % (features.g_pids[g],
                                         features.g_cams[g]),
                         fontsize=7, color=colour)

    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_identity_embedding(features, n_identities=8,
                            title='Gallery embeddings of a few identities'):
    """A two-dimensional t-SNE view of the crops of a few gallery identities.

    The identities with the most crops in the gallery are taken, so that each
    one is seen under several cameras. A model that has learnt identity rather
    than appearance under one camera places the crops of one person in one
    cluster, whichever camera they come from; the marker shows the camera.
    """
    from sklearn.manifold import TSNE

    pids, cams = np.asarray(features.g_pids), np.asarray(features.g_cams)
    labelled, counts = np.unique(pids[pids > 0], return_counts=True)
    chosen = labelled[np.argsort(-counts, kind='stable')[:n_identities]]
    take = np.flatnonzero(np.isin(pids, chosen))
    embedded = TSNE(n_components=2, init='pca', perplexity=30,
                    random_state=42).fit_transform(features.gf.numpy()[take])

    markers = ['o', 's', '^', 'D', 'v', 'P']
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    for i, pid in enumerate(chosen):
        for cam in sorted(set(cams[take])):
            mask = (pids[take] == pid) & (cams[take] == cam)
            if not mask.any():
                continue
            ax.scatter(embedded[mask, 0], embedded[mask, 1], s=18,
                       marker=markers[(int(cam) - 1) % len(markers)],
                       color=PALETTE[i % len(PALETTE)], alpha=0.8, zorder=3)
    for i, pid in enumerate(chosen):
        ax.scatter([], [], s=30, color=PALETTE[i % len(PALETTE)],
                   label='id %d' % pid)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(frameon=False, fontsize=9, ncol=2,
              title='colour: identity, marker: camera', title_fontsize=9)
    _style(ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig
