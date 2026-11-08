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


def plot_split(split):
    """Four views of the validation split, so its shape is on the record.

    The panels answer the questions a reader should ask of a reconstructed
    split: how many queries each identity contributes, how many positives each
    query can find, how many cameras an identity was seen by, and what the
    gallery is made of.
    """
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.0))

    per_identity = split.query_index.groupby('pid').size()
    axes[0].hist(per_identity, bins=range(1, per_identity.max() + 2),
                 color=PALETTE[0], zorder=3)
    axes[0].set_xlabel('queries per identity')
    axes[0].set_ylabel('identities')

    gallery = split.gallery_index
    positives = [int((gallery['pid'] == p).sum()) - 1
                 for p in split.query_index['pid']]
    axes[1].hist(positives, bins=20, color=PALETTE[1], zorder=3)
    axes[1].set_xlabel('gallery crops sharing the query identity')
    axes[1].set_ylabel('queries')

    cameras = split.query_index.groupby('pid')['cam'].nunique()
    axes[2].hist(cameras, bins=range(1, cameras.max() + 2), color=PALETTE[2],
                 zorder=3)
    axes[2].set_xlabel('cameras per query identity')
    axes[2].set_ylabel('identities')

    query_ids = set(split.query_ids)
    composition = [
        int(gallery['pid'].isin(query_ids).sum()),
        int(((gallery['pid'] > 0) & ~gallery['pid'].isin(query_ids)).sum()),
        int((gallery['pid'] == -2).sum())]
    axes[3].bar(range(3), composition,
                color=[PALETTE[1], PALETTE[0], PALETTE[3]], zorder=3)
    axes[3].set_xticks(range(3), ['query\nidentities', 'other\nidentities',
                                  'ambiguous'], fontsize=9)
    axes[3].set_ylabel('gallery crops')
    _label_bars(axes[3], range(3), composition, '%d')

    for ax in axes:
        _style(ax)
    fig.suptitle('The reconstructed validation split')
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


def plot_ap_distribution(results, title='Per-query average precision'):
    """How the average precision is spread over queries, not just its mean.

    A mean of eighty can be eighty everywhere or a hundred on most queries and
    nothing on a tail of them, and the two call for different work.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for i, (name, entry) in enumerate(results.items()):
        aps = np.asarray(entry.get('aps', []))
        if not len(aps):
            continue
        colour = PALETTE[i % len(PALETTE)]
        label = entry.get('display_name', name)
        axes[0].hist(aps * 100, bins=20, alpha=0.55, color=colour,
                     label=label, zorder=3)
        axes[1].plot(np.sort(aps)[::-1] * 100, color=colour, linewidth=2,
                     label=label)
    axes[0].set_xlabel('average precision [%]')
    axes[0].set_ylabel('queries')
    axes[1].set_xlabel('queries, ordered by average precision')
    axes[1].set_ylabel('average precision [%]')
    for ax in axes:
        _style(ax)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_accuracy_breakdown(aps, query_index, scored=None,
                            bands=(0, 64, 96, 128, 192, 10000),
                            title='Where the retrieval fails'):
    """Average precision against crop height and camera.

    query_index must carry a height column. scored gives the positions of the
    queries that were actually scored, since a query with no positive left in
    the gallery is dropped and the two would otherwise slide out of step.
    """
    frame = query_index.reset_index(drop=True)
    frame = frame.iloc[scored if scored is not None
                       else range(len(aps))].copy()
    frame['ap'] = np.asarray(aps) * 100

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    labels = ['%d-%d' % (bands[i], bands[i + 1]) for i in range(len(bands) - 2)]
    labels.append('%d+' % bands[-2])
    frame['band'] = np.digitize(frame['height'], bands[1:-1])
    grouped = frame.groupby('band')['ap'].agg(['mean', 'size'])
    axes[0].bar(grouped.index, grouped['mean'], color=PALETTE[0], zorder=3)
    axes[0].set_xticks(range(len(labels)), labels, fontsize=8)
    axes[0].set_xlabel('crop height [px]')
    axes[0].set_ylabel('mean average precision [%]')
    _label_bars(axes[0], grouped.index, grouped['mean'], '%.1f')

    by_camera = frame.groupby('cam')['ap'].mean()
    axes[1].bar(by_camera.index, by_camera.values, color=PALETTE[1], zorder=3)
    axes[1].set_xlabel('camera')
    axes[1].set_ylabel('mean average precision [%]')
    _label_bars(axes[1], by_camera.index, by_camera.values, '%.1f')

    axes[2].scatter(frame['height'], frame['ap'], s=18, color=PALETTE[2],
                    alpha=0.6, zorder=3)
    axes[2].set_xlabel('crop height [px]')
    axes[2].set_ylabel('average precision [%]')

    for ax in axes:
        _style(ax)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_embedding_projection(features, colour_by='cam', sample=1500,
                              title='Gallery embeddings'):
    """A two-dimensional view of the gallery embeddings.

    Colouring by camera shows whether the representation is organised by who
    the person is or by which camera saw them; the second is the failure mode
    fine-tuning on the target domain is meant to remove.
    """
    from sklearn.manifold import TSNE

    attribute = {'cam': 'g_cams', 'pid': 'g_pids'}[colour_by]
    values = getattr(features, attribute)
    take = np.random.default_rng(42).choice(
        len(values), size=min(sample, len(values)), replace=False)
    embedded = TSNE(n_components=2, init='pca', perplexity=30,
                    random_state=42).fit_transform(
        features.gf.numpy()[take])

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    groups = sorted(set(values[take]))
    for i, value in enumerate(groups):
        mask = values[take] == value
        ax.scatter(embedded[mask, 0], embedded[mask, 1], s=8,
                   color=PALETTE[i % len(PALETTE)], alpha=0.7,
                   label='%s %s' % (colour_by, value), zorder=3)
    ax.set_xticks([])
    ax.set_yticks([])
    # Colouring by identity produces hundreds of groups, and a legend for them
    # would be longer than the figure.
    if len(groups) <= 12:
        ax.legend(frameon=False, fontsize=9, ncol=2)
    _style(ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig
