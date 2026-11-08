"""Matplotlib figures for the pipeline, one per function.

Conventions, inherited from the other three deliverables so that the four read
as one piece of work: the palette and the discreet chrome come from
reid_utils.plots, comparisons share axes because a difference of one point is
invisible across two figures, and every function returns the Figure already
laid out so the notebook only calls plt.show().

One convention is specific to this notebook. Its qualitative figures are made
of 1920 by 1080 frames, and the submitted notebook has to stay under twenty
megabytes with its outputs stored. Every frame is therefore thumbnailed before
it reaches imshow, at a width the figure can actually resolve, and the ranked
galleries show crops rather than whole scenes wherever the crop carries the
argument. The one place a whole scene is worth its size is the detector error
figure, where the point is what is around the box.
"""

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patches
from PIL import Image

from reid_utils.plots import PALETTE, _INK, _GRID, _style, _label_bars

_RIGHT, _WRONG = '#1baf7a', '#e34948'
_MISSED, _EXTRA, _DUPLICATE = '#2a78d6', '#e34948', '#eda100'
_HEAT = 'viridis'

# Figures made of photographs are rasterised at a lower resolution than the
# charts. The submitted notebook has to carry its outputs and stay under twenty
# megabytes a file, and a contact sheet of fifty crops at the default resolution
# costs two megabytes on its own without being any more readable.
_RASTER_DPI = 76


# --- Reading pixels without paying for them ---------------------------------

def thumbnail(path, box=None, max_width=520, padding=0.0):
    """Read a frame, optionally one box out of it, at a sensible size."""
    with Image.open(path) as im:
        im = im.convert('RGB')
        if box is not None:
            width, height = im.size
            x1, y1, x2, y2 = box[:4]
            if padding:
                dx = 0.5 * padding * (x2 - x1)
                dy = 0.5 * padding * (y2 - y1)
                x1, y1, x2, y2 = x1 - dx, y1 - dy, x2 + dx, y2 + dy
            im = im.crop((max(0, int(x1)), max(0, int(y1)),
                          min(width, int(x2) + 1), min(height, int(y2) + 1)))
        im.thumbnail((max_width, max_width))
        return np.asarray(im)


def _frame_path(prw_root, name):
    return os.path.join(prw_root, 'frames',
                        name if name.endswith('.jpg') else name + '.jpg')


# --- Stage one --------------------------------------------------------------

def plot_detection_curves(grid, title='Detection quality against confidence'):
    """Recall, precision and gallery size against the confidence threshold."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for i, iou in enumerate(sorted(grid['nms_iou'].unique())):
        part = grid[grid['nms_iou'] == iou].sort_values('conf')
        colour = PALETTE[i % len(PALETTE)]
        label = 'NMS IoU %.2f' % iou
        axes[0].plot(part['conf'], part['recall'] * 100, color=colour,
                     linewidth=2, marker='o', markersize=3, label=label)
        axes[1].plot(part['conf'], part['precision'] * 100, color=colour,
                     linewidth=2, marker='o', markersize=3, label=label)
        axes[2].plot(part['conf'], part['boxes_per_frame'], color=colour,
                     linewidth=2, marker='o', markersize=3, label=label)
    axes[0].set_ylabel('recall [%]')
    axes[1].set_ylabel('precision [%]')
    axes[2].set_ylabel('detections per frame')
    axes[2].set_yscale('log')
    for ax in axes:
        ax.set_xlabel('confidence threshold')
        _style(ax)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_recall_thresholds(strict, adaptive,
                           title='The threshold the evaluator actually uses'):
    """Recall under a flat IoU of 0.5 against recall under the adaptive rule."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (name, table) in enumerate((('IoU 0.5, as the assignment states',
                                        strict),
                                       ('the evaluator\'s adaptive threshold',
                                        adaptive))):
        part = table.sort_values('conf')
        ax.plot(part['conf'], part['recall'] * 100, color=PALETTE[i],
                linewidth=2, marker='o', markersize=4, label=name)
    ax.set_xlabel('confidence threshold')
    ax.set_ylabel('recall [%]')
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_detector_comparison(grids, labels, metric='recall',
                             label='Recall [%]',
                             title='The two detectors on one axis'):
    """The same curve for several detectors, at their best NMS threshold."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (grid, name) in enumerate(zip(grids, labels)):
        best = grid.loc[grid[metric].idxmax(), 'nms_iou']
        part = grid[grid['nms_iou'] == best].sort_values('conf')
        scale = 100 if part[metric].max() <= 1.5 else 1
        ax.plot(part['conf'], part[metric] * scale, color=PALETTE[i],
                linewidth=2, marker='o', markersize=4,
                label='%s, NMS IoU %.2f' % (name, best))
    ax.set_xlabel('confidence threshold')
    ax.set_ylabel(label)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig


# --- The operating point ----------------------------------------------------

def plot_grid_heatmap(grids, labels, metric='mAP', label='mAP [%]',
                      title='End-to-end quality over the grid'):
    """One heatmap per detector, on a shared colour scale, argmax marked."""
    fig, axes = plt.subplots(1, len(grids),
                             figsize=(6.2 * len(grids), 4.8), squeeze=False)
    tables = [g.pivot(index='nms_iou', columns='conf', values=metric) * 100
              for g in grids]
    low = min(t.values.min() for t in tables)
    high = max(t.values.max() for t in tables)
    image = None
    for ax, table, name in zip(axes[0], tables, labels):
        image = ax.imshow(table.values, cmap=_HEAT, aspect='auto',
                          vmin=low, vmax=high, origin='lower')
        ax.set_xticks(range(len(table.columns)),
                      ['%.2f' % c for c in table.columns], rotation=45,
                      fontsize=8)
        ax.set_yticks(range(len(table.index)),
                      ['%.2f' % r for r in table.index], fontsize=8)
        ax.set_xlabel('confidence threshold')
        ax.set_ylabel('NMS IoU')
        r, c = np.unravel_index(np.argmax(table.values), table.values.shape)
        ax.add_patch(patches.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False,
                                       edgecolor='white', linewidth=2.5))
        ax.text(c, r, '%.1f' % table.values[r, c], ha='center', va='center',
                color='white', fontsize=8, fontweight='bold')
        ax.set_title('%s, best %.2f' % (name, table.values[r, c]))
        ax.grid(False)
    fig.colorbar(image, ax=axes[0].tolist(), label=label, fraction=0.03)
    fig.suptitle(title)
    return fig


def plot_conf_profile(grid, nms_iou, title='Where the trade-off turns over'):
    """mAP, top-1 and gallery size against confidence, at one NMS threshold."""
    part = grid[grid['nms_iou'] == nms_iou].sort_values('conf')
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(part['conf'], part['mAP'] * 100, color=PALETTE[0], linewidth=2,
            marker='o', markersize=4, label='mAP')
    ax.plot(part['conf'], part['top1'] * 100, color=PALETTE[1], linewidth=2,
            marker='s', markersize=4, label='top-1')
    best = part.loc[part['mAP'].idxmax()]
    ax.axvline(best['conf'], color=_INK, linestyle='--', linewidth=1)
    ax.annotate('best mAP at conf %.2f' % best['conf'],
                xy=(best['conf'], best['mAP'] * 100), xytext=(8, -18),
                textcoords='offset points', fontsize=9, color=_INK)
    ax.set_xlabel('confidence threshold, the det_thresh the evaluator receives')
    ax.set_ylabel('[%]')
    _style(ax)
    twin = ax.twinx()
    twin.plot(part['conf'], part['boxes_per_frame'], color=PALETTE[3],
              linewidth=1.5, linestyle=':', label='boxes per frame')
    twin.set_ylabel('detections per frame', color=PALETTE[3])
    twin.grid(False)
    ax.legend(frameon=False, fontsize=9, loc='lower left')
    ax.set_title('%s (NMS IoU %.2f)' % (title, nms_iou))
    fig.tight_layout()
    return fig


def plot_knob_bars(table, name_column, metric='mAP', label='mAP [%]',
                   title='Inference-time settings of the Re-ID stage'):
    """A bar per setting, sorted, with the value written above it."""
    ordered = table.sort_values(metric, ascending=False)
    values = ordered[metric].values * (100 if ordered[metric].max() <= 1.5
                                       else 1)
    positions = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(max(8, len(ordered) * 1.5), 4.8))
    ax.bar(positions, values, color=PALETTE[0], zorder=3)
    ax.set_xticks(positions, ordered[name_column].astype(str), rotation=20,
                  ha='right', fontsize=8)
    ax.set_ylabel(label)
    ax.set_ylim(0, max(values) * 1.12)
    _label_bars(ax, positions, values, '%.2f')
    _style(ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig


# --- Results ----------------------------------------------------------------

def plot_headline(entries, title='Person search on the PRW test split'):
    """mAP and top-1 for a handful of runs, side by side."""
    names = list(entries)
    positions = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 2.0), 4.8))
    for i, (key, label) in enumerate((('mAP', 'mAP'), ('top1', 'top-1'))):
        values = [entries[n][key] * 100 for n in names]
        offset = (i - 0.5) * 0.38
        ax.bar(positions + offset, values, width=0.36, color=PALETTE[i],
               label=label, zorder=3)
        _label_bars(ax, positions + offset, values, '%.2f')
    ax.set_xticks(positions, names, rotation=15, ha='right', fontsize=9)
    ax.set_ylabel('[%]')
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_ap_distribution(tables, labels,
                         title='Per-query average precision'):
    """The spread of the per-query average precisions, not only their mean."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for i, (table, name) in enumerate(zip(tables, labels)):
        aps = np.asarray(table['ap'].dropna()) * 100
        colour = PALETTE[i % len(PALETTE)]
        axes[0].hist(aps, bins=25, alpha=0.55, color=colour, label=name,
                     zorder=3)
        axes[1].plot(np.sort(aps)[::-1], color=colour, linewidth=2, label=name)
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


def plot_cmc(curves, labels, title='Cumulative matching characteristic'):
    """The chance the first correct match is at rank k or better."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (curve, name) in enumerate(zip(curves, labels)):
        ranks = np.arange(1, len(curve) + 1)
        ax.plot(ranks, np.asarray(curve) * 100, color=PALETTE[i], linewidth=2,
                marker='o', markersize=3, label=name)
    ax.set_xlabel('rank')
    ax.set_ylabel('matching rate [%]')
    ax.set_xlim(1, None)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_error_budget(entries, title='Where the error lives'):
    """The pipeline against its two oracles, with the gaps annotated."""
    names = list(entries)
    values = [entries[n]['mAP'] * 100 for n in names]
    positions = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.bar(positions, values, color=[PALETTE[0], PALETTE[1], PALETTE[2]][:len(names)],
           zorder=3)
    _label_bars(ax, positions, values, '%.2f')
    for i in range(1, len(values)):
        ax.annotate('%+.2f pp' % (values[i] - values[0]),
                    xy=(positions[i], values[i]), xytext=(0, 16),
                    textcoords='offset points', ha='center', fontsize=9,
                    color=_INK)
    ax.set_xticks(positions, names, rotation=12, ha='right', fontsize=9)
    ax.set_ylabel('mAP [%]')
    ax.set_ylim(0, max(values) * 1.2)
    _style(ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_taxonomy(series, labels, title='What happens to a query'):
    """A stacked bar of the failure classes, one bar per run."""
    order = ['correct at rank 1', 'correct within top 10',
             'outranked by distractors', 'never detected', 'unscorable']
    colours = {'correct at rank 1': _RIGHT,
               'correct within top 10': PALETTE[0],
               'outranked by distractors': _EXTRA,
               'never detected': PALETTE[4],
               'unscorable': _GRID}
    fig, ax = plt.subplots(figsize=(9, 4.4))
    positions = np.arange(len(series))
    bottom = np.zeros(len(series))
    for kind in order:
        share = np.asarray([100.0 * (s == kind).mean() for s in series])
        if share.max() == 0:
            continue
        ax.barh(positions, share, left=bottom, color=colours[kind],
                label=kind, zorder=3)
        for y, (value, start) in enumerate(zip(share, bottom)):
            if value >= 4:
                ax.text(start + value / 2, y, '%.0f' % value, ha='center',
                        va='center', fontsize=8, color='white')
        bottom += share
    ax.set_yticks(positions, labels, fontsize=9)
    ax.set_xlabel('queries [%]')
    ax.set_xlim(0, 100)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc='upper center',
              bbox_to_anchor=(0.5, -0.18))
    _style(ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_stratified(table, bands=(0, 96, 128, 192, 256, 10000),
                    title='Where the search fails'):
    """Average precision against the attributes of the query."""
    frame = table.dropna(subset=['ap']).copy()
    frame['ap100'] = frame['ap'] * 100
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))

    labels = ['%d-%d' % (bands[i], bands[i + 1])
              for i in range(len(bands) - 2)] + ['%d+' % bands[-2]]
    frame['band'] = np.digitize(frame['height'], bands[1:-1])
    grouped = frame.groupby('band')['ap100'].mean()
    axes[0].bar(grouped.index, grouped.values, color=PALETTE[0], zorder=3)
    axes[0].set_xticks(range(len(labels)), labels, fontsize=8)
    axes[0].set_xlabel('query box height [px]')
    _label_bars(axes[0], grouped.index, grouped.values, '%.1f')

    by_camera = frame.groupby('cam')['ap100'].mean()
    axes[1].bar(by_camera.index, by_camera.values, color=PALETTE[1], zorder=3)
    axes[1].set_xlabel('camera')
    _label_bars(axes[1], by_camera.index, by_camera.values, '%.1f')

    occurrence_bands = [0, 1, 2, 5, 10, 20, 10000]
    frame['occ'] = np.digitize(frame['n_gt_frames'], occurrence_bands[1:-1])
    occ_labels = ['1', '2-4', '5-9', '10-19', '20+']
    grouped = frame.groupby('occ')['ap100'].mean()
    axes[2].bar(grouped.index, grouped.values, color=PALETTE[2], zorder=3)
    axes[2].set_xticks(range(len(occ_labels)), occ_labels, fontsize=8)
    axes[2].set_xlabel('gallery frames holding the identity')
    _label_bars(axes[2], grouped.index, grouped.values, '%.1f')

    axes[3].scatter(frame['frame_crowding'], frame['ap100'], s=14,
                    color=PALETTE[3], alpha=0.45, zorder=3)
    axes[3].set_xlabel('people annotated in the query frame')

    for ax in axes:
        ax.set_ylabel('mean average precision [%]')
        _style(ax)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_gallery_sweep(sweep, title='mAP against the size of the gallery'):
    """How the problem hardens as distractor frames are added."""
    grouped = sweep.groupby('frames')['mAP'].agg(['mean', 'min', 'max'])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(grouped.index, grouped['mean'] * 100, color=PALETTE[0],
            linewidth=2, marker='o', markersize=5)
    ax.fill_between(grouped.index, grouped['min'] * 100, grouped['max'] * 100,
                    color=PALETTE[0], alpha=0.18)
    ax.set_xlabel('gallery frames')
    ax.set_ylabel('mAP [%]')
    _style(ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_cost(table, title='What the pipeline costs'):
    """Wall time per stage and the throughput that follows from it."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    positions = np.arange(len(table))
    axes[0].barh(positions, table['ms'].values, color=PALETTE[0], zorder=3)
    axes[0].set_yticks(positions, table.index, fontsize=9)
    axes[0].set_xlabel('milliseconds per unit')
    axes[0].set_xscale('log')
    axes[1].barh(positions, table['total_minutes'].values, color=PALETTE[1],
                 zorder=3)
    axes[1].set_yticks(positions, table.index, fontsize=9)
    axes[1].set_xlabel('minutes for the whole test split')
    for ax in axes:
        _style(ax)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_embedding_projection(feats, pids, cams, sample=2000, top_ids=12,
                              seed=42, title='The gallery embedding space'):
    """A two-dimensional view, coloured by identity and by camera.

    Coloured by identity it shows whether the space groups people; coloured by
    camera it shows whether it groups cameras instead, which is the failure
    mode fine-tuning on the target domain is meant to remove.
    """
    from sklearn.manifold import TSNE

    pids, cams = np.asarray(pids), np.asarray(cams)
    counts = {}
    for pid in pids:
        counts[pid] = counts.get(pid, 0) + 1
    frequent = [p for p, _ in sorted(counts.items(), key=lambda kv: -kv[1])
                if p > 0][:top_ids]
    mask = np.isin(pids, frequent)
    rng = np.random.default_rng(seed)
    pool = np.where(mask)[0]
    if len(pool) > sample:
        pool = rng.choice(pool, size=sample, replace=False)

    embedded = TSNE(n_components=2, init='pca', perplexity=30,
                    random_state=seed).fit_transform(
        np.asarray(feats, dtype=np.float32)[pool])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, values, name in ((axes[0], pids[pool], 'identity'),
                             (axes[1], cams[pool], 'camera')):
        for i, value in enumerate(sorted(set(values))):
            selected = values == value
            ax.scatter(embedded[selected, 0], embedded[selected, 1], s=10,
                       color=PALETTE[i % len(PALETTE)], alpha=0.75,
                       label='%s %s' % (name, value), zorder=3)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title('coloured by ' + name)
        if len(set(values)) <= 12:
            ax.legend(frameon=False, fontsize=8, ncol=2)
        _style(ax)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


# --- Qualitative ------------------------------------------------------------

def plot_ranked_crops(prw_root, queries, records, positions, top_k=8,
                      aps=None, title='Ranked matches'):
    """The query crop beside its highest scoring gallery boxes.

    Crops rather than whole scenes: the question a reader asks of this figure
    is whether the person is the same person, and the crop is what answers it
    at a twentieth of the file size.
    """
    fig, axes = plt.subplots(len(positions), top_k + 1,
                             figsize=(1.45 * (top_k + 1), 3.1 * len(positions)),
                             dpi=_RASTER_DPI, squeeze=False)
    for r, position in enumerate(positions):
        row = queries.index.iloc[position]
        record = records[position]
        if queries.crop_dir is not None:
            query_image = thumbnail(os.path.join(queries.crop_dir, row['crop']),
                                    max_width=200)
        else:
            query_image = thumbnail(_frame_path(prw_root, row['frame']),
                                    box=(row['x1'], row['y1'], row['x2'],
                                         row['y2']), max_width=200)
        axes[r, 0].imshow(query_image)
        caption = 'query\nid %d cam %d' % (row['pid'], row['cam'])
        if aps is not None:
            caption += '\nAP %.1f%%' % (aps[position] * 100)
        axes[r, 0].set_title(caption, fontsize=8, color=_INK)
        axes[r, 0].axis('off')

        for c in range(top_k):
            ax = axes[r, c + 1]
            ax.set_xticks([])
            ax.set_yticks([])
            if c >= len(record['frames']):
                ax.axis('off')
                continue
            box = record['boxes'][c]
            ax.imshow(thumbnail(_frame_path(prw_root, record['frames'][c]),
                                box=box, max_width=200))
            correct = bool(record['labels'][c])
            colour = _RIGHT if correct else _WRONG
            for side in ax.spines.values():
                side.set_visible(True)
                side.set_color(colour)
                side.set_linewidth(3)
            ax.set_title('%d  %.3f' % (c + 1, record['scores'][c]),
                         fontsize=7, color=colour)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_ranked_scenes(prw_root, queries, records, position, top_k=4,
                       max_width=560, title=None):
    """The whole frames the top matches came from, with the box drawn on them.

    This is the paper-style view: the query is inset in the corner of every
    scene so the reader compares the person against the person, and the box
    says where in the scene the system looked.
    """
    row = queries.index.iloc[position]
    record = records[position]
    shown = min(top_k, len(record['frames']))
    fig, axes = plt.subplots(1, shown + 1, figsize=(4.2 * (shown + 1), 3.1),
                             dpi=_RASTER_DPI, squeeze=False)
    axes = axes[0]

    if queries.crop_dir is not None:
        query_image = thumbnail(os.path.join(queries.crop_dir, row['crop']),
                                max_width=240)
    else:
        query_image = thumbnail(_frame_path(prw_root, row['frame']),
                                box=(row['x1'], row['y1'], row['x2'],
                                     row['y2']), max_width=240)
    axes[0].imshow(query_image)
    axes[0].set_title('query, id %d, camera %d' % (row['pid'], row['cam']),
                      fontsize=9, color=PALETTE[0])
    axes[0].axis('off')

    for c in range(shown):
        ax = axes[c + 1]
        path = _frame_path(prw_root, record['frames'][c])
        with Image.open(path) as im:
            full_width = im.size[0]
        image = thumbnail(path, max_width=max_width)
        scale = image.shape[1] / float(full_width)
        ax.imshow(image)
        x1, y1, x2, y2 = (v * scale for v in record['boxes'][c][:4])
        correct = bool(record['labels'][c])
        colour = _RIGHT if correct else _WRONG
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                       fill=False, edgecolor=colour,
                                       linewidth=2.5,
                                       linestyle='-' if correct else '--'))
        inset = ax.inset_axes([0.72, 0.02, 0.26, 0.42])
        inset.imshow(query_image)
        inset.set_xticks([])
        inset.set_yticks([])
        for side in inset.spines.values():
            side.set_color('white')
            side.set_linewidth(2)
        ax.set_title('rank %d, score %.3f, %s'
                     % (c + 1, record['scores'][c],
                        'correct' if correct else 'wrong'),
                     fontsize=9, color=colour)
        ax.axis('off')
    fig.suptitle(title or 'Query %d' % position)
    fig.tight_layout()
    return fig


def plot_frame_errors(prw_root, anno, det, parts, max_width=760, title=None):
    """One scene with everything the detector got right and wrong on it."""
    path = _frame_path(prw_root, anno['img_name'])
    with Image.open(path) as im:
        full_width = im.size[0]
    image = thumbnail(path, max_width=max_width)
    scale = image.shape[1] / float(full_width)

    fig, ax = plt.subplots(figsize=(10, 10 * image.shape[0] / image.shape[1]),
                           dpi=_RASTER_DPI)
    ax.imshow(image)
    for index in parts['missed']:
        box = anno['boxes'][index] * scale
        ax.add_patch(patches.Rectangle((box[0], box[1]), box[2] - box[0],
                                       box[3] - box[1], fill=False,
                                       edgecolor=_MISSED, linewidth=2.5))
    for kind, colour in (('hit', _RIGHT), ('duplicate', _DUPLICATE),
                         ('spurious', _EXTRA)):
        for index in parts[kind]:
            box = det[index][:4] * scale
            ax.add_patch(patches.Rectangle(
                (box[0], box[1]), box[2] - box[0], box[3] - box[1],
                fill=False, edgecolor=colour, linewidth=2,
                linestyle='-' if kind == 'hit' else '--'))
    handles = [patches.Patch(color=_RIGHT, label='detected'),
               patches.Patch(color=_MISSED, label='missed'),
               patches.Patch(color=_DUPLICATE, label='duplicate'),
               patches.Patch(color=_EXTRA, label='spurious')]
    ax.legend(handles=handles, frameon=False, fontsize=9, ncol=4,
              loc='upper center', bbox_to_anchor=(0.5, -0.02))
    ax.axis('off')
    ax.set_title(title or anno['img_name'])
    fig.tight_layout()
    return fig
