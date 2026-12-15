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

from reid_utils.plots import PALETTE, _INK, _style, _label_bars

from . import detect

_RIGHT, _WRONG = '#1baf7a', '#e34948'
_MISSED, _EXTRA, _DUPLICATE = '#2a78d6', '#e34948', '#eda100'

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


# --- Sweeps of the confidence -----------------------------------------------

def plot_detection_curves(sweeps, title='Detection quality'):
    """Recall, precision and gallery size against the confidence threshold.

    sweeps maps the name of each detector to its sweep.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    panels = (('recall', 'recall [%]', 100),
              ('precision', 'precision [%]', 100),
              ('boxes_per_frame', 'detections per frame', 1))
    for ax, (column, label, scale) in zip(axes, panels):
        for colour, (name, sweep) in zip(PALETTE, sweeps.items()):
            ax.plot(sweep['conf'], sweep[column] * scale, color=colour,
                    linewidth=2, marker='o', markersize=4, label=name)
        ax.set_xlabel('confidence threshold')
        ax.set_ylabel(label)
        _style(ax)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_conf_sweep(sweeps, title='mAP and top-1 against confidence'):
    """End-to-end quality against the confidence threshold, best mAP circled.

    sweeps maps the name of each system to its sweep.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, (column, label) in zip(axes, (('mAP', 'mAP [%]'),
                                          ('top1', 'top-1 [%]'))):
        for colour, (name, sweep) in zip(PALETTE, sweeps.items()):
            ax.plot(sweep['conf'], sweep[column] * 100, color=colour,
                    linewidth=2, marker='o', markersize=4, label=name)
        ticks = list(sweep['conf'])
        ax.set_xscale('log')
        ax.set_xticks(ticks, ['%g' % c for c in ticks], rotation=45,
                      fontsize=8)
        ax.minorticks_off()
        ax.set_xlabel('confidence threshold')
        ax.set_ylabel(label)
        _style(ax)
    for colour, sweep in zip(PALETTE, sweeps.values()):
        best = sweep.loc[sweep['mAP'].idxmax()]
        axes[0].plot(best['conf'], best['mAP'] * 100, marker='o',
                     markersize=11, markerfacecolor='none',
                     markeredgecolor=colour, markeredgewidth=2)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


# --- Results ----------------------------------------------------------------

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


def plot_pipelines(table, title='Accuracy and cost'):
    """The accuracy and the cost of several pipelines, from cost.comparison."""
    names = list(table.columns)
    positions = np.arange(len(names))
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, row in zip(axes, ('mAP (%)', 'Top-1 (%)')):
        values = list(table.loc[row])
        ax.bar(positions, values, width=0.6, color=PALETTE[0], zorder=3)
        _label_bars(ax, positions, values, '%.2f')
        ax.set_ylim(0, 110)
        ax.set_title(row, fontsize=10)
    for ax, unit in zip(axes[2:], ('GFLOPs per frame', 'ms per frame')):
        base = np.zeros(len(names))
        for i, stage in enumerate(('detection', 're-identification')):
            values = np.asarray(table.loc['%s, %s' % (unit, stage)], float)
            ax.bar(positions, values, width=0.6, bottom=base,
                   color=PALETTE[i + 1], label=stage, zorder=3)
            base += values
        _label_bars(ax, positions, base, '%.0f')
        ax.set_ylim(0, 1.15 * base.max())
        ax.set_title(unit, fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xticks(positions, names, fontsize=9, rotation=15, ha='right')
        _style(ax)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


# --- Qualitative ------------------------------------------------------------

def _query_image(prw_root, queries, position, max_width):
    """The pixels of one query."""
    row = queries.index.iloc[position]
    if queries.crop_dir is not None:
        return thumbnail(os.path.join(queries.crop_dir, row['crop']),
                         max_width=max_width)
    return thumbnail(_frame_path(prw_root, row['frame']),
                     box=(row['x1'], row['y1'], row['x2'], row['y2']),
                     max_width=max_width)


def plot_ranked_crops(prw_root, queries, rows, top_k=8, title='Ranked matches'):
    """Queries beside their highest scoring boxes, one row per ranking.

    rows lists the rankings as (position of the query, record, score of the
    query, name of the pipeline), where the name may be empty.
    """
    fig, axes = plt.subplots(len(rows), top_k + 1,
                             figsize=(1.45 * (top_k + 1), 3.1 * len(rows)),
                             dpi=_RASTER_DPI, squeeze=False)
    for line, (position, record, ap, name) in zip(axes, rows):
        query = queries.index.iloc[position]
        line[0].imshow(_query_image(prw_root, queries, position, 200))
        line[0].set_title('%squery id %d cam %d\nAP %.1f%%'
                          % (name + '\n' if name else '', query['pid'],
                             query['cam'], ap * 100), fontsize=8, color=_INK)
        line[0].axis('off')
        for rank, ax in enumerate(line[1:]):
            ax.set_xticks([])
            ax.set_yticks([])
            if rank >= len(record['frames']):
                ax.axis('off')
                continue
            ax.imshow(thumbnail(_frame_path(prw_root, record['frames'][rank]),
                                box=record['boxes'][rank], max_width=200))
            colour = _RIGHT if record['labels'][rank] else _WRONG
            for side in ax.spines.values():
                side.set_visible(True)
                side.set_color(colour)
                side.set_linewidth(3)
            ax.set_title('%d  %.3f' % (rank + 1, record['scores'][rank]),
                         fontsize=7, color=colour)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_ranked_scenes(prw_root, queries, runs, position, top_k=4,
                       max_width=560, title=None):
    """The whole frames the top matches of one query come from.

    runs maps the name of each pipeline to its rankings, one row per pipeline.
    The query is repeated in the corner of every frame.
    """
    query_image = _query_image(prw_root, queries, position, 240)
    fig, axes = plt.subplots(len(runs), top_k + 1,
                             figsize=(4.2 * (top_k + 1), 3.1 * len(runs)),
                             dpi=_RASTER_DPI, squeeze=False)
    for line, (name, records) in zip(axes, runs.items()):
        record = records[position]
        line[0].imshow(query_image)
        line[0].set_title(name or 'query', fontsize=9, color=PALETTE[0])
        for ax in line:
            ax.axis('off')
        for rank, ax in enumerate(line[1:]):
            if rank < len(record['frames']):
                _draw_match(ax, prw_root, record, rank, query_image, max_width)
    fig.suptitle(title or 'Query %d' % position)
    fig.tight_layout()
    return fig


def _draw_match(ax, prw_root, record, rank, query_image, max_width):
    """One ranked frame, with the matched box and the query in the corner."""
    path = _frame_path(prw_root, record['frames'][rank])
    with Image.open(path) as im:
        full_width = im.size[0]
    image = thumbnail(path, max_width=max_width)
    scale = image.shape[1] / float(full_width)
    ax.imshow(image)
    x1, y1, x2, y2 = (v * scale for v in record['boxes'][rank][:4])
    correct = bool(record['labels'][rank])
    colour = _RIGHT if correct else _WRONG
    ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                   edgecolor=colour, linewidth=2.5,
                                   linestyle='-' if correct else '--'))
    inset = ax.inset_axes([0.72, 0.02, 0.26, 0.42])
    inset.imshow(query_image)
    inset.set_xticks([])
    inset.set_yticks([])
    for side in inset.spines.values():
        side.set_color('white')
        side.set_linewidth(2)
    ax.set_title('rank %d, score %.3f, %s'
                 % (rank + 1, record['scores'][rank],
                    'correct' if correct else 'wrong'),
                 fontsize=9, color=colour)


def plot_frame_errors(prw_root, anno, det, max_width=760):
    """One scene with everything the detector got right and wrong on it."""
    parts = detect.frame_errors(anno, det)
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
    ax.set_title('%s: %d annotated, %d detected, %d missed, %d duplicate, '
                 '%d spurious' % (anno['img_name'], len(anno['boxes']),
                                  len(parts['hit']), len(parts['missed']),
                                  len(parts['duplicate']),
                                  len(parts['spurious'])))
    fig.tight_layout()
    return fig
