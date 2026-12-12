"""Matplotlib figures for the detector ablation, one per function.

Conventions
-----------
- Every figure is built for direct comparison: when two or more
  configurations are being weighed against each other their curves go on the
  same axes, because a difference of one percentage point is invisible across
  two separate plots.
- The palette is the one used by the dataset analysis notebook, so that the
  two deliverables read as one piece of work.
- Discreet chrome: thin grid behind the marks, no top and right spines.
- Every function returns the matplotlib Figure, already laid out, so the
  notebook only has to call plt.show().
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib import rcParams

PALETTE = ['#2a78d6', '#1baf7a', '#eda100', '#e34948',
           '#4a3aa7', '#e87ba4', '#eb6834', '#008300']
_INK, _GRID, _BOX = '#0b0b0b', '#e1e0d9', '#1baf7a'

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


# --- Converted dataset ------------------------------------------------------

def show_converted(root, split, n=1):
    """Draw converted frames with the labels read back from the text files.

    The labels are read from the written files rather than from the
    annotations, so a systematic error in the coordinate conversion would be
    visible here rather than silent.
    """
    paths = [p for p in sorted(glob.glob(os.path.join(root, 'images', split, '*.jpg')))
             if os.path.exists(p)][:n]
    if not paths:
        print(f'No readable image found for the {split} split.')
        return None
    fig, axes = plt.subplots(1, len(paths), figsize=(9 * len(paths), 5),
                             squeeze=False)
    for ax, p in zip(axes[0], paths):
        img = np.asarray(Image.open(p).convert('RGB'))
        img_h, img_w = img.shape[:2]
        lbl = p.replace(f'{os.sep}images{os.sep}', f'{os.sep}labels{os.sep}')
        lbl = os.path.splitext(lbl)[0] + '.txt'
        ax.imshow(img)
        for line in open(lbl):
            _, xc, yc, bw, bh = (float(v) for v in line.split())
            ax.add_patch(plt.Rectangle(((xc - bw / 2) * img_w, (yc - bh / 2) * img_h),
                                       bw * img_w, bh * img_h,
                                       fill=False, edgecolor=_BOX, linewidth=2))
        ax.set_title(f'{split}: {os.path.basename(p)}', fontsize=10)
        ax.axis('off')
    fig.tight_layout()
    return fig


# --- Experiment figures -----------------------------------------------------

def plot_training_curves(run_names, labels=None, title='Training'):
    """Overlay the per-epoch histories of several runs on shared axes.

    Three panels: total training loss, validation mAP@0.5 and validation
    recall. Passing a single run gives its own curve, passing a phase gives
    the comparison.
    """
    from . import experiment as exp   # imported here: needs torch, plots does not

    labels = labels or run_names
    panels = [('total train loss', None),
              ('metrics/mAP50(B)', 'validation mAP@0.5'),
              ('metrics/recall(B)', 'validation recall')]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    plotted = False
    for i, (run, label) in enumerate(zip(run_names, labels)):
        df = exp.run_history(run)
        if df is None:
            print(f'  no history for {run}')
            continue
        plotted = True
        colour = PALETTE[i % len(PALETTE)]
        epochs = df['epoch']
        loss = (df['train/box_loss'] + df['train/cls_loss'] + df['train/dfl_loss'])
        for ax, (col, _) in zip(axes, panels):
            y = loss if col == 'total train loss' else df.get(col)
            if y is None:
                continue
            ax.plot(epochs, y, linewidth=2, color=colour, label=label)
    if not plotted:
        plt.close(fig)
        return None
    for ax, (col, name) in zip(axes, panels):
        ax.set_xlabel('epoch')
        ax.set_ylabel(name or col)
        ax.legend(frameon=False, fontsize=9)
        _style(ax)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_metric_bars(results, metrics=('mAP50', 'recall'),
                     labels=('mAP@0.5', 'Recall'), title='Comparison'):
    """Grouped bars of the chosen metrics across runs, with value labels."""
    names = list(results)
    display_names = [results[n].get('display_name', n) for n in names]
    pos = np.arange(len(names))
    width = 0.8 / len(metrics)
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.9), 4.8))
    for i, (metric, label) in enumerate(zip(metrics, labels)):
        vals = [results[n].get(metric, 0) * 100 for n in names]
        offset = (i - (len(metrics) - 1) / 2) * width
        ax.bar(pos + offset, vals, width, color=PALETTE[i], label=label, zorder=3)
        for x, v in zip(pos + offset, vals):
            ax.text(x, v, f'{v:.2f}', ha='center', va='bottom', fontsize=8,
                    color=_INK)
    ax.set_xticks(pos, display_names, rotation=20, ha='right')
    ax.set_ylabel('%')
    ax.set_ylim(0, 105)
    ax.legend(frameon=False)
    ax.set_title(title)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_quality_vs_cost(results, metric='mAP50', label='mAP@0.5 [%]'):
    """Accuracy against latency, marker area proportional to parameter count.

    This single figure carries what a four-panel chart of quality, size,
    compute and speed conveys separately, and it shows the trade-off rather
    than leaving it to be reconstructed.
    """
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for i, (name, r) in enumerate(results.items()):
        size = max(40, r.get('total_params', 1e6) / 1e6 * 30)
        ax.scatter(r.get('inference_ms', 0), r.get(metric, 0) * 100, s=size,
                   color=PALETTE[i % len(PALETTE)], alpha=0.85, zorder=3,
                   edgecolor='white', linewidth=1.5)
        ax.annotate(r.get('display_name', name),
                    (r.get('inference_ms', 0), r.get(metric, 0) * 100),
                    textcoords='offset points', xytext=(8, 6), fontsize=8,
                    color=_INK)
    ax.set_xlabel('latency [ms per image]')
    ax.set_ylabel(label)
    ax.set_title('Quality against cost, marker area proportional to parameters')
    _style(ax)
    fig.tight_layout()
    return fig


def plot_resolution_sweep(sweep, metric='recall', label='Recall [%]'):
    """One line per model: a metric against the inference input size."""
    by_model = {}
    for entry in sweep.values():
        by_model.setdefault(entry['run'], []).append(entry)
    sizes = sorted({e['imgsz'] for e in sweep.values()})
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (run, entries) in enumerate(sorted(by_model.items())):
        entries = sorted(entries, key=lambda e: e['imgsz'])
        ax.plot([e['imgsz'] for e in entries],
                [e[metric] * 100 for e in entries],
                marker='o', linewidth=2, color=PALETTE[i % len(PALETTE)],
                label=entries[0].get('display_name', run))
    ax.set_xlabel('inference input size [px]')
    ax.set_ylabel(label)
    ax.set_xticks(sizes)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title('Effect of the inference resolution')
    _style(ax)
    fig.tight_layout()
    return fig
