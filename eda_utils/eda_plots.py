"""Matplotlib figures for the PRW exploratory analysis, one per function.

Conventions
-----------
- Fixed categorical palette, chosen to stay readable for colour blind
  readers. Camera i always maps to CAMERA_COLORS[i], so the same camera
  keeps the same hue in every figure of the notebook.
- Labelled boxes are drawn in green, ambiguous boxes (pid = -2) in red.
- Quantities that only differ in magnitude use a single hue ramp (Blues).
- Discreet chrome: thin grid behind the marks, no top and right spines.
- Every function returns the matplotlib Figure, already laid out, so the
  notebook only has to call plt.show().
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

# --- Palette (validated order, do not re-sort) ------------------------------
CATEGORICAL = ["#2a78d6", "#1baf7a", "#eda100", "#008300",
               "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"]
CAMERA_COLORS = {i + 1: CATEGORICAL[i] for i in range(6)}
COLOR_LABELED, COLOR_AMBIGUOUS = "#008300", "#e34948"
SEQUENTIAL_CMAP = "Blues"
_GRID, _MUTED, _INK = "#e1e0d9", "#898781", "#0b0b0b"


def _style(ax):
    """Discreet chart chrome: thin grid, muted axes, no top and right spines."""
    ax.grid(True, color=_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_MUTED)
    ax.tick_params(colors=_MUTED, labelcolor=_INK)
    return ax


def _read_rgb(path):
    """Load an image as an RGB numpy array."""
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))


# --- Splits -----------------------------------------------------------------

def plot_split_comparison(summaries):
    """Grouped bars of frames, boxes and identities across the splits.

    Parameters
    ----------
    summaries : dict of {split_name: pd.Series}
        Outputs of eda_analysis.summarize_split.
    """
    metrics = ["frames", "boxes", "identities"]
    splits = list(summaries.keys())
    fig, axes = plt.subplots(1, len(metrics), figsize=(13, 4))
    for ax, metric in zip(axes, metrics):
        vals = [summaries[s][metric] for s in splits]
        ax.bar(splits, vals,
               color=[CATEGORICAL[i] for i in range(len(splits))], zorder=3)
        for x, v in zip(splits, vals):
            ax.text(x, v, f"{int(v):,}", ha="center", va="bottom",
                    fontsize=9, color=_INK)
        ax.set_title(metric, fontsize=10, color=_INK)
        _style(ax)
    fig.tight_layout()
    return fig


def plot_official_comparison(recon_df):
    """Official value against measured value, one panel per split.

    Parameters
    ----------
    recon_df : pd.DataFrame
        Output of eda_analysis.reconcile_official_counts.
    """
    splits = list(dict.fromkeys(recon_df["split"]))
    fig, axes = plt.subplots(1, len(splits), figsize=(6.5 * len(splits), 4.2),
                             squeeze=False)
    for ax, split in zip(axes[0], splits):
        g = recon_df[recon_df["split"] == split]
        pos = np.arange(len(g))
        ax.bar(pos - 0.2, g["official"], width=0.4, color=CATEGORICAL[4],
               label="official", zorder=3)
        ax.bar(pos + 0.2, g["measured"], width=0.4, color=CATEGORICAL[0],
               label="measured", zorder=3)
        for p, o, m in zip(pos, g["official"], g["measured"]):
            if o != m:
                ax.text(p, max(o, m), f"{m - o:+,.0f}", ha="center",
                        va="bottom", fontsize=9, color=COLOR_AMBIGUOUS)
        ax.set_yscale("log")
        ax.set_xticks(pos, g["metric"], rotation=30, ha="right")
        ax.set_title(f"{split} split", fontsize=10, color=_INK)
        ax.legend(frameon=False, fontsize=9)
        _style(ax)
    fig.tight_layout()
    return fig


# --- Geometry ---------------------------------------------------------------

def plot_bbox_geometry(df, by_split=False):
    """Panel of box geometry: width, height, area in log scale, aspect ratio.

    Parameters
    ----------
    df : pd.DataFrame
        Per box table, any mix of splits.
    by_split : bool
        Overlay one normalised outline per split instead of a single
        filled histogram.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    panels = [("w", "Box width [px]", axes[0, 0]),
              ("h", "Box height [px]", axes[0, 1]),
              ("area", "Box area [px^2], log10", axes[1, 0]),
              ("aspect", "Aspect ratio h/w", axes[1, 1])]
    splits = list(df["split"].unique())
    for col, label, ax in panels:
        vals = df[col].replace([np.inf, -np.inf], np.nan).dropna()
        if col == "area":
            vals = np.log10(vals[vals > 0])
        if by_split and len(splits) > 1:
            for i, s in enumerate(splits):
                sv = df.loc[df["split"] == s, col].dropna()
                sv = np.log10(sv[sv > 0]) if col == "area" else sv
                ax.hist(sv, bins=60, density=True, histtype="step",
                        linewidth=2, color=CATEGORICAL[i], label=s, zorder=3)
            ax.legend(frameon=False)
        else:
            ax.hist(vals, bins=60, color=CATEGORICAL[0], zorder=3)
        med = float(np.median(vals))
        ax.axvline(med, color=_INK, linewidth=1, linestyle=":", zorder=4)
        ax.text(med, ax.get_ylim()[1] * 0.95, f" median {med:.2f}",
                color=_INK, fontsize=9, va="top")
        ax.set_xlabel(label)
        _style(ax)
    fig.tight_layout()
    return fig


def plot_spatial_heatmap(df, per_camera=False, bins=60):
    """Two dimensional histogram of the normalised box centres.

    The vertical axis is inverted so that the figure is read like the
    image itself, with the top of the frame on top.
    """
    if per_camera:
        cams = sorted(c for c in df["cam"].dropna().unique())
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        for ax, cam in zip(axes.flat, cams):
            g = df[df["cam"] == cam]
            hb = ax.hist2d(g["cx_norm"], g["cy_norm"], bins=bins,
                           range=[[0, 1], [0, 1]], cmap=SEQUENTIAL_CMAP)
            ax.set_title(f"Camera {int(cam)}", fontsize=10, color=_INK)
            ax.invert_yaxis()
            ax.set_xticks([]), ax.set_yticks([])
            fig.colorbar(hb[3], ax=ax, shrink=0.8)
        for ax in axes.flat[len(cams):]:
            ax.axis("off")
    else:
        fig, ax = plt.subplots(figsize=(8, 5))
        hb = ax.hist2d(df["cx_norm"], df["cy_norm"], bins=bins,
                       range=[[0, 1], [0, 1]], cmap=SEQUENTIAL_CMAP)
        ax.invert_yaxis()
        ax.set_xlabel("Normalised centre x")
        ax.set_ylabel("Normalised centre y")
        fig.colorbar(hb[3], ax=ax, label="Boxes")
    fig.tight_layout()
    return fig


def plot_height_vs_y(df, gridsize=50):
    """Box height against vertical position, the signature of perspective."""
    fig, ax = plt.subplots(figsize=(8, 5))
    hb = ax.hexbin(df["cy_norm"], df["h"], gridsize=gridsize,
                   cmap=SEQUENTIAL_CMAP, mincnt=1)
    ax.set_xlabel("Normalised centre y (0 = top of the image)")
    ax.set_ylabel("Box height [px]")
    fig.colorbar(hb, ax=ax, label="Boxes")
    _style(ax)
    fig.tight_layout()
    return fig


# --- Crowding and occlusion -------------------------------------------------

def plot_crowding(crowd_df):
    """People per frame: distribution and labelled or ambiguous composition."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

    max_n = int(crowd_df["n_boxes"].max())
    ax1.hist(crowd_df["n_boxes"], bins=np.arange(0.5, max_n + 1.5),
             color=CATEGORICAL[0], zorder=3)
    ax1.set_xlabel("Ground truth boxes per frame")
    ax1.set_ylabel("Frames")
    _style(ax1)

    comp = crowd_df.groupby("n_boxes")[["n_labeled", "n_ambiguous"]].sum()
    ax2.bar(comp.index, comp["n_labeled"], color=COLOR_LABELED,
            label="labelled", zorder=3, edgecolor="white", linewidth=0.5)
    ax2.bar(comp.index, comp["n_ambiguous"], bottom=comp["n_labeled"],
            color=COLOR_AMBIGUOUS, label="ambiguous (pid = -2)", zorder=3,
            edgecolor="white", linewidth=0.5)
    ax2.set_xlabel("Ground truth boxes per frame")
    ax2.set_ylabel("Total boxes")
    ax2.legend(frameon=False)
    _style(ax2)
    fig.tight_layout()
    return fig


def plot_occlusion(pair_df, thresholds=(0.3, 0.5, 0.7)):
    """Histogram of the IoU between boxes of the same frame."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(pair_df["iou"], bins=50, color=CATEGORICAL[0], zorder=3)
    ax.set_yscale("log")
    for t in thresholds:
        n = int((pair_df["iou"] > t).sum())
        ax.axvline(t, color=COLOR_AMBIGUOUS, linewidth=1.2, zorder=4)
        ax.text(t, ax.get_ylim()[1] * 0.6, f" IoU > {t}: {n}",
                color=COLOR_AMBIGUOUS, fontsize=9, rotation=90, va="top")
    ax.set_xlabel("IoU between overlapping box pairs of the same frame")
    ax.set_ylabel("Pairs (log)")
    _style(ax)
    fig.tight_layout()
    return fig


# --- Identities and cameras -------------------------------------------------

def plot_identity_longtail(id_stats):
    """Boxes per identity: sorted counts in log scale and cumulative share."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    counts = id_stats["n_boxes"].sort_values(ascending=False).to_numpy()

    ax1.plot(np.arange(1, len(counts) + 1), counts,
             color=CATEGORICAL[0], linewidth=2, zorder=3)
    ax1.set_yscale("log")
    ax1.set_xlabel("Identity rank")
    ax1.set_ylabel("Boxes per identity (log)")
    _style(ax1)

    cum = np.cumsum(counts) / counts.sum()
    ax2.plot(np.arange(1, len(counts) + 1) / len(counts) * 100, cum * 100,
             color=CATEGORICAL[0], linewidth=2, zorder=3)
    ax2.set_xlabel("Top identities [%]")
    ax2.set_ylabel("Share of labelled boxes [%]")
    _style(ax2)
    fig.tight_layout()
    return fig


def plot_cams_per_id(id_stats):
    """Bar chart of how many cameras each identity appears in."""
    fig, ax = plt.subplots(figsize=(7, 4))
    counts = id_stats["n_cams"].value_counts().sort_index()
    ax.bar(counts.index, counts.values, color=CATEGORICAL[0], zorder=3)
    for x, v in counts.items():
        ax.text(x, v, f"{v}", ha="center", va="bottom", fontsize=9, color=_INK)
    ax.set_xlabel("Cameras per identity")
    ax.set_ylabel("Identities")
    ax.set_xticks(counts.index.tolist())
    _style(ax)
    fig.tight_layout()
    return fig


def plot_camera_cooccurrence(matrix):
    """Annotated matrix of the identities shared by each pair of cameras."""
    n = matrix.shape[0]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(matrix, cmap=SEQUENTIAL_CMAP)
    ax.set_xticks(range(n), [f"c{i+1}" for i in range(n)])
    ax.set_yticks(range(n), [f"c{i+1}" for i in range(n)])
    thresh = matrix.max() * 0.6
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    fontsize=9,
                    color="white" if matrix[i, j] > thresh else _INK)
    ax.set_title("Identities shared by camera pairs, diagonal = camera total",
                 fontsize=10, color=_INK)
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    return fig


# --- Temporal ---------------------------------------------------------------

def plot_temporal_timeline(df, cam, seq, max_ids=30):
    """Presence of the identities along the frame index of one sequence.

    The max_ids identities with the most boxes get one row each, and every
    marker is one annotated appearance.
    """
    g = df[(df["cam"] == cam) & (df["seq"] == seq) & df["is_labeled"]]
    top = g["pid"].value_counts().head(max_ids).index
    fig, ax = plt.subplots(figsize=(12, max(3, 0.22 * len(top))))
    for row, pid in enumerate(top):
        idx = g.loc[g["pid"] == pid, "frame_idx"]
        ax.plot(idx, np.full(len(idx), row), marker="o", markersize=3,
                linewidth=0.8, color=CATEGORICAL[row % len(CATEGORICAL)],
                zorder=3)
    ax.set_yticks(range(len(top)), [str(p) for p in top], fontsize=7)
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Identity (pid)")
    ax.set_title(f"Camera {cam}, sequence {seq}, top {len(top)} identities",
                 fontsize=10, color=_INK)
    _style(ax)
    fig.tight_layout()
    return fig


# --- Image quality ----------------------------------------------------------

def plot_image_quality(quality_df):
    """Per camera boxplots of brightness and sharpness."""
    cams = sorted(quality_df["cam"].dropna().unique())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, col, label in ((ax1, "brightness_mean", "Mean grey level"),
                           (ax2, "laplacian_var", "Laplacian variance (sharpness)")):
        data = [quality_df.loc[quality_df["cam"] == c, col] for c in cams]
        bp = ax.boxplot(data, tick_labels=[f"c{int(c)}" for c in cams],
                        patch_artist=True, medianprops={"color": _INK})
        for patch, c in zip(bp["boxes"], cams):
            patch.set_facecolor(CAMERA_COLORS[int(c)])
            patch.set_alpha(0.75)
        ax.set_ylabel(label)
        _style(ax)
    fig.tight_layout()
    return fig


# --- Query set --------------------------------------------------------------

def plot_query_gallery_counts(qg_df):
    """How many gallery occurrences each query identity has.

    Parameters
    ----------
    qg_df : pd.DataFrame
        Output of eda_analysis.query_gallery_gt_counts.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

    ax1.hist(qg_df["n_gallery_frames_with_pid"], bins=40,
             color=CATEGORICAL[0], zorder=3)
    med = float(qg_df["n_gallery_frames_with_pid"].median())
    ax1.axvline(med, color=_INK, linewidth=1, linestyle=":", zorder=4)
    ax1.text(med, ax1.get_ylim()[1] * 0.95, f" median {med:.0f}",
             color=_INK, fontsize=9, va="top")
    ax1.set_xlabel("Gallery frames containing the query identity")
    ax1.set_ylabel("Queries")
    _style(ax1)

    per_cam = qg_df.groupby("cam")["pid"].size()
    ax2.bar(per_cam.index, per_cam.values,
            color=[CAMERA_COLORS[int(c)] for c in per_cam.index], zorder=3)
    for x, v in per_cam.items():
        ax2.text(x, v, f"{v}", ha="center", va="bottom", fontsize=9, color=_INK)
    ax2.set_xlabel("Camera the query crop comes from")
    ax2.set_ylabel("Queries")
    _style(ax2)
    fig.tight_layout()
    return fig


# --- Qualitative visualisation ----------------------------------------------

def show_frames(root, frame_names, ncols=3, titles=None):
    """Display raw frames, without any annotation drawn on top."""
    nrows = int(np.ceil(len(frame_names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 3.2 * nrows),
                             squeeze=False)
    for k, name in enumerate(frame_names):
        ax = axes[k // ncols][k % ncols]
        ax.imshow(_read_rgb(os.path.join(root, "frames", name + ".jpg")))
        ax.set_title(titles[k] if titles else name, fontsize=10, color=_INK)
        ax.axis("off")
    for k in range(len(frame_names), nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")
    fig.tight_layout()
    return fig


def show_annotated_frames(root, boxes_df, frame_names, ncols=2, titles=None):
    """Display frames with their boxes, green if labelled, red if pid = -2."""
    nrows = int(np.ceil(len(frame_names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(8 * ncols, 4.5 * nrows),
                             squeeze=False)
    for k, name in enumerate(frame_names):
        ax = axes[k // ncols][k % ncols]
        img = _read_rgb(os.path.join(root, "frames", name + ".jpg"))
        g = boxes_df[boxes_df["frame"] == name]
        for b in g.itertuples(index=False):
            color = COLOR_LABELED if b.is_labeled else COLOR_AMBIGUOUS
            rect = plt.Rectangle((b.x1, b.y1), b.x2 - b.x1, b.y2 - b.y1,
                                 fill=False, edgecolor=color, linewidth=2)
            ax.add_patch(rect)
            if b.is_labeled:
                ax.text(b.x1, b.y1 - 4, str(b.pid), color=color, fontsize=8,
                        fontweight="bold")
        ax.imshow(img)
        n_lab = int(g["is_labeled"].sum())
        ax.set_title(titles[k] if titles else
                     f"{name}: {n_lab} labelled, {len(g) - n_lab} ambiguous",
                     fontsize=10, color=_INK)
        ax.axis("off")
    for k in range(len(frame_names), nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")
    fig.tight_layout()
    return fig


def show_query_crops(root, query_crops_df, pids=None, n=16, ncols=8):
    """Grid of query crops taken from query_box/, titled with their identity.

    Parameters
    ----------
    pids : list of int, optional
        Show every crop of these identities, for instance one identity
        across the cameras. When None, show the first n crops.
    """
    sel = (query_crops_df[query_crops_df["pid"].isin(pids)]
           if pids is not None else query_crops_df.head(n))
    nrows = int(np.ceil(len(sel) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.7 * ncols, 3.2 * nrows),
                             squeeze=False)
    for k, row in enumerate(sel.itertuples(index=False)):
        ax = axes[k // ncols][k % ncols]
        ax.imshow(_read_rgb(os.path.join(root, "query_box", row.filename)))
        cam = row.frame[1] if row.frame.startswith("c") else "?"
        ax.set_title(f"pid {row.pid} (c{cam})", fontsize=8, color=_INK)
        ax.axis("off")
    for k in range(len(sel), nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")
    fig.tight_layout()
    return fig
