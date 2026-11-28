"""Pandas computations over the parsed PRW data.

Every function consumes the per box table produced by
``prw_loader.build_boxes_dataframe`` and returns a DataFrame or a Series
ready to be displayed or plotted. Nothing here prints, plots or keeps global
state, and the functions that sample take an explicit seed, so that the same
call always gives the same numbers.
"""

from itertools import combinations

import numpy as np
import pandas as pd

from eda_utils.prw_loader import ANNOTATION_KEYS


# --- Split summaries and comparison with the official table -----------------

def summarize_split(df):
    """Summarise the per box table of one split.

    Returns
    -------
    pd.Series
        frames, boxes, labelled and ambiguous box counts, distinct
        labelled identities, mean boxes per frame.
    """
    labeled = df[df["is_labeled"]]
    return pd.Series({
        "frames":          df["frame"].nunique(),
        "boxes":           len(df),
        "boxes_labeled":   len(labeled),
        "boxes_ambiguous": int((~df["is_labeled"]).sum()),
        "identities":      labeled["pid"].nunique(),
        "boxes_per_frame": round(len(df) / max(df["frame"].nunique(), 1), 2),
    })


def reconcile_official_counts(measured_dfs, official):
    """Compare the measured counts against the official table.

    Parameters
    ----------
    measured_dfs : dict of {split_name: pd.DataFrame}
        Per box tables, one per split.
    official : dict of {split_name: dict}
        Official numbers per split, with keys images, identities,
        pedestrians, with_id and without_id.

    Returns
    -------
    pd.DataFrame
        One row per split and metric, with the official value, the
        measured value and their difference.
    """
    metric_getters = {
        "images":      lambda d: d["frame"].nunique(),
        "identities":  lambda d: d.loc[d["is_labeled"], "pid"].nunique(),
        "pedestrians": len,
        "with_id":     lambda d: int(d["is_labeled"].sum()),
        "without_id":  lambda d: int((~d["is_labeled"]).sum()),
    }
    rows = []
    for split, off in official.items():
        measured = measured_dfs.get(split)
        for metric, get in metric_getters.items():
            value = get(measured) if measured is not None else np.nan
            rows.append({
                "split": split, "metric": metric,
                "official": off[metric], "measured": value,
                "difference": value - off[metric] if measured is not None else np.nan,
            })
    return pd.DataFrame(rows)


def id_overlap(df_a, df_b, name_a="a", name_b="b"):
    """Compare the labelled identity sets of two splits.

    Returns
    -------
    dict
        Identity count of each split, shared count, exclusive counts,
        Jaccard index and the sorted list of the shared identities.
    """
    ids_a = set(df_a.loc[df_a["is_labeled"], "pid"].unique())
    ids_b = set(df_b.loc[df_b["is_labeled"], "pid"].unique())
    shared = ids_a & ids_b
    return {
        f"ids_{name_a}": len(ids_a),
        f"ids_{name_b}": len(ids_b),
        "shared": len(shared),
        f"only_{name_a}": len(ids_a - ids_b),
        f"only_{name_b}": len(ids_b - ids_a),
        "jaccard": round(len(shared) / max(len(ids_a | ids_b), 1), 4),
        "shared_pids": sorted(shared),
    }


def annotation_key_impact(df):
    """Count what a reader that only knows the box_new key would lose.

    Parameters
    ----------
    df : pd.DataFrame
        Per box table carrying the anno_key column.

    Returns
    -------
    pd.DataFrame
        One row per split: frames and boxes stored under a legacy key, how
        many of those boxes are ambiguous, and the box count such a reader
        would end up with.
    """
    rows = []
    for split, g in df.groupby("split"):
        legacy = g[g["anno_key"] != "box_new"]
        rows.append({
            "split": split,
            "frames_legacy_key": legacy["frame"].nunique(),
            "boxes_lost": len(legacy),
            "boxes_lost_ambiguous": int((~legacy["is_labeled"]).sum()),
            "boxes_shipped": len(g),
            "boxes_seen": len(g) - len(legacy),
        })
    return pd.DataFrame(rows).sort_values("split").reset_index(drop=True)


def annotation_key_combinations(boxes, reference):
    """Box and identity counts for every subset of annotation keys read.

    A parser that knows only some of the three keys treats the files
    stored under the other ones as empty. Recomputing the counts for each
    such parser, and putting the reference table on top, shows which
    reading the reference was produced with. Every subset contains
    box_new, the key used by almost every file.

    Parameters
    ----------
    boxes : dict of {split_name: pd.DataFrame}
        Per box tables carrying the anno_key column.
    reference : dict of {split_name: dict}
        Reference counts per split, with keys pedestrians, with_id,
        without_id and identities.

    Returns
    -------
    pd.DataFrame
        One row for the reference and one per subset of keys, columns
        (split, metric), plus a final column saying whether the three box
        counts of every split equal the reference.
    """
    metrics = ("pedestrians", "with_id", "without_id", "identities")
    legacy = [k for k in ANNOTATION_KEYS if k != "box_new"]
    subsets = [("box_new",) + c for r in range(len(legacy) + 1)
               for c in combinations(legacy, r)]

    rows = {"reference": {(s, m): reference[s][m]
                          for s in boxes for m in metrics}}
    for keys in subsets:
        row = {}
        for split, df in boxes.items():
            d = df[df["anno_key"].isin(keys)]
            row[(split, "pedestrians")] = len(d)
            row[(split, "with_id")] = int(d["is_labeled"].sum())
            row[(split, "without_id")] = int((~d["is_labeled"]).sum())
            row[(split, "identities")] = d.loc[d["is_labeled"], "pid"].nunique()
        rows[" + ".join(keys)] = row

    out = pd.DataFrame.from_dict(rows, orient="index")
    out.columns = pd.MultiIndex.from_tuples(out.columns)
    box_cols = [(s, m) for s in boxes for m in metrics[:3]]
    ref = out.loc["reference", box_cols]
    out[("all splits", "box counts match")] = [
        bool((out.loc[i, box_cols] == ref).all()) for i in out.index]
    out.index.name = "keys read"
    return out


# --- Identity and camera statistics -----------------------------------------

def identity_statistics(df):
    """Per identity statistics over the labelled boxes of one split.

    Returns
    -------
    pd.DataFrame
        Indexed by pid: n_boxes, n_frames, n_cams, mean and standard
        deviation of the area, mean height. Sorted by n_boxes descending.
    """
    labeled = df[df["is_labeled"]]
    stats = labeled.groupby("pid").agg(
        n_boxes=("frame", "size"),
        n_frames=("frame", "nunique"),
        n_cams=("cam", "nunique"),
        area_mean=("area", "mean"),
        area_std=("area", "std"),
        height_mean=("h", "mean"),
    )
    return stats.sort_values("n_boxes", ascending=False)


def camera_cooccurrence(df, n_cameras=6):
    """Count the identities shared by each pair of cameras.

    Returns
    -------
    np.ndarray
        Square integer matrix where entry [i, j] is the number of labelled
        identities seen by both camera i+1 and camera j+1. The diagonal
        holds the identities seen by that camera.
    """
    labeled = df[df["is_labeled"]]
    cams_per_id = labeled.groupby("pid")["cam"].agg(lambda s: set(s.dropna()))
    matrix = np.zeros((n_cameras, n_cameras), dtype=int)
    for cams in cams_per_id:
        cams = sorted(c for c in cams if 1 <= c <= n_cameras)
        for i in cams:
            for j in cams:
                matrix[i - 1, j - 1] += 1
    return matrix


# --- Crowding and occlusion -------------------------------------------------

def crowding_stats(df):
    """Per frame crowding statistics.

    Returns
    -------
    pd.DataFrame
        Indexed by frame: cam, n_boxes, n_labeled, n_ambiguous,
        n_identities. Sorted by n_boxes descending.
    """
    stats = df.groupby("frame").agg(
        cam=("cam", "first"),
        n_boxes=("pid", "size"),
        n_labeled=("is_labeled", "sum"),
        n_identities=("pid", lambda s: s[s != -2].nunique()),
    )
    stats["n_ambiguous"] = stats["n_boxes"] - stats["n_labeled"]
    return stats.sort_values("n_boxes", ascending=False)


def pairwise_iou_stats(df):
    """IoU of every pair of ground truth boxes inside the same frame.

    Two annotated people whose boxes overlap heavily are, in practice, one
    occluding the other, so this distribution is used as a proxy for how
    much occlusion the dataset contains.

    Returns
    -------
    pd.DataFrame
        One row per unordered pair with a strictly positive IoU: frame,
        cam, pid_a, pid_b, iou. Pairs that do not overlap at all are not
        listed, the total number of pairs examined is stored in
        df.attrs["n_pairs_total"].
    """
    rows, n_pairs_total = [], 0
    for frame, g in df.groupby("frame"):
        n = len(g)
        if n < 2:
            continue
        n_pairs_total += n * (n - 1) // 2
        boxes = g[["x1", "y1", "x2", "y2"]].to_numpy()
        pids = g["pid"].to_numpy()
        cam = g["cam"].iloc[0]
        # Vectorised N by N intersection over union.
        ix1 = np.maximum(boxes[:, None, 0], boxes[None, :, 0])
        iy1 = np.maximum(boxes[:, None, 1], boxes[None, :, 1])
        ix2 = np.minimum(boxes[:, None, 2], boxes[None, :, 2])
        iy2 = np.minimum(boxes[:, None, 3], boxes[None, :, 3])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        union = areas[:, None] + areas[None, :] - inter
        iou = np.where(union > 0, inter / union, 0.0)
        ai, bi = np.triu_indices(n, k=1)
        pos = iou[ai, bi] > 0
        for a, b, v in zip(ai[pos], bi[pos], iou[ai, bi][pos]):
            rows.append({"frame": frame, "cam": cam,
                         "pid_a": int(pids[a]), "pid_b": int(pids[b]),
                         "iou": float(v)})
    out = pd.DataFrame(rows, columns=["frame", "cam", "pid_a", "pid_b", "iou"])
    out.attrs["n_pairs_total"] = n_pairs_total
    return out


# --- Temporal and sequence structure ----------------------------------------

def temporal_stats(df):
    """Frame index statistics of each camera and segment.

    Parameters
    ----------
    df : pd.DataFrame
        Any table with one or more rows per frame and the columns frame,
        cam, seq and frame_idx. When a split column is present too, the
        frames of each segment are also counted per split.

    Returns
    -------
    pd.DataFrame
        One row per (cam, seq): n_frames, idx_min, idx_max and the median
        gap between consecutive annotated frame indices. With a split
        column, also n_train, n_test and train_first, which is true when
        every train frame of the segment comes before every test frame.
    """
    cols = ["cam", "seq", "frame_idx"] + (["split"] if "split" in df else [])
    frames = df.drop_duplicates("frame")[cols].dropna(subset=cols[:3])
    rows = []
    for (cam, seq), g in frames.groupby(["cam", "seq"]):
        idx = np.sort(g["frame_idx"].to_numpy())
        gaps = np.diff(idx)
        row = {
            "cam": int(cam), "seq": int(seq), "n_frames": len(idx),
            "idx_min": int(idx.min()), "idx_max": int(idx.max()),
            "median_gap": float(np.median(gaps)) if len(gaps) else np.nan,
        }
        if "split" in g:
            tr = g.loc[g["split"] == "train", "frame_idx"]
            te = g.loc[g["split"] == "test", "frame_idx"]
            row["n_train"], row["n_test"] = len(tr), len(te)
            row["train_first"] = bool(len(tr) == 0 or len(te) == 0 or
                                      tr.max() < te.min())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["cam", "seq"]).reset_index(drop=True)


def frame_gaps(df):
    """Gaps between consecutive annotated frame indices of every segment.

    Returns
    -------
    pd.Series
        One value per pair of consecutive annotated frames of the same
        camera and segment, in frame indices.
    """
    frames = df.drop_duplicates("frame")[["cam", "seq", "frame_idx"]].dropna()
    gaps = [np.diff(np.sort(g["frame_idx"].to_numpy()))
            for _, g in frames.groupby(["cam", "seq"])]
    return pd.Series(np.concatenate(gaps), name="gap")


def track_lengths(df, gap_factor=2.0):
    """Length of the runs of consecutive annotated frames of each identity.

    A track is a maximal run of frames of the same identity, camera and
    sequence whose frame index gaps stay below gap_factor times the median
    gap of that sequence, that is, the person stays in view from one
    annotated frame to the next.

    Returns
    -------
    pd.DataFrame
        One row per track: pid, cam, seq, track_len in annotated frames.
    """
    labeled = df[df["is_labeled"]].dropna(subset=["cam", "seq", "frame_idx"])
    seq_gap = temporal_stats(df).set_index(["cam", "seq"])["median_gap"]
    rows = []
    for (pid, cam, seq), g in labeled.groupby(["pid", "cam", "seq"]):
        idx = np.sort(g["frame_idx"].unique())
        max_gap = gap_factor * seq_gap.get((cam, seq), np.nan)
        if np.isnan(max_gap):
            max_gap = np.inf
        run = 1
        for d in np.diff(idx):
            if d <= max_gap:
                run += 1
            else:
                rows.append({"pid": pid, "cam": int(cam), "seq": int(seq),
                             "track_len": run})
                run = 1
        rows.append({"pid": pid, "cam": int(cam), "seq": int(seq),
                     "track_len": run})
    return pd.DataFrame(rows)


def holdout_leakage(df, holdout_frac=0.1, mode="tail", seed=42,
                    gap_factor=2.0):
    """How many held out boxes keep a near copy among the training frames.

    A fraction of the frames of df is held out, as a validation split
    would be, and every labelled box of the held out frames is checked
    against the frames that stay in training. A box counts as a near
    duplicate when the same identity appears in a training frame of the
    same camera and segment at most gap_factor times the median gap of
    that segment away, that is, within the same track.

    Parameters
    ----------
    df : pd.DataFrame
        Per box table of the frames to split.
    holdout_frac : float
        Share of the frames held out.
    mode : str
        random draws the held out frames uniformly, with the given seed.
        tail holds out the last holdout_frac of the frames of every camera
        and segment, in frame index order.
    seed : int
        Seed of the random generator, used by mode random only.
    gap_factor : float
        Same meaning as in track_lengths.

    Returns
    -------
    dict
        held_out_frames, held_out_boxes (labelled ones), the percentage of
        held out boxes whose identity is also in training, the percentage
        that are near duplicates of a training box, the number of held out
        identities and how many of them never appear in training.
    """
    frames = df.drop_duplicates("frame")[["frame", "cam", "seq", "frame_idx"]]
    if mode == "random":
        rng = np.random.default_rng(seed)
        draw = rng.random(len(frames)) < holdout_frac
        held = set(frames["frame"].to_numpy()[draw])
    elif mode == "tail":
        held = set()
        for _, g in frames.groupby(["cam", "seq"]):
            n = int(round(len(g) * holdout_frac))
            if n:
                held |= set(g.sort_values("frame_idx")["frame"].iloc[-n:])
    else:
        raise ValueError(f"unknown mode {mode!r}, expected random or tail")

    seq_gap = temporal_stats(df).set_index(["cam", "seq"])["median_gap"]
    labeled = df[df["is_labeled"]]
    train = labeled[~labeled["frame"].isin(held)]
    val = labeled[labeled["frame"].isin(held)]
    train_idx = {k: np.sort(g["frame_idx"].unique())
                 for k, g in train.groupby(["pid", "cam", "seq"])}

    near = 0
    for b in val.itertuples(index=False):
        idx = train_idx.get((b.pid, b.cam, b.seq))
        if idx is not None and (np.abs(idx - b.frame_idx).min()
                                <= gap_factor * seq_gap[(b.cam, b.seq)]):
            near += 1
    ids_val, ids_train = set(val["pid"]), set(train["pid"])
    return {
        "mode": mode,
        "held_out_frames": len(held),
        "held_out_boxes": len(val),
        "identity_in_train_pct": round(val["pid"].isin(ids_train).mean() * 100, 1),
        "near_duplicate_pct": round(near / max(len(val), 1) * 100, 1),
        "held_out_identities": len(ids_val),
        "unseen_identities": len(ids_val - ids_train),
    }


# --- Query set properties ---------------------------------------------------

def query_gallery_gt_counts(query_df, gallery_df, ignore_cam_id=True):
    """Count how many times each query identity reappears in the gallery.

    For one query, the gallery is every test frame except the frame the
    query crop was taken from. With ignore_cam_id set to False the frames
    coming from the same camera as the query are excluded too, which is
    the stricter cross camera reading of the retrieval task.

    Parameters
    ----------
    query_df : pd.DataFrame
        Output of prw_loader.load_query_info, with columns pid, frame, cam.
    gallery_df : pd.DataFrame
        Per box table of the test split.
    ignore_cam_id : bool
        Whether frames from the query own camera stay in the gallery.

    Returns
    -------
    pd.DataFrame
        One row per query: pid, frame, cam, n_gallery_frames_with_pid,
        n_gallery_gt_boxes and the flag zero_gt, which marks a query that
        has nothing to retrieve.
    """
    labeled = gallery_df[gallery_df["is_labeled"]]
    by_pid = {pid: g[["frame", "cam"]] for pid, g in labeled.groupby("pid")}
    rows = []
    for q in query_df.itertuples(index=False):
        g = by_pid.get(q.pid)
        if g is None:
            n_frames = n_boxes = 0
        else:
            mask = g["frame"] != q.frame
            if not ignore_cam_id:
                mask &= g["cam"] != q.cam
            n_frames = g.loc[mask, "frame"].nunique()
            n_boxes = int(mask.sum())
        rows.append({"pid": q.pid, "frame": q.frame, "cam": q.cam,
                     "n_gallery_frames_with_pid": n_frames,
                     "n_gallery_gt_boxes": n_boxes,
                     "zero_gt": n_frames == 0})
    return pd.DataFrame(rows)


def duplicate_pid_frames(df):
    """Frames where the same labelled identity is annotated more than once.

    A person can only be in one place at a time, so these cases are either
    annotation noise or a reflection, and they are worth counting because
    they break the assumption that identity and frame together identify a
    single box.

    Returns
    -------
    pd.DataFrame
        One row per (frame, pid) annotated at least twice: frame, cam, pid,
        n_boxes.
    """
    labeled = df[df["is_labeled"]]
    counts = (labeled.groupby(["frame", "pid"])
              .agg(cam=("cam", "first"), n_boxes=("pid", "size"))
              .reset_index())
    return (counts[counts["n_boxes"] >= 2]
            .sort_values("n_boxes", ascending=False)
            .reset_index(drop=True))
