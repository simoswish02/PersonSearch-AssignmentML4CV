"""Raw parsing of the PRW dataset files.

Every function here reads the dataset as it is shipped (Kaggle upload
``edoardomerli/prw-person-re-identification-in-the-wild``). Nothing is
filtered, clipped away or reinterpreted, so that the numbers measured by the
notebook describe the package itself and not a processed version of it.

The module has no torch dependency, it only needs numpy, pandas, scipy and
PIL.
"""

import glob
import os
import re

import numpy as np
import pandas as pd
import scipy.io
from PIL import Image

# The annotation files of the original PRW release do not all use the same
# variable name for the box matrix: the key depends on the annotation round
# the frame went through.
ANNOTATION_KEYS = ("box_new", "anno_file", "anno_previous")

# Spellings under which a split index file could name each role. The list
# is matched ignoring case, so that a validation index is recognised whether
# it is called frame_val.mat, frame_valid.mat or frame_validation.mat.
SPLIT_ALIASES = {
    "train": ("train", "training"),
    "val":   ("val", "valid", "validation", "dev"),
    "test":  ("test", "testing"),
}

_FRAME_NAME_RE = re.compile(r"^c(\d+)s(\d+)_(\d+)")


# --- Dataset root resolution ------------------------------------------------

def _looks_like_prw_root(path):
    """True if the directory contains the two folders every PRW copy has."""
    return (os.path.isdir(os.path.join(path, "frames")) and
            os.path.isdir(os.path.join(path, "annotations")))


def _search_prw_root(base, max_depth=6):
    """Search a directory tree for the PRW root, breadth first.

    Parameters
    ----------
    base : str
        Directory to search in.
    max_depth : int
        Maximum depth explored below base.

    Returns
    -------
    str or None
        Path of the first directory that looks like a PRW root.
    """
    if not os.path.isdir(base):
        return None
    level = [base]
    for _ in range(max_depth + 1):
        nxt = []
        for d in level:
            if _looks_like_prw_root(d):
                return d
            try:
                entries = sorted(os.scandir(d), key=lambda e: e.name)
            except OSError:
                continue
            nxt.extend(e.path for e in entries if e.is_dir())
        if not nxt:
            return None
        level = nxt
    return None


def resolve_dataset_root(explicit_path=None, kaggle_slug=None,
                         cache_dir="prw_data"):
    """Locate the PRW dataset, downloading it only as a last resort.

    The candidates are tried in this order, so that the same notebook runs
    unchanged on a local machine, on Kaggle and on Colab:

    1. explicit_path, when the location is already known;
    2. the Kaggle input folders, populated when the dataset is attached to
       the session;
    3. cache_dir, a copy downloaded by a previous run;
    4. kagglehub.dataset_download, which writes into cache_dir and is
       skipped when the files are already there.

    Parameters
    ----------
    explicit_path : str, optional
        Directory holding frames/ and annotations/, or any parent of it.
    kaggle_slug : str, optional
        Kaggle dataset identifier used for the download fallback.
    cache_dir : str
        Local directory used as the kagglehub cache root.

    Returns
    -------
    (str, str)
        The dataset root and a short label saying where it was found, one
        of explicit, kaggle_input, local_cache, kagglehub.
    """
    if explicit_path:
        found = _search_prw_root(explicit_path)
        if found:
            return found, "explicit"

    for base in sorted(glob.glob(os.path.join("/kaggle", "input", "*"))):
        found = _search_prw_root(base)
        if found:
            return found, "kaggle_input"

    found = _search_prw_root(cache_dir)
    if found:
        return found, "local_cache"

    if not kaggle_slug:
        raise FileNotFoundError(
            "PRW not found and no kaggle_slug given for the download.")

    import kagglehub
    os.environ["KAGGLEHUB_CACHE"] = os.path.abspath(cache_dir)
    downloaded = kagglehub.dataset_download(kaggle_slug)
    found = _search_prw_root(downloaded)
    if found is None:
        raise FileNotFoundError(
            "kagglehub returned %s but no frames folder was found there."
            % downloaded)
    return found, "kagglehub"


# --- Dataset discovery ------------------------------------------------------

def discover_dataset_structure(root, max_depth=2, n_examples=3):
    """Walk the dataset root and summarise its directory tree.

    Parameters
    ----------
    root : str
        Dataset root directory.
    max_depth : int
        Maximum directory depth relative to root (0 = root itself).
    n_examples : int
        Number of example file names reported per directory.

    Returns
    -------
    pd.DataFrame
        One row per directory: relative path, number of files, file
        extensions with counts, example file names.
    """
    rows = []
    root = os.path.abspath(root)
    for dirpath, dirnames, filenames in os.walk(root):
        rel = os.path.relpath(dirpath, root)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        if depth > max_depth:
            dirnames[:] = []
            continue
        ext_counts = {}
        for f in filenames:
            ext = os.path.splitext(f)[1].lower() or "<none>"
            ext_counts[ext] = ext_counts.get(ext, 0) + 1
        rows.append({
            "path":       "." if rel == "." else rel.replace(os.sep, "/"),
            "n_files":    len(filenames),
            "extensions": ", ".join(f"{k}: {v}" for k, v in sorted(ext_counts.items())),
            "examples":   ", ".join(sorted(filenames)[:n_examples]),
        })
    return pd.DataFrame(rows).sort_values("path").reset_index(drop=True)


def inspect_mat_file(path):
    """Report the anatomy of a MATLAB .mat file.

    Returns
    -------
    dict
        Key to (dtype, shape) for every key that is not MATLAB metadata,
        metadata keys being the ones starting with a double underscore.
    """
    mat = scipy.io.loadmat(path)
    return {k: (str(v.dtype), v.shape)
            for k, v in mat.items() if not k.startswith("__")}


def list_split_files(root):
    """List every frame_*.mat split file present at the dataset root.

    The match ignores case, so that FRAME_Val.mat is found as well.

    Returns
    -------
    list of str
        File names, sorted.
    """
    return sorted(f for f in os.listdir(root)
                  if f.lower().startswith("frame_") and f.lower().endswith(".mat"))


def _load_frame_list(path):
    """Read the frame names stored in one split index file.

    The file is expected to hold a single variable, a cell array of frame
    names. A file holding more than one variable is rejected rather than
    read partially, because a second variable could be a second split.
    """
    mat = scipy.io.loadmat(path)
    keys = [k for k in mat.keys() if not k.startswith("__")]
    if len(keys) != 1:
        raise ValueError(f"{os.path.basename(path)} holds {len(keys)} "
                         f"variables, expected one: {keys}")
    names = []
    for item in mat[keys[0]].flatten():
        names.append(str(item[0]) if isinstance(item, np.ndarray) else str(item))
    return names


def load_split_index(root):
    """Load every split index file at the root, whatever its split name.

    Returns
    -------
    dict of {str: list of str}
        Split name, as written in the file name between frame_ and .mat,
        to the frame names it lists, without extension.
    """
    return {f[len("frame_"):-len(".mat")]:
            _load_frame_list(os.path.join(root, f))
            for f in list_split_files(root)}


def match_split(split_names, role):
    """Find the shipped split that plays a given role.

    Parameters
    ----------
    split_names : iterable of str
        Split names as returned by load_split_index.
    role : str
        One of train, val, test.

    Returns
    -------
    str or None
        The split name whose spelling is one of the aliases of the role,
        ignoring case, or None when no shipped split matches.

    Raises
    ------
    ValueError
        When two shipped splits match the same role.
    """
    hits = [n for n in split_names if n.lower() in SPLIT_ALIASES[role]]
    if len(hits) > 1:
        raise ValueError(f"more than one split file matches {role}: {hits}")
    return hits[0] if hits else None


def load_id_list(root, split):
    """Load the official identity list ID_{split}.mat, when shipped.

    The original release declares the train and test identity partition in
    these two files, which are the authoritative reference for identity
    accounting.

    Returns
    -------
    list of int or None
        Sorted identity ids, or None when the file does not exist.
    """
    path = os.path.join(root, f"ID_{split}.mat")
    if not os.path.exists(path):
        return None
    mat = scipy.io.loadmat(path)
    key = [k for k in mat.keys() if not k.startswith("__")][0]
    return sorted(int(v) for v in np.asarray(mat[key]).flatten())


def read_text_file(root, name, max_chars=None):
    """Read one of the plain text files shipped with the dataset.

    Parameters
    ----------
    name : str
        File name relative to the root, for instance readme.txt.
    max_chars : int, optional
        Truncate the returned text after this many characters.

    Returns
    -------
    str
        File content, decoded as latin-1 so that no byte can fail.
    """
    with open(os.path.join(root, name), "rb") as f:
        text = f.read().decode("latin-1")
    return text if max_chars is None else text[:max_chars]


# --- Frame names and annotations --------------------------------------------

def parse_frame_name(frame_name):
    """Decode the PRW frame naming convention c{cam}s{seq}_{frame_idx}.

    Returns
    -------
    dict
        Keys cam, seq and frame_idx as integers, with None values when the
        name does not match the convention.
    """
    m = _FRAME_NAME_RE.match(frame_name)
    if m is None:
        return {"cam": None, "seq": None, "frame_idx": None}
    return {"cam": int(m.group(1)), "seq": int(m.group(2)),
            "frame_idx": int(m.group(3))}


def load_frame_annotations(root, frame_name):
    """Load the ground truth boxes of one frame, whatever key they use.

    The three keys are tried in the order box_new, anno_file,
    anno_previous.

    Returns
    -------
    (np.ndarray, str)
        An array of shape (N, 5) with rows [pid, x, y, w, h] in pixel
        coordinates, and the key the boxes were found under. The array has
        shape (0, 5) when the frame carries no box.
    """
    path = os.path.join(root, "annotations", frame_name + ".jpg.mat")
    mat = scipy.io.loadmat(path)
    for key in ANNOTATION_KEYS:
        if key in mat:
            arr = np.asarray(mat[key], dtype=np.float64)
            return (arr.reshape(-1, 5) if arr.size else np.zeros((0, 5))), key
    raise KeyError(f"No known annotation key in {path}: {list(mat.keys())}")


def annotation_key_census(root, frame_names, per_frame=False):
    """Report which key each frame annotation file uses.

    Parameters
    ----------
    per_frame : bool
        When True return the frame level mapping instead of the aggregate
        counts, which is what identifies the individual frames a reader
        looking only for box_new would skip.

    Returns
    -------
    pd.Series or pd.DataFrame
        Aggregate counts, key to number of files, by default, or a
        DataFrame with columns frame and key when per_frame is True. The
        key is <unknown> when none of the three matches.
    """
    rows = []
    for name in frame_names:
        path = os.path.join(root, "annotations", name + ".jpg.mat")
        mat = scipy.io.loadmat(path)
        key = next((k for k in ANNOTATION_KEYS if k in mat), "<unknown>")
        rows.append({"frame": name, "key": key})
    df = pd.DataFrame(rows)
    if per_frame:
        return df
    return df["key"].value_counts().rename("n_files")


# --- Query files ------------------------------------------------------------

def load_query_info(root):
    """Parse query_info.txt, one query per line: pid x y w h frame.

    Returns
    -------
    pd.DataFrame
        One row per line with exactly six fields, plus the decoded cam,
        seq and frame_idx. Lines with a different number of fields are
        counted in df.attrs["n_skipped_lines"].
    """
    rows, skipped = [], 0
    with open(os.path.join(root, "query_info.txt")) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 6:
                skipped += bool(line.strip())
                continue
            pid = int(parts[0])
            x, y, w, h = (float(p) for p in parts[1:5])
            frame = parts[5]
            rows.append({"pid": pid, "x": x, "y": y, "w": w, "h": h,
                         "frame": frame, **parse_frame_name(frame)})
    df = pd.DataFrame(rows)
    df.attrs["n_skipped_lines"] = skipped
    return df


def list_query_crops(root):
    """Inventory the crops already extracted in query_box/.

    File names follow {pid}_{frame}.jpg, so the identity and the source
    frame of each crop are read off the name.

    Returns
    -------
    pd.DataFrame
        One row per crop: pid, frame, filename.
    """
    qdir = os.path.join(root, "query_box")
    rows = []
    for fname in sorted(os.listdir(qdir)):
        if not fname.lower().endswith(".jpg"):
            continue
        pid_str, _, frame = fname[:-4].partition("_")
        rows.append({"pid": int(pid_str), "frame": frame, "filename": fname})
    return pd.DataFrame(rows)


# --- Images and boxes -------------------------------------------------------

def get_image_sizes(root, frame_names):
    """Read the pixel size of each frame from the JPEG header.

    Returns
    -------
    pd.DataFrame
        One row per frame: frame, img_w, img_h, cam, seq, frame_idx.
    """
    rows = []
    for name in frame_names:
        with Image.open(os.path.join(root, "frames", name + ".jpg")) as img:
            w, h = img.size
        rows.append({"frame": name, "img_w": w, "img_h": h,
                     **parse_frame_name(name)})
    return pd.DataFrame(rows)


def build_boxes_dataframe(root, frame_names, split_name, image_sizes=None):
    """Build the per box table that most of the analysis works on.

    Every annotated box of every frame is kept. Both the coordinates as
    written in the annotation file and the same coordinates clipped to the
    image are reported, so that boxes sticking out of the frame can be
    counted instead of being silently corrected.

    Parameters
    ----------
    root : str
        Dataset root.
    frame_names : list of str
        Frames of one split, as returned by load_split_frames.
    split_name : str
        Value stored in the split column.
    image_sizes : pd.DataFrame, optional
        Output of get_image_sizes for these frames. Passing it avoids
        reading the JPEG headers a second time.

    Returns
    -------
    pd.DataFrame
        One row per ground truth box, with columns frame, split, cam, seq,
        frame_idx, anno_key, pid, is_labeled, the raw geometry (x_raw,
        y_raw, w_raw, h_raw), the clipped geometry (x1, y1, x2, y2, w, h,
        area, aspect), the normalised centre (cx_norm, cy_norm), the image
        size (img_w, img_h) and the flag touches_border, true when the raw
        box extends beyond the image on at least one side.
    """
    if image_sizes is None:
        image_sizes = get_image_sizes(root, frame_names)
    size_map = image_sizes.set_index("frame")[["img_w", "img_h"]].to_dict("index")

    rows = []
    for name in frame_names:
        W = size_map[name]["img_w"]
        H = size_map[name]["img_h"]
        meta = parse_frame_name(name)
        boxes, anno_key = load_frame_annotations(root, name)
        for pid, x, y, w, h in boxes:
            # Clip both corners to the image. The far corner is computed
            # from the raw origin, so that a box starting left of the image
            # loses the part outside it instead of being shifted inwards.
            x1 = max(0.0, x)
            y1 = max(0.0, y)
            x2 = min(float(W), x + w)
            y2 = min(float(H), y + h)
            cw, ch = x2 - x1, y2 - y1
            rows.append({
                "frame": name, "split": split_name,
                "cam": meta["cam"], "seq": meta["seq"],
                "frame_idx": meta["frame_idx"], "anno_key": anno_key,
                "pid": int(pid), "is_labeled": int(pid) != -2,
                "x_raw": x, "y_raw": y, "w_raw": w, "h_raw": h,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "w": cw, "h": ch, "area": cw * ch,
                "aspect": ch / cw if cw > 0 else np.nan,
                "cx_norm": (x1 + x2) / 2 / W, "cy_norm": (y1 + y2) / 2 / H,
                "img_w": W, "img_h": H,
                "touches_border": x < 0 or y < 0 or x + w > W or y + h > H,
            })
    return pd.DataFrame(rows)
