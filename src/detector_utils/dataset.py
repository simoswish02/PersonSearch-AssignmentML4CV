"""Dataset preparation for the YOLO26 detector study.

The module covers everything that happens before a model is loaded: locating
the two datasets on disk, reading the PRW MATLAB annotations, carving the
validation split out of the training frames, writing both datasets in the
layout ultralytics expects, and checking that what ended up on disk matches
what was annotated.

It depends only on numpy, pandas, scipy, PIL, PyYAML and tqdm, so it can be
imported on a machine with no GPU and no ultralytics installed.
"""

import glob
import json
import os
import shutil

import numpy as np
import pandas as pd
import scipy.io
import yaml
from PIL import Image
from tqdm import tqdm

# The PRW annotation files do not all use the same variable name for the box
# matrix: 11,792 of the 11,816 files use box_new, 23 use anno_file and one
# uses anno_previous. A reader that only knows box_new treats those 24 frames
# as empty and silently loses 181 boxes, 17 of them in the training frames.
ANNOTATION_KEYS = ('box_new', 'anno_file', 'anno_previous')


# --- Locating the datasets --------------------------------------------------

def find_dir(markers, extra_roots=(), max_depth=5):
    """Find a directory containing every name in markers, searching breadth first.

    The datasets are attached to the Kaggle session as inputs, but the exact
    mount path depends on how they were added, so it is searched for rather
    than hardcoded.
    """
    roots = list(extra_roots) + sorted(glob.glob('/kaggle/input/*')) + ['.']
    for root in roots:
        if not os.path.isdir(root):
            continue
        level = [root]
        for _ in range(max_depth + 1):
            nxt = []
            for d in level:
                if all(os.path.exists(os.path.join(d, m)) for m in markers):
                    return d
                try:
                    nxt.extend(e.path for e in os.scandir(d) if e.is_dir())
                except OSError:
                    continue
            if not nxt:
                break
            level = nxt
    return None


# --- Reading the PRW annotations --------------------------------------------

def load_boxes(prw_root, frame_name):
    """Return the (N, 4) array of [x, y, w, h] boxes annotated in one frame.

    Each row of the stored matrix is an identity followed by the box in
    pixels. The identity is irrelevant for detection, so only the four box
    columns are returned.
    """
    path = os.path.join(prw_root, 'annotations', frame_name + '.jpg.mat')
    mat = scipy.io.loadmat(path)
    for key in ANNOTATION_KEYS:
        if key in mat:
            arr = np.asarray(mat[key], dtype=np.float64)
            if arr.size == 0:
                return np.zeros((0, 4))
            return arr.reshape(-1, 5)[:, 1:5]
    return np.zeros((0, 4))


def load_split_frames(prw_root, split):
    """Read the frame name list of one split from frame_{split}.mat."""
    mat = scipy.io.loadmat(os.path.join(prw_root, f'frame_{split}.mat'))
    key = [k for k in mat if not k.startswith('__')][0]
    return [str(v[0]) if isinstance(v, np.ndarray) else str(v)
            for v in mat[key].flatten()]


def parse_frame_name(name):
    """Decode c{cam}s{seq}_{index} into its three integers."""
    cam, _, rest = name[1:].partition('s')
    seq, _, idx = rest.partition('_')
    return int(cam), int(seq), int(idx)


# --- Validation split -------------------------------------------------------

def build_validation_split(frame_names, val_fraction):
    """Split frames into train and validation by holding out the tail of each segment.

    The frames are grouped by camera and segment, each group is sorted by its
    position in the original video, and the final val_fraction of each group
    is held out. Because the held-out frames form one contiguous block per
    segment, at most one person can be in view across the boundary, whereas a
    random draw would scatter near-duplicate frames on both sides.

    Returns two lists of frame names. Deterministic, no random draw.
    """
    groups = {}
    for name in frame_names:
        cam, seq, idx = parse_frame_name(name)
        groups.setdefault((cam, seq), []).append((idx, name))

    train_names, val_names = [], []
    for key in sorted(groups):
        ordered = [n for _, n in sorted(groups[key])]
        n_val = int(round(len(ordered) * val_fraction))
        train_names.extend(ordered[:len(ordered) - n_val])
        val_names.extend(ordered[len(ordered) - n_val:])
    return train_names, val_names


def split_summary(split_frames):
    """Table of frames per split and per camera, one row per split."""
    rows = []
    for split, names in split_frames.items():
        cams = (pd.Series([parse_frame_name(n)[0] for n in names])
                .value_counts().sort_index())
        rows.append({'split': split, 'frames': len(names),
                     **{f'cam {c}': int(v) for c, v in cams.items()}})
    return pd.DataFrame(rows).set_index('split')


# --- Conversion to the YOLO layout ------------------------------------------

def to_yolo_line(x, y, w, h, img_w, img_h, cls=0):
    """Clip a pixel box to the image and format it as one YOLO label line.

    Corners are clipped first, then the centre and size are recomputed, so a
    truncated box stays on the visible part of the person. Clipping the centre
    and the size independently would instead move the centre while leaving the
    width untouched, producing a label that no longer covers anybody. Returns
    None when nothing of the box remains inside the image.
    """
    x1 = max(0.0, min(float(x), img_w))
    y1 = max(0.0, min(float(y), img_h))
    x2 = max(0.0, min(float(x) + float(w), img_w))
    y2 = max(0.0, min(float(y) + float(h), img_h))
    bw, bh = x2 - x1, y2 - y1
    if bw <= 1 or bh <= 1:
        return None
    return (f'{cls} {(x1 + bw / 2) / img_w:.6f} {(y1 + bh / 2) / img_h:.6f} '
            f'{bw / img_w:.6f} {bh / img_h:.6f}\n')


def link_or_copy(src, dst, use_symlinks=True):
    """Link src to dst, falling back to a copy when linking is not possible.

    An entry that exists but does not resolve is a link left over from an
    earlier session whose target is no longer mounted, so it is removed and
    rebuilt rather than trusted.
    """
    if os.path.lexists(dst):
        if os.path.exists(dst):
            return
        os.remove(dst)
    if use_symlinks:
        try:
            os.symlink(os.path.abspath(src), dst)
            return
        except (OSError, NotImplementedError, AttributeError):
            pass
    shutil.copy2(src, dst)


def readable_images(directory):
    """Count the entries of a directory that actually resolve to a file."""
    return sum(1 for p in glob.glob(os.path.join(directory, '*'))
               if os.path.exists(p))


def count_labels(root, split):
    """Count label files and boxes on disk for one converted split."""
    paths = glob.glob(os.path.join(root, 'labels', split, '*.txt'))
    total = sum(sum(1 for _ in open(p)) for p in paths)
    return len(paths), total


def conversion_is_complete(output_root, expected):
    """Return the recorded stats only when every file is still on disk.

    The completion marker on its own is not enough. Images are symbolic links
    into the read-only dataset mount, and a session that restores its working
    directory brings back the labels, which are real files, while the links
    are left pointing at a mount that no longer exists. Counting what resolves
    catches that, so the conversion is rebuilt instead of being skipped over
    an empty directory.
    """
    marker = os.path.join(output_root, '.conversion_complete')
    if not os.path.exists(marker):
        return None
    stats = json.load(open(marker))
    for split, n_expected in expected.items():
        n_img = readable_images(os.path.join(output_root, 'images', split))
        n_lbl = len(glob.glob(os.path.join(output_root, 'labels', split, '*.txt')))
        if n_img != n_expected or n_lbl != n_expected:
            print(f'  {split}: {n_img} images and {n_lbl} labels on disk for '
                  f'{n_expected} frames, rebuilding.')
            return None
    return stats


def convert_prw_to_yolo(prw_root, output_root, split_frames, use_symlinks=True):
    """Materialise the PRW splits in the layout ultralytics expects.

    Images are linked rather than copied, since the two conversions together
    would otherwise duplicate about thirty thousand full-resolution images
    inside the session storage. The image size is read from the JPEG header
    rather than by decoding the pixels, which is all the conversion needs.
    """
    marker = os.path.join(output_root, '.conversion_complete')
    done = conversion_is_complete(output_root,
                                  {k: len(v) for k, v in split_frames.items()})
    if done is not None:
        print('PRW already converted, skipping.')
        return done

    stats = {}
    for split, names in split_frames.items():
        img_dir = os.path.join(output_root, 'images', split)
        lbl_dir = os.path.join(output_root, 'labels', split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        n_images, n_boxes, n_empty = 0, 0, 0
        for name in tqdm(names, desc=f'PRW {split}'):
            src = os.path.join(prw_root, 'frames', name + '.jpg')
            try:
                with Image.open(src) as im:
                    img_w, img_h = im.size
            except OSError:
                continue

            lines = []
            for x, y, w, h in load_boxes(prw_root, name):
                line = to_yolo_line(x, y, w, h, img_w, img_h)
                if line:
                    lines.append(line)

            link_or_copy(src, os.path.join(img_dir, name + '.jpg'), use_symlinks)
            with open(os.path.join(lbl_dir, name + '.txt'), 'w') as f:
                f.writelines(lines)
            n_images += 1
            n_boxes += len(lines)
            n_empty += (len(lines) == 0)

        stats[split] = {'images': n_images, 'boxes': n_boxes, 'empty': n_empty}
        print(f'  {split}: {n_images:,} images, {n_boxes:,} boxes, '
              f'{n_empty} without a box')

    with open(marker, 'w') as f:
        json.dump(stats, f)
    return stats


def convert_crowdhuman_to_yolo(ch_root, output_root, use_symlinks=True):
    """Convert the CrowdHuman odgt annotations into YOLO labels.

    Only entries tagged person and not flagged as ignored are kept, and the
    full-body box fbox is the one used, since that is what PRW annotates too.
    """
    marker = os.path.join(output_root, '.conversion_complete')
    if os.path.exists(marker):
        recorded = json.load(open(marker))
        done = conversion_is_complete(
            output_root, {k: v['images'] for k, v in recorded.items()})
        if done is not None:
            print('CrowdHuman already converted, skipping.')
            return done

    sources = {
        'train': (os.path.join(ch_root, 'Images'),
                  os.path.join(ch_root, 'annotation_train.odgt')),
        'val':   (os.path.join(ch_root, 'Images_val'),
                  os.path.join(ch_root, 'annotation_val.odgt')),
    }

    stats = {}
    for split, (img_src, odgt) in sources.items():
        if not (os.path.exists(odgt) and os.path.isdir(img_src)):
            print(f'CrowdHuman {split}: source missing, skipped.')
            continue
        img_dir = os.path.join(output_root, 'images', split)
        lbl_dir = os.path.join(output_root, 'labels', split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        n_images, n_boxes, n_missing = 0, 0, 0
        with open(odgt) as f:
            records = f.readlines()
        for line in tqdm(records, desc=f'CrowdHuman {split}'):
            rec = json.loads(line)
            img_id = rec['ID']

            src = None
            for ext in ('.jpg', '.JPG', '.jpeg', '.png'):
                cand = os.path.join(img_src, img_id + ext)
                if os.path.exists(cand):
                    src = cand
                    break
            if src is None:
                n_missing += 1
                continue
            try:
                with Image.open(src) as im:
                    img_w, img_h = im.size
            except OSError:
                n_missing += 1
                continue

            lines = []
            for ann in rec.get('gtboxes', []):
                if ann.get('tag') != 'person':
                    continue
                if ann.get('extra', {}).get('ignore', 0) == 1:
                    continue
                fbox = ann.get('fbox')
                if not fbox:
                    continue
                out = to_yolo_line(*fbox, img_w, img_h)
                if out:
                    lines.append(out)
            if not lines:
                continue

            link_or_copy(src, os.path.join(img_dir, os.path.basename(src)),
                         use_symlinks)
            with open(os.path.join(lbl_dir, img_id + '.txt'), 'w') as f:
                f.writelines(lines)
            n_images += 1
            n_boxes += len(lines)

        stats[split] = {'images': n_images, 'boxes': n_boxes, 'missing': n_missing}
        print(f'  {split}: {n_images:,} images, {n_boxes:,} boxes '
              f'({n_missing} unreadable)')

    with open(marker, 'w') as f:
        json.dump(stats, f)
    return stats


def make_yaml(root, out_path, splits, nc=1, names=None):
    """Write the data.yaml descriptor ultralytics reads."""
    doc = {'path': os.path.abspath(root), 'nc': nc, 'names': names or ['person']}
    for split in splits:
        doc[split] = f'images/{split}'
    with open(out_path, 'w') as f:
        yaml.dump(doc, f, default_flow_style=False, sort_keys=False)
    print(f'YAML saved in {out_path}')
    return out_path


# --- Sanity checks ----------------------------------------------------------

def sanity_table(yolo_root, split_frames, prw_root):
    """Compare the converted copy on disk against the original annotations.

    Returns one row per split with the number of label files written, the
    boxes they contain, the boxes read from the MATLAB files and the
    difference between the two, which is how many boxes the clipping removed.

    The function also verifies that every frame has an image that actually
    resolves, and raises RuntimeError when it does not: a converted copy with
    missing images would otherwise train on a fraction of the dataset without
    saying so.
    """
    rows = []
    for split, names in split_frames.items():
        n_files, n_boxes = count_labels(yolo_root, split)
        n_img = readable_images(os.path.join(yolo_root, 'images', split))
        expected = sum(len(load_boxes(prw_root, n)) for n in names)
        rows.append({'split': split, 'frames': len(names), 'label files': n_files,
                     'boxes on disk': n_boxes, 'boxes annotated': expected,
                     'clipped away': expected - n_boxes,
                     'images readable': n_img})
    table = pd.DataFrame(rows).set_index('split')

    short = table[(table['images readable'] != table['frames']) |
                  (table['label files'] != table['frames'])]
    if len(short):
        raise RuntimeError(
            'The converted dataset is incomplete for: ' + ', '.join(short.index) +
            '. Re-run the conversion cell above, it rebuilds whatever is missing.')
    return table.drop(columns='images readable')
