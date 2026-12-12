"""Measuring the overlap between PRW and Market-1501.

The question this answers is whether a checkpoint fine-tuned on Market-1501 is
a legitimate starting point for a model that will be evaluated on PRW. The
literature settles it on its own: the readme shipped inside PRW says the two
datasets have the same origin, the authors' project page says PRW is annotated
from the same video as Market-1501, and the PRW paper says a pedestrian is
given an identity when that person already exists in Market-1501. The last of
those means the identity sets are the same people under different numbers, not
different people, which is the opposite of how the sentence about identities
not corresponding is usually read.

What this module adds is a measurement from the files themselves, which needs
no trust in anybody's reading. Both datasets name their images after the camera,
the segment and the frame index of the video they came from, so the frames one
dataset sampled can be intersected with the frames the other sampled. Where the
two sets meet, the same pixels are in both datasets.

Only file names are needed for the counts. Images are read once, for the figure
that shows a colliding frame beside the crops Market-1501 took from it.
"""

import os
import re

import numpy as np
import pandas as pd

from .dataset import load_annotation, parse_frame_name

# Market-1501 names a crop identity_camera_sequence_frame_box, for example
# 0001_c1s1_001051_00.jpg: identity 1, camera 1, segment 1, frame 1051 of that
# segment at 25 frames per second, first of the boxes the detector found there.
# PRW names a frame c1s1_000151.jpg with the same three leading fields.
MARKET_NAME = re.compile(r'^(-?\d+)_c(\d+)s(\d+)_(\d+)_(\d+)\.jpg$')

# The subdirectories of a Market-1501 distribution, and whether the crops in
# them carried identity supervision during training.
MARKET_SUBSETS = {'bounding_box_train': 'train',
                  'bounding_box_test': 'gallery',
                  'query': 'query'}

MARKET_MARKERS = ['bounding_box_train', 'bounding_box_test', 'query']


def parse_market_name(name):
    """Decode a Market-1501 crop name, or return None when it is not one."""
    match = MARKET_NAME.match(os.path.basename(name))
    if not match:
        return None
    pid, cam, seq, frame, box = (int(g) for g in match.groups())
    return {'pid': pid, 'cam': cam, 'seq': seq, 'fidx': frame, 'box': box}


def build_market_index(market_root):
    """List every Market-1501 crop with the video frame it was cut from.

    The distractor and junk identities, numbered -1 and 0, are kept and
    labelled, because they are still pixels from the same video even though
    they carry no identity supervision.
    """
    rows = []
    for folder, subset in MARKET_SUBSETS.items():
        directory = os.path.join(market_root, folder)
        if not os.path.isdir(directory):
            continue
        for name in sorted(os.listdir(directory)):
            fields = parse_market_name(name)
            if fields is None:
                continue
            fields['subset'] = subset
            fields['crop'] = name
            fields['frame'] = 'c%ds%d_%06d' % (fields['cam'], fields['seq'],
                                               fields['fidx'])
            fields['supervised'] = subset == 'train' and fields['pid'] > 0
            rows.append(fields)
    return pd.DataFrame(rows)


def build_prw_frame_index(split_frames):
    """List every PRW frame with its camera, segment and position.

    split_frames maps a split name to its list of frame names, so the result
    carries which split each frame belongs to.
    """
    rows = []
    for split, names in split_frames.items():
        for name in names:
            cam, seq, fidx = parse_frame_name(name)
            rows.append({'frame': name, 'cam': cam, 'seq': seq, 'fidx': fidx,
                         'split': split})
    return pd.DataFrame(rows)


def sampling_grid(index):
    """Describe how each segment was sampled: extent, spacing, regularity.

    Both datasets count frames of the same 25 frames per second video, so the
    index of a frame means the same thing in each and the two can be compared
    directly. This table is the check that the indices really do behave like
    positions in one long recording: the segments should span tens of
    thousands of frames and advance in a regular step, which is what a fixed
    sampling rate looks like. The step does not have to agree between the two
    datasets, and the phase does not have to be constant within a segment;
    what matters is only that the numbers are commensurable, so that an equal
    pair of indices means one frame rather than a coincidence.
    """
    rows = []
    for (cam, seq), part in index.groupby(['cam', 'seq']):
        idx = np.sort(part['fidx'].unique())
        steps = np.diff(idx)
        modal = int(np.bincount(steps).argmax()) if len(steps) else 0
        rows.append({'segment': 'c%ds%d' % (cam, seq),
                     'frames': len(idx),
                     'first': int(idx[0]), 'last': int(idx[-1]),
                     'commonest step': modal,
                     'steps at that value (%)':
                         round(100.0 * float(np.mean(steps == modal)), 1)
                         if len(steps) else 0.0,
                     'median step': int(np.median(steps)) if len(steps) else 0})
    return pd.DataFrame(rows).set_index('segment')


def frame_collisions(market_index, prw_index):
    """Count the frames, and the crops, the two datasets share.

    A collision is one video frame that PRW annotated and that Market-1501 also
    cut at least one crop out of. The row that matters is the one pairing
    Market-1501's supervised training crops with PRW's test frames: those are
    crops a model was trained on with identity labels, taken from the very
    frames the model is later asked to search.
    """
    market_frames = set(market_index['frame'])
    prw_frames = set(prw_index['frame'])
    shared = market_frames & prw_frames

    rows = []
    for split, part in prw_index.groupby('split'):
        frames = set(part['frame'])
        hit = frames & shared
        crops = market_index[market_index['frame'].isin(hit)]
        rows.append({'PRW split': split,
                     'PRW frames': len(frames),
                     'also a Market-1501 source frame': len(hit),
                     'share (%)': round(100.0 * len(hit) / max(1, len(frames)), 1),
                     'Market-1501 crops from them': len(crops),
                     'of those, supervised training crops':
                         int(crops['supervised'].sum())})
    return pd.DataFrame(rows).set_index('PRW split')


def segment_overlap(market_index, prw_index):
    """Break the collisions down by camera and segment."""
    rows = []
    segments = sorted(set(zip(prw_index['cam'], prw_index['seq'])) |
                      set(zip(market_index['cam'], market_index['seq'])))
    for cam, seq in segments:
        prw_part = prw_index[(prw_index['cam'] == cam) &
                             (prw_index['seq'] == seq)]
        mk_part = market_index[(market_index['cam'] == cam) &
                               (market_index['seq'] == seq)]
        shared = set(prw_part['fidx']) & set(mk_part['fidx'])
        rows.append({'segment': 'c%ds%d' % (cam, seq),
                     'PRW frames': len(prw_part),
                     'Market-1501 frames': mk_part['fidx'].nunique(),
                     'shared frames': len(shared),
                     'Market-1501 crops there':
                         int(mk_part['fidx'].isin(shared).sum())})
    return pd.DataFrame(rows).set_index('segment')


def identity_reach(market_index, prw_index, prw_crop_index):
    """How far Market-1501's supervised identities reach into PRW.

    For every PRW identity, count how many of the frames it appears in are also
    Market-1501 source frames, and how many of the Market-1501 crops taken from
    those frames carried identity supervision. It does not prove that a given
    PRW identity is a given Market-1501 identity, which no public mapping
    provides, but it bounds how much of PRW a supervised Market-1501 model has
    already been shown.
    """
    shared = set(market_index['frame']) & set(prw_index['frame'])
    supervised = set(market_index[market_index['supervised']]['frame'])
    labelled = prw_crop_index[prw_crop_index['pid'] > 0]
    rows = []
    for pid, part in labelled.groupby('pid'):
        frames = set(part['frame'])
        rows.append({'pid': int(pid), 'frames': len(frames),
                     'shared with Market-1501': len(frames & shared),
                     'in a supervised Market-1501 frame':
                         len(frames & supervised)})
    table = pd.DataFrame(rows).set_index('pid')
    table['reach (%)'] = (100.0 * table['in a supervised Market-1501 frame'] /
                          table['frames']).round(1)
    return table


def collision_examples(market_index, prw_index, split='test', minimum=3):
    """Pick colliding frames worth showing, busiest first."""
    part = prw_index[prw_index['split'] == split]
    counts = (market_index[market_index['frame'].isin(set(part['frame']))]
              .groupby('frame').size().sort_values(ascending=False))
    return [f for f, n in counts.items() if n >= minimum]


def plot_collision(prw_root, market_root, frame_name, market_index,
                   max_crops=6):
    """Show one PRW frame beside the Market-1501 crops taken from it.

    This is the whole argument in one picture: the annotated PRW frame on the
    left, and on the right the crops that Market-1501 distributes, each labelled
    with the identity it was given there and the subset it belongs to.
    """
    import matplotlib.pyplot as plt
    from matplotlib import patches
    from PIL import Image

    from .plots import PALETTE, _INK

    crops = market_index[market_index['frame'] == frame_name].head(max_crops)
    columns = 1 + max(1, len(crops))
    fig = plt.figure(figsize=(6 + 1.5 * len(crops), 5.5))
    grid = fig.add_gridspec(1, columns, width_ratios=[4] + [1] * (columns - 1))

    ax = fig.add_subplot(grid[0, 0])
    with Image.open(os.path.join(prw_root, 'frames',
                                 frame_name + '.jpg')) as im:
        ax.imshow(im.convert('RGB'))
    for box in load_annotation(prw_root, frame_name):
        pid = int(box[0])
        colour = PALETTE[1] if pid > 0 else PALETTE[3]
        ax.add_patch(patches.Rectangle((box[1], box[2]), box[3], box[4],
                                       linewidth=1.6, edgecolor=colour,
                                       facecolor='none'))
        ax.text(box[1], box[2] - 6, 'PRW %d' % pid if pid > 0 else 'PRW n/a',
                fontsize=7, color=colour)
    ax.set_title('PRW frame %s' % frame_name, fontsize=10, color=_INK)
    ax.axis('off')

    for i, row in enumerate(crops.itertuples()):
        cell = fig.add_subplot(grid[0, i + 1])
        folder = next(k for k, v in MARKET_SUBSETS.items() if v == row.subset)
        with Image.open(os.path.join(market_root, folder, row.crop)) as im:
            cell.imshow(im.convert('RGB'))
        cell.set_title('Market %d\n%s' % (row.pid, row.subset), fontsize=8,
                       color=_INK)
        cell.axis('off')

    fig.suptitle('The same video frame in both datasets', fontsize=12)
    fig.tight_layout()
    return fig


def zero_shot_gap(results, keys=('duke', 'market1501', 'msmt', 'occ_duke')):
    """Restate the zero-shot results as evidence, largest first.

    MSMT17 is the larger and more varied source domain, with roughly four times
    the identities and four times the images of Market-1501, and it is the
    stronger starting point almost everywhere in the literature. If Market-1501
    nevertheless transfers to PRW far better than MSMT17 does, the explanation
    is not domain proximity.
    """
    rows = []
    for key in keys:
        entry = results.get(key)
        if entry:
            rows.append({'source domain': key,
                         'zero-shot mAP (%)': round(entry['mAP'] * 100, 2),
                         'zero-shot Rank-1 (%)':
                             round(entry['rank1'] * 100, 2)})
    table = pd.DataFrame(rows).set_index('source domain')
    return table.sort_values('zero-shot mAP (%)', ascending=False)
