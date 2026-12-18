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
