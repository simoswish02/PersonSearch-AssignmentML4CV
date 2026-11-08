"""Interactive viewers, and the static figures that stand in for them.

The assignment is explicit that points one and two are scored exclusively on
what is displayed in the notebook, and no further code will be run. An
ipywidgets viewer does not survive being saved: its output area is empty in the
stored file and only comes back when somebody executes the cell. Every viewer
here is therefore paired with a static rendering of the same thing, the static
figures are drawn first, and the viewer is an addition for whoever does run the
notebook rather than the way the results are presented.

The viewers redraw a whole figure per interaction, which is slower than
updating an artist in place but keeps the drawing code shared with the static
path, so the two can never drift apart.
"""

import numpy as np

from . import detect
from . import plots as viz


def available():
    """Whether ipywidgets can be used in this kernel."""
    try:
        import ipywidgets  # noqa: F401
        return True
    except Exception:
        return False


def _unavailable(what):
    print('ipywidgets is not available, so the %s is not shown. The static '
          'figures above carry the same content.' % what)


# --- Browsing the ranked results -------------------------------------------

def pick_examples(table, n_good=2, n_middling=2, n_bad=2):
    """Positions of a few representative queries, best to worst.

    The selection is deterministic: the highest scoring, the ones nearest the
    median, and the lowest scoring that were at least scorable. Showing only
    successes would be dishonest and showing only failures uninformative.
    """
    frame = table.dropna(subset=['ap']).sort_values('ap', ascending=False)
    if not len(frame):
        return []
    positions = list(frame.index[:n_good])
    middle = len(frame) // 2
    positions += list(frame.index[middle:middle + n_middling])
    positions += list(frame.index[-n_bad:])
    seen, unique = set(), []
    for p in positions:
        if p not in seen:
            seen.add(p)
            unique.append(int(p))
    return unique


def query_browser(prw_root, queries, records, table, default_top_k=5,
                  max_top_k=10):
    """A slider over the queries, showing the scenes their top matches came from."""
    if not available():
        return _unavailable('query browser')
    import ipywidgets as widgets
    from IPython.display import display
    import matplotlib.pyplot as plt

    ordered = table.sort_values('ap', ascending=False)
    failures = [int(i) for i in ordered.index if ordered.loc[i, 'top1'] != 1]

    def draw(rank, top_k, only_failures):
        pool = failures if (only_failures and failures) else list(ordered.index)
        position = int(pool[min(rank, len(pool) - 1)])
        row = table.loc[position]
        caption = ('query %d of %d, identity %d, camera %d, AP %.2f%%, '
                   'top-1 %s, %d gallery frames hold this person'
                   % (position, len(table), row['pid'], row['cam'],
                      row['ap'] * 100,
                      'correct' if row['top1'] == 1 else 'wrong',
                      row.get('n_gt_frames', -1)))
        fig = viz.plot_ranked_scenes(prw_root, queries, records, position,
                                     top_k=top_k, title=caption)
        plt.show()
        plt.close(fig)

    controls = widgets.interactive(
        draw,
        rank=widgets.IntSlider(min=0, max=len(table) - 1, step=1, value=0,
                               description='Query rank:',
                               style={'description_width': 'initial'},
                               continuous_update=False,
                               layout=widgets.Layout(width='70%')),
        top_k=widgets.IntSlider(min=1, max=max_top_k, step=1,
                                value=default_top_k, description='Top-K:',
                                style={'description_width': 'initial'},
                                continuous_update=False,
                                layout=widgets.Layout(width='40%')),
        only_failures=widgets.Checkbox(value=False,
                                       description='only queries whose rank 1 '
                                                   'is wrong'))
    display(controls)
    return controls


def detector_browser(prw_root, gallery, dets, adaptive=True, sort_by='missed'):
    """A slider over frames, showing what the detector got right and wrong."""
    if not available():
        return _unavailable('detector browser')
    import ipywidgets as widgets
    from IPython.display import display
    import matplotlib.pyplot as plt

    breakdown = []
    for i, (anno, det) in enumerate(zip(gallery.annotations, dets)):
        parts = detect.frame_errors(anno, det, adaptive=adaptive)
        breakdown.append((i, len(parts['missed']), len(parts['spurious']),
                          len(parts['duplicate'])))
    column = {'missed': 1, 'spurious': 2, 'duplicate': 3}[sort_by]
    ordered = [row[0] for row in sorted(breakdown, key=lambda r: -r[column])]

    def draw(rank):
        position = ordered[rank]
        anno, det = gallery.annotations[position], dets[position]
        parts = detect.frame_errors(anno, det, adaptive=adaptive)
        title = ('%s: %d annotated, %d detected, %d missed, %d duplicate, '
                 '%d spurious' % (anno['img_name'], len(anno['boxes']),
                                  len(parts['hit']), len(parts['missed']),
                                  len(parts['duplicate']),
                                  len(parts['spurious'])))
        fig = viz.plot_frame_errors(prw_root, anno, det, parts, title=title)
        plt.show()
        plt.close(fig)

    controls = widgets.interactive(
        draw,
        rank=widgets.IntSlider(min=0, max=len(ordered) - 1, step=1, value=0,
                               description='Frame, worst %s first:' % sort_by,
                               style={'description_width': 'initial'},
                               continuous_update=False,
                               layout=widgets.Layout(width='70%')))
    display(controls)
    return controls


def worst_frames(gallery, dets, kind='missed', n=6, adaptive=True):
    """The positions of the frames with the most errors of one kind."""
    scored = []
    for i, (anno, det) in enumerate(zip(gallery.annotations, dets)):
        parts = detect.frame_errors(anno, det, adaptive=adaptive)
        scored.append((len(parts[kind]), i))
    scored.sort(reverse=True)
    return [i for _, i in scored[:n]]


def hardest_queries(table, n=12, scorable_only=True):
    """The positions of the lowest scoring queries that could be scored."""
    frame = table.dropna(subset=['ap'])
    if scorable_only and 'count_gt' in frame.columns:
        frame = frame[frame['count_gt'] > 0]
    return [int(i) for i in frame.sort_values('ap').index[:n]]


def compare_similarity(table_a, table_b, label_a, label_b, n=10):
    """The queries two configurations disagree about most, as a table."""
    merged = table_a[['pid', 'cam', 'ap']].copy()
    merged.columns = ['pid', 'cam', label_a]
    merged[label_b] = np.asarray(table_b['ap'])
    merged['change'] = merged[label_b] - merged[label_a]
    ordered = merged.reindex(merged['change'].abs().sort_values(
        ascending=False).index)
    for column in (label_a, label_b, 'change'):
        ordered[column] = (ordered[column] * 100).round(2)
    return ordered.head(n)
