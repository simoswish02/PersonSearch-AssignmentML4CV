"""The ipywidgets viewers, and the choice of the examples in the figures.

A viewer works only while the notebook is running: its output is empty in the
saved file. Each one is therefore paired with a static figure, drawn by the
same plotting functions.
"""

from . import detect
from . import plots as viz


# --- Choosing the examples --------------------------------------------------

def pick_examples(table, n=2):
    """The n queries with the highest AP, then n around the median."""
    ordered = [int(i) for i in table.sort_values('ap', ascending=False).index]
    middle = len(ordered) // 2
    return ordered[:n] + ordered[middle:middle + n]


def random_queries(table, n=3, seed=42):
    """n queries drawn at random, so that the figure is not chosen by its AP."""
    import numpy as np
    picked = np.random.default_rng(seed).choice(len(table), n, replace=False)
    return [int(table.index[i]) for i in sorted(picked)]


def hardest_queries(table, n=6):
    """The n queries with the lowest AP."""
    return [int(i) for i in table.sort_values('ap').index[:n]]


def largest_losses(table, other, n=3):
    """The n queries whose AP drops the most from one pipeline to another."""
    loss = (table['ap'] - other['ap']).sort_values(ascending=False)
    return [int(i) for i in loss.index[:n]]


def worst_frames(gallery, dets, kind='missed', n=2):
    """The n frames with the most detection errors of one kind."""
    counts = [len(detect.frame_errors(anno, det)[kind])
              for anno, det in zip(gallery.annotations, dets)]
    return sorted(range(len(counts)), key=lambda i: -counts[i])[:n]


# --- The viewers ------------------------------------------------------------

def _show(draw, **controls):
    """Display a figure redrawn at every change of its controls."""
    import ipywidgets as widgets
    from IPython.display import display
    import matplotlib.pyplot as plt

    def redraw(**values):
        fig = draw(**values)
        plt.show()
        plt.close(fig)

    display(widgets.interactive(redraw, **controls))


def _slider(description, low, high, value, width='70%'):
    import ipywidgets as widgets
    return widgets.IntSlider(min=low, max=high, value=value,
                             description=description, continuous_update=False,
                             style={'description_width': 'initial'},
                             layout=widgets.Layout(width=width))


def _checkbox(description):
    import ipywidgets as widgets
    return widgets.Checkbox(value=False, description=description,
                            style={'description_width': 'initial'})


def query_browser(prw_root, queries, records, table, top_k=4, max_top_k=8):
    """Browse the queries of one pipeline, from the highest AP to the lowest."""
    ordered = [int(i) for i in table.sort_values('ap', ascending=False).index]
    failed = [i for i in ordered if not table.loc[i, 'top1']]

    def draw(query, shown, only_failed):
        pool = failed if only_failed and failed else ordered
        position = pool[min(query, len(pool) - 1)]
        return viz.plot_ranked_scenes(
            prw_root, queries, {'': records}, position, top_k=shown,
            title='Query %d, identity %d, camera %d, AP %.1f%%'
                  % (position, table.loc[position, 'pid'],
                     table.loc[position, 'cam'],
                     100 * table.loc[position, 'ap']))

    _show(draw, query=_slider('Query:', 0, len(ordered) - 1, 0),
          shown=_slider('Results:', 1, max_top_k, top_k, '40%'),
          only_failed=_checkbox('only queries with a wrong first result'))


def pipeline_browser(prw_root, queries, runs, top_k=4, max_top_k=8):
    """Browse the queries of two pipelines, one above the other.

    runs maps the name of each pipeline to its table and its rankings. The
    queries are sorted by how much AP the second pipeline loses on the first.
    """
    names = list(runs)
    first, second = (runs[name][0] for name in names)
    ordered = largest_losses(first, second, n=len(first))
    changed = [i for i in ordered
               if first.loc[i, 'top1'] != second.loc[i, 'top1']]

    def draw(query, shown, only_different):
        pool = changed if only_different and changed else ordered
        position = pool[min(query, len(pool) - 1)]
        labels = ['%s, AP %.1f%%' % (name, 100 * runs[name][0].loc[position, 'ap'])
                  for name in names]
        return viz.plot_ranked_scenes(
            prw_root, queries,
            {label: runs[name][1] for label, name in zip(labels, names)},
            position, top_k=shown,
            title='Query %d, identity %d, camera %d'
                  % (position, first.loc[position, 'pid'],
                     first.loc[position, 'cam']))

    _show(draw, query=_slider('Query:', 0, len(ordered) - 1, 0),
          shown=_slider('Results:', 1, max_top_k, top_k, '40%'),
          only_different=_checkbox('only queries with a different top-1'))


def detector_browser(prw_root, gallery, dets):
    """Browse the frames, from the one with the most missed people."""
    ordered = worst_frames(gallery, dets, n=len(dets))

    def draw(frame):
        position = ordered[frame]
        return viz.plot_frame_errors(prw_root, gallery.annotations[position],
                                     dets[position])

    _show(draw, frame=_slider('Frame:', 0, len(ordered) - 1, 0))
