"""Helper code for the detector study (experiments/02_detector_study.ipynb).

Submodules
----------
dataset    : dataset location, PRW annotation reading, construction of the
             validation split, conversion of PRW and CrowdHuman into the
             layout ultralytics expects, and the sanity checks run on the
             converted copy.
experiment : credentials, the results registry and its persistence, the
             HuggingFace publishing and resume helpers, and the training,
             evaluation and profiling entry points.
plots      : matplotlib figures, one function per figure, plus the drawing
             of converted frames with their labels read back from disk.

The three modules keep the notebook itself short: every cell below section 3
is a call and a comment. Import them explicitly:

    from detector_utils import dataset as prep
    from detector_utils import experiment as exp
    from detector_utils import plots as viz

`dataset` needs numpy, pandas, scipy, PIL, PyYAML and tqdm; `experiment`
adds torch and ultralytics, and uses huggingface_hub only when a token is
available; `plots` adds matplotlib.
"""
