"""Helper code for the person search pipeline (04.PersonSearch_Pipeline.ipynb).

Submodules
----------
protocol   : the objects the provided evaluator expects, the official and the
             validation query sets, the measured reading of the evaluator's
             unguarded paths, and the identity that lets any similarity be
             scored by the evaluator without editing it.
detect     : running the detector once at a permissive operating point, and
             reconstructing every other operating point from what was stored;
             detection metrics against the ground truth; the per-frame error
             breakdown behind the qualitative figures.
embed      : cropping detections and embedding them in batches that cross frame
             boundaries, with the evaluation transform of the Re-ID study.
cache      : the content-addressed store that makes the second execution mode
             possible, local first and on the HuggingFace Hub second.
search     : composing the two stages, sweeping the operating point on
             validation, the oracles, re-ranking, and the ranked lists the
             evaluator does not return.
experiment : credentials, the two selected checkpoints, the results registry
             and the runtime budget.
plots      : matplotlib figures, one function per figure.
interactive: the ipywidgets viewers, and the static figures that stand in for
             them in a saved notebook.

Import them explicitly, the way the other three notebooks do:

    from pipeline_utils import protocol as proto
    from pipeline_utils import detect as det
    from pipeline_utils import embed as emb
    from pipeline_utils import cache
    from pipeline_utils import search
    from pipeline_utils import experiment as exp
    from pipeline_utils import plots as viz
    from pipeline_utils import interactive as ui

The package depends on reid_utils, which must be importable alongside it: the
annotations are read with reid_utils.dataset, the model is built with
reid_utils.model on its vendored backbone, and the palette and the re-ranking
come from reid_utils as well.

Dependency footprint. protocol, cache, search and plots need numpy, pandas,
scipy, scikit-learn, PIL, matplotlib and tqdm, and nothing else; detect and
embed additionally need torch, torchvision, albumentations and ultralytics, but
only inside the functions that actually run a model, so a cached run on a
machine with none of them installed still imports and executes everything.
interactive needs ipywidgets, and says so instead of failing when it is absent.
"""
