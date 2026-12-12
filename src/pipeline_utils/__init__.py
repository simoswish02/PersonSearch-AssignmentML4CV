"""Helper code for the person search pipeline (main.ipynb).

Submodules
----------
protocol   : the objects the provided evaluator expects, and the official and
             the validation query sets.
detect     : running the detector once at a low confidence; detection metrics
             against the ground truth; the per-frame error breakdown behind the
             qualitative figures.
embed      : cropping detections and embedding them in batches that cross frame
             boundaries, with the evaluation transform of the Re-ID study.
cache      : the content-addressed store of the predictions, local first and on
             the HuggingFace Hub second.
stages     : the stages of a pipeline, read from the store or computed.
search     : composing the two stages, sweeping the confidence on validation,
             the perfect stages, the rankings the evaluator does not return,
             and the cause of every wrong first result.
ablation   : the system with one stage replaced, scored once and stored, and
             the paired comparison of the variants.
registries : the results registries published by the two studies.
cost       : parameters, operations and time per frame of a pipeline.
experiment : credentials, the trained checkpoints and the results registry.
plots      : matplotlib figures, one function per figure.
interactive: the ipywidgets viewers, and the choice of the examples shown.

Import them explicitly, the way the other three notebooks do:

    from pipeline_utils import protocol as proto
    from pipeline_utils import detect as det
    from pipeline_utils import embed as emb
    from pipeline_utils import cache
    from pipeline_utils import search
    from pipeline_utils import stages
    from pipeline_utils import ablation
    from pipeline_utils import registries
    from pipeline_utils import cost
    from pipeline_utils import experiment as exp
    from pipeline_utils import plots as viz
    from pipeline_utils import interactive as ui

The package depends on reid_utils, which must be importable alongside it: the
annotations are read with reid_utils.dataset, the model is built with
reid_utils.model on its vendored backbone, and the palette comes from
reid_utils.plots.

Dependency footprint. protocol, cache, search, ablation, registries and plots
need numpy, pandas, scipy, scikit-learn, PIL, matplotlib, tqdm and
huggingface_hub, and nothing else; detect and embed additionally need torch,
torchvision, albumentations and ultralytics, but only inside the functions that
actually run a model, so a cached run on a machine with none of them installed
still imports and executes everything.
interactive needs ipywidgets.
"""
