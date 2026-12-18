"""Helper code for the Re-ID study (experiments/03_reid_study.ipynb).

Submodules
----------
dataset            : PRW annotation reading, the crop index, the
                     reconstruction of the validation split and the hold-out
                     of its identities, the crop cache, the datasets, the
                     augmentation pipeline and the identity-balanced sampler.
model              : the PersonViT module, checkpoint loading with a report
                     rather than a shrug, the three freezing strategies and
                     the parameter counts.
personvit_backbone : vendored third-party source, the transformer itself. Not
                     written here and not reformatted; see its header for the
                     provenance and for what was changed.
losses             : the identity and triplet losses of the generic
                     baselines, written out with tensor operations.
experiment         : credentials, the results registry and its persistence,
                     the HuggingFace publishing and resume helpers, the
                     training loop, retrieval evaluation, profiling and the
                     summary tables.
leakage            : the measured overlap between PRW and Market-1501, which
                     is why this study starts from MSMT17.
plots              : matplotlib figures, one function per figure, including
                     the retrieval galleries and the failure breakdowns.

The modules keep the notebook itself short: below the dataset section every
cell is a call and a comment. Import them explicitly:

    from reid_utils import dataset as prep
    from reid_utils import model as arch
    from reid_utils import experiment as exp
    from reid_utils import leakage as leak
    from reid_utils import plots as viz

`dataset` needs numpy, pandas, scipy, PIL, albumentations and tqdm; `model`,
`losses` and `personvit_backbone` need only torch; `experiment` adds
pytorch-metric-learning and thop, and uses huggingface_hub and wandb only when
the matching secret is available; `plots` adds matplotlib, and its embedding
projection also needs scikit-learn; `leakage` needs only pandas and numpy for
its tables, and PIL for its one figure.
"""
