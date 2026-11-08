# Person Search Pipeline, file: 04.PersonSearch_Pipeline.ipynb

![Person Search Example 1](assets/PersonSearch.png)
![Person Search Example 2](assets/PersonSearch2.png)
![Person Search Example 3](assets/PersonSearch3.png)
![Person Search Example 4](assets/PersonSearch4.png)

## Overview

The final deliverable: the notebook that composes the two trained stages into an end-to-end
**person search** system on **PRW** and reports the two numbers the assignment grades, mAP and
top-1 accuracy, under the provided `eval_search_prw`.

- **Stage one** is the fine-tuned **YOLO26** detector selected in `02.Detector_Training.ipynb`.
- **Stage two** is the fine-tuned **PersonViT** (ViT-Base, last six blocks, TripletMarginLoss,
  MSMT17 source) selected in `03.ReIdentificator_Training.ipynb`, producing L2-normalised
  768-dimensional embeddings ranked by cosine similarity.
- The evaluator is the **provided** `eval_function.py`, vendored beside the notebook, checked
  against the course repository at run time and used unaltered.

What the notebook adds beyond running the two stages back to back:

- a **grid search** over the detector's confidence and suppression thresholds, and over the
  inference-time settings of the Re-ID stage, decided entirely on the validation split;
- an **error budget** that separates the loss caused by imperfect boxes from the loss caused by
  imperfect ranking, using a detector oracle and a Re-ID oracle on the same protocol;
- **per-query average precisions** obtained from the provided evaluator itself, which makes the
  average precision distribution, the CMC curve, the failure taxonomy, the paired confidence
  intervals and the evaluation of k-reciprocal re-ranking all possible without editing it;
- **static and interactive** qualitative results, ranked matches and detector errors alike.

## Documentation

The four notebooks are self-documenting: each interleaves prose with the code it describes and
carries its executed output. The exploratory analysis of the dataset is
[`01.PRW_Dataset_EDA.ipynb`](01.PRW_Dataset_EDA.ipynb), the two training studies are
[`02.Detector_Training.ipynb`](02.Detector_Training.ipynb) and
[`03.ReIdentificator_Training.ipynb`](03.ReIdentificator_Training.ipynb), and
[`04.PersonSearch_Pipeline.ipynb`](04.PersonSearch_Pipeline.ipynb) is the `main.ipynb` the
assignment asks for; its first cell carries the student identifier, name and institutional
address. This README collects the experimental design and the results of all four.

## Requirements

### Platform

Two execution modes, and the notebook prints which one it is in.

| Mode | Where | What it needs | Time |
|---|---|---|---|
| inference | Kaggle or Colab, one GPU | the two checkpoints, ultralytics, torch, a HuggingFace token to publish | about 2 hours |
| cached | any machine, processor only | nothing but the tier 1 packages below; the predictions are downloaded | under 10 minutes |

The cached mode is not an approximation. The stored artefacts are the outputs of the models, so
the numbers and the figures are identical, not similar. Reading them needs no credentials,
because the repository is public; only publishing new ones needs a token.

### Dependencies

See [`requirements.txt`](requirements.txt), which is split into three tiers:
what every notebook always needs, what running the models adds, and what reproducing the two
training studies from scratch adds. The first cell of the notebook installs the first two tiers.

**No repository is cloned.** The PersonViT backbone is vendored as a single file in
`reid_utils/personvit_backbone.py` with a provenance header, and the model is rebuilt
on top of it in about fifty lines, because section 5 of the assignment instructions penalises cloning whole
repositories.

### Input Datasets and Models

| Resource | Where it comes from |
|---|---|
| PRW dataset | `kagglehub`, or the Kaggle input folders, or a local `prw_data/`; located by search |
| Detector, 640 px | `simoswish/prw-person-search`, `detector/large_full_ft.pt` |
| Detector, 1280 px | `simoswish/prw-person-search`, `detector/detector_best.pt` |
| Re-ID model | `simoswish/prw-person-search`, `reid/vit_base_lastk_triplet.pth` |
| Cached predictions | `simoswish/prw-person-search`, `pipeline/` |
| Evaluator | vendored as `eval_function.py`, verified against the course repository |

## Notebook Structure

| Section | Description |
|---|---|
| 1 - Introduction | What is being composed, what is selected where, the two execution modes |
| 2 - Preliminaries Operations | Installation, helper modules, the evaluator's integrity check, configuration, credentials, dataset |
| 3 - The Search Protocol | The objects the evaluator expects, the annotation reader, the official and validation query sets, a measured reading of the evaluator, and the identity that yields per-query scores |
| 4 - Stage One, Detection | One permissive pass, the nesting proof and its empirical check, detection quality, the confidence floor |
| 5 - Stage Two, Re-Identification | The model and its preprocessing, embedding once, the cost of half precision, box padding and flip |
| 6 - Selecting the Operating Point | The end-to-end grid, choosing the detector, the strict validation check, re-ranking, the frozen configuration |
| 7 - Test Set Evaluation | The official mAP and top-1, the per-query verification, re-ranking, a post-hoc sensitivity grid, the literature comparison |
| 8 - Where the Error Lives | The error budget with two oracles, the failure taxonomy, stratified accuracy, the embedding space |
| 9 - Qualitative Results | Static ranked matches, the interactive browser, detector errors, the hardest queries |
| 10 - Cost and Scalability | The runtime budget, mAP against gallery size |
| 11 - Conclusions | Summary, findings, limitations |

Helper code lives in [`pipeline_utils/`](pipeline_utils/) (`protocol.py`,
`detect.py`, `embed.py`, `cache.py`, `search.py`, `stages.py`, `experiment.py`, `plots.py`,
`interactive.py`), found next to the notebook, then among the Kaggle inputs, then downloaded from
this repository, exactly as the other three notebooks find theirs.

## Outputs

Locally, under `pipeline_results/`: `operating_point.json` (the frozen configuration),
`pipeline_results.json` (the registry), `grid_*.csv`, `test_per_query.csv`, `gallery_sweep.csv`.

On the Hub, under `simoswish/prw-person-search/pipeline/`: the detections and the embeddings, one
compressed `.npz` per artefact, named by a hash of the configuration that produced it, plus
`manifest.json` explaining what each hash means and `results.json`.

The cache is **content addressed**: the manifest of an artefact records the checkpoint, the input
size, the thresholds, the split, the padding and the code version, and its hash is the file name.
Changing any of them addresses a different file, so a stale artefact can never be silently reused.

## Key Results

Executed end to end on a Kaggle T4 in 114 minutes: 54 of 54 code cells in order, no errors, every
cell carrying output. Every figure below comes from the provided `eval_search_prw`, unaltered, on
the official 2,057-query PRW test protocol with `ignore_cam_id = True`.

### The operating point, chosen on validation

| Setting | Value | Chosen by |
|---|---|---|
| Detector | YOLO26-Large at 640 px | tied with the 1280 px model, so the cheaper one ships |
| Re-ID | PersonViT ViT-Base, last 6 blocks, triplet, MSMT17 | notebook 03 |
| Confidence | 0.05 | the grid of section 6 |
| Extra suppression IoU | 0.70 | the grid, though the whole axis is worth under 0.4 pp |
| Box padding | 10% | the sweep of section 5 |
| Flip averaging | on, both sides | the same sweep |

Validation mAP 92.98%, top-1 97.34%.

The 1280 px detector reached 93.32% on validation, ahead by 0.35 pp with a 95% paired interval of
[-0.09, +0.78] that straddles zero. The two are therefore indistinguishable on this data, and the
notebook breaks the tie on cost rather than on the argmax: 44.9 ms per frame against 105.3. On the
test split that choice turned out to cost 0.06 pp of mAP and to *gain* 0.24 pp of top-1, for 2.4x
the speed.

### The test split

| Run | mAP (%) | Top-1 (%) | What it is |
|---|---:|---:|---|
| **the pipeline** | **74.57** | **91.25** | the delivered system |
| the pipeline, re-ranked | 75.02 | 89.74 | k-reciprocal, reported as an extension |
| perfect detection | 77.84 | 93.78 | ground truth boxes, PersonViT ranking |
| perfect re-identification | 98.72 | 100.00 | detector boxes, oracle ranking |

**Findings:**

- **The second stage is the bottleneck, by an order of magnitude.** Perfect boxes would add
  3.28 pp; perfect ranking would add 24.15 pp. Neither training study could have shown this: the
  detector reaches 96.61 test mAP@0.5 and the Re-ID model 77.53 test mAP, and comparing those two
  numbers suggests the opposite.
- **The error budget is internally consistent.** Running the delivered Re-ID model against ground
  truth boxes on the test split gives 77.84 mAP, against the 77.53 notebook 03 measured on test
  crops. Nothing is being lost unaccounted for.
- **The detector is close to saturated.** At the selected confidence it recovers 98.66% of the
  annotated pedestrians in 4.45 boxes per frame, and **no query at all** falls into the "never
  detected" class: 91.2% are correct at rank 1, 6.7% are found within the top ten, and 2.0% are
  outranked by distractors.
- **YOLO26 is natively end-to-end, so one of the two detector knobs does not exist.** The notebook
  proves the nesting property that lets one detection pass reconstruct the whole grid, then checks
  it against a fresh detector run: 37 of 50 frames match and the reconstruction does not reproduce
  what the detector returns, because the model applies no non-maximum suppression and the `iou`
  argument does nothing. The suppression axis was swept anyway, as an extra pass on an
  already-deduplicated output, and measured at **0.38 pp** across the entire grid. Confidence is
  the only detector setting that matters, and it matters a great deal: validation mAP falls from
  92.9% at confidence 0.05 to 30.2% at 0.90.
- **Validation ranked well and predicted nothing.** Recomputing the confidence sweep on the test
  split after the fact puts the best cell at 0.10 with 74.60 mAP, so selecting on validation cost
  **0.03 pp**. The same validation split reads 18.4 points higher than the test split in absolute
  terms.
- **Re-ranking is worth far less here than on crops.** The Re-ID study measured +5.01 pp on
  curated test crops; on the full pipeline it is +0.45 pp (95% interval [+0.18, +0.74], separated)
  and costs 1.51 pp of top-1. The gallery is detector output, roughly one box per frame of which
  is not a person, and k-reciprocal neighbourhoods polluted by such boxes carry less information.

### Against the literature

| Method | Kind | mAP (%) | Top-1 (%) | Reference |
|---|---|---:|---:|---|
| **This pipeline** | two-stage | **74.6** | **91.3** | this notebook |
| COAT | end-to-end | 53.3 | 87.4 | Yu et al., CVPR 2022 |
| AGWF | end-to-end | 53.3 | 87.7 | Han et al., ICCV 2021 |
| IGPN | two-stage | 47.2 | 87.0 | Dong et al., CVPR 2020 |
| SeqNet | end-to-end | 46.7 | 83.4 | Li and Miao, AAAI 2021 |
| AlignPS | end-to-end | 45.9 | 81.9 | Yan et al., CVPR 2021 |
| OIM | end-to-end | 21.3 | 49.9 | Xiao et al., CVPR 2017 |
| DPM + IDE | two-stage | 20.5 | 48.3 | Zheng et al., CVPR 2017 (PRW paper) |

Published figures transcribed from Table 4 of Yu et al., CVPR 2022. **The comparison is
indicative, not like for like, and all three differences favour this pipeline**: the provided
evaluator scales average precision by detection recall and relaxes its IoU threshold for small
boxes, where published numbers use the standard PRW protocol; the Re-ID stage here was trained on
crops cut from ground truth boxes, a cleaner signal than an end-to-end method ever sees; and a
two-stage pipeline pays twice the compute for a re-identification model that never had to
compromise with a detection loss, which is why two-stage methods already sit high in the published
table.

### Cost

| Stage | Per unit | Over the test split |
|---|---:|---:|
| Detection, per frame | 44.9 ms | 4.6 min |
| Re-identification, per crop | 12.8 ms | 7.7 min |
| The provided evaluator, per query | 141.7 ms | 4.9 min |

Published cache: 124 MB. The evaluator costs as much as the detector does, cannot be changed, and
is called once per configuration.

## Reproducibility

A global seed of 42 is applied to Python, NumPy and PyTorch. Selection happens on the 571
validation frames both stages already held out, and the test split is read once, after section 6
prints the frozen operating point; section 7 then recomputes the grid on the test split **after
the fact**, purely to report what selecting on validation cost.

Five claims the notebook checks rather than asserts, each printing its verdict. Four passed and
one failed, which is the point of checking:

1. **failed, informatively.** Suppressing the stored boxes offline does *not* reproduce a fresh
   detector run: 37 of 50 frames match, and YOLO26 applies no suppression to reproduce. This is
   the finding above, not a defect.
2. **passed.** The mean of the 2,057 per-query average precisions equals the mAP the batched
   evaluator returns to 1.77e-09, which is what licenses every per-query figure in sections 8
   and 9.
3. **passed.** The mirror that produces the ranked lists reproduces the official per-query scores
   to 1.11e-16 over 200 sampled queries.
4. **passed.** Storing the embeddings in half precision changes the validation mAP by less than
   0.005 pp.
5. **passed.** The NumPy k-reciprocal re-ranking agrees exactly with the torch implementation the
   Re-ID study published its +5.01 pp with.

## Estimated Runtime

Measured on one Kaggle T4: **114 minutes** end to end against a warm cache, of which the post-hoc
confidence sweep of section 7 is 34 and the gallery-size sweep of section 10 is 27. A first run,
with nothing cached, costs about an hour more for the detection and embedding passes.

Most of the time is the provided evaluator, which is a pure Python double loop over queries and
gallery frames, costs 4.9 minutes per call on this gallery, is called once per configuration, and
cannot be changed.

A cached run needs no accelerator, no ultralytics and no PyTorch, and reproduces every number and
figure below section 6 from the 124 MB of published artefacts.

---
# Detector Training, file: 02.Detector_Training.ipynb

> **The results below come from the rewritten notebook.** The earlier version used the PRW test
> split as YOLO's validation set, so early stopping, checkpoint selection and the phase winners
> were all decided on the images the numbers were then reported on. The notebook now carves a real
> validation split out of the training frames and reads the test split exactly once, at the end,
> so validation and test figures are reported separately below.


## Overview

This notebook presents a structured ablation study on the transferability of **YOLO26** to pedestrian detection on the **PRW** (Person Re-identification in the Wild) dataset.
It constitutes the **detection stage** of a two-stage person search pipeline, where high recall is a primary design objective since any missed detection propagates as an unrecoverable error to the downstream Re-ID module.

The study evaluates the impact of:
- CrowdHuman intermediate pre-training vs. direct COCO initialisation
- Full fine-tuning vs. partial fine-tuning (frozen backbone layers 0-9), at an identical budget
- Model scale: YOLO26-Small vs. YOLO26-Large
- Input resolution: 640 vs. 960 vs. 1280 px, first at inference only and then with a retrain

## Requirements

### Platform

The notebook was developed and executed on **Kaggle** with a **dual NVIDIA T4 GPU** configuration (16 GB VRAM each). Multi-GPU training is enabled by default via `cfg.use_multi_gpu = True`.
To run on a single GPU or CPU, set this flag to `False` in the `Config` class.

### Dependencies

All required packages are installed in the first cell:
- ultralytics (pinned), huggingface_hub, wandb, scipy, pandas, tqdm, pyyaml


### Input Datasets

Before running the notebook, add the following two datasets as input sources in the Kaggle session (Notebook -> Input -> Add Input):

| Dataset | Kaggle URL | Version |
|---|---|---|
| CrowdHuman | https://www.kaggle.com/datasets/leducnhuan/crowdhuman | 1 |
| PRW -- Person Re-identification in the Wild | https://www.kaggle.com/datasets/edoardomerli/prw-person-re-identification-in-the-wild | 1 |

The dataset paths are pre-configured in the `Config` class and match the default Kaggle mount locations. No manual path editing is required.

## Notebook Structure

| Phase | Description |
|---|---|
| 0 - Baseline | YOLO26-Small COCO zero-shot eval on PRW |
| 1 - CrowdHuman Pre-training | Fine-tune Small on CrowdHuman, then eval on PRW |
| 2 - Strategy Comparison | Full FT vs. Partial FT (freeze backbone layers 0-9), identical budget |
| 3 - Scale-up | Best strategy applied to YOLO26-Large |
| 4 - Resolution Sweep | Every trained model re-evaluated at 640, 960 and 1280 px |
| 5 - High-Resolution Fine-tuning | The winner retrained at the best input size |
| Final | Cross-model comparison on validation, then one pass over the held-out test split |

### Validation split

PRW ships no validation index: `frame_train.mat` merges the official train and validation splits.
The notebook rebuilds one by holding out the last 10% of each (camera, segment) by frame index,
which gives 5,133 training and 571 validation frames against the official 5,134 and 570. The
blocks are contiguous rather than randomly drawn, because identity tracks run up to 28
consecutive annotated frames and a random split would put near-duplicates on both sides.

### Tokens and tracking

Training curves go to Weights and Biases, with TensorBoard as an offline fallback, and every
checkpoint is published to a HuggingFace model repository under `detector/`. Both are optional.
To enable them on Kaggle, create a HuggingFace token with the **Write** role and copy the W&B key
from `wandb.ai/authorize`, then add them in the notebook editor under **Add-ons -> Secrets** as
`HF_TOKEN` and `WANDB_API_KEY`, ticking *Attach to notebook* for each, and set **Internet** to on
and **Accelerator** to **GPU T4 x2**.

Publishing to the Hub is also what lets the study span more than one session: a full run exceeds
the twelve-hour Kaggle limit, so each phase looks for its checkpoint locally, then on the Hub, and
trains only if neither has it. Running the notebook again resumes instead of starting over.

## Outputs

All results are saved under `/kaggle/working/yolo_ablation/`:
- `all_results.json` -- incremental results registry, persisted after each run
- `validation_results.csv` and `test_results.csv` -- summary tables sorted by mAP@0.5
- `detector_best.json` -- which run was selected and where it was published

Model checkpoints are saved under `/kaggle/working/runs/detect/prw-detector-yolo26/{run_name}/weights/`
and published to the HuggingFace repository under `detector/{run_name}.pt`, with the selected one
also copied to `detector/detector_best.pt`.

The helper code lives in `training_utils/` (`dataset.py` for the data preparation,
`experiment.py` for training, evaluation and publishing, `plots.py` for the figures). The notebook
finds it next to itself, then among the Kaggle inputs, and downloads it from this repository only
as a last resort, so uploading the single `.ipynb` to Kaggle still works.

## Key Results

Selection was done on the validation split; the test split was read once, at the end.

| Model | Strategy | Input | val mAP@0.5 | val Recall | test mAP@0.5 | test Recall | Params (M) | Latency (ms) |
|---|---|---|---|---|---|---|---|---|
| YOLO26-Large | Full FT | 1280 | **94.37** | **94.52** | **96.87** | **91.65** | 26.2 | 103.1 |
| YOLO26-Large | Full FT | 640 | 92.49 | 92.91 | 96.61 | 91.63 | 26.2 | 26.0 |
| YOLO26-Small | Full FT | 640 | 90.52 | 91.56 | 95.75 | 90.46 | 9.9 | 7.0 |
| YOLO26-Small | Partial FT | 640 | 89.03 | 92.05 | -- | -- | 9.9 | 7.2 |
| YOLO26-Small | Zero-shot (CH) | 640 | 79.23 | 82.08 | -- | -- | 9.9 | 7.4 |
| YOLO26-Small | Zero-shot (COCO) | 640 | 74.14 | 77.22 | 86.28 | 79.41 | 10.0 | 6.0 |

Fine-tuning on PRW is by far the largest effect: more than sixteen points of validation mAP@0.5 at
the same cost. CrowdHuman pre-training adds five points before fine-tuning, freezing the backbone
costs 1.49 points at an identical budget, and the scale-up adds 1.97 points for 3.7x the latency.

Evaluating a model trained at 640 px on larger inputs *lowers* mAP (92.49 -> 89.53 at 1280 px for
the Large model) while recall peaks at 960 px, which is a train and test scale mismatch rather
than a limit of the resolution: retraining at 1280 px gives the best validation figures of the
study. On the test split, though, that retrain is worth only +0.26 mAP and +0.02 recall over the
640 px model at four times the latency, so **YOLO26-Large at 640 px** is the operating point
recommended for the pipeline.

## Reproducibility

A global seed (42) is applied to Python, NumPy, PyTorch, and CUDA. All training cells are idempotent: if a valid checkpoint already exists, training is skipped and the existing weights are used.
Results can be fully regenerated from saved checkpoints without re-running any training phase.

## Estimated Runtime

Full end-to-end execution (dataset conversion, all training phases, evaluation, and plotting) takes approximately **8-10 hours** on a Kaggle dual T4 session, depending on dataset I/O speed and early stopping behaviour.

# Re-ID Training, file: 03.ReIdentificator_Training.ipynb


## Overview


This notebook presents a structured ablation study on the fine-tuning of **PersonViT** for person re-identification on the **Person Re-identification in the Wild** (PRW) dataset.
It constitutes the **Re-ID stage** of a two-stage person search pipeline, where the input is a set of pedestrian crops produced by the upstream YOLO26 detector and the output is an L2-normalised embedding used for cosine-similarity gallery retrieval.

The study follows a **small-first, scale-up** design: the full ablation over fine-tuning strategies and loss functions is conducted on the lightweight **ViT-Small** (22 M parameters) to minimise GPU time, and only the winning configuration is then replicated on **ViT-Base** (86 M parameters). This reduces total compute by approximately 3x compared to running the ablation directly on ViT-Base, while preserving full causal interpretability of each experimental variable.

The study evaluates the impact of:
- Source domain selection (Duke, Market-1501, MSMT17, Occluded-Duke) in zero-shot evaluation
- Fine-tuning strategy: Full FT vs. Partial FT (head only) vs. Last-6-blocks
- Metric learning loss function: TripletMarginLoss vs. ArcFaceLoss vs. NTXentLoss
- Model scale: ViT-Small vs. ViT-Base
- Post-processing: k-reciprocal re-ranking, applied without retraining


> **This notebook supersedes `Training/ReIdentificator_Training.ipynb` and `Training/ReIdentificator_Training_MSMT.ipynb`**, which are retained as an archive of the earlier Market-1501 study. That study selected every checkpoint and every phase winner on the PRW **test** split, and started from a Market-1501 checkpoint. Section 3 of the new notebook shows why the second of those is disqualifying. Its numbers are not comparable with the ones below and are no longer reported here.


## Data Leakage Between PRW and Market-1501


The single most consequential finding of this stage is that **PRW and Market-1501 are annotations of the same raw video**, so a checkpoint fine-tuned with identity supervision on Market-1501 has already been trained on the people it is later asked to search for.

The evidence is documentary and measured. The `readme.txt` shipped inside PRW states that "PRW has the same origin with Market-1501"; the authors' project page states that PRW "is annotated from the same video as the Market-1501 dataset, i.e., captured with 6 cameras in the summer of 2014 in Tsinghua University"; and the PRW paper describes assigning an identity to a pedestrian "if it exists in the Market-1501 dataset". The frequently quoted remark that the identities of the two datasets do not correspond refers to the **label systems**, not to the people.

Measured in section 3 of the notebook, from the file names alone:

| Quantity | Value |
|---|---|
| PRW test frames that are also Market-1501 source frames | **6,094 of 6,112 (99.7%)** |
| PRW train frames that are also Market-1501 source frames | 5,699 of 5,704 (99.9%) |
| Market-1501 **supervised training** crops cut from PRW test frames | **4,689** |
| PRW identities appearing in at least one supervised Market-1501 frame | 456 of 483 |
| Mean share of an identity's frames shared with Market-1501 | 61.0% |

For every video segment the two datasets share, the first frame index, the last frame index and the distribution of spacings are identical: `c1s1` runs from frame 151 to frame 72,681 in both, with 32.1% of gaps at 25 frames and a median gap of 75. Market-1501 was cut from 25 segments; PRW annotates 17 of them.

The zero-shot ranking is the symptom: Market-1501 scores **95.32%** validation mAP without ever training on PRW, **9.64 points** clear of MSMT17, which has roughly four times the identities and four times the images and is the stronger transfer source almost everywhere else in the literature.

**Following a supervisor meeting on this point, MSMT17 is the source domain for every fine-tuning run.** Market-1501 is retained in Phase 0 as evidence and excluded from everything after it.


## Requirements


### Platform

The notebook was developed and executed on **Kaggle** with **NVIDIA T4** GPUs. Mixed-precision training (fp16) is enabled by default via `cfg.use_amp = True`.


### Dependencies


All required packages are installed in the first cell:
- albumentations (>= 2.0, < 3.0), opencv-python-headless
- pytorch-metric-learning (>= 2.6), thop, scipy
- huggingface_hub, wandb


### Input Datasets and Models


Before running the notebook, add the following sources as inputs in the Kaggle session (Notebook -> Input -> Add Input):

| Resource | Type | Kaggle URL | Version |
|---|---|---|---|
| PRW -- Person Re-identification in the Wild | Dataset | [https://www.kaggle.com/datasets/edoardomerli/prw-person-re-identification-in-the-wild](https://www.kaggle.com/datasets/edoardomerli/prw-person-re-identification-in-the-wild) | 1 |
| Market-1501 | Dataset | [https://www.kaggle.com/datasets/pengcw1/market-1501](https://www.kaggle.com/datasets/pengcw1/market-1501) | 1 |
| PersonViT Pre-trained Weights | Model | [https://www.kaggle.com/models/simonerimondi/personvit](https://www.kaggle.com/models/simonerimondi/personvit) | 4 |

All three are located by searching the Kaggle input folders for marker files rather than by hardcoded path, with a `kagglehub` download as a last resort, so the notebook runs unchanged if a source is attached differently. Market-1501 is required only by section 3; without it the notebook reports the fact and continues.

Secrets `HF_TOKEN` (Write role) and `WANDB_API_KEY` are read through `kaggle_secrets`, falling back to environment variables. Both are optional: without them the study runs with publishing and tracking switched off.


### No Repository Cloning


The assignment instructions record that cloning entire repositories is heavily penalised. Earlier versions of this project cloned `github.com/simoswish02/PersonViT` at runtime to import two symbols from it. Instead, `reid_utils/personvit_backbone.py` vendors the **single** self-contained backbone file with its provenance and Apache-2.0 licence recorded in its header, and `reid_utils/model.py` reimplements the inference path of `build_transformer` in about fifty lines.

The two are equivalent where it matters: every published PersonViT checkpoint and every checkpoint produced by the archived study loads into the local module with **all 157 tensors matched, none missing and none left over**.


## Notebook Structure


| Section | Description |
|---|---|
| 3 - Provenance and Leakage | Measured overlap between PRW and Market-1501; selection of MSMT17 as source |
| 4 - Dataset Utilities | Crop index, reconstructed validation split, crop cache, identity-balanced loaders |
| Phase 0 - Pretrained Baselines | Zero-shot evaluation of all four ViT-Small checkpoints on the validation split |
| Phase 1 - Strategy Comparison | Full FT vs. Partial FT vs. Last-6-blocks, ArcFace loss fixed (ViT-Small) |
| Phase 2 - Loss Comparison | TripletMarginLoss vs. ArcFaceLoss vs. NTXentLoss, best strategy fixed (ViT-Small) |
| Phase 3 - Scale-Up | Winning configuration replicated on ViT-Base (embedding dim 768) |
| 7 - Final Comparison | Validation table, CMC curves, quality against cost; selection frozen here |
| 8 - Test Set Evaluation | The single pass over the PRW test split, with and without re-ranking |
| 9 - Qualitative and Failure Analysis | Retrieval galleries, per-query AP, breakdowns by crop height and camera, embedding projection |


## Validation Protocol


PRW ships no validation index and `frame_train.mat` merges the official train and validation splits, so a validation set is reconstructed. **The archived study had none**: it evaluated on the test queries every fifth epoch, kept the best-by-test checkpoint, and chose all three phase winners by the same number.

The frame split is the detector study's, so that both stages of the pipeline are validated on the same frames: the last 10% of every camera and segment, held out as one contiguous block, giving **5,133 / 571** frames against the official 5,134 / 570.

Re-identification adds a requirement detection does not have, since its protocol is open set: the validation identities must be unseen. Only 35 identities appear in the held-out frames and nowhere else, yielding 80 queries, which is too few to separate two configurations. The adopted rule holds out every validation-frame identity contributing at most **20** training crops and deletes those crops from training outright:

| Split | Frames | Crops | Identities | Queries |
|---|---|---|---|---|
| train | 5,003 | 13,181 | 403 | -- |
| val gallery | 571 | 1,861 (573 ambiguous) | 157 | 169 |
| test gallery | 6,112 | 25,062 (5,935 ambiguous) | 544 | 2,057 |

The notebook asserts that none of the 76 validation query identities appears in the training crops. The PRW test split is read exactly once, after every selection is frozen.

Two properties of this split constrain how its numbers are read, and both are stated where they arise. Its frames are one contiguous tail per segment, so most queries have a near-duplicate positive in the same camera and **Rank-1 saturates near 98%**; every selection is therefore made on mAP, with a cross-camera figure reported beside it. And with 169 queries, differences between runs are tested with a **paired bootstrap** rather than compared directly, so a gap that fails to clear the noise is labelled as tied.

Because the annotation reader now accepts all three variable names PRW uses (`box_new`, `anno_file`, `anno_previous`), the crop counts match the official assignment table exactly: **18,048** train and validation crops, **25,062** test crops, **43,110** in total.


## Outputs


Results are written to `./evaluation_results/` (`all_results.json`, `validation_results.csv`, `test_results.csv`) and checkpoints to `./checkpoints/`. Both are mirrored to the HuggingFace repository [`simoswish/prw-person-search`](https://huggingface.co/simoswish/prw-person-search) under `reid/`, which is what lets the study span more than one Kaggle session: each phase looks for its checkpoint locally, then on the Hub, and trains only when neither has it. Runs are grouped by phase in Weights and Biases.


## Key Results


**Validation split** (169 queries, 1,861 gallery crops), used for every selection:

| Run | Strategy | Loss | Scale | mAP (%) | Rank-1 (%) | Cross-cam mAP (%) | Latency (ms) |
|---|---|---|---|---|---|---|---|
| vit_base_lastk_triplet | Last 6 blocks | Triplet | ViT-Base | **95.00** | 96.45 | 94.08 | 14.75 |
| lastk_triplet | Last 6 blocks | Triplet | ViT-Small | 94.35 | 97.63 | 93.40 | 8.24 |
| lastk_ntxent | Last 6 blocks | NTXent | ViT-Small | 94.02 | 98.22 | 92.74 | 6.97 |
| lastk_arcface | Last 6 blocks | ArcFace | ViT-Small | 91.88 | 98.22 | 90.45 | 6.85 |
| full_arcface | Full FT | ArcFace | ViT-Small | 90.69 | 97.04 | 88.83 | 8.62 |
| partial_arcface | Partial FT | ArcFace | ViT-Small | 85.86 | 97.63 | 82.47 | 7.92 |
| msmt (zero-shot) | Pretrained | -- | ViT-Small | 85.68 | 97.63 | 82.30 | 7.13 |
| occ_duke (zero-shot) | Pretrained | -- | ViT-Small | 85.46 | 97.63 | 82.38 | 7.25 |
| duke (zero-shot) | Pretrained | -- | ViT-Small | 84.02 | 97.63 | 80.54 | 7.21 |
| *market (zero-shot, disqualified)* | *Pretrained* | *--* | *ViT-Small* | *95.32* | *98.82* | *95.09* | *7.30* |

**PRW test split** (2,057 official query crops, 25,062 gallery crops), read once:

| Run | mAP (%) | Rank-1 (%) | Rank-5 (%) | Cross-cam mAP (%) | Params (M) | GFLOPs | Latency (ms) | Throughput (img/s) |
|---|---|---|---|---|---|---|---|---|
| **vit_base_lastk_triplet + re-ranking** | **82.54** | 92.32 | 96.69 | 79.28 | 86.5 | 11.04 | 13.44 | 104 |
| **vit_base_lastk_triplet** | **77.53** | **93.49** | 97.62 | 73.37 | 86.5 | 11.04 | 13.26 | 103 |
| lastk_triplet (ViT-Small) | 73.00 | 92.46 | 96.89 | 68.46 | 22.0 | 2.78 | 6.55 | 361 |

Findings:

- **Partial-depth fine-tuning beats full fine-tuning**, reversing the archived study's conclusion. Releasing the last six transformer blocks reaches 91.88% against 90.69% for full fine-tuning, a gap of **+1.19 pp with a 95% paired interval of [+0.14, +2.25]**, which clears the noise. With 13,181 training crops over 403 identities, updating all 22 M parameters disturbs generic early-layer features in service of a small target.
- **Head-only fine-tuning is not a strategy.** With 768 trainable parameters it peaks in its first epoch at 85.86%, which is 0.18 pp above the untouched MSMT17 checkpoint.
- **Objectives without a class vocabulary win.** Triplet (94.35%) and NTXent (94.02%) are tied with each other -- +0.33 pp, interval [-0.34, +1.05] -- and both beat ArcFace (91.88%) by about 2.5 pp. ArcFace maintains a weight vector per training identity, and at test time none of those 403 identities is ever queried.
- **Validation ranks but does not predict.** The val-to-test gap is **-17.47 pp** for ViT-Base and **-21.35 pp** for ViT-Small. Scale is worth +0.65 pp on validation and **+4.53 pp** on test: on a gallery of 1,861 crops both models are near the ceiling, on 25,062 capacity is decisive.
- **Re-ranking is the cheapest accuracy in the study.** k-reciprocal encoding lifts test mAP by **+5.01 pp** with no training, at a cost of -1.17 pp Rank-1, which is its expected shape: it rewrites the tail of the ranked list, not its head.


## Reproducibility


A global seed (42) is applied to Python, NumPy, PyTorch and CUDA, with cuDNN in deterministic mode. All training cells are idempotent: `ensure_weights` returns a checkpoint from disk or from the Hub and training is skipped, and `full_eval_and_profile` skips a run key already present in the registry. A kernel restart costs nothing.


## Estimated Runtime


Full end-to-end execution takes approximately **15-20 hours** on a Kaggle T4 session. A clean re-run with the checkpoints already on the Hub takes well under an hour, since every training phase is skipped.


# References

[1] Zheng, L., Zhang, H., Sun, S., Chandraker, M., Yang, Y., and Tian, Q.
"Person Re-identification in the Wild."
*IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2017.
[https://arxiv.org/abs/1604.02531](https://arxiv.org/abs/1604.02531)

[2] Hu, B., Wang, X., and Liu, W.
"PersonViT: Large-scale Self-supervised Vision Transformer for Person Re-Identification."
*Machine Vision and Applications*, 2025. DOI: 10.1007/s00138-025-01659-y
[https://arxiv.org/abs/2408.05398](https://arxiv.org/abs/2408.05398)

[3] hustvl.
"PersonViT — Official GitHub Repository."
[https://github.com/hustvl/PersonViT](https://github.com/hustvl/PersonViT)

[4] lakeAGI.
"PersonViT Pre-trained Weights (ViT-Base and ViT-Small)."
*Hugging Face Model Hub*, 2024.
[https://huggingface.co/lakeAGI/PersonViTReID/tree/main](https://huggingface.co/lakeAGI/PersonViTReID/tree/main)

[5] He, S., Luo, H., Wang, P., Wang, F., Li, H., and Jiang, W.
"TransReID: Transformer-based Object Re-Identification."
*IEEE International Conference on Computer Vision (ICCV)*, 2021.
[https://arxiv.org/abs/2102.04378](https://arxiv.org/abs/2102.04378)

[6] Musgrave, K., Belongie, S., and Lim, S.
"PyTorch Metric Learning."
*arXiv preprint arXiv:2008.09164*, 2020.
[https://arxiv.org/abs/2008.09164](https://arxiv.org/abs/2008.09164)