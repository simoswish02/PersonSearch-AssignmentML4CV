# Person Search on PRW - YOLO26 and PersonViT

| ID | Student | Email |
|---|---|---|
| 0001189110 | Rimondi Simone | simone.rimondi5@studio.unibo.it |

A two-stage **person search** system for the **PRW** dataset: given the crop of a person, it
finds the frames in which that person appears and marks where. A fine-tuned **YOLO26** detector
finds the pedestrians in every gallery frame, a fine-tuned **PersonViT** turns each detection into
an embedding, and the detections are ranked by their cosine similarity to the query. The system is
evaluated with the function provided by the course, `eval_search_prw`, unaltered and with
`ignore_cam_id=True`.

![Ranked results of a query](assets/ranked_scenes.png)

## Repository Structure

```
.
|-- main.ipynb                           the main notebook: the complete system and its ablation study, inference only
|-- experiments/
|   |-- 01_prw_dataset_analysis.ipynb    exploratory analysis of the dataset
|   |-- 02_detector_study.ipynb          study of the detector (YOLO26)
|   |-- 03_reid_study.ipynb              study of the re-identification model (PersonViT)
|-- src/
|   |-- eda_utils/                       helper code of 01
|   |-- detector_utils/                  helper code of 02
|   |-- reid_utils/                      helper code of 03, also used by main
|   |-- pipeline_utils/                  helper code of main
|   |-- eval_function.py                 the evaluation function provided by the course, unaltered
|-- requirements.txt                     dependencies for a local run
|-- assets/                              figures of this README
```

**`main.ipynb` is the main notebook** requested by the assignment: it trains nothing and
evaluates the whole system with the selected models. Their predictions are downloaded from
the Hub when they are already published, and computed only otherwise. The notebooks in `experiments/` document how the
dataset was analysed and how the two models were chosen; they do not need to be run to use the
main notebook.

Each notebook looks for its helper package in `src/`, then among the Kaggle inputs, and otherwise
downloads it from this repository, so a notebook uploaded on its own still runs. Every
notebook carries its executed outputs, and its first cell holds the student data.

## Models and Weights

The weights are published on the HuggingFace Hub, in the public repository
[`simoswish/prw-person-search`](https://huggingface.co/simoswish/prw-person-search), and the
notebooks download them automatically. No token is needed to read them.

| Model | Role | File |
|---|---|---|
| YOLO26-Large, full fine-tuning, 1280 px | detector of the delivered system | [`detector/detector_best.pt`](https://huggingface.co/simoswish/prw-person-search/blob/main/detector/detector_best.pt) |
| PersonViT ViT-Base, last six blocks, triplet loss | re-identification model of the delivered system | [`reid/vit_base_lastk_triplet.pth`](https://huggingface.co/simoswish/prw-person-search/blob/main/reid/vit_base_lastk_triplet.pth) |
| YOLO26-Small, full fine-tuning, 640 px | detector of the reference system | [`detector/small_full_ft.pt`](https://huggingface.co/simoswish/prw-person-search/blob/main/detector/small_full_ft.pt) |
| PersonViT ViT-Small, last six blocks, triplet loss | re-identification model of the reference system | [`reid/lastk_triplet.pth`](https://huggingface.co/simoswish/prw-person-search/blob/main/reid/lastk_triplet.pth) |

The weights of the two systems are also available as `.pt` files in this
[OneDrive folder](https://liveunibo-my.sharepoint.com/:f:/g/personal/simone_rimondi5_studio_unibo_it/cgrYENo-KBbiR4j18qQs5R3aEgUDtsG0sLcnXwL1dBzYHMMqZg),
which requires signing in with a University of Bologna account. They are the same checkpoints.
Downloading them is optional: when they are placed in a `weights/` folder next to `main.ipynb`,
the main notebook uses them instead of downloading its own copy.

The same repository holds the checkpoints of every other run of the two studies, under
`detector/` and `reid/`, and the predictions of the main notebook under `pipeline/`. When the
predictions of a configuration are already published, the main notebook downloads them instead of recomputing
them.

## Execution Instructions

### Kaggle

This is the environment the notebooks were run in.

1. Create a notebook and import the `.ipynb` file with **File -> Import Notebook**. Kaggle
   refuses files larger than about 1 MB, so the outputs may have to be cleared first, for example
   with `jupyter nbconvert --clear-output --inplace main.ipynb`.
2. Add the inputs with **Add Input**:

   | Notebook | Inputs |
   |---|---|
   | 01 | [PRW](https://www.kaggle.com/datasets/edoardomerli/prw-person-re-identification-in-the-wild) |
   | main | PRW, [PersonViT weights](https://www.kaggle.com/models/simonerimondi/personvit) (version 4, used only if the results of the zero-shot variant of section 5 are not stored) |
   | 02 | PRW, [CrowdHuman](https://www.kaggle.com/datasets/leducnhuan/crowdhuman) |
   | 03 | PRW, [PersonViT weights](https://www.kaggle.com/models/simonerimondi/personvit) (version 4), [Market-1501](https://www.kaggle.com/datasets/pengcw1/market-1501) (used only by section 3) |

3. In the settings turn **Internet** on and choose the accelerator: **GPU T4** for 03 and main,
   **GPU T4 x2** for 02. Notebook 01 needs no accelerator.
4. Optionally add the secrets under **Add-ons -> Secrets**, ticking **Attach to notebook**:
   `HF_TOKEN`, a HuggingFace token with the Write role, to publish weights and predictions, and
   `WANDB_API_KEY`, for the training curves of 02 and 03. Without them everything runs, with
   publishing and tracking disabled. With a token, the main notebook looks for its stored
   predictions in the repository of the token's owner and recomputes what it does not find
   there: to reproduce the published results, leave `HF_TOKEN` unset.
5. **Run All**.

The first run of the main notebook on a T4, which computed the predictions of every variant of
its ablation study, took about two hours and three quarters; since they are published, a new
run downloads them instead. Notebook 01 takes a few minutes. Training 02
and 03 from scratch spans several Kaggle sessions: each phase publishes its checkpoint to the Hub
and, when run again with the same token, finds it there and skips the training.

### Colab

1. Open the notebook with **File -> Upload notebook** and choose a GPU runtime
   (**Runtime -> Change runtime type**).
2. The helper packages are downloaded from this repository, and PRW through `kagglehub`. If
   `kagglehub` asks for credentials, create a Kaggle API token and set `KAGGLE_USERNAME` and
   `KAGGLE_KEY` as environment variables in a first cell.
3. Secrets are read from the environment outside Kaggle. To publish, set them in a first cell:

   ```python
   import os
   from google.colab import userdata
   os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
   ```

4. Run all the cells. Notebook 03 also needs the PersonViT weights, to be downloaded and given
   with `weights_root` in its `Config` cell; Market-1501 is fetched through `kagglehub`. In 02,
   without CrowdHuman (`ch_root`) the CrowdHuman pre-training phase is skipped.

### Local

```bash
git clone https://github.com/simoswish02/PersonSearch-AssignmentML4CV.git
cd PersonSearch-AssignmentML4CV
python -m venv .venv
source .venv/bin/activate            # on Windows: .venv\Scripts\activate
pip install torch torchvision        # the build for the local accelerator, see pytorch.org
pip install -r requirements.txt
jupyter notebook
```

`requirements.txt` is divided into three tiers: what every notebook needs, what running the models
adds, and what training them adds. The notebooks were run with Python 3.13.

- PRW is found automatically if it is already in the `kagglehub` cache, and otherwise downloaded
  into `prw_data/`; an existing copy can be given with `prw_root` in the `Config` cell.
- **The main notebook runs without an accelerator.** Skip its installation cell: the detections, the embeddings
  and the timings are downloaded from the Hub and every number and figure is reproduced. Most of
  the time is then spent in the evaluation function, about six minutes for each evaluation on the
  test split.
- 01 needs only the first tier and no accelerator.

### Interactive Viewers

Sections 7 and 9 of the main notebook contain interactive viewers, which let the user browse the results of
every query. They are drawn by the running kernel, so **they show nothing in a saved notebook**,
for example one opened on GitHub or in VS Code without running it. To use them, run the main notebook again, on
Kaggle for example: the predictions are downloaded and nothing is recomputed. The static figures
of the same sections show the same content.

## Results

All figures are on the PRW test split, 2,057 queries against 6,112 frames, measured by
`eval_search_prw`. Models, thresholds and paddings were selected on a validation split held out
from the training frames, and no test score was used to select any of them. The design of the
ablation study was revised after the first test results were known.

### The Person Search System (main)

The main notebook builds two systems with the same configuration, the one selected by the two
studies: a **reference system** of small models, on which the main design choices are ablated, and
the **delivered system**, which applies the same choices to larger models.

| System | mAP (%) | Top-1 (%) |
|---|---|---|
| **Delivered system: YOLO26-Large 1280 px + PersonViT ViT-Base** | **74.58** | **91.44** |
| with perfect detection | 77.62 | 93.78 |
| with perfect re-identification | 98.93 | 100.00 |
| Reference system: YOLO26-Small 640 px + PersonViT ViT-Small | 69.87 | 90.81 |
| Generic weights: YOLO26-Small from COCO + ResNet-50 from ImageNet, both fine-tuned on PRW | 55.72 | 88.77 |

The confidence threshold and the padding of the boxes were chosen on validation for each system:
0.02 and no padding for the delivered one, 0.10 and 5% for the reference one. Replacing each
stage with a perfect one shows that re-identification is the bottleneck: perfect detection would
add about 3 points of mAP, perfect re-identification about 24.

![The error of each stage](assets/error_budget.png)

The best published methods considered reach 62.0 mAP (DiffPS, ICCV 2025) and 92.4 top-1
(SeqNeXt + GFN, WACV 2023). Both stages of this system were pre-trained on much more pedestrian
data than most published methods, so the comparison measures the whole system rather than its
design alone; section 10 of the main notebook gives the complete table. With generic weights in
both stages the same design reaches 55.72 mAP, within the range of the published methods.
SOLIDER (CVPR 2023), whose backbone is also pre-trained on LUPerson, reaches 59.8 mAP, about
ten points below the reference system.

The ablation study of the main notebook changes one model of the reference system at a time
and scores every variant on the complete system, with a paired 95% interval over the test
queries. Some rows are measured against another variant rather than the reference system, as
the tables of the notebook state:

- the re-identification model decides the accuracy: its fine-tuning on PRW is worth 16.43
  points of mAP, its pre-training on pedestrians 9.12 over ImageNet, the triplet loss 7.12
  over ArcFace at the hyperparameters used, and the ViT-Small 3.87 over a ResNet-50, both
  from ImageNet with their own recipes;
- the choices of the detector are all separated but smaller: its fine-tuning on PRW is worth
  2.84 points over the COCO weights and its pre-training on CrowdHuman 1.36;
- from generic weights to the reference system the mAP rises by 14.15 points, 12.79 of them
  from the re-identification model.

Scaling up to the delivered system adds 4.71 points, 4.08 of them from the ViT-Base. The
detector decides the cost: YOLO26-Large at 1280 px accounts for three quarters of the
operations of the delivered system, and the small detector with the ViT-Base keeps 73.85 of
its 74.58 points with about a quarter of the operations and a third of the time.

![Accuracy and cost of four systems](assets/pipelines.png)

![Ranked matches of four queries](assets/ranked_crops.png)

### The Detector (02)

| Model | val mAP@0.5 | test mAP@0.5 | test Recall | Latency |
|---|---|---|---|---|
| **YOLO26-Large, full fine-tuning, 1280 px** | **94.37** | **96.87** | **91.65** | 92.1 ms |
| YOLO26-Large, full fine-tuning, 640 px | 92.49 | 96.61 | 91.63 | 20.6 ms |
| YOLO26-Small, full fine-tuning, 640 px | 90.52 | 95.75 | 90.46 | 6.8 ms |
| YOLO26-Small, full fine-tuning from COCO, without CrowdHuman | 84.83 | 90.91 | 83.42 | 6.9 ms |
| YOLO26-Small, COCO weights, no training on PRW | 74.14 | 86.28 | 79.41 | 6.9 ms |

The study compares an intermediate pre-training on CrowdHuman, full and partial fine-tuning, two
model scales and three input resolutions. Fine-tuning on PRW is by far the largest effect.
The latencies are those of the network alone, measured in 02; the time per frame in the main
notebook, about 100 ms for the large detector, also includes the preparation of the image and
of the boxes.

### The Re-Identification Model (03)

| Model | val mAP | test mAP | test Rank-1 |
|---|---|---|---|
| **PersonViT ViT-Base, last six blocks, triplet loss** | **95.00** | **77.53** | **93.49** |
| PersonViT ViT-Small, last six blocks, triplet loss | 94.34 | 73.01 | 92.46 |
| PersonViT ViT-Small, MSMT17 checkpoint, no training on PRW | 85.66 | 55.61 | 90.13 |
| ViT-Small from ImageNet, full fine-tuning, cross-entropy and triplet (TransReID recipe) | 91.63 | 63.51 | 91.05 |
| ResNet-50 from ImageNet, full fine-tuning, cross-entropy and triplet (Luo et al. recipe) | 91.93 | 59.47 | 91.35 |
| ViT-Small from ImageNet, the same recipe with the triplet loss alone | 90.65 | 62.39 | 89.60 |
| ResNet-50 from ImageNet, the same recipe with the triplet loss alone | 89.55 | 53.75 | 86.97 |

These figures are measured on the annotated crops. The study compares three fine-tuning
strategies, three metric learning losses and two model scales, all starting from the MSMT17
checkpoint, and two baselines trained from ImageNet weights with published recipes: PRW and Market-1501 are annotations of the same video, so the Market-1501 checkpoint
has already been trained on many of the PRW test people and was excluded, as section 3 of 03
shows.

## Use of AI Tools

I used an AI assistant to write and refactor parts of the code, to draft and revise the text of
the notebooks and of this README, and to check the results and track down errors. I ran the
experiments, took the design decisions, and am responsible for the whole content.

## References

- L. Zheng et al. *Person Re-identification in the Wild*. CVPR, 2017. https://arxiv.org/abs/1604.02531
- Ultralytics. *YOLO26*. https://docs.ultralytics.com/models/yolo26/
- B. Hu, X. Wang, W. Liu. *PersonViT: Large-scale Self-supervised Vision Transformer for Person
  Re-Identification*. arXiv:2408.05398, 2024. https://arxiv.org/abs/2408.05398
- Z. Li, D. Miao. *Sequential End-to-end Network for Efficient Person Search*. AAAI, 2021. The
  evaluation function of the course derives from its code, https://github.com/serend1p1ty/SeqNet.

The complete references are given at the end of each notebook.
