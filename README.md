# Edge AI Industrial Inspection System

Visual anomaly detection and defect localization for industrial inspection,
built as an end-to-end system. It learns only from defect-free images and
flags anomalous parts. It produces a pixel-level defect mask and runs on a
local NVIDIA GPU behind an interactive inspection dashboard.

The selected model is **PatchCore** with a frozen **Wide ResNet50-2**
backbone at **512 × 512** input. It uses category-specific memory banks of
normal patch embeddings and frozen image- and pixel-level thresholds
calibrated on reserved normal images. A deterministic FP32 PyTorch/CUDA
runtime serves single-image inspection and dataset replay to a local web
dashboard.

On a **retrospective benchmark cohort of 484 MVTec AD test images** from four
categories (Bottle, Leather, Carpet and Screw), the system reaches
**0.9929 image AUROC** and **0.9075 pixel recall** at the frozen operating
point. The cohort is disjoint from the fitting and calibration images but was
examined repeatedly during research. It is not an independent prospective
validation. The median
end-to-end latency is **67.4 ms** on an RTX 4050 Laptop GPU.

**▶ Interactive dashboard demo: <https://baturalpoz06.github.io/edge-ai-industrial-inspection/>** — a recorded
inspection demo that runs in the browser with no installation. It replays genuine frozen-model outputs (scores,
heatmaps, masks, evaluation metrics and recorded CUDA telemetry) for 32 MVTec AD samples across the four categories.
It performs no live inference. Live CUDA inference and image upload are available in the
[local dashboard](docs/DASHBOARD.md). Demo images are MVTec AD material used under CC BY-NC-SA 4.0.

[Architecture](docs/ARCHITECTURE.md) · [Technical report](docs/PROJECT_TECHNICAL_REPORT.md) · [Exact results](docs/PROJECT_RESULTS.json) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Dashboard](docs/DASHBOARD.md)

## Key results

Retrospective evaluation, macro-averaged with equal weight per category. The
evaluation used 844 fitting normals and 210 separate calibration normals.
The test set has 121 normal and 363 anomalous images. Pixel metrics use a
common 256 × 256 grid.

| Level | Metric | PatchCore 512, FP32 |
| --- | --- | ---: |
| Image | AUROC | 0.99287397 |
| Image | Recall at the frozen threshold | 0.96008403 |
| Pixel | IoU at the frozen threshold | 0.35556658 |
| Pixel | Recall at the frozen threshold | 0.90750759 |
| Pixel | Average precision | 0.63875417 |

| Runtime (RTX 4050 Laptop GPU, batch 1) | Median | p95 |
| --- | ---: | ---: |
| File decode through final prediction | 67.44 ms | 92.05 ms |
| Peak CUDA memory (PyTorch allocator) | 441 MiB allocated | 486 MiB reserved |

Image AUROC measures how well anomaly scores rank defective images above
normal ones. It is not classification accuracy. Anomaly scores are feature
distances, not calibrated probabilities. The localization target of
**pixel IoU ≥ 0.60 with pixel recall ≥ 0.90 was not met**: masks keep high
recall but cover excess area, especially on Leather.

## Inspection dashboard

The dashboard is a local browser application served from the GPU workstation.

- **Inputs**: single-image inspection, replay of stored dataset images, and
  upload of a local image file. Four validated categories are available.
- **Replay control**: start, pause, resume, next frame and stop. The
  configurable rate defaults to 5 FPS.
- **Views**: RGB at original resolution or aligned to the evaluation grid,
  the continuous anomaly heatmap, the binary segmentation mask, and an overlay
  with adjustable opacity (default 40%).
- **Evaluation mode**: a five-panel layout with the ground-truth mask, plus
  per-image IoU, precision, recall, Dice and TP/FP/FN/TN counts. A
  color-coded pixel error map is also available.
- **Telemetry**: per-stage timing, GPU memory and model identity. Session
  history keeps the latest 60 records.
- **Quality diagnostics**: optional acquisition-quality measurements,
  disabled by default and advisory only.

Replay reads stored dataset files. The system has no camera integration.
Screenshots are not included because they show dataset images, which carry
the dataset's license restrictions. [Dashboard guide and interface schematic](docs/DASHBOARD.md)

## System architecture

```mermaid
flowchart LR
    Input["Image input<br/>dataset replay or upload"] --> Prep["Preprocessing<br/>RGB, bilinear 512 × 512, ImageNet normalization"]
    Prep --> Backbone["Frozen Wide ResNet50-2<br/>ImageNet V1 weights"]
    Backbone --> Features["Multiscale features<br/>pooled layer2 + layer3 patch embeddings"]
    Features --> Match["Nearest-neighbor matching<br/>category normal memory bank, FP32 CUDA"]
    Bank[("Coreset memory bank<br/>fitted from normal images")] --> Match
    Match --> Score["Image anomaly score<br/>reweighted maximum patch distance"]
    Match --> Map["Spatial anomaly map<br/>256 × 256, Gaussian smoothing"]
    Cal[("Frozen thresholds<br/>from reserved normals")] --> Decide
    Score --> Decide["Strict threshold comparison"]
    Map --> Decide
    Decide --> Result["Inspection decision<br/>and segmentation mask"]
    Result --> UI["Dashboard visualization<br/>and telemetry"]
    Input -.-> Quality["Optional quality diagnostics<br/>blur, noise, exposure"]
    Quality -.->|"advisory only,<br/>never overrides the decision"| UI
```

The image decision and the pixel mask use separate frozen thresholds. The
quality branch runs beside the model and never alters the score, decision or
mask. [Detailed architecture](docs/ARCHITECTURE.md)

## Anomaly detection methodology

- **Normal-only fitting.** Each category model is fitted from defect-free
  training images only. Defect images and masks are not used for fitting
  or threshold selection.
- **Patch embeddings.** The frozen backbone's layer2 and layer3 feature maps
  are locally average-pooled, aligned and concatenated. The result is one
  1,536-dimensional embedding per 8 × 8 input patch (a 64 × 64 grid at 512
  input).
- **Coreset memory banks.** Greedy k-center selection keeps a representative
  subset of normal embeddings per category: 1,720 to 2,621 rows.
- **Nearest-neighbor scoring.** Each test patch is scored by its Euclidean
  distance to the closest bank entry. The image score is the maximum patch
  distance, reweighted by the support of its nearest neighbors. The patch-score
  grid is resampled to 256 × 256 and smoothed with a Gaussian filter
  (σ = 4).
- **Reserved normal calibration.** Disjoint normal images are held out from
  fitting. The image threshold is the higher empirical 95th percentile of
  their image scores. The pixel threshold is the same percentile of their
  per-image maximum map values. Both use a strict `>` comparison and are
  frozen before test evaluation.
- **CUDA execution.** The `pytorch-cuda-reference` backend runs in
  deterministic FP32 with IEEE matmul and convolution. It verifies every
  artifact by SHA-256 before loading and has no CPU fallback.

## Experimental evaluation and model selection

The final model was selected through controlled comparisons. Splits,
calibration rules and adoption criteria were frozen before test-cohort
evaluation, and negative results were kept.

| Study | Scope | Outcome |
| --- | --- | --- |
| PatchCore vs. PaDiM | 15 categories, 1,725 test images, 256 input | PatchCore macro image AUROC 0.9800 vs. 0.9173. Pixel AP 0.5949 vs. 0.4476. PatchCore retained. |
| Normal-only calibration | Frozen 256 PatchCore | High AUROC coexisted with weak locked operating points (25/32 Leather normals flagged). Finite-sample uncertainty documented. |
| Spatial localization diagnosis | 4 categories | Excess positive support originated before visualization, which motivated higher input resolution. |
| Input resolution scaling | 4 categories, equal bank sizes, common grid | 256 → 384 → 512 raised pixel IoU 0.2001 → 0.2850 → 0.3556 with recall above 0.90. **PatchCore 512 adopted.** |
| Multi-branch localization | Normal-only | IoU up to 0.388, but recall fell to 0.49–0.55. Not adopted. |
| SuperSimpleNet | Synthetic-anomaly supervision | Image AUROC 0.8727, common-grid IoU 0.2300. Not adopted. |
| Learned segmentation and DINOv2 features | Synthetic-supervised (target normals plus synthetic defects) and auxiliary-supervised (annotated masks of other categories), reported separately | Synthetic-supervised residual: IoU 0.2896, recall 0.8646. DINOv2 normal reference bank: IoU 0.1757, recall 0.4662 (recipe selected on synthetic development evidence). Auxiliary-supervised map-only: IoU 0.3283, recall 0.8673. Auxiliary-supervised DINO hybrid: IoU 0.2955, recall 0.9634. No variant met the joint target and recall guards. |
| Fine-scale localization | Normal-only, locked operating points | Local feature contrast: IoU 0.3992, recall 0.8034. Normal-reference-conditioned: IoU 0.3751, recall 0.6122. Neither met the joint objective and category guards. Not adopted. |

These studies cover different category sets, supervision regimes and
evaluation grids, so their numbers are not directly comparable. Native-
resolution metrics and retrospective threshold frontiers, which are oracle
diagnostics and not deployable operating points, are reported separately
in the [technical report](docs/PROJECT_TECHNICAL_REPORT.md).

PatchCore 512 was retained because it combined the strongest image ranking
with pixel recall above 0.90 under normal-only calibration. Every
alternative that raised IoU lost the required recall or failed category
guards.

## Robustness and reliability

- **Corruption stress tests.** Paired synthetic blur, noise, JPEG
  compression, brightness and geometric shifts were applied at the frozen
  operating point. Common-grid IoU fell to 0.053 under σ = 2 px blur, 0.123
  under noise and 0.175 at JPEG quality 70. The model is sensitive to
  acquisition quality.
- **Quality gate study.** An experimental acquisition-quality gate flagged
  9/210 calibration normals and 62/121 clean test normals. Automatic
  rejection was therefore dropped. The diagnostics remain an optional
  advisory panel.
- **Fail-closed runtime.** Inputs are validated for format, size and
  finiteness. Integrity violations, malformed predictions and CUDA
  initialization failures stop inspection with an explicit error. They do
  not trigger a silent fallback.

## Edge runtime performance

Five CUDA execution variants were benchmarked under matched conditions:
reference FP32, direct common-map generation, cached bank norms,
channels-last memory layout and FP16 backbone autocast. Parity was measured
at two levels: continuous image scores and score maps, and image decisions
and binary masks. Direct common-map generation and cached norms matched the
reference exactly at both levels. Channels-last changed continuous scores by
at most 6.1e-6 without changing any decision or mask. FP16 changed no image
decision but altered 806 binary-mask pixels across 252 images. Cached norms
were 2.85% faster at the median but raised memory peaks. Under the frozen
eligibility rule, the FP32 reference remained the default.

| Measurement (RTX 4050 Laptop GPU) | Median | p95 |
| --- | ---: | ---: |
| Runtime, file decode through prediction | 67.44 ms | 92.05 ms |
| Dashboard session, direct runtime call | 66.76 ms | 81.77 ms |
| Dashboard session, decode through prediction | 78.66 ms | 97.68 ms |
| Dashboard worker, through rendered assets | 100.01 ms | 116.76 ms |

Median observed replay throughput was 5.69 FPS, including pacing and
warmup. Each row has its own timing boundary. Eight representative
images produced identical scores, maps, masks and decisions through the
direct runtime and the dashboard. ONNX Runtime and TensorRT deployment were
not implemented.

## Getting started

Requirements: Linux x86-64 (verified on Ubuntu 24.04 under WSL2),
Python 3.12, and an NVIDIA GPU with a driver supporting CUDA 13.0. The
default configuration admits only the validated RTX 4050. Dataset, weights
and memory banks are not included and must be configured separately
([ARTIFACTS.md](docs/ARTIFACTS.md)).

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements/base.in

export INSPECTION_ARTIFACT_ROOT=/path/to/bundle     # weights, memory banks, thresholds
export INSPECTION_DATASET_ROOT=/path/to/mvtec_ad    # for replay and evaluation mode
.venv/bin/python -B -m edge_runtime.bundle verify --dataset

# Headless inspection of one image
.venv/bin/python -B -m edge_runtime bottle "$INSPECTION_DATASET_ROOT/bottle/test/good/000.png"

# Portable tests (no GPU or artifacts required)
.venv/bin/python -B -m pytest -q
```

The dependency installation has not been verified in a clean environment.
[Setup details and verified versions](docs/REPRODUCIBILITY.md)

## Dashboard usage

```bash
.venv/bin/python -B -m dashboard --port 8765
```

Open [http://localhost:8765/](http://localhost:8765/), select a category and
a sample, and choose **Inspect image** or **Start replay**. Select **Local
image** to inspect your own file. Enable **Evaluation annotations** to
compare against ground truth. Press Ctrl+C in the terminal to stop the
server and release the GPU. [Dashboard guide](docs/DASHBOARD.md)

## Repository structure

| Path | Contents |
| --- | --- |
| `edge_runtime/` | CUDA inference runtime, headless CLI, artifact bundle tool, backend comparison study |
| `dashboard/` | Local HTTP server, inspection worker, catalog, rendering and browser frontend |
| `inspection/` | Artifact configuration and integrity checks, input validation, mask overlay logic |
| `baseline/`, `padim_baseline/` | Dataset integrity and split rules, PatchCore and PaDiM baselines |
| `high_resolution_patchcore/` | Matched-cardinality resolution study and the PatchCore 512 fit and evaluation |
| `multicategory/`, `calibration_analysis/` | 15-category benchmark and normal-only calibration analysis |
| `spatial_diagnosis/`, `advanced_localization/`, `learned_localization/`, `reference_localization/`, `supersimple/` | Localization research |
| `robustness/`, `quality_supervisor/` | Corruption studies and acquisition-quality diagnostics |
| `tests/` | Portable unit tests and opt-in artifact-dependent tests |
| `docs/` | Architecture, technical report, results, setup, artifacts, testing |
| `requirements/` | Dependency pins and the verified environment record |

The research packages document how the published results were produced.
Rerunning them requires research records that are not part of this
repository.

## Reproducibility

- Frozen splits with verified file identities and leakage checks. Fitting,
  calibration and test sets are disjoint.
- Fixed seeds and deterministic FP32 CUDA settings, with exact library
  versions recorded ([REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)).
- SHA-256 manifests for all model artifacts, with the frozen model
  identities pinned in source code.
- Each reported metric is traceable to locally retained raw predictions,
  labels and evaluation records through recorded SHA-256 identities
  ([PROJECT_RESULTS.json](docs/PROJECT_RESULTS.json)).
- On the development workstation, the portable runtime reproduced all 484
  frozen historical predictions bit for bit: scores, decisions, maps and
  masks.
- Test groups and recorded results: [TESTING.md](docs/TESTING.md).

## Known limitations

- **Retrospective benchmark.** Results come from the public MVTec AD
  benchmark, and the evaluation images were examined repeatedly during
  research. Production lot, camera and object-group identifiers were
  unavailable for grouped validation.
- **Localization.** The pixel IoU target of 0.60 was not met (0.356).
  Masks over-segment, especially on Leather. Small or weak defects remain
  difficult.
- **Acquisition sensitivity.** Blur, noise and compression degrade the
  operating point substantially.
- **Scope.** The system does not integrate a physical camera, perform
  defect metrology or have independent field validation. It is not an
  industrial certification or safety system, and a `NORMAL` result does not
  guarantee a defect-free part.
- **Hardware and portability.** Verified on one RTX 4050 Laptop GPU under
  WSL2. Other GPUs, drivers and a clean installation are unverified.
  ONNX Runtime and TensorRT are not supported.
- **Artifacts.** The dataset, pretrained weights and fitted memory banks
  are not distributed. Regenerating the banks needs the frozen split records,
  which are not included.

## Dataset and third-party licensing

The original source code and documentation of this project are released
under the [MIT License](LICENSE). The MIT License does not cover, and does not
replace the terms of, separately licensed material. This includes MVTec AD,
third-party dependencies, pretrained weights, fitted memory banks,
dataset-derived material and any other content under its own license.

MVTec AD is © 2019 MVTec Software GmbH and licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). No
dataset images, masks, derived visualizations, weights or memory banks are
included. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## References

- P. Bergmann, M. Fauser, D. Sattlegger and C. Steger. [MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection](https://openaccess.thecvf.com/content_CVPR_2019/html/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_Detection_CVPR_2019_paper.html). CVPR 2019.
- K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox and P. Gehler. [Towards Total Recall in Industrial Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html). CVPR 2022.
- T. Defard, A. Setkov, A. Loesch and R. Audigier. [PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization](https://arxiv.org/abs/2011.08785). ICPR Workshops 2021.
- B. Rolih, M. Fučka and D. Skočaj. [SuperSimpleNet: Unifying Unsupervised and Supervised Learning for Fast and Reliable Surface Defect Detection](https://arxiv.org/abs/2408.03143). ICPR 2024.
- S. Zagoruyko and N. Komodakis. [Wide Residual Networks](https://arxiv.org/abs/1605.07146). BMVC 2016.
- M. Oquab et al. [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193). TMLR 2024.
- S. Akçay et al. [Anomalib: A Deep Learning Library for Anomaly Detection](https://arxiv.org/abs/2202.08341). ICIP 2022.
