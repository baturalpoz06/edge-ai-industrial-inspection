# Architecture

This document describes the inspection system. The verified path is
PatchCore 512 through `pytorch-cuda-reference` on CUDA, with one category and
one image per inference. Model artifacts are supplied externally as an
integrity-checked bundle ([ARTIFACTS.md](ARTIFACTS.md)).

## Operational pipeline

```mermaid
flowchart LR
    Input["Decoded RGB image"] --> Prep["PIL bilinear resize to 512<br/>Float32 scaling and ImageNet normalization"]
    Prep --> Backbone["Frozen Wide ResNet50-2<br/>layer2 and layer3"]
    Backbone --> Features["Average pooling<br/>Bilinear alignment and concatenation"]
    Features --> Search["IEEE FP32 Euclidean nearest neighbors<br/>Category normal memory bank"]
    Search --> Scoring["Image score<br/>9-neighbor support reweighting"]
    Search --> Grid["64 × 64 patch scores<br/>Nearest to 256 × 256, reflect Gaussian sigma 4"]
    Scoring --> Image["Score > frozen image cutoff"]
    Grid --> Mask["Map > frozen pixel cutoff"]
    Image --> Result["Score, decision, map and mask"]
    Mask --> Result
    Input -. optional .-> Quality["Frozen acquisition-quality measurements"]
    Quality -. advisory fields .-> Result
    Result --> Dashboard["Original, heatmap, exact mask and overlay"]
```

The installed Anomalib reference forward also materializes its native-resolution
map. The selected runtime captures the pre-map patch grid and derives the
common map directly from that grid with the original Gaussian. Native-grid
metrics in the research record use a separate cutoff and evaluation raster.
The runtime does not use the image decision to erase the pixel mask.

## Application boundary

```mermaid
flowchart TD
    Browser["Browser UI and in-memory view controls"] <--> HTTP["Local Python HTTP server<br/>127.0.0.1:8765"]
    HTTP --> Catalog["Verified sample catalog<br/>or bounded uploaded image bytes"]
    Catalog --> Worker["Single inspection worker<br/>Replay lifecycle and rate pacing"]
    Worker --> API["edge_runtime Python API<br/>Public inspect and inspect_file interfaces"]
    API --> CUDA["PyTorch/CUDA FP32 reference"]
    Artifacts["Artifact bundle manifest<br/>SHA-256 checked weights, bank and cutoffs"] --> API
    CUDA --> API
    API --> Views["Layout and PNG/NPY encoding<br/>Exact 256 × 256 mask support"]
    Catalog -. evaluation mode only .-> Views
    Views --> State["Three frame payloads<br/>60 scalar history records"]
    State --> HTTP
```

Model initialization is lazy. The worker acquires the shared backend lease for
one active runtime session and releases it after stop, error cleanup or replay
completion. Browser controls blend already decoded rasters and do not rerun
inference. Input validation and task receipts restrict data admission to
approved source identities from the artifact manifest. Local uploads use
bytes and an explicit category.
An evaluation annotation is display-only and loaded after prediction.

## Fitting, calibration and evaluation

```mermaid
flowchart LR
    Source["Pinned MVTec AD source"] --> Validate["Hash and decode validation<br/>Explicit category and split identities"]
    Validate --> Fit["Fitting normals"]
    Validate --> Cal["Disjoint reserved normals"]
    Validate --> Held["Historical test images and masks"]
    Back["Frozen pretrained features"] --> Fit
    Fit --> Bank["Category PatchCore memory bank"]
    Bank --> Cal
    Cal --> Thresholds["Higher 95th percentile<br/>Image scores and per-image pixel maxima"]
    Thresholds --> Eval["Locked retrospective evaluation"]
    Bank --> Eval
    Held --> Eval
    Eval --> Audit["Metrics, error analysis and retrospective frontiers"]
    Held --> Corrupt["Paired synthetic corruptions"]
    Thresholds --> Corrupt
    Corrupt --> Audit
```

Normal-only fitting and threshold estimation are separate. Test images and masks
supply metrics after the operating point is locked. Duplicate and split checks
cover known identities. Physical group identifiers are unavailable. Threshold
frontiers use the retained evaluation cohort for diagnosis and never supply
the operational thresholds.

## Code ownership by responsibility

| Responsibility | Authoritative paths in the full checkout |
| --- | --- |
| Dataset acquisition, integrity and split rules | `baseline/acquire.py`, `baseline/data.py`, frozen manifests |
| Weights and model construction | `baseline/backbone.py`, `baseline/run.py`, `edge_runtime/runtime.py` |
| Normal-bank preparation and locked calibration | `high_resolution_patchcore/{fit,runtime,evaluate}.py` and the sealed fit and calibration records |
| Artifact configuration, bundle manifest and integrity rules | `inspection/artifacts.py`, `edge_runtime/bundle.py` |
| Feature extraction, nearest neighbors, reweighting and Gaussian map | Installed Anomalib PatchCore through the validated `edge_runtime` adapter |
| Corruption studies | `robustness/` and historical `quality_supervisor/` evaluation drivers |
| Advisory measurements | `quality_supervisor/quality.py` and the frozen profiles in the bundle, through `edge_runtime/runtime.py` |
| CUDA runtime, API and headless entry point | `edge_runtime/` |
| HTTP, category catalog, replay and assets | `dashboard/{catalog,controller,runtime,server,render}.py`, `dashboard/static/` |
| Exact overlay support | `inspection/localization.py` |
| Runtime comparison studies and tests | `edge_runtime/{study,analyze}.py`, `tests/` ([TESTING.md](TESTING.md)) |

Early 256-pixel runners, PaDiM, SuperSimpleNet, branch ensembles, learned
localization heads and reference-conditioned experiments remain research
implementations. The live path invokes the frozen FP32 PatchCore scorer.
Optional diagnostics reuse the frozen measurements and advisory cutoff of the
quality study.
The historical rejection policy and experimental runtime variants remain
separate from the default dashboard.
[Scientific comparison and limitations](PROJECT_TECHNICAL_REPORT.md)
