# External artifacts

This repository contains source code, tests and documentation only. It does
not include the MVTec AD dataset, pretrained weights, fitted memory banks,
checkpoints or prediction archives. Operational inspection reads an
externally prepared **artifact bundle**, and dashboard replay additionally
reads a local copy of MVTec AD.

## Configuration

| Variable | Purpose | Default |
| --- | --- | --- |
| `INSPECTION_ARTIFACT_ROOT` | Operational artifact bundle | `artifacts/bundle` |
| `INSPECTION_DATASET_ROOT` | MVTec AD root with `bottle/`, `leather/`, `carpet/`, `screw/` | `artifacts/mvtec_ad` |
| `INSPECTION_ARTIFACT_MANIFEST_SHA256` | Optional expected SHA-256 of the bundle manifest | unset |
| `INSPECTION_LOCK_PATH` | Machine-local GPU ownership lock | `.runtime/backend.lock` |
| `INSPECTION_ALLOW_UNVALIDATED_GPU` | `1` permits a CUDA device other than the validated RTX 4050 | unset |
| `INSPECTION_RESEARCH_SOURCE_ROOT` | Research store used by historical experiment scripts | `artifacts/research-source` |

Relative defaults resolve against the repository root. `artifacts/` and
`.runtime/` are ignored by Git.

## Bundle layout

```text
<INSPECTION_ARTIFACT_ROOT>/
├── manifest.json
├── weights/
│   ├── backbone.json
│   └── wide_resnet50_2-95faca4d.pth
└── categories/
    ├── bottle/memory-bank.pt
    ├── leather/memory-bank.pt
    ├── carpet/memory-bank.pt
    └── screw/memory-bank.pt
```

The bundle for the four validated categories is about 190 MB
(138,223,492 bytes of backbone weights and four float32 memory banks).

## Manifest format

`manifest.json` uses schema `edge-ai-inspection/operational-artifacts/v1`.

| Field | Content |
| --- | --- |
| `files` | Every bundle file as a relative POSIX path with `bytes` and `sha256` |
| `model` | Model name, default backend, FP32 precision, 512 input size, 256 map size and backbone path |
| `categories.<name>.config` | The frozen PatchCore 512 configuration for the category |
| `categories.<name>.memory_bank` | Bank path, row count and 1,536-dimensional embedding size |
| `categories.<name>.thresholds` | Frozen `image` and `common` (256 × 256 pixel) cutoffs and the `strict-greater-than` rule |
| `categories.<name>.calibration_normals` | Number of reserved normals used for calibration |
| `categories.<name>.quality_diagnostics` | Optional experimental advisory profile and threshold, or `null` |
| `categories.<name>.replay` | Approved dataset replay files with SHA-256 identities |
| `categories.<name>.annotations` | SHA-256 identities of the matching ground-truth masks |
| `evaluation_reference` | Frozen retrospective metrics and benchmark summary shown by the dashboard |

## Integrity rules

Loading fails closed with an explicit error when any rule is violated.
`inspection/artifacts.py` implements the rules.

- Every listed file must exist as a regular file inside the bundle with the
  recorded size and SHA-256. Symbolic links, absolute paths, `..` segments
  and backslashes are rejected.
- The backbone must be the torchvision Wide ResNet50-2 ImageNet V1 file with
  SHA-256 `95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8`.
- The memory-bank digests, row counts, thresholds and calibration counts are
  pinned in source code to the frozen PatchCore 512 model. A bundle cannot
  substitute a different bank or cutoff.
- Dataset images and annotations are hash-checked against the manifest before
  use. Dataset symbolic links are rejected.
- Setting `INSPECTION_ARTIFACT_MANIFEST_SHA256` additionally pins the
  manifest file itself.

Verify a bundle, and optionally the dataset files it references:

```bash
python -B -m edge_runtime.bundle verify
python -B -m edge_runtime.bundle verify --dataset
```

## Obtaining the artifacts

**MVTec AD.** Obtain the dataset from MVTec Software GmbH under its license
(CC BY-NC-SA 4.0) and keep the publisher directory structure. The dataset is
not redistributed here. [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)

**Backbone weights.** The model uses the torchvision
`Wide_ResNet50_2_Weights.IMAGENET1K_V1` file `wide_resnet50_2-95faca4d.pth`.
`weights/backbone.json` must contain at least `{"sha256": "<digest>"}`.
Automatic downloads are disabled at inference time.
[torchvision Wide ResNet50-2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.wide_resnet50_2.html)

**Memory banks and thresholds.** The banks were fitted from normal training
images only, and the thresholds were calibrated on disjoint reserved normals.
`python -m edge_runtime.bundle export` builds a bundle from a research
checkout that holds the frozen fit and calibration receipts. It checks
every receipt and copies the bytes without refitting. Those research records
are not part of this repository. Banks fitted again with
`high_resolution_patchcore` would have new digests. The pinned identities
would then reject them, unless they are deliberately re-frozen as a new model
version. The bundle and its memory banks have not been published.
Redistribution requires a separate rights review of the dataset-derived
banks and the pretrained weights.

## Historical research store

Historical experiment drivers, such as the fitting, robustness and
localization studies, read `INSPECTION_RESEARCH_SOURCE_ROOT` with `dataset/`
and `weights/` subdirectories. They also read research records under
`outputs/` that are not included. These drivers document the original
method and are not needed for operational inspection.
