# Reproducibility and setup

The system was developed and verified on a single workstation. This document
separates what was verified there from what a new environment still has to
establish. A clean installation on another machine has **not** been verified.

## Verified environment

| Component | Verified setting |
| --- | --- |
| Operating system | Ubuntu 24.04.1 LTS on WSL2 (Linux 6.6, x86-64) |
| Interpreter | Python 3.12.3 |
| Deep learning stack | PyTorch 2.14.1 (CUDA 13.0 build), torchvision 0.29.1, Anomalib 2.7.0, timm 1.0.30 |
| Imaging and tests | Pillow 12.3.0, OpenCV headless 4.12.0.88, NumPy 2.2.6, pytest 9.1.1 |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU (6 GiB), driver 617.14, cuDNN 9.24.0 |
| Reference settings | Batch size 1, deterministic eager FP32, IEEE FP32 matmul and convolution, seed 42, `cuda:0` |

On WSL2, the Windows NVIDIA driver exposes CUDA inside the Linux guest.
Confirm device discovery before staging artifacts.
[Microsoft WSL](https://learn.microsoft.com/en-us/windows/wsl/install) ·
[NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)

Inspection requires a CUDA GPU. There is no CPU fallback. The runtime
admits the validated RTX 4050 by default. `INSPECTION_ALLOW_UNVALIDATED_GPU=1`
admits another CUDA device. Score and mask parity on such devices is
unverified.

## Dependencies

`requirements/base.in` lists the direct dependencies with exact versions.
They were resolved from PyPI. The PyPI `torch==2.14.1` and
`torchvision==0.29.1` wheels are CUDA 13.0 builds and pull in the NVIDIA CUDA
runtime wheels. A host driver that supports CUDA 13.0 is therefore required.
FrEIA 0.2, a mandatory Anomalib dependency, is published as source only
and is built locally during installation.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements/base.in
.venv/bin/python -m pip check
.venv/bin/python -B -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

These commands were **not** run in a clean environment for this release.
The verified environment was installed offline from a reviewed, hash-checked
wheelhouse. `requirements/base-linux-x86_64-py312.replay.lock` records the
exact 107 distributions and their SHA-256 values. The FrEIA entry in that
lock is the hash of the locally built wheel, so `--require-hashes`
installation from PyPI does not reproduce it without the same wheel. Use the
lock as the reference record of the verified environment.

## Artifacts

Configure the external bundle and dataset as described in
[ARTIFACTS.md](ARTIFACTS.md), then verify them:

```bash
export INSPECTION_ARTIFACT_ROOT=/path/to/bundle
export INSPECTION_DATASET_ROOT=/path/to/mvtec_ad
.venv/bin/python -B -m edge_runtime.bundle verify --dataset
```

## Headless inference

```bash
.venv/bin/python -B -m edge_runtime bottle "$INSPECTION_DATASET_ROOT/bottle/test/good/000.png" \
  --arrays /tmp/inspection-result.npz
```

The command prints JSON with the backend, model and bank identities,
anomaly score, frozen cutoffs, decision, mask pixel count and stage timings.
`--arrays` writes the 256 × 256 score map and binary mask. `--backend`
selects one of the experimental CUDA variants. `--quality-diagnostics` adds
the advisory measurements. Any input image of a validated category can be
used. Scores are distances from the normal memory bank, not probabilities.

## Dashboard

```bash
.venv/bin/python -B -m dashboard --port 8765
```

Open [http://localhost:8765/](http://localhost:8765/). The server binds to
127.0.0.1 only. See [DASHBOARD.md](DASHBOARD.md).

## Tests

```bash
.venv/bin/python -B -m pytest -q
```

The default target needs neither a GPU nor external artifacts. With the
artifact variables set, the artifact-dependent tests also run and compare
eight representative predictions with the frozen reference on CUDA. See
[TESTING.md](TESTING.md).

## Fitting and calibration method

The bank and threshold procedure is implemented in `baseline/` and
`high_resolution_patchcore/`. For each category, the frozen split separates
fitting normals, reserved calibration normals and the retrospective test images.
Fitting extracts pooled layer2/layer3 patch embeddings from the fitting
normals, applies a fixed-seed sparse random projection for the greedy
k-center coreset search, and retains a coreset of the original bank
cardinality (1,720 / 2,007 / 2,293 / 2,621 rows for Bottle / Leather / Carpet /
Screw). Calibration takes the higher empirical 95th percentile of the image
scores and of the per-image maximum common-map scores on the reserved
normals. Both decisions use a strict greater-than comparison.

The original drivers depend on the frozen split manifests and the sealed
research receipts. These records are kept outside the repository, so a
public checkout cannot rerun the historical fitting end to end. A sanitized
split manifest (relative sample identifiers and fit/calibration/test
assignments) was considered but is not published. Its redistribution status
as dataset-derived material has not been established, and reproducing the
frozen banks bit for bit from such a manifest has not been verified. A refit
produces new bank digests and must be versioned as a new model, not
presented as the frozen one.

## Determinism and verification evidence

The reference backend enables deterministic algorithms, disables cuDNN
benchmarking, uses IEEE FP32 for matmul and convolution, and sets
`CUBLAS_WORKSPACE_CONFIG=:4096:8`. On the verified workstation, the
release-candidate runtime reproduced all 484 frozen historical predictions
bit for bit when loading the external bundle: image scores, image decisions,
256 × 256 score maps and binary masks. Determinism across GPUs, drivers or
library versions has not been established.
