# Source changes for the portable release

The public source tree was derived from the original research checkout with
an explicit file allowlist. The changes below make the runtime portable and
separate operational artifact validation from the validation of historical
research evidence. Scientific behavior is unchanged. The preprocessing,
backbone features, nearest-neighbor scoring, image-score reweighting, common
grid geometry, frozen thresholds and strict `>` semantics are untouched.

## Operational runtime and dashboard

| File | Change |
| --- | --- |
| `inspection/artifacts.py` (new) | Environment-configurable artifact, dataset, research-store and lock locations. Bundle manifest schema and loader with per-file SHA-256 and size checks, symlink and path-escape rejection, and pinned frozen identities (backbone, memory banks, thresholds, calibration counts). Optional manifest digest pin and an explicit opt-in for unvalidated GPUs. |
| `edge_runtime/bundle.py` (new) | `export` reads the sealed historical fit, calibration, quality and runtime-study records from a research checkout, checks their receipts and writes a bundle without refitting. `verify` checks a bundle and optionally the dataset files it lists. |
| `edge_runtime/runtime.py` | Reads the configuration, thresholds, backbone and memory bank from the verified bundle instead of the historical `outputs/task015` records and the fixed store path. Reads the optional quality profile from the bundle instead of the `outputs/task019` records. The model is built with the unchanged `baseline.run.build_model`. |
| `dashboard/catalog.py` | Reads the replay cohort, annotation identities and evaluation reference from the bundle manifest instead of the historical runtime-study receipts. The demo-sample selection, path validation, symlink rejection and hash checks are unchanged. The dataset root is configurable. |
| `dashboard/lease.py` | The lock path is configurable (`INSPECTION_LOCK_PATH`, default `.runtime/backend.lock`). |
| `high_resolution_patchcore/runtime.py` | `configure_cuda` keeps the RTX 4050 admission rule. `INSPECTION_ALLOW_UNVALIDATED_GPU=1` can explicitly admit another CUDA device. The error now distinguishes a missing CUDA device. |
| `inspection/registry.py` | The historical research store path comes from `INSPECTION_RESEARCH_SOURCE_ROOT` instead of a fixed absolute path. |

## Historical research drivers

These modules document how the published results were produced. They still
need the research records under `outputs/`, which are not included.

| File | Change |
| --- | --- |
| `padim_baseline/run.py`, `multicategory/protocol.py`, `reference_localization/protocol.py`, `quality_supervisor/protocol.py`, `calibration_analysis/run.py` | The fixed absolute research-store path was replaced with `inspection.artifacts.research_source_root()`. |
| `robustness/report.py` | A generated-report sentence names the configurable research store instead of an absolute path. |
| `calibration_analysis/run.py`, `edge_runtime/study_protocol.py`, `supersimple/state.py` | Local development-environment control files were removed from the historical preservation lists. These files are not part of the source release. |
| `multicategory/report.py`, `calibration_analysis/report.py`, `robustness/report.py` | Generated-report wording refers to the project owner and to the local development-environment configuration. A status label reads "implementation report". |

## Dependencies

`requirements/base.in` pins FrEIA as `FrEIA==0.2` instead of a local wheel
path and documents the CUDA 13.0 PyTorch build.

## Not included

The following stay in the research archive: the datasets, weights, banks,
predictions and all `outputs/` records. Also excluded are the historical
task reports and `docs/evidence/`, the offline wheelhouse installation
tooling and its tests, and the historical receipt generators
(`edge_runtime/verify.py`, `quality_supervisor/verify.py`,
`reference_localization/verify.py`). The browser and end-to-end harnesses
bound to sealed run directories, the local environment smoke scripts and
all machine-local development-environment configuration are excluded as well.

Test changes are listed in [TESTING.md](TESTING.md).
