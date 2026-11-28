# Test contract

Tests fall into three groups. Markers and automatic skipping are defined in
`tests/conftest.py` and `pyproject.toml`.

| Group | Marker | Runs when | Covers |
| --- | --- | --- | --- |
| Functional unit tests | none | Always; no GPU, dataset or model artifacts | Preprocessing, split and leakage rules, metrics, calibration statistics, strict thresholds, map and mask rendering, dashboard state machine, HTTP security boundary, upload limits, lease ownership, artifact-manifest integrity, catalog path safety, startup error handling, corruption transforms, localization and research utilities |
| Artifact-dependent tests | `requires_artifacts` | `INSPECTION_ARTIFACT_ROOT` and `INSPECTION_DATASET_ROOT` are set | Bundle and dataset hash verification, the frozen 484-image catalog, CUDA parity of eight representative predictions with the frozen reference |
| Research-store tests | `requires_research_source` | `INSPECTION_RESEARCH_SOURCE_ROOT` is set | The early single-category inspection application with its research store layout |
| Historical integrity checks | `historical` | A full research checkout and `INSPECTION_HISTORICAL_EVIDENCE=1` | Preservation of sealed experiment records and source lineage in the private research archive |

The synthetic fixtures use generated images, placeholder artifact files and
patched identities. They contain no dataset images, weights or banks. One
early inspection test writes a temporary run directory under
`outputs/task009/`, which Git ignores, and removes its contents afterwards.

## Commands

```bash
# Portable target (CPU only, no external inputs)
.venv/bin/python -B -m pytest -q

# Artifact-dependent target (needs the bundle, MVTec AD and a CUDA GPU)
INSPECTION_ARTIFACT_ROOT=/path/to/bundle INSPECTION_DATASET_ROOT=/path/to/mvtec_ad \
  .venv/bin/python -B -m pytest -q -m requires_artifacts
```

## Recorded results

These results come from the verification workstation
([REPRODUCIBILITY.md](REPRODUCIBILITY.md)), using the release tree and the
existing environment.

| Run | Passed | Failed | Skipped |
| --- | ---: | ---: | ---: |
| Portable target, CUDA hidden, no artifact variables | 245 | 0 | 22 (5 artifact-dependent, 2 research-store, 15 historical) |
| `requires_artifacts or requires_research_source`, external bundle, dataset and RTX 4050 | 7 | 0 | 0 |

The historical integrity checks are not part of the public contract. They
validate records that are not published. In the full research checkout, a
separately recorded run retained four historical preservation failures. Three
concern a documented, accepted revision of a local project-configuration
file. One concerns an approved dashboard source transition.

## Changes relative to the research test suite

To separate the groups, the release copies of the tests were changed as
follows. The research repository keeps its original tests.

- Markers were added to the tests that read sealed research records
  (`historical`), the external bundle (`requires_artifacts`) or the
  research store (`requires_research_source`).
- Two reporting tests import a historical evidence helper inside the test
  instead of at module import. Test discovery therefore does not depend on
  the excluded helper.
- The dashboard catalog test for the historical dataset-validation receipt was
  removed because the portable catalog no longer reads that receipt. Its
  fail-closed behavior is covered by the new tamper tests in
  `tests/test_artifacts.py`.
- A SuperSimpleNet recovery-transition test was removed. It exercised a
  private historical record of local configuration-file changes.
- `tests/test_artifacts.py` and `tests/test_artifact_runtime.py` were added.

Private offline-installation tooling, its tests, and the browser and
end-to-end harnesses tied to sealed run directories are not included.
