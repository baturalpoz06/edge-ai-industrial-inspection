"""Artifact-dependent checks of the frozen PatchCore 512 runtime and dashboard catalog.

These tests need the externally prepared operational bundle and the MVTec AD
dataset (see docs/ARTIFACTS.md); the CUDA parity test also needs a CUDA GPU.
Reference values are the frozen historical PatchCore 512 predictions on the
common 256 x 256 grid: image score, image decision, binary-mask pixel count
and the SHA-256 of the float32 score map.
"""
import hashlib

import numpy as np
import pytest

pytestmark = pytest.mark.requires_artifacts

REFERENCE = {
    'bottle/test/good/000.png': (1.7999837398529053, 'NORMAL', 0,
                                 '65f44ca2a08b7d7f37078e3a821157790b2a2cd75619edad18c03ffb4032db62'),
    'bottle/test/broken_large/000.png': (3.2599565982818604, 'ANOMALY', 12525,
                                         '73d3f1a1cd0c81c1c9d48e92c2d763e36490b0836d9dff6f847775e6c234aed6'),
    'leather/test/good/000.png': (1.5571502447128296, 'NORMAL', 0,
                                  '4ec2a4aeceda04a97eeddf7fd4a630fac1caae6d3d68c796d3efe3535746672e'),
    'leather/test/color/000.png': (3.1924660205841064, 'ANOMALY', 3697,
                                   '69784bced4249d5148ca3019b5491289c38ae68766ca1fdd5591954d76576437'),
    'carpet/test/good/000.png': (1.7294855117797852, 'NORMAL', 0,
                                 '7c60f80efe7e21f6683e6172909ebf739844776644c2af2398dc0c1f81489d74'),
    'carpet/test/color/000.png': (2.9902617931365967, 'ANOMALY', 6125,
                                  '285eaf907529747b8331204fed2c0dcdb8a03aaa42c8195552b174207cfb077e'),
    'screw/test/good/000.png': (1.871161937713623, 'NORMAL', 0,
                                'a506282e8f369b0b03c6330666c8310750ab9bbb5cd86ab0185abd9e52bbbeaa'),
    'screw/test/manipulated_front/000.png': (2.166736364364624, 'ANOMALY', 139,
                                             'a395e4601222d4883c161888a5abc15c517be6ee5fc77c1b02bd822290e1d96e'),
}


def test_bundle_and_dataset_verify():
    from edge_runtime.bundle import verify
    from inspection.artifacts import dataset_root

    summary = verify(dataset=dataset_root())
    assert summary['categories'] == ['bottle', 'carpet', 'leather', 'screw']
    assert summary['dataset_files_checked'] == 484 + 363


def test_catalog_lists_the_frozen_evaluation_cohort():
    from dashboard.catalog import Catalog

    catalog = Catalog()
    assert [len(catalog.frames(c, 'test')) for c in catalog.categories] == [83, 124, 117, 160]
    assert catalog.project['historical_images'] == 484
    assert catalog.project['calibration_normals'] == 210


def test_runtime_reproduces_frozen_reference_predictions():
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('CUDA device required; there is no CPU fallback')
    from edge_runtime.runtime import open_runtime
    from inspection.artifacts import dataset_root

    for category in ('bottle', 'leather', 'carpet', 'screw'):
        with open_runtime(category) as runtime:
            assert runtime.identity.backend == 'pytorch-cuda-reference'
            for name, (score, decision, pixels, map_sha) in REFERENCE.items():
                if not name.startswith(category + '/'):
                    continue
                result = runtime.inspect_file(dataset_root() / name)
                assert result.anomaly_score == score, name
                assert result.image_decision == decision, name
                assert int(result.binary_mask.sum()) == pixels, name
                grid = np.ascontiguousarray(result.score_map)
                assert grid.shape == (256, 256) and grid.dtype == np.float32
                assert hashlib.sha256(grid.tobytes()).hexdigest() == map_sha, name
