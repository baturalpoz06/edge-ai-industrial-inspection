"""Portable contracts for the operational artifact bundle, catalog and startup errors.

All fixtures are synthetic: tiny placeholder files stand in for weights and
memory banks, and the pinned frozen identities are patched to match them.
No dataset image, pretrained weight or fitted bank is used.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from inspection import artifacts
from inspection.artifacts import ArtifactError, load_manifest

REPO = Path(__file__).resolve().parents[1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(root, relative, data):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {'bytes': len(data), 'sha256': sha(data)}


def replay_names(category):
    groups = ('good', 'broken_small', 'broken_large', 'contamination') if category == 'bottle' else (
        'good', 'color', 'cut', 'hole')
    return [f'{category}/test/{group}/{i:03d}.png' for group in groups for i in range(2)]


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    """A synthetic two-category bundle and dataset with patched frozen identities."""
    root, dataset = tmp_path / 'bundle', tmp_path / 'dataset'
    weights = b'synthetic-backbone'
    files = {artifacts.BACKBONE_PATH: write(root, artifacts.BACKBONE_PATH, weights)}
    files[artifacts.BACKBONE_METADATA_PATH] = write(
        root, artifacts.BACKBONE_METADATA_PATH, json.dumps({'sha256': sha(weights)}).encode())
    frozen, categories = {}, {}
    for index, category in enumerate(('bottle', 'leather')):
        bank = f'categories/{category}/memory-bank.pt'
        files[bank] = write(root, bank, f'synthetic-bank-{category}'.encode())
        frozen[category] = {'memory_bank_sha256': files[bank]['sha256'], 'rows': 10 + index,
                            'calibration_normals': 5, 'image': 2.5, 'common': 2.25}
        replay, annotations = [], {}
        for n, name in enumerate(replay_names(category)):
            image = np.full((8, 8, 3), n, np.uint8)
            path = dataset / name
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(image).save(path)
            replay.append({'name': name, 'sha256': sha(path.read_bytes())})
            if '/good/' not in name:
                mask = name.replace('/test/', '/ground_truth/').replace('.png', '_mask.png')
                mask_path = dataset / mask
                mask_path.parent.mkdir(parents=True, exist_ok=True)
                values = np.zeros((8, 8), np.uint8)
                values[2:4, 2:6] = 255
                Image.fromarray(values).save(mask_path)
                annotations[mask] = sha(mask_path.read_bytes())
        categories[category] = {
            'config': {'category': category, 'image_size': 512, 'backbone': 'wide_resnet50_2',
                       'precision': 'float32', 'layers': ['layer2', 'layer3'], 'num_neighbors': 9,
                       'batch_size': 1, 'device': 'cuda:0'},
            'memory_bank': {'path': bank, 'rows': 10 + index, 'dim': 1536},
            'calibration_bank_sha256': files[bank]['sha256'],
            'thresholds': {'image': 2.5, 'common': 2.25, 'rule': 'strict-greater-than'},
            'calibration_normals': 5, 'quality_diagnostics': None,
            'replay': replay, 'annotations': annotations,
        }
    manifest = {
        'schema': artifacts.SCHEMA,
        'model': {'default_backend': 'pytorch-cuda-reference', 'input_size': 512, 'map_size': 256,
                  'backbone_path': artifacts.BACKBONE_PATH},
        'files': files, 'categories': categories,
        'evaluation_reference': {'backend': 'pytorch-cuda-reference', 'scope': 'synthetic fixture',
                                 'historical_images': 16, 'calibration_normals': 10, 'metrics': {},
                                 'historical_benchmark': {}},
    }
    (root / 'manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setattr(artifacts, 'FROZEN_MODEL', frozen)
    monkeypatch.setattr(artifacts, 'BACKBONE_SHA256', sha(weights))
    for name in (artifacts.ENV_ARTIFACT_ROOT, artifacts.ENV_DATASET_ROOT, artifacts.ENV_MANIFEST_SHA256):
        monkeypatch.delenv(name, raising=False)
    return root, dataset, manifest


def rewrite(root, manifest):
    (root / 'manifest.json').write_text(json.dumps(manifest))


def test_valid_bundle_loads_and_reports_categories(bundle):
    root, _, _ = bundle
    manifest = load_manifest(root)
    assert sorted(manifest['categories']) == ['bottle', 'leather']
    assert artifacts.category_entry(manifest, 'bottle')['thresholds']['image'] == 2.5
    with pytest.raises(ArtifactError, match='not present'):
        artifacts.category_entry(manifest, 'carpet')
    with pytest.raises(ValueError, match='Unknown category'):
        artifacts.category_entry(manifest, '../bottle')


def test_missing_bundle_names_the_configuration_variable(tmp_path, monkeypatch):
    monkeypatch.setenv(artifacts.ENV_ARTIFACT_ROOT, str(tmp_path / 'absent'))
    with pytest.raises(ArtifactError, match=artifacts.ENV_ARTIFACT_ROOT):
        load_manifest()
    monkeypatch.setenv(artifacts.ENV_ARTIFACT_ROOT, '  ')
    with pytest.raises(ArtifactError, match='empty'):
        artifacts.artifact_root()


@pytest.mark.parametrize('mutation, message', [
    (lambda root, m: (root / 'categories/bottle/memory-bank.pt').write_bytes(b'synthetic-bank-bottlX'), 'SHA-256'),
    (lambda root, m: (root / 'categories/bottle/memory-bank.pt').write_bytes(b'short'), 'size'),
    (lambda root, m: (root / 'categories/leather/memory-bank.pt').unlink(), 'Missing artifact'),
])
def test_file_tampering_fails_closed(bundle, mutation, message):
    root, _, manifest = bundle
    mutation(root, manifest)
    with pytest.raises(ArtifactError, match=message):
        load_manifest(root)


def test_manifest_cannot_substitute_frozen_identities(bundle):
    root, _, original = bundle
    cases = [
        (lambda m: m['categories']['bottle']['thresholds'].update(image=2.4), 'Thresholds'),
        (lambda m: m['categories']['bottle']['thresholds'].update(rule='greater-or-equal'), 'Thresholds'),
        (lambda m: m['categories']['bottle']['memory_bank'].update(rows=11), 'Memory bank'),
        (lambda m: m['categories']['bottle']['config'].update(image_size=256), 'configuration'),
        (lambda m: m['categories'].update(pill=m['categories']['bottle']), 'unvalidated category'),
        (lambda m: m.update(schema='other/v0'), 'schema'),
        (lambda m: m['model'].update(input_size=256), 'geometry'),
        (lambda m: m['files'][artifacts.BACKBONE_PATH].update(sha256='0' * 64), 'Backbone'),
    ]
    for mutate, message in cases:
        manifest = copy.deepcopy(original)
        mutate(manifest)
        rewrite(root, manifest)
        with pytest.raises(ArtifactError, match=message):
            load_manifest(root)


@pytest.mark.parametrize('relative', ['../outside.bin', '/etc/passwd', 'weights\\x.bin', 'a/./b', ''])
def test_unsafe_manifest_paths_are_rejected(bundle, relative):
    root, _, manifest = bundle
    manifest = copy.deepcopy(manifest)
    manifest['files'][relative] = {'bytes': 1, 'sha256': '0' * 64}
    rewrite(root, manifest)
    with pytest.raises(ArtifactError, match='Unsafe artifact path'):
        load_manifest(root)


def test_symbolic_links_inside_the_bundle_are_rejected(bundle, tmp_path):
    root, _, _ = bundle
    target = root / 'categories/bottle/memory-bank.pt'
    outside = tmp_path / 'outside.pt'
    outside.write_bytes(target.read_bytes())
    target.unlink()
    target.symlink_to(outside)
    with pytest.raises(ArtifactError, match='Symbolic links'):
        load_manifest(root)


def test_pinned_manifest_digest(bundle, monkeypatch):
    root, _, _ = bundle
    monkeypatch.setenv(artifacts.ENV_MANIFEST_SHA256, sha((root / 'manifest.json').read_bytes()))
    load_manifest(root)
    monkeypatch.setenv(artifacts.ENV_MANIFEST_SHA256, '0' * 64)
    with pytest.raises(ArtifactError, match=artifacts.ENV_MANIFEST_SHA256):
        load_manifest(root)


def test_invalid_optional_quality_profile_is_rejected(bundle):
    root, _, manifest = bundle
    manifest = copy.deepcopy(manifest)
    manifest['categories']['bottle']['quality_diagnostics'] = {'profile': {'indicators': []}, 'threshold': 1.0}
    rewrite(root, manifest)
    with pytest.raises(ArtifactError, match='quality'):
        load_manifest(root)


def test_catalog_reads_replay_and_annotations_from_bundle(bundle):
    from dashboard.catalog import Catalog

    root, dataset, _ = bundle
    catalog = Catalog(root, dataset)
    assert list(catalog.categories) == ['bottle', 'leather']
    assert catalog.project['backend'] == 'pytorch-cuda-reference'
    assert [len(catalog.frames(c, 'demo')) for c in catalog.categories] == [8, 8]
    row = catalog.frames('bottle', 'test')[2]
    assert catalog.checked_path(row, 'bottle') == dataset.resolve() / row['name']
    mask = catalog.ground_truth(row, 'bottle')
    assert mask.shape == (256, 256) and mask.dtype == np.bool_ and mask.any()
    assert catalog.ground_truth(catalog.frames('bottle', 'test')[0], 'bottle') is None
    for bad in ({'name': 'bottle/test/../../x.png', 'sha256': row['sha256']},
                {'name': '/bottle/test/good/000.png', 'sha256': row['sha256']},
                {'name': 'leather/test/good/000.png', 'sha256': row['sha256']}):
        with pytest.raises(ValueError):
            catalog.checked_path(bad, 'bottle')
    with pytest.raises(ValueError):
        catalog.frames('carpet', 'test')
    with pytest.raises(ValueError):
        catalog.frames('bottle', '../../etc')


def test_catalog_rejects_changed_or_linked_dataset_files(bundle, tmp_path):
    from dashboard.catalog import Catalog

    root, dataset, _ = bundle
    catalog = Catalog(root, dataset)
    row = catalog.frames('bottle', 'test')[0]
    path = dataset / row['name']
    Image.fromarray(np.full((8, 8, 3), 200, np.uint8)).save(path)
    with pytest.raises(ValueError, match='identity'):
        catalog.checked_path(row, 'bottle')
    path.unlink()
    path.symlink_to(tmp_path / 'elsewhere.png')
    with pytest.raises(ValueError):
        catalog.checked_path(row, 'bottle')


def test_catalog_requires_configured_dataset(bundle, tmp_path):
    from dashboard.catalog import Catalog

    root, _, _ = bundle
    with pytest.raises(ValueError, match=artifacts.ENV_DATASET_ROOT):
        Catalog(root, tmp_path / 'missing')


def test_runtime_reports_missing_bundle_without_cuda_work(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from edge_runtime import runtime

    monkeypatch.setenv(artifacts.ENV_ARTIFACT_ROOT, str(tmp_path / 'absent'))
    monkeypatch.setattr(runtime, 'configure_cuda', lambda: None)
    monkeypatch.setattr(runtime, 'BackendLease', nullcontext)
    with pytest.raises(runtime.RuntimeInitializationError, match='Artifact bundle not found'):
        with runtime.open_runtime('bottle'):
            pass


def test_lock_path_is_configurable(tmp_path, monkeypatch):
    from dashboard.lease import BackendLease

    monkeypatch.setenv(artifacts.ENV_LOCK_PATH, str(tmp_path / 'locks' / 'gpu.lock'))
    with BackendLease() as lease:
        assert lease.path == tmp_path / 'locks' / 'gpu.lock' and lease.path.exists()


def test_unvalidated_gpu_requires_explicit_opt_in(monkeypatch):
    monkeypatch.delenv(artifacts.ENV_ALLOW_UNVALIDATED_GPU, raising=False)
    assert not artifacts.unvalidated_gpu_allowed()
    monkeypatch.setenv(artifacts.ENV_ALLOW_UNVALIDATED_GPU, 'yes')
    assert not artifacts.unvalidated_gpu_allowed()
    monkeypatch.setenv(artifacts.ENV_ALLOW_UNVALIDATED_GPU, '1')
    assert artifacts.unvalidated_gpu_allowed()


def run_module(args, env_root, tmp_path):
    env = {**os.environ, artifacts.ENV_ARTIFACT_ROOT: str(env_root),
           artifacts.ENV_DATASET_ROOT: str(tmp_path / 'no-dataset'),
           artifacts.ENV_LOCK_PATH: str(tmp_path / 'backend.lock'), 'PYTHONDONTWRITEBYTECODE': '1'}
    return subprocess.run([sys.executable, '-B', '-m', *args], cwd=REPO, env=env, capture_output=True,
                          text=True, timeout=120)


def test_dashboard_startup_fails_visibly_without_artifacts(tmp_path):
    result = run_module(['dashboard', '--port', '18999'], tmp_path / 'absent', tmp_path)
    assert result.returncode == 1
    assert 'DASHBOARD ERROR' in result.stdout and artifacts.ENV_ARTIFACT_ROOT in result.stdout


def test_bundle_verify_command_fails_visibly_without_artifacts(tmp_path):
    result = run_module(['edge_runtime.bundle', 'verify'], tmp_path / 'absent', tmp_path)
    assert result.returncode == 1 and 'Artifact verify failed' in result.stderr


def test_bundle_export_refuses_to_overwrite(tmp_path):
    from edge_runtime.bundle import export

    with pytest.raises(ArtifactError, match='overwrite'):
        export(tmp_path, tmp_path, tmp_path)
