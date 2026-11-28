"""Portable configuration and integrity checks for externally supplied artifacts.

The source release contains no dataset, pretrained weights or fitted memory
banks. Operational inspection reads a separately prepared artifact bundle
whose manifest records the SHA-256 digest and size of every file. The frozen
identities of the selected PatchCore 512 model are pinned below, so a bundle
cannot silently substitute a different backbone, memory bank or threshold.

Configuration (environment variables):

``INSPECTION_ARTIFACT_ROOT``
    Operational artifact bundle. Default: ``<repository>/artifacts/bundle``.
``INSPECTION_DATASET_ROOT``
    MVTec AD root containing ``bottle/``, ``leather/``, ``carpet/`` and
    ``screw/``. Required only for dashboard dataset replay and evaluation
    annotations. Default: ``<repository>/artifacts/mvtec_ad``.
``INSPECTION_ARTIFACT_MANIFEST_SHA256``
    Optional expected SHA-256 of the bundle ``manifest.json``.
``INSPECTION_RESEARCH_SOURCE_ROOT``
    Research store used by historical experiment scripts (``dataset/`` and
    ``weights/`` layout). Default: ``<repository>/artifacts/research-source``.
``INSPECTION_LOCK_PATH``
    Machine-local GPU ownership lock. Default:
    ``<repository>/.runtime/backend.lock``.
``INSPECTION_ALLOW_UNVALIDATED_GPU``
    Set to ``1`` to run on a CUDA device other than the validated RTX 4050.
    Results on other devices have not been verified.
"""

import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[1]

ENV_ARTIFACT_ROOT = 'INSPECTION_ARTIFACT_ROOT'
ENV_DATASET_ROOT = 'INSPECTION_DATASET_ROOT'
ENV_MANIFEST_SHA256 = 'INSPECTION_ARTIFACT_MANIFEST_SHA256'
ENV_RESEARCH_SOURCE = 'INSPECTION_RESEARCH_SOURCE_ROOT'
ENV_LOCK_PATH = 'INSPECTION_LOCK_PATH'
ENV_ALLOW_UNVALIDATED_GPU = 'INSPECTION_ALLOW_UNVALIDATED_GPU'

SCHEMA = 'edge-ai-inspection/operational-artifacts/v1'
MANIFEST = 'manifest.json'
MAX_MANIFEST_BYTES = 64 * 1024**2
CATEGORIES = ('bottle', 'leather', 'carpet', 'screw')
BACKBONE_PATH = 'weights/wide_resnet50_2-95faca4d.pth'
BACKBONE_METADATA_PATH = 'weights/backbone.json'
BACKBONE_SHA256 = '95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8'
EMBEDDING_DIM = 1536

# Frozen identities of the selected PatchCore 512 model. Thresholds come from
# reserved category normals (higher empirical Q95) and use strict ``>``.
FROZEN_MODEL = {
    'bottle': {'memory_bank_sha256': 'e3fcb70d30b563ffda27467dbea2f056c24c8557ea785055f620b27c1c5ae085',
               'rows': 1720, 'calibration_normals': 41,
               'image': 2.1261000633239746, 'common': 2.0384364128112793},
    'leather': {'memory_bank_sha256': '42ff1ed373ac556cbc7e0ca801236886475d7bdffdceb87c9e1645d71fc65fb8',
                'rows': 2007, 'calibration_normals': 49,
                'image': 1.604966163635254, 'common': 1.6606014966964722},
    'carpet': {'memory_bank_sha256': '662a450c558045f4b2da554cadf2095a700c3a0ca058cbdf9a16066746cc3959',
               'rows': 2293, 'calibration_normals': 56,
               'image': 1.8213690519332886, 'common': 1.9162551164627075},
    'screw': {'memory_bank_sha256': '2ffce45496617044d16bdfbf9db31745b67606bfde6b9dd29cbd4e423e53f68b',
              'rows': 2621, 'calibration_normals': 64,
              'image': 2.102442979812622, 'common': 2.0036227703094482},
}


class ArtifactError(ValueError):
    """Missing, malformed or integrity-violating external artifact."""


def _env_path(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    if not value.strip():
        raise ArtifactError(f'{name} is set but empty')
    return Path(value).expanduser()


def artifact_root():
    return _env_path(ENV_ARTIFACT_ROOT, REPO / 'artifacts' / 'bundle')


def dataset_root():
    return _env_path(ENV_DATASET_ROOT, REPO / 'artifacts' / 'mvtec_ad')


def research_source_root():
    return _env_path(ENV_RESEARCH_SOURCE, REPO / 'artifacts' / 'research-source')


def lock_path():
    return _env_path(ENV_LOCK_PATH, REPO / '.runtime' / 'backend.lock')


def unvalidated_gpu_allowed():
    return os.environ.get(ENV_ALLOW_UNVALIDATED_GPU) == '1'


def sha256_file(path, chunk=1024**2):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def contained_file(root, relative):
    """Resolve a manifest-relative POSIX path without symlinks or escapes."""
    root = Path(root)
    if not isinstance(relative, str) or not relative or '\\' in relative or '\0' in relative:
        raise ArtifactError(f'Unsafe artifact path: {relative!r}')
    parts = relative.split('/')
    if any(p in ('', '.', '..') for p in parts) or PurePosixPath(relative).is_absolute():
        raise ArtifactError(f'Unsafe artifact path: {relative!r}')
    resolved_root = root.resolve()
    path = root.joinpath(*parts)
    current = root
    for part in parts:
        current = current / part
        if current.is_symlink():
            raise ArtifactError(f'Symbolic links are not accepted in artifacts: {relative}')
    if not path.resolve().is_relative_to(resolved_root):
        raise ArtifactError(f'Artifact path escapes its root: {relative}')
    if not path.is_file():
        raise ArtifactError(f'Missing artifact file: {relative}')
    return path


def verify_file(root, relative, record):
    path = contained_file(root, relative)
    if (not isinstance(record, dict) or type(record.get('bytes')) is not int
            or not isinstance(record.get('sha256'), str) or len(record['sha256']) != 64):
        raise ArtifactError(f'Malformed integrity record: {relative}')
    if path.stat().st_size != record['bytes']:
        raise ArtifactError(f'Artifact size mismatch: {relative}')
    if sha256_file(path) != record['sha256']:
        raise ArtifactError(f'Artifact SHA-256 mismatch: {relative}')
    return path


def _finite_positive(value):
    return type(value) is float and math.isfinite(value) and value > 0


def _check_category(name, entry, files):
    frozen = FROZEN_MODEL[name]
    try:
        config = entry['config']
        bank = entry['memory_bank']
        thresholds = entry['thresholds']
    except (KeyError, TypeError) as error:
        raise ArtifactError(f'Incomplete category entry: {name}') from error
    if (config.get('category') != name or config.get('image_size') != 512
            or config.get('backbone') != 'wide_resnet50_2' or config.get('precision') != 'float32'
            or config.get('layers') != ['layer2', 'layer3'] or config.get('num_neighbors') != 9
            or config.get('batch_size') != 1 or config.get('device') != 'cuda:0'):
        raise ArtifactError(f'Unexpected frozen PatchCore configuration: {name}')
    record = files.get(bank.get('path'))
    if (record is None or record['sha256'] != frozen['memory_bank_sha256']
            or bank.get('rows') != frozen['rows'] or bank.get('dim') != EMBEDDING_DIM
            or entry.get('calibration_bank_sha256') != frozen['memory_bank_sha256']):
        raise ArtifactError(f'Memory bank identity differs from the frozen model: {name}')
    if (not all(_finite_positive(thresholds.get(k)) for k in ('image', 'common'))
            or thresholds['image'] != frozen['image'] or thresholds['common'] != frozen['common']
            or thresholds.get('rule') != 'strict-greater-than'
            or entry.get('calibration_normals') != frozen['calibration_normals']):
        raise ArtifactError(f'Thresholds differ from the frozen calibration: {name}')
    quality = entry.get('quality_diagnostics')
    if quality is not None:
        threshold = quality.get('threshold') if isinstance(quality, dict) else None
        if (not isinstance(quality.get('profile'), dict) or not quality['profile'].get('indicators')
                or type(threshold) is not float or not math.isfinite(threshold) or threshold < 0):
            raise ArtifactError(f'Invalid optional quality diagnostic profile: {name}')
    replay = entry.get('replay', [])
    if not isinstance(replay, list) or len(replay) > 1000:
        raise ArtifactError(f'Invalid replay list: {name}')
    for row in replay:
        if not isinstance(row, dict) or not isinstance(row.get('name'), str) or not isinstance(row.get('sha256'), str):
            raise ArtifactError(f'Invalid replay record: {name}')
    if not isinstance(entry.get('annotations', {}), dict):
        raise ArtifactError(f'Invalid annotation identities: {name}')


def load_manifest(root=None, *, verify_files=True):
    """Read and validate the operational bundle. Every check fails closed."""
    root = Path(root) if root is not None else artifact_root()
    path = root / MANIFEST
    if not root.is_dir():
        raise ArtifactError(
            f'Artifact bundle not found at {root}. Set {ENV_ARTIFACT_ROOT} to a prepared bundle '
            '(see docs/ARTIFACTS.md).')
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_MANIFEST_BYTES:
        raise ArtifactError(f'Missing or oversized artifact manifest: {path}')
    expected = os.environ.get(ENV_MANIFEST_SHA256)
    if expected and sha256_file(path) != expected.strip().lower():
        raise ArtifactError(f'Artifact manifest SHA-256 differs from {ENV_MANIFEST_SHA256}')
    try:
        manifest = json.loads(path.read_text(encoding='utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ArtifactError('Artifact manifest is not valid JSON') from error
    if not isinstance(manifest, dict) or manifest.get('schema') != SCHEMA:
        raise ArtifactError(f'Unsupported artifact manifest schema; expected {SCHEMA}')
    files = manifest.get('files')
    categories = manifest.get('categories')
    model = manifest.get('model')
    if not isinstance(files, dict) or not isinstance(categories, dict) or not isinstance(model, dict):
        raise ArtifactError('Artifact manifest is missing files, model or categories')
    if not categories or any(name not in CATEGORIES for name in categories):
        raise ArtifactError('Artifact manifest lists no categories or an unvalidated category')
    backbone = files.get(BACKBONE_PATH)
    if (model.get('backbone_path') != BACKBONE_PATH or backbone is None
            or backbone.get('sha256') != BACKBONE_SHA256 or BACKBONE_METADATA_PATH not in files):
        raise ArtifactError('Backbone identity differs from the frozen Wide ResNet50-2 weights')
    if model.get('input_size') != 512 or model.get('map_size') != 256:
        raise ArtifactError('Unexpected model geometry in artifact manifest')
    for name, entry in categories.items():
        _check_category(name, entry, files)
    if verify_files:
        for relative, record in files.items():
            verify_file(root, relative, record)
        metadata = json.loads(contained_file(root, BACKBONE_METADATA_PATH).read_text())
        if metadata.get('sha256') != BACKBONE_SHA256:
            raise ArtifactError('Backbone metadata identity mismatch')
    manifest['_root'] = str(root)
    return manifest


def category_entry(manifest, category):
    if category not in CATEGORIES:
        raise ValueError(f'Unknown category: {category}')
    entry = manifest['categories'].get(category)
    if entry is None:
        raise ArtifactError(f'Category not present in the artifact bundle: {category}')
    return entry
