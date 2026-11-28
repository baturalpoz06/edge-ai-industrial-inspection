"""Export or verify the portable operational artifact bundle.

``export`` performs *historical research-evidence validation*: it reads a
research checkout's sealed PatchCore 512 fit and calibration receipts, the
frozen quality-diagnostic calibration and the frozen runtime study records,
checks their receipts, and writes a self-contained bundle with a SHA-256
manifest. It requires the local research records and is not needed for
ordinary inspection.

``verify`` performs *operational artifact validation* only: it checks the
bundle manifest, every file digest and the pinned frozen model identities,
and optionally the hashes of the configured dataset replay files.

Usage::

    python -m edge_runtime.bundle export --research-root RESEARCH \\
        --research-source STORE --output BUNDLE
    python -m edge_runtime.bundle verify [--root BUNDLE] [--dataset MVTEC_ROOT]
"""

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import sys

from baseline.data import matching_mask
from inspection.artifacts import (
    BACKBONE_METADATA_PATH, BACKBONE_PATH, BACKBONE_SHA256, CATEGORIES, EMBEDDING_DIM, FROZEN_MODEL,
    MANIFEST, SCHEMA, ArtifactError, contained_file, dataset_root, load_manifest, sha256_file,
)

SIZE = 512
TASK020_RECEIPT = 'fcab83eb1b0f6b365d895e44bf47a4f35288f2045efbd48a840d26e6bb47df57'
QUALITY_STAGE = 'calibrated-composite-quality'


def read(path):
    return json.loads(Path(path).read_text())


def sealed(directory, name):
    """Check one file against its stage receipt; return path, receipt and digest."""
    receipt = read(directory / 'receipt.json')
    record = receipt['artifacts'][name]
    path = directory / name
    if path.is_symlink() or path.stat().st_size != record['bytes'] or sha256_file(path) != record['sha256']:
        raise ArtifactError(f'Historical file differs from its receipt: {path}')
    return path, receipt, record['sha256']


def _historical_category(research, category, task015_sha, quality):
    protocol = read(research / 'outputs/task015/protocol.json')
    config = protocol['categories'][category]['candidates'][str(SIZE)]['config']
    stage = f'{category}-{SIZE}'
    calibration_path, calibration_receipt, _ = sealed(research / 'outputs/task015/calibration' / stage, 'result.json')
    bank_path, fit_receipt, bank_sha = sealed(research / 'outputs/task015/fit' / stage, 'memory-bank.pt')
    for receipt, kind in ((calibration_receipt, 'calibration'), (fit_receipt, 'fit')):
        if (receipt['stage'] != kind or receipt['category'] != category or receipt['size'] != SIZE
                or receipt['protocol_sha256'] != task015_sha):
            raise ArtifactError(f'Historical {kind} receipt owner mismatch: {category}')
    calibration = read(calibration_path)
    frozen = FROZEN_MODEL[category]
    if (calibration['bank_sha256'] != bank_sha or bank_sha != frozen['memory_bank_sha256']
            or calibration['thresholds']['image'] != frozen['image']
            or calibration['thresholds']['common'] != frozen['common']
            or len(calibration['rows']) != frozen['calibration_normals']
            or len(protocol['categories'][category]['splits']['calibration']) != frozen['calibration_normals']):
        raise ArtifactError(f'Historical calibration differs from the frozen model: {category}')
    entry = {
        'config': config,
        'memory_bank': {'path': f'categories/{category}/memory-bank.pt', 'rows': frozen['rows'], 'dim': EMBEDDING_DIM},
        'calibration_bank_sha256': calibration['bank_sha256'],
        'thresholds': {'image': calibration['thresholds']['image'], 'common': calibration['thresholds']['common'],
                       'rule': 'strict-greater-than'},
        'calibration_normals': len(calibration['rows']),
        'quality_diagnostics': quality,
    }
    return entry, bank_path


def _historical_quality(research, category):
    root = research / 'outputs/task019'
    gate = read(root / 'calibration-gate.json')
    freeze = root / 'quality-freeze.json'
    where = root / 'calibration' / category
    receipt = read(where / 'receipt.json')
    if (gate['quality_freeze_sha256'] != sha256_file(freeze)
            or gate['cutoff_receipts'][category] != sha256_file(where / 'receipt.json')
            or receipt['stage'] != QUALITY_STAGE or receipt['category'] != category
            or receipt['condition'] is not None
            or receipt['protocol_sha256'] != sha256_file(root / 'protocol.json')):
        raise ArtifactError(f'Historical quality calibration receipt mismatch: {category}')
    result_path, _, _ = sealed(where, 'result.json')
    return {'profile': read(freeze)['profiles'][category], 'threshold': read(result_path)['threshold'],
            'status': 'experimental-advisory-only'}


def _historical_reference(research, source):
    task020 = research / 'outputs/task020'
    receipt_path = task020 / 'verification.json'
    if sha256_file(receipt_path) != TASK020_RECEIPT:
        raise ArtifactError('Frozen runtime verification record changed')
    receipt = read(receipt_path)
    for name in ('protocol.json', 'summary.json'):
        if sha256_file(task020 / name) != receipt['evidence_sha256'][f'outputs/task020/{name}']:
            raise ArtifactError(f'Frozen runtime study record changed: {name}')
    anchors = receipt['historical_anchors_sha256']
    split_manifest = research / 'outputs/task013/manifest.json'
    if sha256_file(split_manifest) != anchors['outputs/task013/manifest.json']:
        raise ArtifactError('Frozen split manifest changed')
    if sha256_file(research / 'outputs/task015/protocol.json') != anchors['outputs/task015/protocol.json']:
        raise ArtifactError('Frozen PatchCore 512 protocol changed')
    plan, summary = read(task020 / 'protocol.json'), read(task020 / 'summary.json')
    protocol = read(research / 'outputs/task015/protocol.json')
    backend = receipt['recommended_backend']
    if not receipt['passed'] or summary['recommendation']['backend'] != backend:
        raise ArtifactError('Runtime verification and recommendation differ')
    historical = summary['historical'][backend]
    benchmark = summary['benchmark']['pooled'][backend]
    latency = benchmark['stage_latency_ms']['end_to_end_ms']
    reference = {
        'backend': backend, 'scope': 'Retrospective MVTec AD evaluation',
        'historical_images': historical['images'],
        'calibration_normals': sum(len(protocol['categories'][c]['splits']['calibration']) for c in CATEGORIES),
        'metrics': historical['macro_metrics'],
        'historical_benchmark': {
            'median_ms': latency['median'], 'p95_ms': latency['p95'],
            'device': summary['cuda_audit']['gpu']['gpu'],
            'peak_allocated_bytes': benchmark['memory']['warm_peak_allocated_bytes'],
            'peak_reserved_bytes': benchmark['memory']['warm_peak_reserved_bytes'],
        },
    }
    annotations_by_path = read(split_manifest)['inputs']
    replay, annotations = {}, {}
    for category in CATEGORIES:
        names = plan['cases'][category]['historical']
        replay[category] = [{'name': name, 'sha256': plan['inputs'][name]} for name in names]
        annotations[category] = {}
        for name in names:
            mask = matching_mask(name)
            if mask is not None:
                annotations[category][mask] = annotations_by_path[str(source / 'dataset' / mask)]
    return reference, replay, annotations


def export(research, source, output):
    research, source, output = Path(research).resolve(), Path(source).resolve(), Path(output)
    if output.exists():
        raise ArtifactError(f'Refusing to overwrite an existing path: {output}')
    weights = source / BACKBONE_PATH
    if sha256_file(weights) != BACKBONE_SHA256 or read(source / BACKBONE_METADATA_PATH)['sha256'] != BACKBONE_SHA256:
        raise ArtifactError('Research backbone identity mismatch')
    task015_sha = sha256_file(research / 'outputs/task015/protocol.json')
    reference, replay, annotations = _historical_reference(research, source)
    categories, copies = {}, {BACKBONE_PATH: weights, BACKBONE_METADATA_PATH: source / BACKBONE_METADATA_PATH}
    for category in CATEGORIES:
        entry, bank = _historical_category(research, category, task015_sha,
                                           _historical_quality(research, category))
        entry['replay'] = replay[category]
        entry['annotations'] = annotations[category]
        categories[category] = entry
        copies[entry['memory_bank']['path']] = bank
    staging = output.with_name(output.name + '.staging')
    if staging.exists():
        raise ArtifactError(f'Remove the incomplete staging directory first: {staging}')
    files = {}
    try:
        for relative, origin in copies.items():
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin, target)
            digest = sha256_file(target)
            if digest != sha256_file(origin):
                raise ArtifactError(f'Copy verification failed: {relative}')
            files[relative] = {'bytes': target.stat().st_size, 'sha256': digest}
        manifest = {
            'schema': SCHEMA,
            'model': {'name': 'PatchCore 512 / Wide ResNet50-2 IMAGENET1K_V1',
                      'default_backend': reference['backend'], 'precision': 'fp32',
                      'input_size': SIZE, 'map_size': 256, 'backbone_path': BACKBONE_PATH},
            'files': files,
            'categories': categories,
            'evaluation_reference': reference,
            'dataset': {'name': 'MVTec AD', 'layout': '<category>/test/<defect>/<file> and '
                        '<category>/ground_truth/<defect>/<file>_mask.png',
                        'note': 'Images and annotations are not part of the bundle.'},
            'provenance': {'created_utc': dt.datetime.now(dt.UTC).isoformat(),
                           'method': 'Exported from receipt-checked frozen research artifacts; no refitting.'},
        }
        with (staging / MANIFEST).open('x', encoding='utf-8') as handle:
            json.dump(manifest, handle, indent=1, sort_keys=True, allow_nan=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        load_manifest(staging)
        staging.rename(output)
    except BaseException:
        print(f'Export failed; incomplete files remain in {staging} for inspection.', file=sys.stderr)
        raise
    return sha256_file(output / MANIFEST)


def verify(root=None, dataset=None):
    manifest = load_manifest(root)
    summary = {'root': manifest['_root'], 'schema': manifest['schema'], 'files': len(manifest['files']),
               'categories': sorted(manifest['categories']),
               'quality_diagnostics': sorted(c for c, e in manifest['categories'].items()
                                             if e.get('quality_diagnostics') is not None)}
    if dataset is not None:
        checked = 0
        for category, entry in manifest['categories'].items():
            rows = [(r['name'], r['sha256']) for r in entry['replay']] + list(entry['annotations'].items())
            for name, expected in rows:
                path = contained_file(dataset, name)
                if sha256_file(path) != expected:
                    raise ArtifactError(f'Dataset file SHA-256 mismatch: {name}')
                checked += 1
        summary['dataset_files_checked'] = checked
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    commands = parser.add_subparsers(dest='command', required=True)
    out = commands.add_parser('export', help='Create a bundle from local frozen research records')
    out.add_argument('--research-root', type=Path, required=True)
    out.add_argument('--research-source', type=Path, required=True)
    out.add_argument('--output', type=Path, required=True)
    check = commands.add_parser('verify', help='Verify an operational bundle')
    check.add_argument('--root', type=Path)
    check.add_argument('--dataset', type=Path, nargs='?', const=True,
                       help='Also verify replay and annotation hashes (default root if no value)')
    args = parser.parse_args(argv)
    try:
        if args.command == 'export':
            print(json.dumps({'manifest_sha256': export(args.research_root, args.research_source, args.output)}))
        else:
            dataset = dataset_root() if args.dataset is True else args.dataset
            print(json.dumps(verify(args.root, dataset), indent=1))
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f'Artifact {args.command} failed: {error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
