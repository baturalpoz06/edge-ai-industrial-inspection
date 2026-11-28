"""Verify committed optimizer logs and preserve interrupted attempts verbatim."""
import datetime
import hashlib
import io
import json
import math
import tempfile
from pathlib import Path

import numpy as np

from multicategory.state import Inconsistent, atomic_file, durable_mkdir, inspect_stage, publish, seal


LOSSES = ('total', 'map_focal', 'map_truncated_l1', 'score_focal')
COUNTS = ('synthetic_batch', 'synthetic_anomalous', 'synthetic_positive_pixels')
# Read-only recovery preflight identities for the historical unbound Bottle log.
LEGACY_BOTTLE_ATTEMPT = 'bottle-updates-1793435264610597956.jsonl'
LEGACY_MANIFEST_SHA256 = '3801da669a2fbf68eb3dc63b178326615146e4c1af0b6dddcd1d0b78b22143cf'
LEGACY_BOTTLE_EPOCHS = 59
LEGACY_BOTTLE_RAW_SHA256 = 'aaca8db5dbff4f78823f926a76b8a445604557cf80c60e75b43b4da31a0e2af4'
LEGACY_BOTTLE_BOUNDARY = 1576056
LEGACY_BOTTLE_PREFIX_SHA256 = '5ebec98d1bcf22d82b4c7c3f556e9211de05dd8c67f16d7a3245c5294b0c2bc2'
LEGACY_BOTTLE_CHECKPOINT_SHA256 = '4fab4b6a49f45f309a63fa32667449323732ea05f887bb7fb943f8dde471bb3a'


def _sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def _unique_fields(fields):
    row = dict(fields)
    if len(row) != len(fields):
        raise ValueError('Duplicate log field')
    return row


def _read_attempt(path, category, per_epoch):
    attempt = path.name.removeprefix(category + '-updates-').removesuffix('.jsonl')
    if not attempt.isascii() or not attempt.isdecimal():
        raise Inconsistent(f'Invalid training attempt filename: {path}')
    raw = path.read_bytes()
    parsed = 0
    rows = {}
    prior = None
    for line in io.BytesIO(raw):
        try:
            row = json.loads(line, object_pairs_hook=_unique_fields)
            update, epoch = row['update'], row['epoch']
            if (not line.endswith(b'\n') or row['attempt'] != attempt
                    or type(update) is not int or type(epoch) is not int
                    or update < 1 or epoch != (update - 1) // per_epoch + 1
                    or (prior is None and (update - 1) % per_epoch != 0)
                    or (prior is not None and update != prior + 1)
                    or any(type(row[key]) not in (int, float) or not math.isfinite(row[key])
                           or row[key] < 0 for key in (*LOSSES, 'seconds'))
                    or any(type(row[key]) is not int or row[key] < 0 for key in COUNTS)
                    or row['synthetic_anomalous'] > row['synthetic_batch']):
                break
        except (ValueError, KeyError, TypeError, OverflowError):
            break
        end = parsed + len(line)
        rows.setdefault(epoch, []).append((parsed, end, row))
        parsed = end
        prior = update
    return raw, rows, parsed


def _supports_epoch(rows, history):
    if len(rows) != history['updates']:
        return False
    if rows[-1][2]['update'] != history['cumulative_updates']:
        return False
    means = {key: float(np.mean([row[key] for _, _, row in rows])) for key in LOSSES}
    return (means == history['loss']
            and float(np.mean([row['seconds'] for _, _, row in rows])) == history['update_seconds_mean']
            and sum(row['synthetic_anomalous'] for _, _, row in rows) == history['synthetic_anomalous'])


def _archive(destination, metadata, raw, boundary, recover, preview, reserve):
    receipt = inspect_stage(destination)
    if receipt is None:
        if preview and not destination.exists():
            return False
        if destination.exists() or not recover:
            raise Inconsistent(f'Interrupted training log requires verified archive: {destination.name}')
        if reserve is not None:
            reserve(len(raw) + boundary + 4096)
        durable_mkdir(destination.parent)
        with tempfile.TemporaryDirectory(prefix=f'.{destination.name}.staging-', dir=destination.parent) as temp:
            stage = Path(temp) / 'sealed'
            for name, content in [('original.jsonl', raw), ('committed.jsonl', raw[:boundary])]:
                atomic_file(stage / name, lambda stream: stream.write(content))
            seal(stage, {**metadata, 'recovered_at_utc': datetime.datetime.now(datetime.UTC).isoformat()})
            publish(stage, destination)
        receipt = inspect_stage(destination)
    if (any(receipt.get(key) != value for key, value in metadata.items())
            or receipt['artifacts'] != {
                'original.jsonl': {'sha256': metadata['original_sha256'], 'bytes': len(raw)},
                'committed.jsonl': {'sha256': metadata['committed_prefix_sha256'], 'bytes': boundary},
            } or not receipt.get('recovered_at_utc')):
        raise Inconsistent(f'Training log archive differs from verified boundary: {destination}')
    return True


def training_logs(root, category, history, receipts, per_epoch, *, recover=False, preview=False,
                  reserve=None, legacy_epochs=0):
    """Validate checkpoint-backed prefixes. Publication requires the runner lock."""
    if recover and preview:
        raise ValueError('Choose recovery publication or read-only preview')
    if len(history) != len(receipts) or per_epoch <= 0:
        raise Inconsistent('Committed epoch receipts and checkpoint history disagree')
    historical = category == 'bottle' and (legacy_epochs == LEGACY_BOTTLE_EPOCHS or (
        receipts and receipts[0]['owner']['manifest_sha256'] == LEGACY_MANIFEST_SHA256))
    if historical and (len(receipts) < LEGACY_BOTTLE_EPOCHS or
                       receipts[LEGACY_BOTTLE_EPOCHS - 1]['sha256'] != LEGACY_BOTTLE_CHECKPOINT_SHA256):
        raise Inconsistent('Historical Bottle epoch 59 receipt differs from verified identity')
    attempts = {}
    by_epoch = {}
    for path in sorted((root / 'logs').glob(category + '-updates-*.jsonl')):
        raw, by_file, parsed = _read_attempt(path, category, per_epoch)
        attempts[path.name] = (path, raw, parsed, sum(map(len, by_file.values())))
        for epoch, rows in by_file.items():
            by_epoch.setdefault(epoch, []).append((path.name, rows))
    if historical and LEGACY_BOTTLE_ATTEMPT not in attempts:
        raise Inconsistent('Historical Bottle raw update log is missing')

    committed = {}
    for epoch, (entry, receipt) in enumerate(zip(history, receipts), 1):
        if (entry['epoch'] != epoch or receipt['epoch'] != epoch
                or entry['updates'] != per_epoch or entry['cumulative_updates'] != epoch * per_epoch):
            raise Inconsistent(f'Committed {category} epoch {epoch} receipt/history mismatch')
        expected = receipt.get('log')
        if expected is None and epoch > legacy_epochs:
            raise Inconsistent(f'Committed {category} epoch {epoch} is missing its log binding')
        candidates = []
        for name, rows in by_epoch.get(epoch, []):
            if historical and epoch <= LEGACY_BOTTLE_EPOCHS and name != LEGACY_BOTTLE_ATTEMPT:
                continue
            _, raw, _, _ = attempts[name]
            start, end = rows[0][0], rows[-1][1]
            if start != committed.get(name, (0, 0, None))[0] or not _supports_epoch(rows, entry):
                continue
            if expected is not None and expected != {
                'file': name, 'start': start, 'end': end, 'sha256': _sha256(raw[start:end]),
            }:
                continue
            candidates.append((name, end))
        if len(candidates) != 1:
            raise Inconsistent(f'Committed {category} epoch {epoch} has {len(candidates)} verified log spans')
        name, end = candidates[0]
        committed[name] = (end, committed.get(name, (0, 0, None))[1] + per_epoch, receipt)

    archive_root = root / 'log-recovery'
    if any(path.name not in attempts for path in archive_root.glob(category + '-updates-*.jsonl')):
        raise Inconsistent(f'Original {category} log missing for a published archive')
    metadata_by_path = {}
    raw_updates = 0
    for name, (path, raw, parsed, records) in attempts.items():
        boundary, count, checkpoint = committed.get(name, (0, 0, None))
        original_hash = _sha256(raw)
        prefix_hash = _sha256(raw[:boundary])
        if name == LEGACY_BOTTLE_ATTEMPT and (
                original_hash != LEGACY_BOTTLE_RAW_SHA256 or boundary != LEGACY_BOTTLE_BOUNDARY
                or prefix_hash != LEGACY_BOTTLE_PREFIX_SHA256):
            raise Inconsistent('Historical Bottle raw log or committed prefix differs from verified identity')
        entry = {'sha256': original_hash, 'bytes': len(raw), 'committed_records': count,
                 'committed_boundary_bytes': boundary, 'committed_prefix_sha256': prefix_hash,
                 'unsealed_records': records - count, 'invalid_trailing_bytes': len(raw) - parsed}
        destination = archive_root / name
        staging = sorted(archive_root.glob(f'.{name}.staging-*'))
        if staging:
            # A process killed before publication may leave staging evidence.
            # It has no canonical role and remains in the resource accounting.
            entry['unpublished_staging_paths'] = [str(path) for path in staging]
        if boundary != len(raw) or destination.exists():
            metadata = {
                'schema': 1, 'category': category, 'original_path': str(path),
                'original_sha256': original_hash, 'original_bytes': len(raw),
                'committed_boundary_bytes': boundary, 'committed_prefix_sha256': prefix_hash,
                'last_committed_epoch_in_attempt': checkpoint['epoch'] if checkpoint else None,
                'last_committed_checkpoint_sha256': checkpoint['sha256'] if checkpoint else None,
                'owner': checkpoint['owner'] if checkpoint else None,
                **{key: entry[key] for key in ('committed_records', 'unsealed_records', 'invalid_trailing_bytes')},
            }
            if _archive(destination, metadata, raw, boundary, recover, preview, reserve):
                entry['recovery_receipt'] = str(destination / 'receipt.json')
                entry['canonical_log'] = str(destination / 'committed.jsonl')
            else:
                entry['recovery_required'] = True
        metadata_by_path[str(path)] = entry
        raw_updates += records
    return {'committed_updates': len(history) * per_epoch, 'raw_updates': raw_updates,
            'logs': metadata_by_path}


def legacy_log_epochs(category, manifest_sha256):
    if category == 'bottle' and manifest_sha256 == LEGACY_MANIFEST_SHA256:
        return LEGACY_BOTTLE_EPOCHS
    return 0
