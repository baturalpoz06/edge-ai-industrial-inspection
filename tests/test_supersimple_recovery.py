"""Recovery tests use synthetic checkpoint histories and attempt logs."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from multicategory.state import Inconsistent, digest
from supersimple import recovery


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        fixture = tempfile.TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        self.root = Path(fixture.name)
        (self.root / 'logs').mkdir()
        self.owner = {'category': 'bottle', 'stage': 'train', 'manifest_sha256': 'fixture'}
        self.path = self.root / 'logs/bottle-updates-100.jsonl'
        self.prefix = self.rows('100', 1, 2)
        self.tail = self.rows('100', 3, 1) + b'\x00' * 17
        self.path.write_bytes(self.prefix + self.tail)
        self.history = [self.epoch(1)]
        self.receipts = [{'epoch': 1, 'owner': self.owner, 'sha256': 'first'}]

    @staticmethod
    def rows(attempt, start, count):
        return b''.join((json.dumps({
            'attempt': attempt, 'epoch': (update - 1) // 2 + 1, 'update': update,
            'total': float(update), 'map_focal': float(update), 'map_truncated_l1': 0.,
            'score_focal': 0., 'seconds': .2, 'synthetic_batch': 4,
            'synthetic_anomalous': 2, 'synthetic_positive_pixels': 5,
        }) + '\n').encode() for update in range(start, start + count))

    @staticmethod
    def epoch(number):
        return {'epoch': number, 'updates': 2, 'cumulative_updates': number * 2,
                'loss': {'total': number * 2 - .5, 'map_focal': number * 2 - .5,
                         'map_truncated_l1': 0., 'score_focal': 0.},
                'update_seconds_mean': .2, 'synthetic_anomalous': 4}

    def run_recovery(self, publish=False, preview=False):
        return recovery.training_logs(self.root, 'bottle', self.history, self.receipts, 2,
                                      recover=publish, preview=preview, legacy_epochs=1)

    def test_archive_preserves_raw_and_verifies_exact_boundary(self):
        with self.assertRaisesRegex(Inconsistent, 'archive'):
            self.run_recovery()
        self.assertTrue(self.run_recovery(preview=True)['logs'][str(self.path)]['recovery_required'])
        self.assertFalse((self.root / 'log-recovery').exists())
        result = self.run_recovery(True)
        archive = self.root / 'log-recovery' / self.path.name
        self.assertEqual((archive / 'original.jsonl').read_bytes(), self.prefix + self.tail)
        self.assertEqual((archive / 'committed.jsonl').read_bytes(), self.prefix)
        self.assertEqual(self.path.read_bytes(), self.prefix + self.tail)
        receipt = json.loads((archive / 'receipt.json').read_text())
        self.assertEqual(receipt['committed_boundary_bytes'], len(self.prefix))
        self.assertEqual(receipt['original_sha256'], digest(self.path))
        self.assertEqual(receipt['unsealed_records'], 1)
        self.assertEqual(receipt['invalid_trailing_bytes'], 17)
        self.assertEqual(result, self.run_recovery())
        self.assertEqual(result, self.run_recovery(True))
        self.assertEqual(receipt, json.loads((archive / 'receipt.json').read_text()))

        self.path.write_bytes(self.prefix + self.tail + b'\x00')
        with self.assertRaisesRegex(Inconsistent, 'archive differs'):
            self.run_recovery(True)
        self.assertEqual((archive / 'original.jsonl').read_bytes(), self.prefix + self.tail)

    def test_corruption_inside_committed_prefix_is_rejected(self):
        self.path.write_bytes(b'\x00\n' + self.prefix + self.tail)
        with self.assertRaisesRegex(Inconsistent, 'Committed'):
            self.run_recovery(True)
        self.assertFalse((self.root / 'log-recovery').exists())

    def test_atomic_publication_can_retry(self):
        with patch.object(recovery, 'publish', side_effect=OSError('interrupted')):
            with self.assertRaises(OSError):
                self.run_recovery(True)
        self.assertFalse((self.root / 'log-recovery' / self.path.name).exists())
        self.assertEqual(self.path.read_bytes(), self.prefix + self.tail)
        self.run_recovery(True)
        self.assertEqual(self.run_recovery()['committed_updates'], 2)

    def test_new_epoch_uses_bound_attempt_despite_full_discarded_duplicate(self):
        self.path.write_bytes(self.prefix + self.rows('100', 3, 2))
        self.run_recovery(True)
        resumed = self.root / 'logs/bottle-updates-200.jsonl'
        resumed.write_bytes(self.rows('200', 3, 2))
        self.history.append(self.epoch(2))
        self.receipts.append({'epoch': 2, 'owner': self.owner, 'sha256': 'second',
                              'log': {'file': resumed.name, 'start': 0,
                                      'end': resumed.stat().st_size, 'sha256': digest(resumed)}})
        result = self.run_recovery()
        self.assertEqual(result['committed_updates'], 4)
        self.assertEqual(result['raw_updates'], 6)
        original = resumed.read_bytes()
        changed = original.replace(b'"synthetic_positive_pixels": 5', b'"synthetic_positive_pixels": 6')
        self.assertNotEqual(hashlib.sha256(original).digest(), hashlib.sha256(changed).digest())
        resumed.write_bytes(changed)
        with self.assertRaisesRegex(Inconsistent, 'Committed'):
            self.run_recovery(True)

    def test_modern_receipt_cannot_fall_back_to_legacy_matching(self):
        self.path.write_bytes(self.prefix + self.rows('100', 3, 2))
        self.history.append(self.epoch(2))
        self.receipts.append({'epoch': 2, 'owner': self.owner, 'sha256': 'second'})
        with self.assertRaisesRegex(Inconsistent, 'missing its log binding'):
            self.run_recovery(True)

    def test_interrupted_staging_is_reported_without_promotion(self):
        staging = self.root / 'log-recovery' / f'.{self.path.name}.staging-interrupted'
        staging.mkdir(parents=True)
        (staging / 'partial').write_bytes(b'abandoned')
        result = self.run_recovery(True)
        self.assertEqual(result['logs'][str(self.path)]['unpublished_staging_paths'], [str(staging)])
        self.assertEqual((staging / 'partial').read_bytes(), b'abandoned')

    def test_frozen_bottle_cannot_restart_when_all_prior_state_is_missing(self):
        other_root = self.root / 'missing-history'
        legacy_epochs = recovery.legacy_log_epochs('bottle', recovery.LEGACY_MANIFEST_SHA256)
        with self.assertRaisesRegex(Inconsistent, 'Historical Bottle epoch 59 receipt'):
            recovery.training_logs(other_root, 'bottle', [], [], 84, recover=True,
                                   legacy_epochs=legacy_epochs)
        self.assertFalse(other_root.exists())
