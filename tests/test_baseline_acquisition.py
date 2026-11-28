"""Contracts for bounded dataset acquisition, using no external network."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from baseline.acquire import safe_path, verify_object, Budget, allowed_url


class AcquisitionTests(unittest.TestCase):
    def test_paths_reject_traversal_and_links(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for value in ['../escape', '/absolute', 'a/../b', 'a//b', 'a\\b']:
                with self.assertRaises(ValueError):
                    safe_path(root, value)
            (root / 'link').symlink_to('/tmp')
            with self.assertRaises(ValueError):
                safe_path(root, 'link/file')
            self.assertEqual(safe_path(root, 'bottle/train/good/000.png'), root / 'bottle/train/good/000.png')

    def test_object_identities(self):
        b = b'example'
        e = {'size': len(b), 'lfs': {'oid': hashlib.sha256(b).hexdigest()}}
        verify_object(b, e)
        with self.assertRaises(ValueError):
            verify_object(b + b'!', e)
        git_hash = hashlib.sha1(b'blob ' + str(len(b)).encode() + b'\0' + b).hexdigest()
        verify_object(b, {'size': len(b), 'oid': git_hash})

    def test_budget_persists_reservations_across_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'ledger.json'
            budget = Budget(p, 10)
            budget.reserve(6)
            recovered = Budget(p, 10)
            self.assertEqual(recovered.charged, 6)
            with self.assertRaises(RuntimeError):
                recovered.reserve(5)
            recovered.settle(6, 4)
            recovered.reserve(6)
            self.assertEqual(recovered.charged, 10)

    def test_only_reviewed_https_hosts(self):
        for url in ['http://huggingface.co/x', 'https://huggingface.co.evil/x', 'https://u:p@huggingface.co/x']:
            with self.assertRaises(ValueError):
                allowed_url(url, {'huggingface.co'})
        allowed_url('https://huggingface.co/x', {'huggingface.co'})


class TransferTests(unittest.TestCase):
    def test_redirect_body_is_charged_and_bounded(self):
        import io
        from email.message import Message
        from unittest.mock import Mock
        from urllib.request import Request
        from baseline.acquire import Redirects
        for size in [7, 65537]:
            charged = []
            handler = Redirects({'huggingface.co'}, [], charged.append)
            handler.parent = Mock()
            headers = Message()
            headers['Location'] = 'https://huggingface.co/next'
            req = Request('https://huggingface.co/start')
            req.add_unredirected_header('Host', 'huggingface.co')
            req.timeout = 1
            if size == 7:
                handler.http_error_302(req, io.BytesIO(b'x'*size), 302, 'found', headers)
                handler.parent.open.assert_called_once()
                forwarded = handler.parent.open.call_args.args[0]
                self.assertIsNone(forwarded.get_header('Host'))
            else:
                with self.assertRaises(ValueError):
                    handler.http_error_302(req, io.BytesIO(b'x'*size), 302, 'found', headers)
                handler.parent.open.assert_not_called()
            self.assertEqual(charged, [size])

    def _transfer(self, response_factory, partial=b''):
        import io
        import json
        from unittest.mock import patch
        from baseline.acquire import download_dataset, REVISION
        class Response(io.BytesIO):
            status = 200
            headers = {'Content-Length': '7'}
        entry = {'path': 'bottle/train/good/000.png', 'size': 7,
                 'lfs': {'oid': hashlib.sha256(b'example').hexdigest()}, 'oid': 'unused'}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            evidence, store = root / 'evidence', root / 'store'
            evidence.mkdir()
            (evidence / 'repository.json').write_text(json.dumps({'sha': REVISION, 'id': 'foersben/mvtec-ad', 'gated': False, 'private': False}))
            (evidence / 'tree.json').write_text('[]')
            (evidence / 'hf-storage-meta.json').write_text('{"lfsDomains": [], "cdnDomains": []}')
            target = store / 'dataset/bottle/train/good/000.png'
            if partial:
                target.parent.mkdir(parents=True)
                target.with_name(target.name+'.part').write_bytes(partial)
            class Opener:
                def open(self, req, timeout):
                    return response_factory(Response, req)
            error = None
            with patch('baseline.acquire.inventory', return_value=[entry]), patch('baseline.acquire.build_opener', return_value=Opener()):
                try:
                    download_dataset(evidence, store, 1)
                except Exception as exc:
                    error = exc
            ledger = json.loads((store / 'dataset-ledger.json').read_text())
            return error, ledger, target.read_bytes() if target.exists() else None

    def test_success_and_verified_resume(self):
        def normal(cls, req):
            return cls(b'example')
        error, ledger, data = self._transfer(normal)
        self.assertIsNone(error)
        self.assertEqual(data, b'example')
        self.assertEqual(ledger['measured'], 7)
        def resume(cls, req):
            self.assertEqual(req.get_header('Range'), 'bytes=3-')
            r = cls(b'mple')
            r.status = 206
            r.headers = {'Content-Length': '4', 'Content-Range': 'bytes 3-6/7'}
            return r
        error, ledger, data = self._transfer(resume, b'exa')
        self.assertIsNone(error)
        self.assertEqual(data, b'example')
        self.assertEqual(ledger['measured'], 4)

    def test_failed_read_keeps_reservation(self):
        def interrupted(cls, req):
            class Broken(cls):
                def read(self, count):
                    super().read(2)
                    raise TimeoutError('consumed but not returned')
            return Broken(b'example')
        error, ledger, data = self._transfer(interrupted)
        self.assertIsInstance(error, TimeoutError)
        self.assertIsNone(data)
        self.assertEqual(ledger['charged'], 70*1024**2 + 2*(7+5*65537))

    def test_bad_range_and_oversized_body_rejected(self):
        def wrong_range(cls, req):
            return cls(b'example')
        error, ledger, data = self._transfer(wrong_range, b'exa')
        self.assertIsInstance(error, RuntimeError)
        self.assertIsNone(data)
        def oversized(cls, req):
            r = cls(b'example!')
            r.headers = {}
            return r
        error, ledger, data = self._transfer(oversized)
        self.assertIsInstance(error, ValueError)
        self.assertIsNone(data)

    def test_http_error_body_is_rejected_and_charged(self):
        import io
        from urllib.error import HTTPError
        def failed(cls, req):
            raise HTTPError(req.full_url,403,'forbidden',{},io.BytesIO(b'denied'))
        error,ledger,data=self._transfer(failed)
        self.assertIsInstance(error,RuntimeError)
        self.assertIn('403',str(error))
        self.assertIsNone(data)
        self.assertGreater(ledger['charged'],70*1024**2)

    def test_complete_partial_recovery_avoids_network(self):
        def never(cls,req):
            raise AssertionError('Network must not be used for complete verified partial')
        error,ledger,data=self._transfer(never,b'example')
        self.assertIsNone(error)
        self.assertEqual(data,b'example')
        self.assertEqual(ledger['measured'],0)
