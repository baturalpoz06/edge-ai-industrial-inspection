"""Pinned direct-layout acquisition with bounded byte charging and recovery."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

CATEGORIES = set('bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper'.split())
REVISION = 'c75b39616f84db43677bcc8228caaafaf5096d7f'
DATASET_LIMIT = 8 * 1024**3
DISK_LIMIT = 12 * 1024**3


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def safe_path(root, name):
    parts = name.split('/')
    if not name or '\\' in name or any(x in {'', '.', '..'} for x in parts) or PurePosixPath(name).is_absolute():
        raise ValueError(f'Unsafe path: {name!r}')
    target = Path(root)
    if target.is_symlink():
        raise ValueError('Symlink root')
    for part in parts:
        target = target / part
        if target.is_symlink():
            raise ValueError(f'Symlink: {target}')
    return target


def allowed_url(url, hosts):
    u = urlsplit(url)
    if u.scheme != 'https' or u.hostname not in hosts or u.username or u.password or u.port not in (None, 443):
        raise ValueError(f'Unreviewed download endpoint: {u.scheme}://{u.hostname}')


def verify_object(data, entry):
    if len(data) != entry['size']:
        raise ValueError('Object size mismatch')
    if 'lfs' in entry:
        actual = hashlib.sha256(data).hexdigest()
        expected = entry['lfs']['oid']
    else:
        actual = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
        expected = entry['oid']
    if actual != expected:
        raise ValueError('Upstream object identity mismatch')
    return hashlib.sha256(data).hexdigest()


class Budget:
    """Reserve before reading; crashes retain conservative full reservations."""
    def __init__(self, path, limit):
        self.path, self.limit = Path(path), limit
        self.lock = threading.Lock()
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {'charged': 0, 'measured': 0}
        self.charged = self.state['charged']

    def reserve(self, count):
        with self.lock:
            if count < 0 or self.charged + count > self.limit:
                raise RuntimeError('Aggregate response-body allowance exceeded')
            self.charged += count
            self.state['charged'] = self.charged
            atomic_json(self.path, self.state)

    def settle(self, reserved, measured):
        with self.lock:
            if not 0 <= measured <= reserved:
                raise RuntimeError('Invalid byte settlement')
            self.charged -= reserved - measured
            self.state.update(charged=self.charged, measured=self.state['measured'] + measured)
            atomic_json(self.path, self.state)


class Redirects(HTTPRedirectHandler):
    """Consume each intermediate body through the same reserved byte meter."""
    def __init__(self, hosts, history, charge):
        self.hosts, self.history, self.charge = hosts, history, charge

    def http_error_302(self, req, fp, code, msg, headers):
        from urllib.parse import urljoin
        location = headers.get('Location')
        if not location:
            raise ValueError('Redirect without Location')
        newurl = urljoin(req.full_url, location)
        allowed_url(newurl, self.hosts)
        self.history.append({'status': code, 'host': urlsplit(newurl).hostname})
        if len(self.history) > 4:
            fp.close()
            raise ValueError('Redirect bound exceeded')
        try:
            body = fp.read(65537)
            self.charge(len(body))
            if len(body) > 65536:
                raise ValueError('Redirect body exceeds bound')
        finally:
            fp.close()
        # Let urllib generate the new authority's Host; never forward credentials.
        forwarded = {k: v for k, v in req.header_items() if k.lower() in {'accept-encoding', 'range', 'user-agent'}}
        next_request = Request(newurl, headers=forwarded, method=req.get_method())
        return self.parent.open(next_request, timeout=req.timeout)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def inventory(tree):
    selected = []
    seen = set()
    for entry in tree:
        name = entry['path']
        safe_path(Path('/tmp/task005-path-validation'), name)
        if name in seen:
            raise ValueError('Duplicate inventory path')
        seen.add(name)
        if entry['type'] == 'directory':
            continue
        if entry['type'] != 'file':
            raise ValueError('Unexpected object type')
        top = name.split('/')[0]
        if top == 'results':
            continue  # Mirror-generated results are not original MVTec AD data.
        if top not in CATEGORIES and name not in {'.gitattributes', 'README.md', 'readme.txt', 'license.txt'}:
            raise ValueError(f'Unexpected dataset content: {name}')
        if not name.endswith(('.png', '.txt', '.md', '.gitattributes')) or not 0 < entry['size'] < 32*1024**2:
            raise ValueError('Unexpected file extension/size')
        selected.append(entry)
    if {x['path'].split('/')[0] for x in selected} & CATEGORIES != CATEGORIES:
        raise ValueError('Missing category')
    return selected


def download_dataset(evidence, store, workers=4):
    evidence, store = Path(evidence), Path(store)
    meta = json.loads((evidence / 'repository.json').read_text())
    if meta['sha'] != REVISION or meta['id'] != 'foersben/mvtec-ad' or meta['gated'] or meta['private']:
        raise ValueError('Repository identity/access changed')
    entries = inventory(json.loads((evidence / 'tree.json').read_text()))
    total = sum(x['size'] for x in entries)
    if total + 3*1024**3 > DISK_LIMIT or shutil.disk_usage(store.parent).free < total + 20*1024**3:
        raise RuntimeError('Disk admission failed')
    store.mkdir(parents=True, exist_ok=True)
    # Metadata requests preceding this worker were bounded; charge a conservative
    # 70 MiB ceiling (16 tree pages at 4 MiB, repository, card and notices).
    ledger = store / 'dataset-ledger.json'
    budget = Budget(ledger, DATASET_LIMIT)
    if not ledger.exists():
        budget.reserve(70*1024**2)
    domains = json.loads((evidence / 'hf-storage-meta.json').read_text())
    hosts = {'huggingface.co'} | set(domains['lfsDomains']) | set(domains['cdnDomains'])
    log_lock, stop = threading.Lock(), threading.Event()
    start = time.monotonic()
    records = []

    def log(value):
        with log_lock:
            with (store / 'download.jsonl').open('a') as f:
                f.write(json.dumps(value, allow_nan=False) + '\n')
                f.flush()
                os.fsync(f.fileno())

    def one(entry):
        target = safe_path(store / 'dataset', entry['path'])
        if target.exists():
            digest = verify_object(target.read_bytes(), entry)
            return dict(path=entry['path'], size=entry['size'], sha256=digest, recovered=True, upstream_lfs_sha256=entry.get('lfs', {}).get('oid'), upstream_git_oid=entry['oid'])
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + '.part')
        if part.is_symlink():
            raise ValueError('Symlink partial')
        for attempt in range(2):
            if stop.is_set():
                raise RuntimeError('Acquisition cancelled after peer failure')
            offset = part.stat().st_size if part.exists() else 0
            if offset > entry['size']:
                raise ValueError('Oversized partial')
            if offset == entry['size']:
                digest = verify_object(part.read_bytes(), entry)
                part.replace(target)
                return dict(path=entry['path'], size=entry['size'], sha256=digest, recovered=True, upstream_lfs_sha256=entry.get('lfs', {}).get('oid'), upstream_git_oid=entry['oid'])
            url = f'https://huggingface.co/datasets/foersben/mvtec-ad/resolve/{REVISION}/' + quote(entry['path'])
            allowed_url(url, hosts)
            reserved = entry['size'] + 5*65537
            budget.reserve(reserved)
            measured, history = 0, []
            transfer_verified = False
            body_read = 0
            def charge_redirect(count):
                nonlocal measured
                measured += count
            tick = time.monotonic()
            try:
                headers = {'Accept-Encoding': 'identity'}
                if offset:
                    headers['Range'] = f'bytes={offset}-'
                try:
                    response = build_opener(Redirects(hosts, history, charge_redirect)).open(Request(url, headers=headers), timeout=30)
                except HTTPError as error:
                    # Preserve and charge bounded error bodies; never treat them as data.
                    body = error.read(65536)
                    measured += len(body)
                    raise RuntimeError(f'HTTP {error.code}: {body[:80]!r}') from error
                with response as r:
                    expected_status = 206 if offset else 200
                    if r.status != expected_status:
                        raise RuntimeError(f'Unsafe resume/status: {r.status}')
                    if offset and r.headers.get('Content-Range') != f'bytes {offset}-{entry["size"]-1}/{entry["size"]}':
                        raise ValueError('Content-Range mismatch')
                    length = r.headers.get('Content-Length')
                    if length and int(length) != entry['size'] - offset:
                        raise ValueError('Content-Length mismatch')
                    with part.open('ab' if offset else 'wb') as f:
                        while True:
                            if time.monotonic()-tick > 180 or time.monotonic()-start > 3600:
                                raise TimeoutError('Acquisition timeout')
                            chunk = r.read(min(1024**2, entry['size'] - offset - body_read + 1))
                            measured += len(chunk)
                            body_read += len(chunk)
                            if body_read + offset > entry['size']:
                                raise ValueError('Oversized response body')
                            if not chunk:
                                break
                            f.write(chunk)
                digest = verify_object(part.read_bytes(), entry)
                part.replace(target)
                transfer_verified = True
                log(dict(path=entry['path'], attempt=attempt, offset=offset, bytes=measured, seconds=time.monotonic()-tick, redirects=history, status='verified'))
                return dict(path=entry['path'], size=entry['size'], sha256=digest, upstream_lfs_sha256=entry.get('lfs', {}).get('oid'), upstream_git_oid=entry['oid'])
            except (URLError, TimeoutError, OSError) as error:
                log(dict(path=entry['path'], attempt=attempt, bytes=measured, seconds=time.monotonic()-tick, error=type(error).__name__))
                if attempt == 1:
                    raise
            except Exception as error:
                log(dict(path=entry['path'], attempt=attempt, bytes=measured, seconds=time.monotonic()-tick, error=str(error)[:200]))
                raise
            finally:
                # A failed read can consume unreturned partial bytes. Never refund
                # any reservation for a failed attempt, even when measured is lower.
                if transfer_verified:
                    budget.settle(reserved, measured)
        raise RuntimeError('Transfer did not complete')

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(one, x) for x in entries]
            for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
                try:
                    records.append(future.result())
                except BaseException:
                    stop.set()
                    for pending in futures:
                        pending.cancel()
                    raise
                if i % 100 == 0:
                    print(f'verified {i}/{len(entries)}; charged {budget.charged}; elapsed {time.monotonic()-start:.1f}s', flush=True)
    finally:
        atomic_json(store / 'acquisition-checkpoint.json', {'revision': REVISION, 'verified_this_invocation': len(records), 'seconds': time.monotonic()-start, 'charged_bytes': budget.charged})
    atomic_json(store / 'file-manifest.json', sorted(records, key=lambda x: x['path']))
    print(f'COMPLETE {len(records)} files {total} bytes', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--evidence', required=True)
    parser.add_argument('--store', required=True)
    parser.add_argument('--workers', type=int, default=4, choices=range(1,9))
    args = parser.parse_args()
    download_dataset(args.evidence, args.store, args.workers)
