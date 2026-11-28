"""Acquire only the official torchvision ImageNet V1 wide ResNet artifact."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, build_opener
from baseline.acquire import Budget, Redirects, atomic_json

URL = 'https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth'
LIMIT = 512*1024**2


def acquire(store):
    store = Path(store)
    store.mkdir(parents=True, exist_ok=True)
    path = store / 'wide_resnet50_2-95faca4d.pth'
    budget = Budget(store / 'backbone-ledger.json', LIMIT)
    history = []
    measured = 0
    def charge(count):
        nonlocal measured
        measured += count
    opener = build_opener(Redirects({'download.pytorch.org'}, history, charge))
    if path.exists():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if not digest.startswith('95faca4d'):
            raise ValueError('Existing backbone hash prefix mismatch')
        print('Using previously verified backbone', digest)
        return
    with opener.open(Request(URL, method='HEAD'), timeout=30) as r:
        size = int(r.headers['Content-Length'])
        if r.status != 200 or size + 5*65537 > LIMIT:
            raise RuntimeError('Backbone size/status admission failed')
    budget.reserve(size+5*65537)
    started = time.monotonic()
    part = path.with_suffix('.pth.part')
    try:
        with opener.open(Request(URL, headers={'Accept-Encoding':'identity'}), timeout=30) as r, part.open('xb') as f:
            if r.status != 200 or int(r.headers['Content-Length']) != size:
                raise RuntimeError('Backbone response changed')
            count = 0
            while True:
                if time.monotonic()-started > 600:
                    raise TimeoutError('Backbone transfer timeout')
                b = r.read(min(1024**2, size-count+1))
                measured += len(b)
                count += len(b)
                if count > size:
                    raise ValueError('Oversized backbone')
                if not b:
                    break
                f.write(b)
        digest = hashlib.sha256(part.read_bytes()).hexdigest()
        if part.stat().st_size != size or not digest.startswith('95faca4d'):
            raise ValueError('Official artifact size/hash-prefix mismatch')
        atomic_json(store / 'backbone.json', {'url':URL, 'variant':'Wide_ResNet50_2_Weights.IMAGENET1K_V1', 'size':size,'sha256':digest,'official_hash_prefix':'95faca4d','integrity_scope':'Official torchvision filename supplies 32-bit SHA256 prefix; full SHA256 self-computed, not independently publisher-signed.', 'license':'Torchvision code BSD-3-Clause; preserve code notice. Pretrained weights derive from ImageNet; no separate weight-specific license found in inspected official model metadata. Local noncommercial research use only; no blanket commercial/redistribution clearance claimed.','license_source':'https://github.com/pytorch/vision/blob/main/LICENSE','model_source':'https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.wide_resnet50_2.html','seconds':time.monotonic()-started,'redirects':history})
        # Record verified identity before any model can load the artifact.
        part.replace(path)
        budget.settle(size+5*65537, measured)
        print('BACKBONE VERIFIED',size,digest,flush=True)
    except BaseException:
        # Full reservation retained, including unreturned bytes of a failed read.
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--store', required=True)
    acquire(parser.parse_args().store)
