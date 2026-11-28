"""Strict run configuration and finite JSON serialization."""
import hashlib
import json
from pathlib import Path
from baseline.acquire import atomic_json


def write_json(path, value):
    atomic_json(Path(path), value)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def read_config(path):
    c = json.loads(Path(path).read_text())
    if c['schema_version'] != 1 or c['category'] != 'bottle' or c['batch_size'] != 1 or c['precision'] != 'float32':
        raise ValueError('Unsupported experiment configuration')
    if c['device'] != 'cuda:0' or c['image_size'] != 256 or c['backbone'] != 'wide_resnet50_2':
        raise ValueError('Configuration outside reviewed baseline')
    if c['weights'] != 'Wide_ResNet50_2_Weights.IMAGENET1K_V1':
        raise ValueError('Unreviewed pretrained weight configuration')
    if not isinstance(c['seed'],int) or isinstance(c['seed'],bool):
        raise ValueError('Seed must be an integer')
    if c['layers'] != ['layer2', 'layer3'] or not isinstance(c['num_neighbors'],int) or c['num_neighbors'] < 1:
        raise ValueError('Invalid feature/neighbor configuration')
    for key in ['coreset_sampling_ratio','calibration_fraction','normal_quantile']:
        if not 0 < c[key] < 1:
            raise ValueError(f'Invalid fraction: {key}')
    if c['benchmark_repetitions'] < 20 or c['benchmark_warmup'] < 1:
        raise ValueError('Insufficient benchmark iterations')
    return c
