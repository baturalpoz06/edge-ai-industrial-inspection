"""Frozen matched-cardinality PatchCore resolution design."""

import math
from pathlib import Path

ROOT = Path('outputs/task015')
REFERENCE = Path('outputs/task013/manifest.json')
TASK014 = Path('outputs/task014')
CATEGORIES = ('bottle', 'leather', 'carpet', 'screw')
SIZES = (256, 384, 512)
CANDIDATES = SIZES[1:]
CHANNELS = 1536
SEED = 42
CARDINALITY = dict(zip(CATEGORIES,(1720,2007,2293,2621),strict=True))
SELECTION = (
    'Per category: first lexicographic normal, smallest and largest nonempty common-grid '
    'GT, and highest 256 baseline FP count among defects. Break ties lexicographically. '
    'Deduplicate overlapping roles. The highest-FP case is a deliberate failure selection.'
)


def ratio_for_cardinality(n, k):
    if not 0<k<=n:
        raise ValueError('Invalid sample size for installed coreset')
    ratio = math.nextafter(k/n, math.inf) if k<n else 1.0
    if int(n*ratio)!=k:
        raise ValueError('Coreset ratio cannot represent the requested count')
    return ratio


def key(category, size):
    return f'{category}-{size}'
