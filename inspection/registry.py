"""Resolve only the retained, identity-checked Task 007 category records."""
import hashlib
import json
from pathlib import Path
import numpy as np
from inspection.artifacts import research_source_root
from multicategory.state import digest, bound_stage, Inconsistent

REPO = Path(__file__).resolve().parents[1]
# Historical research store (dataset/ and weights/); configurable for portability.
SOURCE = research_source_root()
TASK = REPO / 'outputs/task007'
MANIFEST_SHA256 = 'a6122aa9fd4788762334a571b139c6f360e12d8dfa2c7a6418b8eadbc573788c'


def read(path):
    return json.loads(Path(path).read_text())


def verified_category(category):
    """Fail closed on receipt, config, calibration, backbone or checkpoint changes."""
    if digest(TASK/'manifest.json') != MANIFEST_SHA256:
        raise Inconsistent('Frozen Task 007 manifest changed')
    manifest = read(TASK/'manifest.json')
    if category not in manifest['categories']:
        raise ValueError(f'Unknown category: {category}')
    entry = manifest['experiments'][category+'/patchcore']
    config = entry['config']
    if (entry['category'] != category or entry['model'] != 'patchcore'
            or config['category'] != category
            or hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest() != entry['config_sha256']):
        raise Inconsistent('Category/config identity mismatch')
    # These numerical source identities remain frozen; no old run is executed.
    for name, expected in manifest['numerical_sources'].items():
        if digest(REPO/name) != expected:
            raise Inconsistent('Frozen numerical source changed: '+name)
    exp = TASK/'experiments'/category/'patchcore'
    for stage in ['fit', 'calibration']:
        if bound_stage(exp/stage, MANIFEST_SHA256, category, 'patchcore', stage) is None:
            raise Inconsistent('Missing sealed '+stage)
    fitted, calibration = read(exp/'fit/result.json'), read(exp/'calibration/result.json')
    checkpoint = Path(fitted.get('external_model', str(exp/'fit/model.pt')))
    if not checkpoint.is_absolute():
        checkpoint = REPO/checkpoint
    if digest(checkpoint) != fitted['model_sha256']:
        raise Inconsistent('Checkpoint SHA256 mismatch')
    if calibration['paths'] != entry['calibration']:
        raise Inconsistent('Calibration category/path mismatch')
    t = calibration['thresholds']
    for key, samples in [('image', 'image_scores'), ('pixel', 'pixel_maxima')]:
        values = np.asarray(t[samples], dtype=np.float64)
        if (values.shape != (len(entry['calibration']),) or not np.isfinite(values).all()
                or not np.isfinite(t[key]) or t[key] <= 0
                or float(np.quantile(values, .95, method='higher')) != t[key]):
            raise Inconsistent('Frozen threshold invalid: '+key)
    if category == 'bottle':
        original = read(SOURCE/'run/frozen.json')
        if original['config'] != config or read(SOURCE/'run/fit.json')['memory_bank_sha256'] != fitted['model_sha256']:
            raise Inconsistent('Original Bottle configuration mismatch')
    weights = SOURCE/'weights/wide_resnet50_2-95faca4d.pth'
    expected = '95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8'
    if digest(weights) != expected or read(SOURCE/'weights/backbone.json')['sha256'] != expected:
        raise Inconsistent('Backbone identity mismatch')
    return {'category': category, 'checkpoint': str(checkpoint),
            'checkpoint_sha256': fitted['model_sha256'], 'config': config,
            'thresholds': {'image': t['image'], 'pixel': t['pixel']},
            'manifest_sha256': MANIFEST_SHA256, 'backbone_sha256': expected,
            'calibration_n': len(entry['calibration']),
            'calibration_sha256': digest(exp/'calibration/result.json')}


def available_categories():
    """List verification failures separately; never silently enable broken models."""
    result = {}
    for category in read(TASK/'manifest.json')['categories']:
        try:
            r = verified_category(category)
            result[category] = {'available': True, 'checkpoint_sha256': r['checkpoint_sha256'],
                                'thresholds': r['thresholds']}
        except (OSError, ValueError, KeyError, Inconsistent) as error:
            result[category] = {'available': False, 'error': str(error)}
    return result
