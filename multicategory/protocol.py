"""Prespecified category protocol and aggregation; no test-driven adaptations."""
import math
from statistics import mean,median
from pathlib import Path
from inspection.artifacts import research_source_root
from baseline.data import split_normals,assert_no_content_leakage
from multicategory.state import digest

CATEGORIES='bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper'.split()
MODELS=['patchcore','padim']
STAGES=['preflight','fit','calibration','evaluation','benchmark','validation','finalization']
SOURCE=research_source_root()  # Historical research store; see inspection.artifacts.
BOTTLE={'patchcore':SOURCE/'run','padim':Path('outputs/task006b/run')}


def split_category(names,category,bottle=None):
    if category not in CATEGORIES or any(not p.startswith(f'{category}/train/good/') for p in names):raise ValueError('Wrong category or test leakage')
    if bottle is not None:
        a,b=bottle
        if set(a)|set(b)!=set(names) or set(a)&set(b):raise ValueError('Bottle split mismatch')
        return list(a),list(b)
    return split_normals(names,42,.2)


def benchmark_order(index):return MODELS[:] if index%2==0 else MODELS[::-1]


def aggregate(rows,keys):
    result={}
    for key in keys:
        values=[r[key] for r in rows if r[key] is not None]
        if any(not math.isfinite(v) for v in values):raise ValueError('Nonfinite aggregate')
        result[key]={'macro_mean':mean(values) if values else None,'median':median(values) if values else None,'min':min(values) if values else None,'max':max(values) if values else None,'defined_categories':len(values),'total_categories':len(rows)}
    return result


def numerical_sources():
    paths=[Path('multicategory/runtime.py'),Path('multicategory/protocol.py')]+list(Path('baseline').glob('*.py'))+list(Path('padim_baseline').glob('*.py'))+[Path('configs/task005.json'),Path('padim_baseline/config.json')]
    package=Path('.venv/lib/python3.12/site-packages/anomalib/models')
    paths+=list((package/'image/padim').glob('*.py'))+list((package/'image/patchcore').glob('*.py'))+[package/p for p in ['components/stats/multi_variate_gaussian.py','components/feature_extractors/timm.py','components/sampling/k_center_greedy.py','components/dimensionality_reduction/random_projection.py']]
    return {str(p):digest(p) for p in sorted(paths)}
