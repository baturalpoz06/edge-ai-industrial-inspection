"""Verify the Task 014 deliverables from their focused saved evidence."""

import datetime as dt
import time
from pathlib import Path

import fcntl
import numpy as np

from inspection.registry import read
from multicategory.state import atomic_json, digest, inspect_stage, tree_bytes
from spatial_diagnosis.protocol import CATEGORIES, ROOT, STORAGE_LIMIT, VARIANTS
from spatial_diagnosis.visuals import choose


def verify():
    started = time.perf_counter()
    protocol_path = ROOT/'protocol.json'
    protocol = read(protocol_path)
    protocol_sha = digest(protocol_path)
    analysis = ROOT/'analysis'
    approved = inspect_stage(analysis)
    if approved is None or approved['protocol_sha256']!=protocol_sha:
        raise ValueError('Analysis evidence is not sealed under this protocol')
    report = Path('docs/TASK_014_SPATIAL_LOCALIZATION_DIAGNOSIS.md')
    tests = ROOT/'focused-tests-final.txt'
    if not tests.read_text().strip().endswith('OK') or 'Ran 8 tests' not in tests.read_text():
        raise ValueError('Focused regression evidence incomplete')
    summary = read(analysis/'summary.json')
    sources = {**protocol['numerical_source_sha256'],**summary['source_sha256']}
    for name, expected in sources.items():
        if digest(name)!=expected:
            raise ValueError(f'Captured source identity changed: {name}')
    manifest_path = Path('outputs/task013/manifest.json')
    if digest(manifest_path)!=protocol['reference_sha256']:
        raise ValueError('Frozen matched evaluation cohort changed')
    manifest = read(manifest_path)
    counts = {'clean':0,'normal':0,'calibration':0,'panels':0,'curve_plots':0,'timing_samples':0}
    evidence = [protocol_path, ROOT/'capture-run.json',analysis/'receipt.json',report,tests]
    for c in CATEGORIES:
        cap = ROOT/'capture'/c
        cap_receipt = inspect_stage(cap)
        if cap_receipt is None or (cap_receipt['category'],cap_receipt['protocol_sha256'])!=(c,protocol_sha):
            raise ValueError('Invalid sealed capture')
        evidence.append(cap/'receipt.json')
        data = read(cap/'result.json')
        result = read(analysis/c/'result.json')
        trace = read(analysis/c/'per-image.json')
        split = manifest['categories'][c]
        assert data['paths']==split['test'] and data['calibration_paths']==split['calibration']
        assert not (set(data['paths'])&set(data['calibration_paths']))
        assert all('/train/good/' in name for name in data['calibration_paths'])
        counts['clean'] += len(data['paths'])
        counts['calibration'] += len(data['calibration_paths'])
        counts['normal'] += sum('/good/' in name for name in data['paths'])
        assert all(data[k] for k in ('test_map_exact','test_score_exact','pixel_masks_exact','image_decisions_exact'))
        assert data['calibration_parity']=={'image_score_max_abs':0.0,'pixel_maximum_max_abs':0.0}
        assert result['baseline_metric_parity'] and set(result['variants'])==set(VARIANTS)
        duplicate = result['variants']['nearest'].copy()
        assert duplicate.pop('exact_alias_of')=='baseline' and duplicate==result['variants']['baseline']
        for variant, variants in trace['variants'].items():
            assert len(data['timing'][variant])==100
            assert np.isfinite(data['timing'][variant]).all() and min(data['timing'][variant])>=0
            counts['timing_samples'] += 100
            for scope, rows in variants.items():
                assert [x['path'] for x in rows]==data['paths']
                assert all(sum(x[k] for k in ('tp','fp','fn','tn'))==256**2 for x in rows)
                assert all(sum(x['fp_distance_bins'])==x['fp'] for x in rows if x['stratum']!='normal')
                op = result['variants'][variant]['operating_points'][scope]
                assert all(sum(x[k] for x in rows)==op['all'][k] for k in ('tp','fp','fn','tn'))
                assert sum(op['groups'][s]['images'] for s in ('normal','small','medium','large'))==len(rows)
            curve = result['variants'][variant]['curve']
            assert 'No operating point is selected' in curve['scope'] and len(curve['iou_sweep'])==251
            assert all(k in curve['operating_points'] for k in ('frozen','calibrated'))
        choices = choose(trace['variants']['baseline']['frozen'])
        rendered = {role:v['path'] for v in result['visualizations'] for role in v['roles']}
        assert rendered==choices
        assert all((analysis/'visualizations'/v['file']).is_file() for v in result['visualizations'])
        assert (analysis/c/'threshold-curves.png').is_file()
        counts['panels'] += len(result['visualizations'])
        counts['curve_plots'] += 1
        with np.load(cap/'maps.npz',allow_pickle=False) as maps:
            assert maps['native'].shape==(len(data['paths']),32,32)
            assert maps['calibration_native'].shape==(len(data['calibration_paths']),32,32)
            for i in (0,len(data['paths'])-1):
                grid = maps['native'][i]
                assert np.array_equal(maps['sigma0'][i],np.repeat(np.repeat(grid,8,axis=0),8,axis=1))
    assert counts=={'clean':484,'normal':121,'calibration':210,'panels':15,'curve_plots':4,'timing_samples':2000}
    assert tree_bytes(ROOT)+16384<STORAGE_LIMIT
    evidence.append(Path(__file__))
    return {
        'passed':True,'at_utc':dt.datetime.now(dt.UTC).isoformat(),'counts':counts,
        'baseline_pixel_map_and_image_score_parity':'bitwise exact across the frozen clean cohort',
        'focused_tests_passed':8,
        'scope':'Saved Task 014 artifacts, frozen reference identity, report and tests.',
        'evidence_sha256':{str(p):digest(p) for p in evidence},
        'verification_wall_seconds':time.perf_counter()-started,
    }


def main():
    with (ROOT/'runner.lock').open('rb') as runner, Path('outputs/task010/backend.lock').open('rb') as backend:
        for lease in (runner,backend):
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt = verify()
        receipt['both_locks_available'] = True
        atomic_json(ROOT/'verification.json',receipt)
    print('Task 014 verification passed',receipt['counts'],flush=True)


if __name__ == '__main__':
    main()
