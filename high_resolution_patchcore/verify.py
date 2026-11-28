"""Verify Task 015 publication, cohort integrity, and comparative evidence."""

import datetime as dt
import fcntl
import time
from pathlib import Path

import numpy as np

from baseline.metrics import normal_threshold
from high_resolution_patchcore.compare import fp_counts, validate_receipt
from high_resolution_patchcore.protocol import CANDIDATES, CARDINALITY, CATEGORIES, REFERENCE, ROOT, SIZES, TASK014, key
from inspection.registry import read
from multicategory.state import atomic_json, digest, tree_bytes
from spatial_diagnosis.visuals import choose


def verify():
    start = time.perf_counter()
    plan_file = ROOT/'protocol.json'
    plan_hash = digest(plan_file)
    plan = read(plan_file)
    gate = read(ROOT/'calibration-gate.json')
    driver = read(ROOT/'evaluation-protocol.json')
    assert driver['protocol_sha256']==plan_hash
    assert digest('high_resolution_patchcore/evaluate.py')==driver['driver_sha256']
    assert driver['all_candidate_calibrations_before_test'] and gate['held_out_unseen_by_this_run_before_gate']
    assert plan['task013_split_sha256']==digest(REFERENCE)
    assert plan['task014_verification_sha256']==digest(TASK014/'verification.json')
    published = ROOT/'analysis'
    validate_receipt(published,{'protocol_sha256':plan_hash,'stage':'analysis'})
    main = read(published/'summary.json')
    for name,h in {**plan['source_sha256'],**main['source_sha256']}.items():
        assert digest(name)==h, name
    assert all(main['macro'][str(s)]['categories']==list(CATEGORIES) for s in SIZES)
    fit_run = read(ROOT/'fit-run.json')
    assert all(s=='COMPLETE' for s in fit_run['configurations'].values()) and len(fit_run['configurations'])==8
    test_run = read(ROOT/'evaluation-run.json')
    assert sorted(test_run['jobs'])==sorted(fit_run['configurations'])
    assert not list((ROOT/'blocked').glob('*.json'))
    pilot = read(ROOT/'coreset-pilot.json')
    assert pilot['all_31_indices_equal'] and pilot['projection_max_abs_error']<=1e-5
    tests = ROOT/'focused-tests.txt'
    assert 'Ran 6 tests' in tests.read_text() and tests.read_text().rstrip().endswith('OK')
    evidence = [plan_file,ROOT/'evaluation-protocol.json',ROOT/'preflight.json',ROOT/'coreset-pilot.json',
                ROOT/'calibration-gate.json',ROOT/'fit-run.json',ROOT/'evaluation-run.json',tests,
                published/'receipt.json']
    for retry in fit_run.get('fresh_context_admission',[]):
        recovered = ROOT/'fit-recovery'/retry['name']
        attempt = read(recovered/'fresh-context.json')
        assert attempt['same_frozen_fit'] and attempt['status']=='COMPLETE'
        assert attempt['protocol_sha256']==plan_hash
        assert digest(recovered/'closed-block.json')==digest(recovered/'initial-block.json')==attempt['initial_block_sha256']
        assert digest(ROOT/'fit'/retry['name']/'receipt.json')==attempt['fit_receipt_sha256']
        evidence.extend(recovered/name for name in ('fresh-context.json','initial-block.json','closed-block.json'))
    counts = {'candidate_banks':0,'candidate_calibration_predictions':0,'candidate_test_predictions':0,
              'matched_test_images':0,'matched_calibration_images':0,'benchmark_samples':0,'panels':0}
    for c in CATEGORIES:
        case = plan['categories'][c]
        lists = case['splits']
        names = lists['test']
        count = len(names)
        counts['matched_test_images']+=count
        counts['matched_calibration_images']+=len(lists['calibration'])
        assert all('/train/good/' in name for name in lists['train']+lists['calibration'])
        assert not set(lists['train'])&set(lists['calibration']) and not set(lists['train']+lists['calibration'])&set(names)
        assert digest(case['reference']['checkpoint'])==case['reference']['checkpoint_sha256']
        result = read(published/c/'result.json')
        detail = read(published/c/'per-image.json')
        assert set(result['results'])=={'256','384','512'} and result['rows']==count
        shapes = {'layer2':[1,512,32,32],'layer3':[1,1024,16,16]}
        assert read(TASK014/'capture'/c/'result.json')['layer_shapes']==shapes
        ref = detail['common']['256']
        assert [r['path'] for r in ref]==names
        selected = {role:v['path'] for v in result['visualizations'] for role in v['roles']}
        assert selected==choose(ref)
        counts['panels']+=len(result['visualizations'])
        for s in CANDIDATES:
            name = key(c,s)
            records = {}
            for stage in ('fit','calibration','evaluation'):
                directory = ROOT/stage/name
                validate_receipt(directory,{'protocol_sha256':plan_hash,'category':c,'size':s,'stage':stage})
                evidence.append(directory/'receipt.json')
                records[stage] = read(directory/'result.json')
            fit,cal,test = (records[k] for k in ('fit','calibration','evaluation'))
            counts['candidate_banks']+=1
            assert fit['bank_rows']==CARDINALITY[c]
            assert fit['normal_fitting_paths']==lists['train']
            assert fit['embedding_rows']==len(lists['train'])*(s//8)**2
            assert fit['feature_shapes']=={'layer2':[1,512,s//8,s//8],'layer3':[1,1024,s//16,s//16]}
            assert fit['bank_tensor_bytes']==CARDINALITY[c]*1536*4
            assert len(set(fit['selected_indices']))==CARDINALITY[c]
            assert min(fit['selected_indices'])>=0 and max(fit['selected_indices'])<fit['embedding_rows']
            assert fit['bank_sha256']==test['bank_sha256']==cal['bank_sha256']==digest(ROOT/'fit'/name/'memory-bank.pt')
            assert [x['path'] for x in cal['rows']]==lists['calibration']
            counts['candidate_calibration_predictions']+=len(cal['rows'])
            assert cal['thresholds']=={k:normal_threshold([r[k] for r in cal['rows']],.95) for k in ('common','native','image')}
            assert cal['thresholds']==test['thresholds'] and test['paths']==names
            cal_receipt = digest(ROOT/'calibration'/name/'receipt.json')
            assert test['calibration_receipt_sha256']==gate['completed'][name]==cal_receipt
            assert cal['completed_at_utc']<=gate['at_utc']<=test['started_at_utc']
            rows = detail['common'][str(s)]
            paired = detail['paired_vs_256'][str(s)]
            assert [r['path'] for r in rows]==[r['path'] for r in paired]==names
            assert result['results'][str(s)]['native']['ranking']['count']==count*s*s
            for row,before,d in zip(rows,ref,paired,strict=True):
                assert row['ground_truth_pixels']==before['ground_truth_pixels']
                assert sum(row[k] for k in ('tp','fp','fn','tn'))==256**2
                assert row['fp']-before['fp']==d['fp']
                if row['stratum']!='normal':
                    assert sum(row['fp_distance_bins'])==row['fp']
                    near,far=fp_counts(row)
                    n0,f0=fp_counts(before)
                    assert (near-n0,far-f0)==(d['fp_within_8px'],d['fp_over_32px'])
            with np.load(ROOT/'evaluation'/name/'predictions.npz',allow_pickle=False) as data:
                assert data['paths'].tolist()==names and data['image'].shape==(count,)
                assert data['common'].shape==(count,256,256) and data['native'].shape==(count,s,s)
                assert data['common'].dtype==data['native'].dtype==np.float32
            counts['candidate_test_predictions']+=count
        bench = ROOT/'benchmark'/c
        validate_receipt(bench,{'protocol_sha256':plan_hash,'category':c,'stage':'benchmark'})
        evidence.append(bench/'receipt.json')
        timing = read(bench/'result.json')
        assert timing['order']==driver['benchmark_order'][c]==[b['size'] for b in timing['blocks']]
        assert timing['paths']==lists['train'][:5]
        for s in SIZES:
            relevant = [b for b in timing['blocks'] if b['size']==s]
            assert len(relevant)==2
            samples = [r for b in relevant for r in b['sample_times']]
            assert len(samples)==50 and all(0<r['native_forward_ms']<=r['end_to_end_ms'] for r in samples)
            counts['benchmark_samples']+=len(samples)
    assert counts=={'candidate_banks':8,'candidate_calibration_predictions':420,'candidate_test_predictions':968,
                    'matched_test_images':484,'matched_calibration_images':210,'benchmark_samples':600,'panels':15}
    report = Path('docs/TASK_015_HIGH_RESOLUTION_PATCHCORE.md')
    if not report.is_file():
        raise ValueError('Missing final Task 015 report')
    evidence += [report,Path(__file__),Path('tests/test_high_resolution_patchcore.py')]
    return {'passed':True,'counts':counts,'recorded_at_utc':dt.datetime.now(dt.UTC).isoformat(),
            'evidence_sha256':{str(p):digest(p) for p in evidence},
            'recorded_bytes_before_receipt':tree_bytes(ROOT),'verification_seconds':time.perf_counter()-start}


def main():
    with (ROOT/'runner.lock').open('rb') as runner, Path('outputs/task010/backend.lock').open('rb') as backend:
        for lock in (runner,backend):
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result = verify()
        result['both_locks_available'] = True
        atomic_json(ROOT/'verification.json',result)
    print(result['counts'],flush=True)


if __name__ == '__main__':
    main()
