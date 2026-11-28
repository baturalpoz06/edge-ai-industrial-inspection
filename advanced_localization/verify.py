"""Focused receipt reconciliation and the Task 016 experiment ledger."""
import datetime as dt
import fcntl
from pathlib import Path
import time

import numpy as np

from inspection.registry import read
from multicategory.state import atomic_json,digest,inspect_stage,tree_bytes
from spatial_diagnosis.metrics import mask_metrics
from advanced_localization.protocol import CATEGORIES,CONFIGS,REFERENCE,ROOT,LIMIT,GPU_LIMIT,now


def checked(p,fields=None):
    r=inspect_stage(p)
    if r is None or any(r[k]!=v for k,v in (fields or {}).items()):
        raise ValueError(f'Cannot verify immutable evidence: {p}')
    return r


def ledger():
    protocol=read(ROOT/'protocol.json')
    adaptive=read(ROOT/'adaptive-config.json')
    final=read(ROOT/'finalists.json')
    chosen={s['name'] for s in final['finalists']}
    branch={n for s in final['finalists'] for n in s['branches']}
    design={**CONFIGS,'joint':adaptive['config']}
    rationale={
        'control':'512 development control with matched lattice and coreset',
        'r768':'Raise resolution with unchanged features and matched bank count',
        'r1024':'Probe the feasible source-scale resolution limit',
        'layer2':'Retain stride-8 features with less semantic context',
        'shallow':'Fuse layer1/2 at a stride-4 spatial grid',
        'no_pool':'Isolate the installed 3x3 pooling contribution',
        'tile':'Preserve input resolution with nine overlapping context windows',
        'bank2x':'Test whether increased normal bank coverage reduces false matches',
        'unit_norm':'Test unit L2 rows with the same Euclidean/weighted scorer',
        'joint':'Adapt best higher-resolution and representation ablations using development only',
    }
    gpu={}
    for c in CATEGORIES:
        for n,cfg in design.items():
            loc=ROOT/'development'/c/n
            block=ROOT/'blocked'/f'dev-{c}-{n}.json'
            if block.exists():
                m=read(block)
                gpu[f'{c}/{n}']={'status':'RESOURCE_BLOCKED','reason':m['reason'],'attempt':m,
                                 'config':cfg,'rationale':rationale[n]}
                continue
            checked(loc,{'name':n,'phase':'dev'})
            fm=ROOT/'banks'/'dev'/c/n
            checked(fm)
            fit=read(fm/'result.json')
            v=read(loc/'result.json')
            split=protocol['development_splits'][c]
            assert fit['normal_paths']==split['development_fit']
            assert [r['path'] for r in v['records'] if r['role']=='calibration']==split['calibration']
            assert [r['path'] for r in v['records'] if r['role']=='validation']==split['validation']
            assert [(r['path'],r['replica']) for r in v['records'] if r['role']=='synthetic']==[
                (p,i) for p in split['validation'] for i in (0,1)
            ]
            gpu[f'{c}/{n}']={'status':'COMPLETE','config':cfg,'rationale':rationale[n],
                             'wall_seconds_including_fit':v['wall_seconds'],'fit_seconds':fit['fitting_seconds'],
                             'development_receipt_sha256':digest(loc/'receipt.json'),
                             'disposition':('Final branch' if n in branch else 'Development only')}
    experiments={}
    for p in ('development-metrics','integrated-metrics'):
        r=read(ROOT/(p+'.json'))
        floor=read(ROOT/'development-metrics.json')['floor']
        for n,v in r['results'].items():
            if p=='integrated-metrics' and n in chosen:
                disposition='Shortlisted on synthetic quality or balanced criterion'
            elif v['macro']['recall']<floor:
                disposition='Synthetic macro recall below the development floor'
            else:
                disposition='Passed the recall floor but ranked outside the shortlist under the frozen quality and latency criteria'
            experiments[f'{p}/{n}']={'spec':v['spec'],'macro':v['macro'],
                                    'analysis_seconds':v['analysis_seconds'],'proxy_branch_median_ms_sum':v['mean_branch_ms'],
                                    'rationale':('Controlled single-branch ablation' if len(v['spec']['branches'])==1 else
                                                 'Normal-scaled development fusion and refinement'),
                                    'disposition':disposition}
    atomic_json(ROOT/'experiment-ledger.json',{'cuda_attempts':gpu,'proxy_experiments':experiments,
                                               'historical_test_used_for_selection':False})
    return len(gpu),len(experiments)


def verify():
    begin=time.perf_counter()
    protocol=read(ROOT/'protocol.json')
    ref=read(REFERENCE)
    assert digest(REFERENCE)==protocol['reference_sha256']
    assert digest('outputs/task015/verification.json')==protocol['task015_verification_sha256']
    for name,h in protocol['source_sha256'].items():
        assert digest(name)==h
    manifest=read(ROOT/'finalists.json')
    finalist_sha=digest(ROOT/'finalists.json')
    assert manifest['development_sha256']==digest(ROOT/'integrated-metrics.json')
    assert manifest['postprocessing_source_sha256']==digest('advanced_localization/maps.py')
    gate=read(ROOT/'calibration-gate.json')
    assert gate['finalists_sha256']==finalist_sha and manifest['frozen_utc']<gate['utc']
    assert read(ROOT/'final-run.json')['complete']
    diagnostic=ROOT/'retrospective-threshold-diagnostic.json'
    diagnostic_data=read(diagnostic)
    assert diagnostic_data['finalists_sha256']==finalist_sha
    assert len(diagnostic_data['multipliers'])==101
    assert 'No operating point is selected' in diagnostic_data['scope']
    analysis=ROOT/'analysis'
    checked(analysis,{'finalists_sha256':finalist_sha})
    counts={'finalists':len(manifest['finalists']),'categories':4,'matched_clean_images':0,
            'matched_normal_calibration_images':0,'panels':0,'benchmark_samples':0}
    shared_samples=0
    for c in CATEGORIES:
        case=ref['categories'][c]
        split=protocol['development_splits'][c]
        assert sum(map(len,split.values()))==len(set().union(*(set(v) for v in split.values())))==len(case['train'])
        assert set().union(*(set(v) for v in split.values()))==set(case['train'])
        counts['matched_clean_images']+=len(case['test'])
        counts['matched_normal_calibration_images']+=len(case['calibration'])
        res=read(analysis/c/'result.json')
        if c in ('bottle','carpet'):
            checked(ROOT/'diagnostics'/c,{'finalists_sha256':finalist_sha})
            targeted=read(analysis/c/'failure-analysis.json')['rows']
            assert len(targeted)==6
            for row in targeted:
                assert row['lost_tp']==row['lost_already_below_fixed_cut_before_gaussian']+row['lost_above_fixed_cut_before_gaussian']
        counts['panels']+=len(res['panels'])
        assert any('fixed smallest GT' in panel['roles'] for panel in res['panels'])
        assert any('diagnostic largest recall loss vs 512' in panel['roles'] for panel in res['panels'])
        cols=read(analysis/c/'per-image.json')['finalists']
        tested=set()
        bench=ROOT/'benchmark'/c
        checked(bench,{'finalists_sha256':finalist_sha})
        blocks=read(bench/'result.json')['blocks']
        assert len(blocks)==2+2*counts['finalists']
        counts['benchmark_samples']+=sum(len(b['samples']) for b in blocks)
        anchors=read(Path('outputs/task015/analysis')/c/'result.json')['results']['512']['image']
        baseline=read(Path('outputs/task015/analysis')/c/'per-image.json')['common']['512']
        for s in manifest['finalists']:
            alias=s['alias']
            reuse=ROOT/'shared-benchmark'/c/alias
            if 'unit_norm' in s['branches'] and (ROOT/'shared-benchmark-plan.json').exists():
                checked(reuse,{'finalists_sha256':finalist_sha})
                m=read(reuse/'result.json')
                assert m['fitting_normal_paths']==case['train'][:4]
                if m['status']=='COMPLETE':
                    assert m['masks_equal_on_four_fitting_normals'] and m['parity_max_abs_error']<=1e-7
                    shared_samples+=len(m['samples_ms'])
                else:
                    assert m['status']=='PARITY_REJECTED'
            cut=ROOT/'cutoffs'/c/alias
            checked(cut,{'finalists_sha256':finalist_sha})
            values=read(cut/'result.json')
            assert values['paths']==case['calibration']
            assert all('/train/good/' in p for p in values['paths'])
            assert gate['cutoff_receipts'][f'{c}/{alias}']==digest(cut/'receipt.json')
            assert values['thresholds']=={k:float(np.quantile(v,values['quantile'],method='higher')) for k,v in values['maxima'].items()}
            assert manifest['frozen_utc']<values['completed_utc']<gate['utc']
            rows=cols[alias]['rows']
            assert [r['path'] for r in rows]==case['test']
            result=res['models'][alias]
            assert result['image']==anchors
            assert [r['ground_truth_pixels'] for r in rows]==[r['ground_truth_pixels'] for r in baseline]
            with (np.load(analysis/c/'common.npz',allow_pickle=False) as saved,
                  np.load(Path('outputs/task014/capture')/c/'maps.npz',allow_pickle=False) as reference):
                assert saved['paths'].tolist()==case['test']
                stored_masks=saved[f'{alias}_mask']
                truth=reference['gt']
                assert stored_masks.shape==truth.shape and stored_masks.dtype==bool
                for i in (0,len(rows)//2,len(rows)-1):
                    checked_pixels=mask_metrics(truth[i],stored_masks[i])
                    assert all(checked_pixels[k]==rows[i][k] for k in ('tp','fp','fn','tn'))
            for k in ('tp','fp','fn','tn'):
                assert sum(r[k] for r in rows)==result['common'][k]
            assert all(sum(row['fp_distance_bins'])==row['fp'] for row in rows if row['fp_distance_bins'] is not None)
            for n in s['branches']:
                if n in tested:
                    continue
                tested.add(n)
                bank=ROOT/'banks'/'final'/c/n
                checked(bank,{'phase':'final','name':n})
                info=read(bank/'result.json')
                assert info['normal_paths']==case['train'] and info['bank_sha256']==digest(bank/'bank.pt')
                for part in ('calibration','test'):
                    raw=ROOT/'raw'/part/c/n
                    checked(raw,{'finalists_sha256':finalist_sha})
                    rawinfo=read(raw/'result.json')
                    assert rawinfo['paths']==case[part] and rawinfo['bank_sha256']==info['bank_sha256']
                    assert (rawinfo['completed_utc']>gate['utc'])==(part=='test')
    assert counts['matched_clean_images']==484 and counts['matched_normal_calibration_images']==210
    log=ROOT/'focused-tests.txt'
    assert 'Ran 7 tests' in log.read_text() and log.read_text().rstrip().endswith('OK')
    scopes,proxy=ledger()
    paths=list((ROOT/'workers').glob('*/receipt.json'))
    workers=[read(p) for p in paths]
    assert len(workers)==len(list((ROOT/'workers').glob('*/started.json')))
    failed=[str(p) for p,r in zip(paths,workers,strict=True) if not r['success']]
    if failed:
        recovered=read(ROOT/'benchmark-recovery.json')
        assert failed==[recovered['failed_receipt']]
        assert recovered['failed_receipt_sha256']==digest(failed[0])
        assert recovered['code_after_sha256']==digest('advanced_localization/final_gpu.py')
        assert recovered['failed_log_sha256']==digest(ROOT/'final-stderr.log')
    gpu=sum(w['seconds'] for w in workers)
    total=tree_bytes(ROOT)
    assert gpu<GPU_LIMIT and total<LIMIT
    report=Path('docs/TASK_016_ADVANCED_LOCALIZATION_RND.md')
    resume=ROOT/'RESUME.md'
    evidence=[ROOT/q for q in ('protocol.json','development-metrics.json','adaptive-config.json','integrated-metrics.json',
               'finalists.json','calibration-gate.json','analysis/receipt.json','analysis/summary.json',
               'experiment-ledger.json','focused-tests.txt','seams.json','source-geometry.json','summary.json')]
    evidence.append(diagnostic)
    evidence.extend(p for p in (ROOT/'benchmark-recovery.json',ROOT/'shared-benchmark-plan.json') if p.exists())
    return {'passed':True,'utc':now(),'verification_seconds':time.perf_counter()-begin,
            'counts':counts,'development_cuda_attempts':scopes,'development_proxy_conditions':proxy,
            'parity_gated_shared_benchmark_samples':shared_samples,
            'gpu_worker_seconds':gpu,'storage_bytes_before_receipt':total,
            'source_sha256':{str(p):digest(p) for p in Path('advanced_localization').glob('*.py')},
            'evidence_sha256':{str(p):digest(p) for p in [*evidence,report,resume]},
            'both_locks_available':True}


if __name__=='__main__':
    with (ROOT/'runner.lock').open('rb') as a,Path('outputs/task010/backend.lock').open('rb') as b:
        for p in (a,b):
            fcntl.flock(p,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=verify()
        atomic_json(ROOT/'verification.json',result)
    print(result['counts'],flush=True)
