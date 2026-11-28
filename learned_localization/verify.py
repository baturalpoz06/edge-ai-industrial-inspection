"""Stage identity, supervision boundaries and Task 017 acceptance evidence."""
import fcntl
import time
from collections import Counter
from pathlib import Path
import numpy as np
from learned_localization.protocol import AUX_VALIDATION,CATEGORIES,GPU_LIMIT,LIMIT,ROOT,now
from inspection.registry import read
from multicategory.state import atomic_json,digest,inspect_stage,tree_bytes


def checked(path, expected=None):
    info=inspect_stage(path)
    if info is None or any(info[k]!=v for k,v in (expected or {}).items()):
        raise ValueError(f'Evidence identity mismatch: {path}')
    return info


def verify():
    t=time.perf_counter()
    p=ROOT/'protocol.json'
    plan=read(p)
    for file,h in plan['reference_hashes'].items():
        assert digest(file)==h
    finalist_file=ROOT/'finalists.json'
    freeze=read(finalist_file)
    finalsha=digest(finalist_file)
    assert freeze['training_source_sha256']==digest('learned_localization/train.py')
    assert freeze['benchmark_code_sha256']==digest('learned_localization/final.py')
    gate=read(ROOT/'calibration-gate.json')
    assert gate['finalists_sha256']==finalsha and freeze['frozen_utc']<gate['utc']
    assert read(ROOT/'final-run.json')['finalists_sha256']==finalsha
    assert read(ROOT/'training-run.json')['finalists_sha256']==finalsha
    report=Path('docs/TASK_017_HYBRID_LEARNED_SEGMENTATION.md')
    resume=ROOT/'RESUME.md'
    evidence=[p,finalist_file,ROOT/'calibration-gate.json',ROOT/'training-run.json',ROOT/'final-run.json',
              ROOT/'analysis/receipt.json',ROOT/'analysis/summary.json',report,resume]
    separation=ROOT/'source-separation.json'
    sv=read(separation)
    assert not sv['cross_role_decoded_duplicates'] and not sv['cross_role_byte_duplicates']
    evidence.append(separation)
    inventory=ROOT/'auxiliary-label-inventory.json'
    counts=read(inventory)['tracks']['B']
    assert sum(v.get('train_anomaly',0)+v.get('val_anomaly',0) for v in counts.values())==895
    assert not any(v.get('defect_masks_empty_after_256_resize') for v in counts.values())
    evidence.append(inventory)
    selected={(s['track'],s.get('selected_development_arm')):s for s in freeze['finalists']}
    cpu_test=ROOT/'focused-tests.txt'
    assert 'Ran 5 tests' in cpu_test.read_text() and cpu_test.read_text().strip().endswith('OK')
    evidence.append(cpu_test)
    track_a=set().union(*(set(v['full_fit']) for v in plan['tracks']['A'].values()))
    aux_train=set().union(*(set(v['examples']) for v in plan['tracks']['B'].values() if v['scope']=='train'))
    aux_val=set().union(*(set(v['examples']) for v in plan['tracks']['B'].values() if v['scope']=='val'))
    assert set(AUX_VALIDATION)=={c for c,v in plan['tracks']['B'].items() if v['scope']=='val'}
    stats=Counter()
    ledger=[]
    for track, categories in plan['tracks'].items():
        for c,entry in categories.items():
            dev=ROOT/'cache'/'development'/track/c
            checked(dev,{'tag':track,'category':c,'phase':'development'})
            rows=read(dev/'result.json')['records']
            bank=ROOT/'banks'/track/c
            checked(bank)
            names=read(bank/'result.json')['paths']
            assert all('/train/good/' in n for n in names)
            if track=='A':
                by_role=entry['development']
                assert names==by_role['bank']
                for role,key in (('train','bank'),('val','val'),('calibration','devcal')):
                    got=[r for r in rows if r['role']==role]
                    assert {r['path'] for r in got}==set(by_role[key])
                    assert len(got)==len(by_role[key])*(1 if role=='calibration' else 3)
            else:
                assert names==entry['bank']
                assert [r['path'] for r in rows if r['role']==entry['scope']]==entry['examples']
                assert all(r['replica']==-1 for r in rows)
                for k,v in entry['counts'].items():
                    stats[f'B_{entry["scope"]}_{k}']+=v
            for mode in ('full', 'local') if track == 'A' else ('full',):
                token_dir = ROOT/'dino'/'development'/track/c/mode
                token_bank = ROOT/'dino-bank'/track/c/mode
                checked(token_dir, {'track': track, 'category': c, 'mode': mode})
                checked(token_bank, {'phase': track, 'category': c, 'mode': mode})
                token_rows = read(token_dir/'result.json')['records']
                keys = ('path', 'role', 'replica')
                assert [tuple(r[k] for k in keys) for r in token_rows] == [
                    tuple(r[k] for k in keys) for r in rows if mode == 'full' or r['role'] != 'train']
                assert read(token_bank/'result.json')['paths'] == names
                evidence.extend((token_dir/'receipt.json', token_bank/'receipt.json'))
    for tag in ('A','B'):
        for r in sorted((ROOT/'trained'/tag).glob('*/published/result.json')):
            receipt=r.with_name('receipt.json')
            checked(r.parent,{'track':tag})
            v=read(r)
            cfg=v['owner']
            paths={p['path'] for p in v['training_paths']}
            if tag=='A':
                expected=set().union(*(set(z['development']['bank']) for z in plan['tracks']['A'].values()))
                assert paths==expected and paths<=track_a and not (paths&(aux_train|aux_val))
                assert {p['replica'] for p in v['training_paths']}=={-1,0,1}
            else:
                assert paths==(aux_train|aux_val if cfg['refit'] else aux_train)
                assert not (paths&track_a) and all(p['replica']==-1 for p in v['training_paths'])
            assert digest(r.parent/'decoder.pt')==v['decoder_sha256']
            assert 1<=v['selected_epoch']<=len(v['history'])<=cfg['epochs']
            stats['decoder_arms']+=1
            stats['cuda_decoder_optimizer_updates']+=v['cuda_updates']
            validation=v['selected_validation']
            ledger.append({'configuration':cfg,'selected_epoch':v['selected_epoch'],'examples_per_epoch':v['training_examples'],
                          'updates':v['cuda_updates'],'sample_identities_in':str(r),
                          'training_wall_seconds':sum(h['wall_seconds'] for h in v['history']),
                          'validation':validation['macro'][validation['rule']] if validation is not None else None,
                          'disposition':'fixed auxiliary refit' if cfg['refit'] else
                           'frozen finalist recipe' if (tag,cfg['arm']) in selected else 'development only'})
            evidence.append(receipt)
    checked(ROOT/'analysis',{'finalists_sha256':finalsha})
    summary=read(ROOT/'analysis'/'summary.json')
    assert set(summary['finalists'])=={s['alias'] for s in freeze['finalists']}
    for c in CATEGORIES:
        case=plan['tracks']['A'][c]
        stats['matched_test_images']+=len(case['test'])
        stats['matched_reserved_normals']+=len(case['calibration'])
        assert not set(case['calibration'])&track_a
        assert not set(case['test'])&(track_a|aux_train|aux_val)
        for family in ('banks', 'dino-bank'):
            directory = ROOT/family/'target'/c
            bank = directory if family == 'banks' else directory/'full'
            checked(bank, {'category': c, 'phase': 'target'})
            assert read(bank/'result.json')['paths'] == case['full_fit']
            evidence.append(bank/'receipt.json')
        for phase in ('calibration', 'test'):
            for family in ('cache', 'dino'):
                run = ROOT/family/phase/'A'/c
                run = run/'full' if family == 'dino' else run
                checked(run, {'finalists_sha256': finalsha, 'phase': phase})
                captured = read(run/'result.json')['records']
                assert [r['path'] for r in captured] == case[phase]
                assert all(r['replica'] == -1 and r['role'] == phase for r in captured)
                evidence.append(run/'receipt.json')
        bench=ROOT/'benchmark'/c
        checked(bench,{'finalists_sha256':finalsha})
        b=read(bench/'result.json')
        assert b['anchor_parity_max_abs_error']<=1e-6
        stats['benchmark_samples']+=sum(len(x['measurements']) for x in b['blocks'])
        details=read(ROOT/'analysis'/c/'per-image.json')
        results=read(ROOT/'analysis'/c/'result.json')
        stats['panels']+=len(results['panels'])
        prior=read(Path('outputs/task015/analysis')/c/'result.json')['results']['512']['image']
        for s in freeze['finalists']:
            alias=s['alias']
            ca=ROOT/'predictions'/'calibration'/c/alias
            te=ROOT/'predictions'/'test'/c/alias
            checked(ca,{'finalists_sha256':finalsha})
            checked(te,{'finalists_sha256':finalsha})
            cal,test=read(ca/'result.json'),read(te/'result.json')
            assert cal['paths']==case['calibration'] and test['paths']==case['test']
            assert cal['utc']<gate['utc']<test['utc']
            assert gate['calibration_receipts'][f'{c}/{alias}']==test['cutoff_receipt_sha256']==digest(ca/'receipt.json')
            assert cal['thresholds']=={k:float(np.quantile(v,.95,method='higher')) for k,v in cal['maxima'].items()}
            assert all('/train/good/' in n for n in cal['paths'])
            stat=results['finalists'][alias]
            assert stat['image']==prior
            rows=details[alias]['rows']
            assert [r['path'] for r in rows]==case['test']
            assert all(sum(x[k] for k in ('tp','fp','fn','tn'))==256**2 for x in rows)
            tp, fp, fn, tn = (sum(x[k] for x in rows) for k in ('tp','fp','fn','tn'))
            assert stat['common']['iou'] == tp / (tp + fp + fn)
            assert stat['common']['recall'] == tp / (tp + fn)
            assert stat['common']['fpr'] == fp / (fp + tn)
            assert stat['common']['dice'] == 2 * tp / (2 * tp + fp + fn)
            assert sum(x['recovered_defect_pixels_vs_512'] for x in rows)==stat['recovered_tp']
            assert sum(x['lost_defect_pixels_vs_512'] for x in rows)==stat['lost_tp']
            assert len([x for x in b['blocks'] if x['alias']==alias])==2
            stats['candidate_test_maps']+=len(rows)
            evidence.extend((ca/'receipt.json',te/'receipt.json'))
    assert stats['matched_test_images']==484 and stats['matched_reserved_normals']==210
    workers=[read(r) for r in (ROOT/'workers').glob('*/receipt.json')]
    assert len(workers)==len(list((ROOT/'workers').glob('*/started.json')))
    failed=[w for w in workers if not w['success']]
    recovered=ROOT/'worker-recovery.json'
    blocked=ROOT/'dino-block.json'
    if failed:
        described=(read(recovered)['phases'] if recovered.exists() else [])
        if blocked.exists(): described+=['dino-discovery']
        assert set(w['phase'] for w in failed)<=set(described)
    seconds=sum(w['seconds'] for w in workers)
    assert seconds<GPU_LIMIT
    if (ROOT/'weights/provenance.json').exists():
        weights=read(ROOT/'weights/provenance.json')
        assert weights['sha256']==digest(ROOT/'weights/model.safetensors') and weights['bytes']==88249960
        assert weights['license']=='Apache-2.0'
        evidence.append(ROOT/'weights/provenance.json')
        representation=ROOT/'weights/representation.json'
        assert read(representation)['local_conversion_sha256']==digest('learned_localization/dino.py')
        evidence.append(representation)
    atomic_json(ROOT/'experiment-ledger.json',{'decoder_arms':ledger,'worker_phases':workers,
        'dino':read(ROOT/'dino-development.json') if (ROOT/'dino-development.json').exists() else None,
        'training_only_source_scope':'Track A fit normals and synthetic masks; Track B auxiliary categories only.'})
    evidence.append(ROOT/'experiment-ledger.json')
    n=tree_bytes(ROOT)
    assert n<LIMIT
    return {'passed':True,'utc':now(),'counts':dict(stats),'gpu_worker_seconds':seconds,
            'task_storage_bytes_before_verification':n,'verification_seconds':time.perf_counter()-t,
            'both_locks_available':True,'source_sha256':{str(p):digest(p) for p in Path('learned_localization').glob('*.py')},
            'evidence_sha256':{str(i):digest(i) for i in evidence}}


if __name__=='__main__':
    with (ROOT/'runner.lock').open('rb') as a,Path('outputs/task010/backend.lock').open('rb') as b:
        for f in (a,b):
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        v=verify()
        atomic_json(ROOT/'verification.json',v)
    print(v['counts'],flush=True)
