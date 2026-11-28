"""Independent saved-result audit; no inference, writes to stages, or protocol selection."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from robustness.state import read,check_all_inputs,owner,completed,LIMIT
from robustness.study import validate_stage,selected_indices
from robustness.transforms import apply_rgb,annotation,seed_for,transport_clean_map
from robustness.reference import Reference
from inspection.registry import SOURCE
from multicategory.state import digest,inspect_stage,tree_bytes,Inconsistent


def audit(root,require_all=True):
    root=Path(root);m=read(root/'manifest.json')
    if inspect_stage(root/'frozen') is None or digest(root/'manifest.json')!=digest(root/'frozen/manifest.json'):raise Inconsistent('Frozen bundle mismatch')
    for name,h in m['source_sha256'].items():
        if digest(root/'frozen/source'/name)!=h:raise Inconsistent('Archived numerical source mismatch')
    check_all_inputs(m)
    count=0;predictions=0;diagnostics=0;parity_calls=0;hist_pixels=0;worker_seconds=0.;gpu_peak=0;allocated_peak=0;peak_rss=0;new_calls=0;timings={}
    for c,info in m['categories'].items():
        parity=root/'parity'/c;r=inspect_stage(parity)
        if r is not None:
            if any(r.get(k)!=v for k,v in owner(root,c,'parity').items()):raise Inconsistent('Parity owner mismatch')
            p=read(parity/'result.json');parity_calls+=p['fresh_clean_calls']
            for sample in p['samples']:
                if sample['score_absolute_difference']>m['protocol']['parity']['score_atol'] or sample['map_max_absolute_difference']>m['protocol']['parity']['map_atol']:raise Inconsistent('Parity tolerance failed')
        elif require_all:raise Inconsistent('Missing parity '+c)
        ref=Reference(c,info['entry'],info['identity'])
        for condition in ['clean']+[x['id'] for x in m['protocol']['conditions']]:
            receipt=completed(root,c,condition)
            if receipt is None:
                if require_all:raise Inconsistent('Incomplete '+c+'/'+condition)
                continue
            path=root/'conditions'/c/condition;validate_stage(path,root,m,c,condition);count+=1
            if condition=='clean':continue
            rows=read(path/'rows.json');predictions+=len(rows);worker_seconds+=receipt['worker_seconds'];new_calls+=receipt['new_calls_this_attempt']
            peak_rss=max(peak_rss,receipt['resource_after']['process_peak_rss_kib'])
            hist=read(path/'result.json')['pixel_perturbed'];hist_pixels+=hist['count']
            for row in rows:
                gpu_peak=max(gpu_peak,row['memory']['peak_reserved_bytes'])
                allocated_peak=max(allocated_peak,row['memory']['peak_allocated_bytes'])
                for key,value in row['timing'].items():timings.setdefault(key,[]).append(value)
            spec=next(x for x in m['protocol']['conditions'] if x['id']==condition)
            expected=set(selected_indices(m,c));actual={int(p.stem) for p in (path/'diagnostics').glob('*.npz')}
            if actual!=expected:raise Inconsistent('Diagnostic subset differs from frozen selection')
            for i in expected:
                original=info['rows'][i]
                with Image.open(SOURCE/'dataset'/original['path']) as source:rgb=np.array(source.convert('RGB').resize((256,256),Image.Resampling.BILINEAR))
                transformed,meta,saturation=apply_rgb(rgb,spec,seed_for(c,condition,original['path']))
                old,gt,_=ref.sample(i);target,valid,g=annotation(gt,spec,original['label'])
                with np.load(path/'diagnostics'/f'{i:05d}.npz',allow_pickle=False) as d:
                    if not np.array_equal(d['rgb'],transformed) or not np.array_equal(d['gt'],target) or not np.array_equal(d['valid'],valid) or not np.array_equal(d['transported_clean_map'],transport_clean_map(old,spec)):raise Inconsistent('Diagnostic transform/annotation replay mismatch')
                diagnostics+=1
    runtimes=[read(p) for p in (root/'logs').glob('*runtime-*.json')]
    for runtime in runtimes:
        if runtime['category'] not in m['categories'] or runtime['identity']!=m['categories'][runtime['category']]['identity']:raise Inconsistent('Category runtime identity mismatch')
        if not runtime['cleanup']['ok']:raise Inconsistent('Category resource cleanup not successful')
    if require_all and {r['category'] for r in runtimes}!=set(m['categories']):raise Inconsistent('Category runtime inventory incomplete')
    if require_all and (count!=165 or predictions!=17250 or diagnostics!=80 or parity_calls!=30):raise Inconsistent('Final counts mismatch')
    # Include project source/report/evidence in the added-space total, beyond root outputs.
    extra=tree_bytes('robustness')+tree_bytes('docs/evidence/TASK_012')
    for p in [Path('tests/test_robustness.py'),Path('docs/TASK_012_ROBUSTNESS_STRESS_TEST.md')]:
        if p.exists():extra+=p.stat().st_size
    total=tree_bytes(root)+extra
    if total>LIMIT:raise Inconsistent('Added Task012 disk ceiling exceeded')
    if require_all and list((root/'work').rglob('maps.bin')):raise Inconsistent('Completed study retains uncleaned full-map scratch')
    return {'passed':True,'complete_category_conditions':count,'target':165,'committed_perturbed_predictions':predictions,
            'fresh_clean_parity_calls':parity_calls,'retained_diagnostic_maps':diagnostics,'eligible_histogram_pixels':hist_pixels,
            'worker_condition_seconds':worker_seconds,'sealed_receipt_new_calls':new_calls,'category_runtime_records':len(runtimes),
            'category_worker_seconds':sum(r['worker_seconds'] for r in runtimes),
            'initialization_seconds':sum(r['initialization_seconds'] for r in runtimes),
            'warmup_seconds':sum(r['warmup_seconds'] for r in runtimes),
            'timing_ms':{k:{'count':len(v),'sum':float(np.sum(v)), 'mean':float(np.mean(v)),'median':float(np.median(v)),'p95':float(np.percentile(v,95)),'max':float(np.max(v))} for k,v in timings.items()},
            'peak_pytorch_reserved_bytes':gpu_peak,'peak_pytorch_allocated_bytes':allocated_peak,'maximum_recorded_process_peak_rss_kib':peak_rss,
            'total_added_bytes_including_sources_evidence':total,'disk_ceiling_bytes':LIMIT,
            'preserved_prior_identities':len(m['preservation_sha256']),'source_and_software_identity_checked':True,
            'interpretation':'Retrospective source-annotation stress test; validation uses saved records/ranks and deterministic transform replay, never fresh model inference'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('outputs/task012'));p.add_argument('--allow-partial',action='store_true');a=p.parse_args();print(json.dumps(audit(a.root,not a.allow_partial),indent=2))
