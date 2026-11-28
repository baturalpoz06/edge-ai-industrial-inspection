"""Read-only final matrix/preservation/receipt checks; no fitting or inference."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from multicategory.scheduler import read,validate_completed
from multicategory.protocol import CATEGORIES,MODELS,STAGES,SOURCE,split_category,numerical_sources,aggregate
from multicategory.state import digest,tree_bytes,Inconsistent


def audit(root,require_all=True):
    manifest=read(root/'manifest.json');progress=read(root/'progress.json');summary=read(root/'comparisons/summary.json')
    if digest(root/'manifest.json')!=read(root/'manifest-identity.json')['sha256'] or digest(root/'frozen/manifest.json')!=digest(root/'manifest.json'):raise Inconsistent('Manifest bundle/materializations changed')
    assert manifest['categories']==CATEGORIES and len(manifest['experiments'])==30
    assert numerical_sources()==manifest['numerical_sources']
    for name,expected in {**manifest['inputs'],**manifest['preservation']}.items():assert digest(Path(name))==expected,name
    counts=read('configs/mvtec_original_counts.json')['categories'];original=read(SOURCE/'run/frozen.json');completed=[]
    processes=[];peak=0
    for category in CATEGORIES:
        for kind in MODELS:
            key=category+'/'+kind;entry=manifest['experiments'][key];exp=root/'experiments'/key
            assert len(entry['train'])+len(entry['calibration'])==counts[category][0]
            assert len(entry['calibration'])==int(.2*counts[category][0])
            assert len(entry['test'])==sum(counts[category][1:3])
            assert (entry['train'],entry['calibration'])==split_category(entry['train']+entry['calibration'],category,(original['train'],original['calibration']) if category=='bottle' else None)
            assert not (set(entry['train'])|set(entry['calibration']))&set(entry['test'])
            assert entry['config_sha256']==hashlib.sha256(json.dumps(entry['config'],sort_keys=True).encode()).hexdigest()
            if not (exp/'record.json').exists() or read(exp/'record.json')['status']!='COMPLETED':
                if require_all:raise Inconsistent('Incomplete '+key)
                continue
            record=validate_completed(exp);completed.append(key)
            process=record['process'];assert process['exit_code']==0 and process['child_reaped']
            processes.append(process)
            assert read(exp/'validation/result.json')['passed'] is True
            b=read(exp/'benchmark/result.json');q=read(exp/'evaluation/result.json');fit=read(exp/'fit/result.json')
            expected_row={'image_auroc':q['image']['auroc'],'image_ap':q['image']['average_precision'],'pixel_auroc':q['pixel']['auroc'],'pixel_ap':q['pixel']['average_precision'],'recall':q['threshold']['recall'],'fpr':q['threshold']['fpr'],'precision':q['threshold']['precision'],'median_e2e_ms':b['summary']['end_to_end_ms']['median'],'p95_e2e_ms':b['summary']['end_to_end_ms']['p95'],'throughput':b['throughput_images_per_second']}
            assert summary['individual'][key]==expected_row,key
            assert b['sequence']==entry['test'] and b['repetitions']==100 and b['warmup']>=10
            assert len(b['samples'])==100 and b['benchmark_order']==manifest['benchmark_order'][category]
            peak=max(peak,b['memory']['peak_reserved_bytes'],fit.get('memory',{}).get('peak_reserved_bytes',0))
            if category=='bottle':
                assert fit['reuse'] and 'quality_reused_from' in q
            else:
                assert not fit['reuse'] and len(list((exp/'evaluation/samples').glob('*.npz')))==len(entry['test'])
            masks=set(p.split('/')[2] for p in entry['test'])
            assert set(read(exp/'finalization/result.json')['panels'])=={d+'.png' for d in masks}
            assert q['calibration_normals']==len(entry['calibration'])
    assert progress['completed']==len(completed)==len(summary['individual'])
    if require_all:assert len(completed)==30
    for kind in MODELS:
        values=[v for k,v in summary['individual'].items() if k.endswith('/'+kind)]
        if values:assert aggregate(values,list(values[0]))==summary['aggregate'][kind]
    for category,pair in summary['paired_timing'].items():
        benches=[read(root/'experiments'/category/k/'benchmark/result.json') for k in MODELS]
        sessions=[b['session'] for b in benches]
        assert pair['sessions']==sessions and pair['same_session']==(sessions[0]==sessions[1])
        receipts={kind:read(root/'experiments'/category/kind/'benchmark/receipt.json') for kind in MODELS}
        order=manifest['benchmark_order'][category]
        assert receipts[order[0]]['before']['at_utc']<receipts[order[1]]['before']['at_utc'], 'Actual timing order differs from prespecified order'
        for kind,bench in zip(MODELS,benches):assert receipts[kind]['session']==bench['session']
        assert pair['limitation']==(None if sessions[0]==sessions[1] else 'benchmark invocations differ; no same-session comparison claim')
    if require_all:assert len(summary['paired_timing'])==15
    assert tree_bytes(root)<12*1024**3
    report=Path('docs/TASK_007_MULTICATEGORY_BENCHMARK.md').read_text()
    assert all(line==line.rstrip() for line in report.splitlines())
    for target in re.findall(r'\[[^]]+\]\(([^)]+)\)',report):
        if not target.startswith(('http://','https://')):assert (Path('docs')/target).exists(),target
    return {'completed':len(completed),'target':30,'paired_same_session':sum(r['same_session'] for r in summary['paired_timing'].values()),'output_bytes':tree_bytes(root),'peak_task007_reserved_bytes':peak,'successful_process_seconds':sum(p['seconds'] for p in processes),'checks':'frozen sources/inputs/preservation, exact splits/counts/configs, all immutable stage receipts/artifacts, successful reaped workers, saved validation records, quality reuse/new sample counts, timing sequences/orders, panels, aggregates, disk ceiling and report links/whitespace'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='outputs/task007');p.add_argument('--partial',action='store_true');a=p.parse_args()
    print(json.dumps(audit(Path(a.root),not a.partial),indent=2))
