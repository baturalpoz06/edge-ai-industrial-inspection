"""Lightweight declared-state readout; no model imports, inference or acceptance claims."""
import datetime,json
from pathlib import Path
from multicategory.state import atomic_json,digest

ROOT=Path(__file__).resolve().parents[1]/'outputs/task013'


def snapshot():
    m=json.loads((ROOT/'manifest.json').read_text());sha=digest(ROOT/'manifest.json');states={};epochs={};updates={}
    for c in m['categories']:
        for s in ['train','calibration','evaluation','benchmark']+m['protocol']['optional_robustness']['conditions']:
            p=ROOT/'status'/c/(s+'.json');states[c+'/'+s]=json.loads(p.read_text())['status'] if p.exists() else 'NOT_STARTED'
        p=ROOT/'work'/c/'checkpoint.json'
        if p.exists():
            q=json.loads(p.read_text())
            if q['owner']!={'manifest_sha256':sha,'category':c,'stage':'train'}:raise ValueError('Progress pointer owner mismatch')
            epochs[c]=q['epoch'];updates[c]=q['epoch']*((len(m['categories'][c]['train'])+m['batch_size']-1)//m['batch_size'])
        else:epochs[c]=0;updates[c]=0
    result={'at_utc':datetime.datetime.now(datetime.UTC).isoformat(),'states':states,'reported_committed_epochs':epochs,'reported_optimizer_updates':updates,'core_completed':sum(states[c+'/'+s]=='COMPLETED' for c in m['categories'] for s in ['train','calibration','evaluation','benchmark']),'core_target':16,'resume_command':'.venv/bin/python -B -m supersimple.run','scope':'Declared status and owned committed pointers; final acceptance requires full saved-artifact verification'}
    atomic_json(ROOT/'progress.json',result)
    attempts=[json.loads(p.read_text()) for p in sorted((ROOT/'worker-attempts').glob('*.json'))]
    return {'at_utc':result['at_utc'],'core_completed':result['core_completed'],'epochs':epochs,'updates':updates,'failures':len(list((ROOT/'failures').glob('*.json'))),'active_stages':[k for k,v in states.items() if v=='RUNNING'],'worker_status':attempts[-1]['status'] if attempts else None}


if __name__=='__main__':print(json.dumps(snapshot()),flush=True)
