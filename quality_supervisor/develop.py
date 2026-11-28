"""Normal-only feature selection and composite risk calibration."""
import time

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

from multicategory.state import atomic_json,digest
from quality_supervisor.corruption import apply,prepare512
from quality_supervisor.protocol import CATEGORIES,ROOT,check,finish,freeze,lock,owner,read,source,stage,utc
from quality_supervisor.quality import FLOORS,MECHANISMS,TARGETS,directional,measurements,normal_scales,risks


def load(p):
    with Image.open(p) as im:
        if im.width*im.height>16_000_000:
            raise ValueError('Source outside frame limit')
        return np.array(im.convert('RGB'))


def condition_auc(clean,corrupted):
    return float(roc_auc_score([0]*len(clean)+[1]*len(corrupted),clean+corrupted))


def develop(c,plan):
    ident=owner('normal-quality-development',c)
    final,tmp=stage(f'development/{c}',ident)
    if tmp is None:
        return read(final/'result.json')
    t=time.perf_counter()
    case=plan['categories'][c]
    fit=[{'path':p,'values':measurements(prepare512(load(source(p,plan))),prepared=True)} for p in case['scale_fit']]
    scales=normal_scales([x['values'] for x in fit])
    rows=[]
    for path in case['development']:
        a=prepare512(load(source(path,plan)))
        values={'clean':measurements(a,prepared=True)}
        for id,spec in plan['development_conditions'].items():
            f,e=apply(a,spec,c,path)
            values[id]=measurements(f,prepared=True)
        rows.append({'path':path,'values':values})
    evidence=[]
    for mechanism,(reason,choices) in MECHANISMS.items():
        for key,d in choices:
            sc=scales[key]
            raw={condition:[directional(row['values'][condition][key],sc,d) for row in rows]
                 for condition in rows[0]['values']}
            auc={k:condition_auc(raw['clean'],v) for k,v in raw.items() if k!='clean'}
            evidence.append({'mechanism':mechanism,'reason':reason,'feature':key,'direction':d,
                             'target_auc':float(np.mean([auc[k] for k in TARGETS[mechanism]])),
                             'by_condition_auc':auc,'clean_score_q95':float(np.quantile(raw['clean'],.95))})
    result={'fit_rows':fit,'development_rows':rows,'candidate_evidence':evidence,
            'scales':scales,'seconds':time.perf_counter()-t}
    finish(final,tmp,ident,result)
    print('QUALITY DEVELOPMENT SEALED',c,flush=True)
    return result


def select(datasets):
    result=[]
    for m,(reason,options) in MECHANISMS.items():
        entries=[]
        for feature,d in options:
            by={c:next(r['target_auc'] for r in x['candidate_evidence']
                       if (r['mechanism'],r['feature'],r['direction'])==(m,feature,d))
                for c,x in datasets.items()}
            entries.append({'mechanism':m,'reason':reason,'feature':feature,'direction':d,
                            'category_development_auc':by,'macro_development_auc':float(np.mean(list(by.values()))),
                            'qualified':bool(min(by.values())>=.55 and np.mean(list(by.values()))>=.70)})
        ranked=sorted(entries,key=lambda x:(not x['qualified'],-x['macro_development_auc'],x['feature']))
        result.append({'mechanism':m,'candidate_results':ranked,
                       'chosen':ranked[0] if ranked[0]['qualified'] else None})
    return result


def fit_calibration(c,plan,profile):
    ident=owner('calibrated-composite-quality',c)
    final,tmp=stage(f'calibration/{c}',ident)
    if tmp is None:
        return read(final/'result.json')
    t=time.perf_counter()
    ph=digest(ROOT/'quality-freeze.json')
    rows=[]
    needed=sorted({x['feature'] for x in profile['indicators']})
    for p in plan['categories'][c]['calibration']:
        v=measurements(prepare512(load(source(p,plan))),needed,prepared=True)
        score,detail=risks(v,profile)
        rows.append({'path':p,'measurements':v,'score':score,'directional_risks':detail})
    cut=float(np.quantile([r['score'] for r in rows],.95,method='higher'))
    result={'threshold':cut,'rows':rows,'observed_rejected':sum(r['score']>cut for r in rows),
            'quality_freeze_sha256':ph,'utc':utc(),'seconds':time.perf_counter()-t}
    finish(final,tmp,ident,result)
    return result


def main():
    cv2.setNumThreads(1)
    plan=freeze()
    with lock():
        ds={c:develop(c,plan) for c in CATEGORIES}
        decisions=select(ds)
        features=[{k:y['chosen'][k] for k in ('mechanism','reason','feature','direction')}
                  for y in decisions if y['chosen'] is not None]
        if not features:
            raise ValueError('No candidate met the preregistered development floor')
        profiles={c:{'scales':{r['feature']:x['scales'][r['feature']] for r in features},
                     'indicators':features} for c,x in ds.items()}
        p=ROOT/'quality-freeze.json'
        payload={'profiles':profiles,'selection':decisions,'protocol_sha256':digest(ROOT/'protocol.json'),
                 'development_receipts':{c:digest(ROOT/f'development/{c}/receipt.json') for c in CATEGORIES},
                 'score_rule':'maximum of nonnegative directional standardized deviations',
                 'feature_safety_floors':FLOORS,
                 'quality_code_sha256':digest('quality_supervisor/quality.py')}
        if p.exists():
            assert {k:v for k,v in read(p).items() if k!='utc'}==payload
        else:
            assert not (ROOT/'calibration').exists() and not (ROOT/'captures').exists()
            atomic_json(p,{**payload,'utc':utc()})
        for c in CATEGORIES:
            fit_calibration(c,plan,profiles[c])
        gate=ROOT/'calibration-gate.json'
        record={'quality_freeze_sha256':digest(p),'protocol_sha256':digest(ROOT/'protocol.json'),
                'cutoff_receipts':{c:digest(ROOT/f'calibration/{c}/receipt.json') for c in CATEGORIES}}
        if gate.exists():
            assert {k:v for k,v in read(gate).items() if k!='utc'}==record
        else:
            assert not (ROOT/'captures').exists()
            atomic_json(gate,{**record,'utc':utc()})
        print('QUALITY CALIBRATION GATE SEALED', [r['feature'] for r in features],flush=True)


if __name__=='__main__':
    main()
