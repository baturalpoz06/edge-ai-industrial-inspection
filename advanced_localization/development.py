"""Synthetic development, controlled ablations, and finalist selection."""
import argparse
import itertools
import time
from pathlib import Path

import numpy as np
from PIL import Image

from inspection.registry import read
from multicategory.state import atomic_json, digest, inspect_stage
from advanced_localization.maps import calibrate, edge_blend, gray_frame, mask, normal_scale, proxy_summary, raster
from advanced_localization.protocol import BASE, CATEGORIES, CONFIGS, REFERENCE, ROOT, RULES, now, source
from advanced_localization.synthetic import defect


def load(c,name):
    p=ROOT/'development'/c/name
    receipt=inspect_stage(p)
    if receipt is None:
        raise ValueError('Missing sealed development predictions')
    with np.load(p/'scores.npz',allow_pickle=False) as d:
        return read(p/'result.json')['records'],d['grids'],d['gt'].astype(bool)


def avail(names):
    return [name for name in names if all((ROOT/'development'/c/name/'receipt.json').is_file() for c in CATEGORIES)]


def guides(records,manifest):
    output=[]
    for r in records:
        with Image.open(source(manifest,r['path'])) as image:
            rgb=np.asarray(image.convert('RGB'))
        if r['role']=='synthetic':
            rgb,_,_=defect(rgb,r['path'],r['replica'])
        output.append(gray_frame(rgb,256))
    return output


def stage_scores(names, specs):
    m=read(REFERENCE)
    output={x['name']:{'spec':x,'categories':{},'analysis_seconds':0.} for x in specs}
    for c in CATEGORIES:
        data={n:load(c,n) for n in names}
        records,_,gt=next(iter(data.values()))
        roles=np.array([r['role'] for r in records])
        selected=roles!='calibration'
        cal=~selected
        for rs,_,g in data.values():
            assert [(r['path'],r['replica'],r['role']) for r in rs]==[(r['path'],r['replica'],r['role']) for r in records]
            assert np.array_equal(g,gt)
        guide=guides(records,m) if any(RULES[x['rule']].get('edge') for x in specs) else None
        # Materialize only the map/sigma combinations used in this category.
        cache={}
        for spec in specs:
            tick=time.perf_counter()
            rule=RULES[spec['rule']]
            local=[]
            cost=[]
            for n in spec['branches']:
                k=(n,rule['sigma'])
                if k not in cache:
                    cache[k]=np.stack([raster(g,256,rule['sigma']) for g in data[n][1]])
                local.append(cache[k])
                cost.append(float(np.median([r['timing']['decode_excluded_ms'] for r in data[n][0] if r['role']=='calibration'][2:])))
            scales=[] if len(local)==1 else [normal_scale(a[cal]) for a in local]
            if len(local)==1:
                scores=local[0]
            else:
                scores=sum(weight*(values-center)/width for values,weight,(center,width) in zip(local,spec['weights'],scales,strict=True))
            if rule.get('edge'):
                scores=np.stack([edge_blend(a,b) for a,b in zip(scores,guide,strict=True)])
            cut=calibrate(scores[cal],rule)
            pred=np.stack([mask(a,cut,rule) for a in scores[selected]])
            rows=proxy_summary(gt[selected],pred)
            branches=None
            if len(local)>1:
                individual=[a[selected]>calibrate(a[cal],rule) for a in local]
                truth=gt[selected]
                branches={'only_first_covers':int((truth&individual[0]&~individual[1]).sum()),
                          'only_second_covers':int((truth&~individual[0]&individual[1]).sum()),
                          'both_cover':int((truth&individual[0]&individual[1]).sum())}
            output[spec['name']]['categories'][c]={'metrics':rows,'threshold':cut,'scales':scales,
                        'proxy_branch_median_ms_sum':sum(cost),'complementarity':branches}
            output[spec['name']]['analysis_seconds']+=time.perf_counter()-tick
        print('DEV METRICS',c,len(specs),flush=True)
    for v in output.values():
        rows=list(v['categories'].values())
        v['macro']={k:float(np.mean([x['metrics'][k] for x in rows])) for k in ('iou','dice','recall','precision','fpr')}
        v['macro']['small_recall']=float(np.mean([x['metrics']['small']['recall'] for x in rows]))
        v['macro']['normal_fpr']=float(np.mean([x['metrics']['normal']['fpr'] for x in rows]))
        v['mean_branch_ms']=float(np.mean([x['proxy_branch_median_ms_sum'] for x in rows]))
    return output


def spec(n, branches, rule, weights=None):
    return {'name':n,'branches':branches,'rule':rule,'weights':weights or [1.]}


def rank(value, minimum):
    m=value['macro']
    # With twelve development normals, q95 and q99 can be observationally
    # identical. Preserve the reference quantile in exact metric/cost ties.
    same_quantile=RULES[value['spec']['rule']]['quantile']==.95
    return m['recall']>=minimum,m['iou'],m['recall'],-value['mean_branch_ms'],same_quantile,value['spec']['name']


def discover():
    if (ROOT/'adaptive-config.json').exists():
        assert digest(ROOT/'development-metrics.json')==read(ROOT/'adaptive-config.json')['basis_sha256']
        return
    start=time.perf_counter()
    names=avail(CONFIGS)
    requests=[spec(n,[n],'base') for n in names]
    requests += [spec(f'{n}-{r}',[n],r) for n in ('control','r768') if n in names for r in RULES if r!='base']
    data=stage_scores(names,requests)
    floor=max(0,data['control']['macro']['recall']-.03)
    res=max([n for n in ('r768','r1024') if n in names] or ['control'],key=lambda n:rank(data[n],floor))
    representation=max([n for n in ('layer2','shallow','no_pool','unit_norm') if n in names] or ['control'],key=lambda n:rank(data[n],floor))
    capacity=(2 if 'bank2x' in data and data['bank2x']['macro']['iou']>data['control']['macro']['iou']+.015
              and data['bank2x']['macro']['recall']>=floor else 1)
    joint={**CONFIGS[representation],'size':CONFIGS[res]['size'],'bank_factor':capacity}
    atomic_json(ROOT/'development-metrics.json',{'results':data,'floor':floor,'seconds':time.perf_counter()-start})
    atomic_json(ROOT/'adaptive-config.json',{'name':'joint','config':joint,'resolution_pick':res,
                 'feature_pick':representation,'basis_sha256':digest(ROOT/'development-metrics.json'),
                 'reason':'Best development high resolution and representation ablation; bank expansion requires +0.015 IoU at the recall floor.'})


def integrate():
    published=ROOT/'finalists.json'
    if published.exists():
        assert read(published)['development_sha256']==digest(ROOT/'integrated-metrics.json')
        return
    if (ROOT/'raw'/'test').exists() or (ROOT/'raw'/'calibration').exists():
        raise ValueError('Refuse to select finalists after reserved data access')
    start=time.perf_counter()
    first=read(ROOT/'development-metrics.json')
    adapt=read(ROOT/'adaptive-config.json')
    names=avail([*CONFIGS,'joint'])
    order=sorted((n for n in names if n!='joint'),key=lambda n:rank(first['results'][n],first['floor']),reverse=True)
    top=order[:3]
    bases=list(dict.fromkeys([*top,'control',*(['joint'] if 'joint' in names else [])]))
    requests=[spec(f'{n}:{r}',[n],r) for n in bases for r in RULES]
    fused_pairs=list(dict.fromkeys([tuple(sorted(('control',top[0]))),tuple(sorted((top[0],top[1]))),
                                   tuple(sorted(('joint',top[0]))) if 'joint' in bases else tuple(sorted((top[0],top[1])))]))
    for a,b in fused_pairs:
        if a==b:
            continue
        for r,w in itertools.product(('base','fine','hysteresis','edge'),(.5,.7)):
            requests.append(spec(f'{a}+{b}:{r}:{w}',[a,b],r,[w,1-w]))
    data=stage_scores(bases,requests)
    floor=first['floor']
    ranked=sorted(data.values(),key=lambda v:rank(v,floor),reverse=True)
    quality=ranked[0]
    distinct=[v for v in ranked if v['categories']!=quality['categories']]
    feasible=[v for v in distinct if len(v['spec']['branches'])==1 and v['macro']['recall']>=floor]
    pool=feasible or distinct
    balanced=max(pool,key=lambda v:(v['macro']['iou']-max(0,v['mean_branch_ms']-45)/600,
                                    v['macro']['recall'],RULES[v['spec']['rule']]['quantile']==.95,v['spec']['name']))
    final=[]
    for role,item in [('quality',quality),('balanced',balanced)]:
        s=item['spec']
        final.append({'alias':role,**s,'rule_settings':RULES[s['rule']],
                      'configs':{n:(adapt['config'] if n=='joint' else CONFIGS[n]) for n in s['branches']},
                      'development':item})
    atomic_json(ROOT/'integrated-metrics.json',{'results':data,'seconds':time.perf_counter()-start})
    atomic_json(ROOT/'finalists.json',{'state':'FROZEN_BEFORE_RESERVED_CALIBRATION_AND_TEST','frozen_utc':now(),
                 'development_sha256':digest(ROOT/'integrated-metrics.json'),'finalists':final,
                 'postprocessing_source_sha256':digest('advanced_localization/maps.py'),
                 'image_policy':'Use frozen Task 015 512 image scores and decisions. Charge live anchor in benchmarks.',
                 'selection':'Quality sorts floor attainment, IoU, recall, measured proxy latency. Balanced favors one branch at floor and subtracts latency over 45 ms / 600 from IoU. Exact ties favor the frozen .95 quantile.'})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('discover','integrate'))
    globals()[p.parse_args().phase]()
