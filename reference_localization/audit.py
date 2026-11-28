"""Read and reconcile sealed historical maps before opening new inference."""
import functools
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from multicategory.state import atomic_json, digest
from robustness.metrics import describe, rank_histogram, rank_metrics
from reference_localization.diagnostics import reports, transition_total
from reference_localization.frontiers import category_bounds, curve, point, shared
from reference_localization.protocol import CATEGORIES, ROOT, check, finish, freeze, lock, owner, read, stage

ARMS = ('pc256','pc384','pc512','quality','balanced','normal-learned','normal-dino','transfer','transfer-hybrid')


@functools.cache
def verified_file(folder, member):
    file = folder/member
    receipt = read(folder/'receipt.json')
    expected = receipt['artifacts'][member]
    if file.stat().st_size != expected['bytes'] or digest(file) != expected['sha256']:
        raise ValueError(f'Historical evidence was changed: {file}')
    return file,expected['sha256']


def historical(task):
    return Path('outputs')/f'task{task:03d}'


def checked_analysis(task,c):
    root = historical(task)
    stage = root/'analysis'
    h = read(root/'verification.json')['evidence_sha256'][str(stage/'receipt.json')]
    if digest(stage/'receipt.json') != h:
        raise ValueError('Historical analysis receipt mismatch')
    return read(verified_file(stage,f'{c}/result.json')[0])


def geometry(c, names):
    root = historical(14)
    directory = root/'capture'/c
    verification = read(root/'verification.json')['evidence_sha256']
    if digest(directory/'receipt.json') != verification[str(directory/'receipt.json')]:
        raise ValueError('GT origin does not match the historical receipt')
    meta = read(verified_file(directory,'result.json')[0])
    if meta['paths'] != names:
        raise ValueError('Ground-truth ordering changed')
    with np.load(verified_file(directory,'maps.npz')[0],allow_pickle=False) as capture:
        gt = capture['gt']
    if gt.shape != (len(names),256,256) or not np.isin(gt,[0,1]).all():
        raise ValueError('Unexpected 256 common mask geometry')
    return gt.astype(bool)


def load_old(c, alias, names):
    if alias.startswith('pc'):
        size = alias[2:]
        expected = checked_analysis(15,c)['results'][size]['common']
        if size == '256':
            directory = historical(14)/'capture'/c
            member, key = 'maps.npz','baseline'
        else:
            directory = historical(15)/'evaluation'/f'{c}-{size}'
            member,key = 'predictions.npz','common'
        meta = read(verified_file(directory,'result.json')[0])
        cut,conf,rank = expected['threshold'],expected['all'],expected['ranking']
    elif alias in ('quality','balanced'):
        directory = historical(16)/'analysis'
        member,key = f'{c}/common.npz',f'{alias}_map'
        expected = checked_analysis(16,c)['models'][alias]
        meta = {}
        cut,conf,rank = expected['thresholds']['256'],expected['common'],expected['pixel']
    else:
        directory = historical(17)/'predictions'/'test'/c/alias
        member,key = 'common.npy',None
        meta = read(verified_file(directory,'result.json')[0])
        expected = checked_analysis(17,c)['finalists'][alias]
        cut,conf,rank = expected['thresholds']['common'],expected['common'],expected['pixel']
    path,h = verified_file(directory,member)
    if meta and meta['paths'] != names:
        raise ValueError(f'Score ordering mismatch: {path}')
    if key is None:
        scores = np.load(path,mmap_mode='r',allow_pickle=False)
    else:
        with np.load(path,allow_pickle=False) as arr:
            if 'paths' in arr and arr['paths'].tolist() != names:
                raise ValueError(f'Archive ordering mismatch: {path}')
            scores = arr[key]
    return scores,cut,conf,rank,{'path':str(path),'key':key,'sha256':h,'cutoff':cut}


def scales(plan):
    out = {}
    for c in CATEGORIES:
        source = historical(16)/'development'/c/'control'
        records = read(verified_file(source,'result.json')[0])['records']
        ids = [i for i,r in enumerate(records) if r['role']=='calibration']
        paths = [records[i]['path'] for i in ids]
        if len(ids)!=12 or any(p not in plan['categories'][c]['train'] for p in paths):
            raise ValueError('Historical frontier scale used a non-development source')
        file,h = verified_file(source,'scores.npz')
        with np.load(file,allow_pickle=False) as maps:
            lo,hi = np.quantile(maps['grids'][ids],[.5,.95],method='linear')
        value = float((hi-lo)/lo)
        if not np.isfinite(value) or value<=0:
            raise ValueError('Degenerate historical normal scale')
        out[c] = {'delta':value,'paths':paths,'file':str(file),'sha256':h}
    return out


def compare_saved(observed, expected, ranking, expected_rank):
    for k in ('tp','fp','fn','tn','iou','recall'):
        if observed[k] != expected[k]:
            raise ValueError(f'Operating-point {k} differs: {observed[k]} vs {expected[k]}')
    for k in ('average_precision','auroc'):
        if abs(ranking[k]-expected_rank[k])>1e-12:
            raise ValueError(f'Saved ranking {k} differs')


def scale_and_image_ranking(names,gt,scores):
    per_image = []
    for n,m,y in zip(names,scores,gt,strict=True):
        ap = rank_metrics(rank_histogram(y,m))['average_precision'] if y.any() and (~y).any() else None
        per_image.append({'path':n,'ap':ap,'q95':float(np.quantile(m,.95)),
                          'maximum':float(m.max()),'defect':bool(y.any())})
    return {'within_defect_image_ap':describe([r['ap'] for r in per_image if r['ap'] is not None]),
            'score_scale':{label:{k:describe([r[k] for r in per_image if r['defect']==defect])
                                  for k in ('maximum','q95')}
                           for label,defect in (('normal',False),('defect',True))}}


def budget(c, f):
    g = f['tp']+f['fn']
    per_90 = -(-9*g//10)
    fixed = (Fraction(f['tp'])*5/3-g).__floor__()
    b90 = (Fraction(per_90)*5/3-g).__floor__()
    return {'category':c,'gt':g,'fp_per_1000_gt':1000*f['fp']/g,
            'fp_budget_at_iou_60_same_recall':fixed,'fp_cut_same_recall':f['fp']-fixed,
            'fp_budget_at_iou_60_with_minimal_90_recall':b90,'fp_cut_at_90':f['fp']-b90,
            'additional_tp_for_90':max(0,per_90-f['tp']),
            'contribution_to_macro':f['iou']/4}


def run_model(alias, plan, scale, floors, truth):
    identify = owner('historical-map-'+alias)
    dest,tmp = stage(Path('audit')/alias,identify)
    if tmp is None:
        return
    started = time.perf_counter()
    support = {}
    details = {}
    for c in CATEGORIES:
        gt = truth[c]
        names = plan['categories'][c]['test']
        s,t,e,rank_expected, provenance = load_old(c,alias,names)
        hist = rank_histogram(gt,s)
        rank = rank_metrics(hist)
        support[c] = curve(hist,t,scale[c]['delta'])
        operating = point({c:support[c]},[support[c]['index']])['categories'][c]
        compare_saved(operating,e,rank,rank_expected)
        mask = s > t
        if alias in ('pc512','transfer-hybrid'):
            reference = load_old(c,'pc512',names)[:2] if alias=='transfer-hybrid' else None
            ref_mask = reference[0] > reference[1] if reference else None
            spatial,rows = reports(names,gt,s,mask,ref_mask)
            details[c] = {'spatial':spatial}
            if alias=='transfer-hybrid':
                details[c]['transitions'] = transition_total(rows)
            if c=='screw':
                atomic_json(tmp/'screw-component-rows.json',[{'path':r['path'],'components':r['components']} for r in rows])
            del reference,ref_mask,rows,spatial
        else:
            details[c] = {}
        del mask
        details[c].update(operating_point=operating,ranking=rank,source=provenance,
                          scale_distinguishing_diagnostics=scale_and_image_ranking(names,gt,s))
        del s,hist
    frontier = shared(support,floors)
    bounds = category_bounds(support,floors)
    finish(dest,tmp,identify,{'alias':alias,'retrospective':True,'categories':details,
           'shared':frontier,'category_specific':bounds,'seconds':time.perf_counter()-started})
    print('HISTORICAL SEALED',alias,flush=True)


def main():
    with lock():
        plan = freeze()
        identity = owner('historical-summary')
        dest,tmp = stage(Path('audit')/'summary',identity)
        if tmp is None:
            return
        start = time.perf_counter()
        old = {c:checked_analysis(15,c)['results']['512']['common']['all'] for c in CATEGORIES}
        floors = {c:r['recall']-.02 for c,r in old.items()}
        scale = scales(plan)
        truth = {c:geometry(c,plan['categories'][c]['test']) for c in CATEGORIES}
        for alias in ARMS:
            run_model(alias,plan,scale,floors,truth)
        result = {n:{k:v[k] for k in ('shared','category_specific')} for n in ARMS
                  for v in [read(ROOT/'audit'/n/'result.json')]}
        hybrid = read(ROOT/'audit/transfer-hybrid/result.json')['categories']
        totals = {k:{t:sum(hybrid[c]['transitions'][k][t] for c in CATEGORIES)
                     for t in ('gt_positive','gt_negative','normal_fp_area')}
                  for k in ('reference_only','candidate_only','shared_positive','shared_negative')}
        added = totals['candidate_only']; gone = totals['reference_only']; both = totals['shared_positive']
        far_added = sum(sum(hybrid[c]['transitions']['added_fp_bands'][-2:]) for c in CATEGORIES)
        far_gone = sum(sum(hybrid[c]['transitions']['lost_fp_bands'][-2:]) for c in CATEGORIES)
        assert (added['gt_positive'],gone['gt_positive'])==(23738,2937)
        assert (gone['gt_negative']+both['gt_negative'],added['gt_negative']+both['gt_negative'])==(726874,944400)
        assert far_added-far_gone==125356-40988
        replay = {}
        for c in ('bottle','carpet'):
            file,h = verified_file(historical(16)/'analysis',f'{c}/failure-analysis.json')
            v = read(file)
            replay[c] = {'source':str(file),'sha256':h,'scope':v['scope'],
                         'images':len(v['rows']), 'totals':{k:sum(r[k] for r in v['rows']) for k in
                           ('lost_tp','lost_already_below_fixed_cut_before_gaussian','lost_above_fixed_cut_before_gaussian')}}
        finish(dest,tmp,identity,{'reference_floors':floors,'historical_normal_development_scale':scale,
            'historical':result,'fp_budgets':[budget(c,f) for c,f in old.items()],
            'dino_hybrid_transitions':totals,'far_fp_transitions':{'added':far_added,'lost':far_gone},
            'bottle_carpet_targeted_replay':replay,'seconds':time.perf_counter()-start})
        print('HISTORICAL AUDIT COMPLETE',flush=True)


if __name__=='__main__':
    main()
