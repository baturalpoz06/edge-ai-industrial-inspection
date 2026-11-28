"""Verified retained clean predictions; no model construction or fresh inference."""
import hashlib
import json
from pathlib import Path
import numpy as np
from baseline.data import load_mask
from inspection.registry import SOURCE,TASK,MANIFEST_SHA256,verified_category
from multicategory.state import digest,inspect_stage,Inconsistent
from robustness.metrics import confusion


def read(path):return json.loads(Path(path).read_text())


class Reference:
    def __init__(self,category,entry,identity):
        self.category=category;self.entry=entry;self.identity=identity;self.bottle=None
        self.exp=TASK/'experiments'/category/'patchcore'
        if category=='bottle':
            p=SOURCE/'run/raw-predictions.npz'
            if digest(p)!=read(SOURCE/'run/evaluation.json')['raw_sha256']:raise Inconsistent('Bottle clean raw hash changed')
            with np.load(p,allow_pickle=False) as r:
                if r['paths'].tolist()!=entry['test']:raise Inconsistent('Bottle clean path order mismatch')
                self.bottle={k:r[k].copy() for k in ['maps','masks','scores','labels']}

    def path(self,i):return SOURCE/'run/raw-predictions.npz' if self.bottle is not None else self.exp/'evaluation/samples'/f'{i:05d}.npz'

    def sample(self,i):
        name=self.entry['test'][i];label=int('/good/' not in name)
        if self.bottle is not None:
            a=self.bottle['maps'][i].copy();m=self.bottle['masks'][i].copy();s=float(self.bottle['scores'][i])
            if int(self.bottle['labels'][i])!=label:raise Inconsistent('Bottle source label mismatch')
        else:
            with np.load(self.path(i),allow_pickle=False) as r:
                a=r['map'].copy();m=r['mask'].copy();s=float(r['score'])
                expected=hashlib.sha256(name.encode()+self.identity['checkpoint_sha256'].encode()+np.float64(s).tobytes()+a.tobytes()+m.tobytes()).hexdigest()
                if str(r['path'])!=name or str(r['model_hash'])!=self.identity['checkpoint_sha256'] or str(r['payload_hash'])!=expected:raise Inconsistent('Clean sample payload/owner mismatch')
        if a.shape!=(256,256) or m.shape!=a.shape or a.dtype!=np.float32 or m.dtype!=np.uint8 or not np.isfinite(a).all() or not np.isfinite(s) or not np.isin(m,[0,1]).all():raise Inconsistent('Malformed clean sample')
        return a,m,s


def build_inputs():
    if digest(TASK/'manifest.json')!=MANIFEST_SHA256:raise Inconsistent('Task007 manifest changed')
    old=read(TASK/'manifest.json');validation=read(SOURCE/'dataset-validation.json')
    if digest(SOURCE/'dataset-validation.json')!=old['inputs'][str(SOURCE/'dataset-validation.json')]:raise Inconsistent('Dataset validation manifest changed')
    indexed={r['path']:r['sha256'] for r in validation['files']};inputs={str(TASK/'manifest.json'):MANIFEST_SHA256,str(SOURCE/'dataset-validation.json'):digest(SOURCE/'dataset-validation.json')}
    categories={}
    for category in old['categories']:
        identity=verified_category(category);entry=old['experiments'][category+'/patchcore'];exp=TASK/'experiments'/category/'patchcore';record=read(exp/'record.json')
        if record['status']!='COMPLETED' or record['manifest_sha256']!=MANIFEST_SHA256:raise Inconsistent('Incomplete retained experiment')
        for stage in ['fit','calibration','evaluation']:
            if inspect_stage(exp/stage) is None or digest(exp/stage/'receipt.json')!=record['stage_receipts'][stage]:raise Inconsistent('Clean stage receipt chain changed')
            for p in [exp/stage/'result.json',exp/stage/'receipt.json']:inputs[str(p)]=digest(p)
        inputs[identity['checkpoint']]=identity['checkpoint_sha256']
        ref=Reference(category,entry,identity);rows=[]
        for i,name in enumerate(entry['test']):
            image=SOURCE/'dataset'/name
            if digest(image)!=indexed[name]:raise Inconsistent('Original image changed: '+name)
            inputs[str(image)]=indexed[name]
            a,gt,score=ref.sample(i)
            if not np.array_equal(gt,load_mask(SOURCE/'dataset',name,256)):raise Inconsistent('Clean GT differs from original NN mask')
            mp=None
            if '/good/' not in name:
                p=Path(name);mp=str(SOURCE/'dataset'/p.parts[0]/'ground_truth'/p.parts[2]/(p.stem+'_mask.png'))
                if digest(mp)!=indexed[str(Path(mp).relative_to(SOURCE/'dataset'))]:raise Inconsistent('Original mask changed')
                inputs[mp]=digest(mp)
            source=ref.path(i);inputs[str(source)]=digest(source)
            pred=a>identity['thresholds']['pixel']
            rows.append({'index':i,'path':name,'image_sha256':indexed[name],'mask_path':mp,'label':int('/good/' not in name),
                         'clean_score':score,'clean_decision':bool(score>identity['thresholds']['image']),
                         'clean_area':int(pred.sum()),'source256_gt_pixels':int(gt.sum()),'clean_confusion':confusion(gt,pred),
                         'reference_path':str(source),'reference_sha256':inputs[str(source)]})
        warm=entry['train'][0];warm_path=SOURCE/'dataset'/warm
        if digest(warm_path)!=indexed[warm]:raise Inconsistent('Warmup input changed')
        inputs[str(warm_path)]=indexed[warm]
        categories[category]={'identity':identity,'entry':entry,'rows':rows,'historical_quality':read(exp/'evaluation/result.json'),
                              'warmup_path':warm,'warmup_sha256':indexed[warm]}
        print('Verified retained category',category,len(rows),flush=True)
    if sum(len(v['rows']) for v in categories.values())!=1725:raise Inconsistent('Original test count mismatch')
    return categories,inputs
