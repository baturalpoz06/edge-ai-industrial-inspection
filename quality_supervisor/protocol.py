"""Frozen Task 019 assignments, receipts and bounded isolated execution."""
import datetime as dt
import fcntl
import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path

from inspection.artifacts import research_source_root
from multicategory.state import atomic_json,digest,inspect_stage,publish,seal,tree_bytes

ROOT=Path('outputs/task019')
DATA=research_source_root()  # Historical research store; see inspection.artifacts.
REF=Path('outputs/task015')
CATEGORIES=('bottle','leather','carpet','screw')
LIMIT=5*1024**3
GPU_LIMIT=3600

# Preserve historical seed identifiers even where the Task 019 condition ID
# distinguishes its fixed tensor resolution and geometric scale.
CONDITIONS=(
    ('brightness_080','brightness',.8,'intensity multiplier','brightness_080'),
    ('brightness_120','brightness',1.2,'intensity multiplier','brightness_120'),
    ('blur_px1','blur',1.,'512-input sigma px; pixel matched to TASK 012 sigma 1','blur_1'),
    ('blur_px2','blur',2.,'512-input sigma px; pixel matched to TASK 012 sigma 2 and FOV matched to sigma 1','blur_2'),
    ('blur_fov2','blur',4.,'512-input sigma px; FOV matched to TASK 012 sigma 2','blur_2'),
    ('noise_002','noise',.02,'sigma in [0,1] units per channel/pixel','noise_002'),
    ('jpeg_70','jpeg',70,'Pillow quality units; fixed 8x8 luma blocks','jpeg_70'),
    ('rotate_p5','rotation',5.,'source-to-destination degrees; same FOV angle','rotate_p5'),
    ('rotate_m5','rotation',-5.,'source-to-destination degrees; same FOV angle','rotate_m5'),
    ('translate_px_p4','translation',4.,'512-input horizontal px; pixel matched','translate_p4'),
    ('translate_px_m4','translation',-4.,'512-input horizontal px; pixel matched','translate_m4'),
    ('translate_fov_p4','translation',8.,'512-input horizontal px; FOV matched','translate_p4'),
    ('translate_fov_m4','translation',-8.,'512-input horizontal px; FOV matched','translate_m4'),
)
DEVELOP_EXTRA=(
    ('develop_dark_65','brightness',.65,'development only','develop_dark_65'),
    ('develop_bright_135','brightness',1.35,'development only','develop_bright_135'),
    ('develop_noise_001','noise',.01,'development only','develop_noise_001'),
    ('develop_noise_004','noise',.04,'development only','develop_noise_004'),
    ('develop_jpeg_45','jpeg',45,'development only','develop_jpeg_45'),
    ('develop_jpeg_90','jpeg',90,'development only','develop_jpeg_90'),
    ('develop_contrast_75','contrast',.75,'development only','develop_contrast_75'),
    ('develop_contrast_50','contrast',.50,'development only','develop_contrast_50'),
)


def conditions(rows=CONDITIONS):
    return {n:{'id':n,'kind':k,'value':v,'scale':s,'seed_id':q} for n,k,v,s,q in rows}


def read(p):
    return json.loads(Path(p).read_text())


def utc():
    return dt.datetime.now(dt.UTC).isoformat()


def freeze():
    receipt_files=[REF/'protocol.json',Path('outputs/task013/manifest.json'),Path('robustness/protocol.json'),
                   DATA/'dataset-validation.json',DATA/'weights/backbone.json']
    receipt_files += [Path(f'outputs/task{t:03d}/verification.json') for t in (14,15,18)]
    previous=read(REF/'protocol.json')
    raw=read(receipt_files[1])
    assert previous['task013_split_sha256']==digest(receipt_files[1])
    source_inventory=read(DATA/'dataset-validation.json')
    hashes={r['path']:r['sha256'] for r in source_inventory['files']}
    if source_inventory['decoded_duplicate_groups']:
        raise ValueError('Reconcile recorded decoded duplicates before selecting quality development sources')
    cards=((168,41,20,63),(196,49,32,92),(224,56,28,89),(256,64,41,119))
    cats={}
    sources={}
    anchors={str(f):digest(f) for f in receipt_files}
    for c,counts in zip(CATEGORIES,cards,strict=True):
        split=previous['categories'][c]['splits']
        assert all(split[r]==raw['categories'][c][r] for r in split)
        fit,cal,test=(split[r] for r in ('train','calibration','test'))
        normal=sum('/good/' in p for p in test)
        assert counts==(len(fit),len(cal),normal,len(test)-normal)
        assert len(set(fit+cal+test))==len(fit+cal+test)
        assert all('/train/good/' in p for p in fit+cal)
        chosen=[]
        used={hashes[p] for p in cal+test}
        for p in sorted(fit,key=lambda n:(hashlib.sha256(f'19:{c}:{n}'.encode()).hexdigest(),n)):
            if hashes[p] not in used:
                chosen.append(p)
                used.add(hashes[p])
        assert len(chosen)>=96
        cats[c]={**split,'scale_fit':chosen[:64],'development':chosen[64:96],
                 'parity_fixture':chosen[64:69],'benchmark':chosen[69:74]}
        sources.update({p:hashes[p] for p in fit+cal+test})
        for prefix in (REF/'calibration'/f'{c}-512',REF/'evaluation'/f'{c}-512',REF/'fit'/f'{c}-512',
                       Path('outputs/task014/capture')/c):
            f=prefix/'receipt.json'
            anchors[str(f)]=digest(f)
    plan={'anchors':anchors,'source_hashes':sources,'categories':cats,'conditions':conditions(),
          'development_conditions':conditions(CONDITIONS+DEVELOP_EXTRA),
          'scientific_scope':'Historical cohort already examined. Source identity holds; physical part, lot and acquisition groups unavailable.',
          'corruptions':'direct PIL bilinear RGB 512, then isolated uint8 perturbation, then original float32 ImageNet preprocessing',
          'geometry':'512 RGB linear reflect101; canonical saved 256 GT nearest constant zero; 256 valid ROI intersected with all four corresponding 512 pixels fully supported; transformed GT with any cropped or invalid support excluded from pixel/eligible-image metrics',
          'scales':'Category-normal median and directional Q10/Q90 spread with documented floors, from 64 original fitting normals.',
          'development_rule':'Score candidates on 32 disjoint fitting normals versus family perturbations and record source grouping. Choose one indicator per mechanism by equal-category development AUROC, require >=.70 and each category >=.55, lexical tie. Combine selected directional scores by maximum; no independent per-feature threshold tuning.',
          'calibration_rule':'Combined risk higher empirical Q95 on 210 reserved category-specific normals; reject only risk > threshold.',
          'benchmark':'A,B,B,A; five fit-source images crossed with clean, blur FOV and JPEG. Ten warmups plus 30 measured calls per block. CUDA batch 1.',
          'model':'Frozen TASK 015 PatchCore 512; original image and 256 pixel cuts; no pixel gating by image call.',
          'limits':{'gpu_seconds':GPU_LIMIT,'disk_bytes':LIMIT}}
    p=ROOT/'protocol.json'
    if p.exists():
        existing=read(p)
        if {k:v for k,v in existing.items() if k!='frozen_utc'}!=plan:
            raise ValueError('Frozen Task 019 plan changed')
        return existing
    plan['frozen_utc']=utc()
    atomic_json(p,plan)
    return plan


def source(path,plan):
    f=DATA/'dataset'/path
    if digest(f)!=plan['source_hashes'][path]:
        raise ValueError(f'Frozen source changed: {path}')
    return f


def sealed_file(directory,name):
    path=directory/name
    x=read(directory/'receipt.json')['artifacts'][name]
    if path.stat().st_size!=x['bytes'] or digest(path)!=x['sha256']:
        raise ValueError(f'Historical file differs from receipt: {path}')
    return path,x['sha256']


def owner(kind,c=None,condition=None):
    return {'protocol_sha256':digest(ROOT/'protocol.json'),'stage':kind,'category':c,'condition':condition}


def check(path,identity):
    r=inspect_stage(path)
    if r is None or any(r.get(k)!=v for k,v in identity.items()):
        raise ValueError(f'Stage ownership mismatch: {path}')
    return r


def available(extra=0):
    if tree_bytes(ROOT)+extra>LIMIT:
        raise MemoryError('Task 019 disk ceiling reached')


def stage(label,identity):
    final=ROOT/label
    if final.exists():
        check(final,identity)
        return final,None
    temp=final.with_name(final.name+'.staging')
    if temp.exists():
        if (temp/'receipt.json').exists():
            check(temp,identity)
            publish(temp,final)
            return final,None
        temp.rename(temp.with_name(temp.name+f'.interrupted-{time.time_ns()}'))
    temp.mkdir(parents=True)
    return final,temp


def finish(final,temp,identity,payload):
    atomic_json(temp/'result.json',payload)
    available()
    seal(temp,identity)
    publish(temp,final)


@contextmanager
def lock():
    with (ROOT/'runner.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


if __name__=='__main__':
    print(freeze()['frozen_utc'])
