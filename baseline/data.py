"""Dataset validation, immutable source splits and deterministic transforms."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from baseline.acquire import CATEGORIES, inventory, safe_path, verify_object
from baseline.configuration import sha256_file, write_json


def split_normals(paths, seed, fraction):
    if not 0 < fraction < 1 or len(paths)!=len(set(paths)) or any('/train/good/' not in x for x in paths):
        raise ValueError('Invalid normal-training split input')
    n=int(len(paths)*fraction)
    if n<1 or n>=len(paths):
        raise ValueError('Insufficient calibration/fit samples')
    ordered=sorted(paths,key=lambda x:(hashlib.sha256(f'{seed}:{x}'.encode()).hexdigest(),x))
    return sorted(ordered[n:]),sorted(ordered[:n])


def assert_no_content_leakage(groups, fitting, calibration):
    left,right=set(fitting),set(calibration)
    if left & right:
        raise ValueError('Path overlap between fitting and calibration')
    for group in groups:
        if set(group)&left and set(group)&right:
            raise ValueError('Decoded duplicate crosses fitting/calibration')


def matching_mask(path):
    p=Path(path)
    if len(p.parts)!=4 or p.parts[1]!='test' or p.suffix!='.png':
        raise ValueError('Not a test image path')
    return None if p.parts[2]=='good' else f'{p.parts[0]}/ground_truth/{p.parts[2]}/{p.stem}_mask.png'


def preprocess(image, size):
    with_rgb=image.convert('RGB').resize((size,size),Image.Resampling.BILINEAR)
    x=np.array(with_rgb,dtype=np.float32)/np.float32(255)
    x=(x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    return np.ascontiguousarray(x.transpose(2,0,1))


def load_image(root, path, size):
    target=safe_path(root,path)
    with Image.open(target) as image:
        return preprocess(image,size)


def load_mask(root,path,size):
    name=matching_mask(path)
    if name is None:
        return np.zeros((size,size),np.uint8)
    with Image.open(safe_path(root,name)) as image:
        return (np.array(image.convert('L').resize((size,size),Image.Resampling.NEAREST))>0).astype(np.uint8)


def verify_inputs(root, records, names, with_masks=False):
    """Rehash actual selected files against the validated immutable inventory."""
    indexed={r['path']:r for r in records}
    selected=set(names)
    if with_masks:
        selected.update(mask for n in names if (mask:=matching_mask(n)) is not None)
    for name in sorted(selected):
        if name not in indexed:
            raise ValueError(f'Input missing from validated manifest: {name}')
        path=safe_path(root,name)
        if sha256_file(path)!=indexed[name]['sha256']:
            raise ValueError(f'Input content changed after validation: {name}')


def validate(store,evidence):
    store,evidence=Path(store),Path(evidence)
    root=store/'dataset'
    entries=inventory(json.loads((evidence/'tree.json').read_text()))
    expected={e['path'] for e in entries}
    actual=set()
    for p in root.rglob('*'):
        if p.is_symlink() or (not p.is_dir() and not p.is_file()):
            raise ValueError('Unsafe local object')
        if p.is_file():actual.add(p.relative_to(root).as_posix())
    if actual!=expected:
        raise ValueError(f'Unexpected/missing files: {sorted(actual^expected)[:10]}')
    counts=Counter(); dimensions=defaultdict(Counter); images={}; hashes=defaultdict(list); records=[]
    for e in entries:
        name=e['path'];p=safe_path(root,name)
        digest=sha256_file(p)
        if p.stat().st_size!=e['size']:
            raise ValueError(f'Size mismatch: {name}')
        if 'lfs' in e and digest!=e['lfs']['oid']:
            raise ValueError(f'Upstream SHA mismatch: {name}')
        if 'lfs' not in e:
            verify_object(p.read_bytes(),e)
        record={'path':name,'bytes':p.stat().st_size,'sha256':digest}
        if p.suffix=='.png':
            parts=name.split('/');category,split,defect,_=parts
            if category not in CATEGORIES or split not in {'train','test','ground_truth'} or (split=='train' and defect!='good'):
                raise ValueError(f'Unexpected image structure: {name}')
            with Image.open(p) as image:
                image.load();a=np.array(image)
                if image.format!='PNG' or image.mode not in {'RGB','L'} or min(image.size)<1:
                    raise ValueError(f'Invalid image: {name}')
                record.update(width=image.width,height=image.height,mode=image.mode)
                if split=='ground_truth' and (image.mode!='L' or not set(np.unique(a)).issubset({0,255}) or not a.any()):
                    raise ValueError(f'Invalid binary anomaly mask: {name}')
                pixel_hash=hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()
                if split!='ground_truth':hashes[pixel_hash].append(name)
                images[name]=image.size
            counts[f'{category}/{split}/{defect}']+=1
            dimensions[category][f'{record["width"]}x{record["height"]}:{record["mode"]}']+=1
        records.append(record)
    used=set()
    for name in images:
        if '/test/' in name:
            mask=matching_mask(name)
            if mask is not None:
                if mask not in images or images[name]!=images[mask]:
                    raise ValueError(f'Missing/mismatched mask: {name}')
                used.add(mask)
    if used!={x for x in images if '/ground_truth/' in x}:
        raise ValueError('Orphan ground truth masks')
    duplicates=[v for v in hashes.values() if len(v)>1]
    for group in duplicates:
        if len({x.split('/')[1] for x in group})>1:
            raise ValueError(f'Train/test decoded duplicate: {group}')
    train=sum(v for k,v in counts.items() if '/train/' in k)
    test=sum(v for k,v in counts.items() if '/test/' in k)
    if train!=3629 or test!=1725 or len(used)!=1258:
        raise ValueError('Original MVTec total counts mismatch')
    published=json.loads(Path('configs/mvtec_original_counts.json').read_text())
    for category,(train_n,normal_n,anomaly_n,side) in published['categories'].items():
        observed=[counts[f'{category}/train/good'],counts[f'{category}/test/good'],sum(v for k,v in counts.items() if k.startswith(f'{category}/test/') and not k.endswith('/good'))]
        if observed!=[train_n,normal_n,anomaly_n]:
            raise ValueError(f'Published per-category count mismatch: {category}')
        if any(size!=(side,side) for name,size in images.items() if name.startswith(category+'/')):
            raise ValueError(f'Published image dimensions mismatch: {category}')
    result={'published_counts_source':published['source'],'published_counts_location':published['source_location'],'status':'passed','train':train,'test':test,'masks':len(used),'categories':sorted(CATEGORIES),'counts':dict(sorted(counts.items())),'dimensions':{k:dict(v) for k,v in dimensions.items()},'decoded_duplicate_groups':duplicates,'files':records,'group_identity_limitation':'Original filenames provide no lot/camera/object sequence identifiers; related-object leakage beyond exact decoded duplicates cannot be excluded.'}
    write_json(store/'dataset-validation.json',result)
    print('DATASET VALIDATED',train,test,len(used),'duplicate groups',len(duplicates),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--store',required=True);p.add_argument('--evidence',required=True);a=p.parse_args();validate(a.store,a.evidence)
