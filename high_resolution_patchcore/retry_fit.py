"""Fresh-context recovery of a recorded pre-extraction CUDA admission block."""

import argparse
import time

from inspection.registry import read
from multicategory.state import atomic_file, atomic_json, digest
from high_resolution_patchcore.protocol import CANDIDATES, CATEGORIES, ROOT, key
from high_resolution_patchcore.runtime import admission, configure_cuda, fit_one, lease, read_protocol, torch, utc


def retry(category, size):
    name = key(category,size)
    with lease():
        started = time.perf_counter()
        current = ROOT/'fit-run.json'
        run = read(current)
        active = ROOT/'blocked'/f'{name}.json'
        block = read(active)
        if run['configurations'][name]!='RESOURCE_BLOCKED' or not block['reason'].startswith('Projected coreset requires'):
            raise ValueError('Fresh-context recovery applies only to a pre-extraction admission block')
        configure_cuda()
        resources = admission()
        plan,manifest = read_protocol()
        recovery = ROOT/'fit-recovery'/name
        recovery.mkdir(parents=True,exist_ok=False)
        path = ROOT/'fit'/f'{name}.staging'
        if not path.is_dir() or any(path.iterdir()):
            raise RuntimeError('Unexpected unsealed fit artifacts. Recovery needs diagnosis.')
        initial = ROOT/'fit-run-initial.json'
        if not initial.exists():
            atomic_file(initial,lambda f:f.write(current.read_bytes()))
        path.rename(recovery/'unsealed-before-admission')
        atomic_file(recovery/'initial-block.json',lambda f:f.write(active.read_bytes()))
        outcome = {'at_utc':utc(),'resource_before_model':resources,
                   'protocol_sha256':digest(ROOT/'protocol.json'),
                   'initial_block_sha256':digest(active),'same_frozen_fit':True}
        try:
            result = fit_one(category,size,plan['categories'][category],manifest)
        except (MemoryError,torch.cuda.OutOfMemoryError) as error:
            atomic_json(recovery/'fresh-context.json',{**outcome,'status':'RESOURCE_BLOCKED',
                        'reason':str(error),'wall_seconds':time.perf_counter()-started})
            print('RESOURCE BLOCKED in fresh process',name,str(error),flush=True)
            return
        seconds = time.perf_counter()-started
        final = ROOT/'fit'/name/'receipt.json'
        atomic_json(recovery/'fresh-context.json',{**outcome,'status':'COMPLETE','wall_seconds':seconds,
                                                   'bank_sha256':result['bank_sha256'],'fit_receipt_sha256':digest(final)})
        active.rename(recovery/'closed-block.json')
        run['configurations'][name] = 'COMPLETE'
        run.setdefault('fresh_context_admission',[]).append({'name':name,'wall_seconds':seconds})
        run['wall_seconds'] += seconds
        atomic_json(current,run)
        print('FIT COMPLETE in fresh process',name,round(seconds,2),flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('category',choices=CATEGORIES)
    p.add_argument('size',type=int,choices=CANDIDATES)
    a = p.parse_args()
    retry(a.category,a.size)


if __name__=='__main__':
    main()
