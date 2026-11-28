"""Discarded fitting-only steady training-cost measurement, never held-out data."""
import json,time
from pathlib import Path
import numpy as np
import torch
from baseline.data import load_image
from dashboard.lease import BackendLease
from inspection.registry import SOURCE,TASK
from multicategory.state import atomic_json
from supersimple.model import build,deterministic,training_mode,optimizer,loss_components


def main():
    root=Path('outputs/task013');pilot=json.loads((root/'backbone-pilot.json').read_text());batch=pilot['selected_batch']
    names=json.loads((TASK/'manifest.json').read_text())['experiments']['bottle/patchcore']['train'][:batch]
    with BackendLease():
        deterministic(training=True);m=build().cuda();training_mode(m);opt,scheduler=optimizer(m)
        x=torch.from_numpy(np.stack([load_image(SOURCE/'dataset',n,256) for n in names])).cuda();times=[]
        for i in range(14):
            torch.cuda.synchronize();start=time.perf_counter();opt.zero_grad(set_to_none=True);loss,parts,meta=loss_components(m,x);loss.backward();opt.step();torch.cuda.synchronize()
            if i>=2:times.append(time.perf_counter()-start)
        atomic_json(root/'training-cost.json',{'fitting_only':True,'pilot_weights_discarded':True,'batch_size':batch,'warmup_updates':2,'recorded_updates':12,'seconds':times,
            'mean_update_seconds':float(np.mean(times)),'median_update_seconds':float(np.median(times)),'p95_update_seconds':float(np.quantile(times,.95)),
            'projected_four_category_updates':126600,'projected_update_seconds':float(np.mean(times))*126600,
            'scope':'Cached normalized fitting input, backbone+synthetic generation+loss+backward+optimizer+synchronization; excludes initial decode and durable epoch writes; one small pilot, no convergence/performance selection'})
        print('STEADY FITTING-ONLY UPDATE MEAN',float(np.mean(times)),flush=True)


if __name__=='__main__':main()
