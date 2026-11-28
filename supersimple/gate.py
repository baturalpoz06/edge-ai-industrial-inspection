"""Local-only backbone parity and fitting-only bounded training-memory pilot."""
import datetime
import json
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from dashboard.lease import BackendLease
from baseline.data import load_image
from inspection.registry import SOURCE,TASK
from multicategory.state import atomic_json,digest
from supersimple.model import backbone,build,deterministic,training_mode,optimizer,loss_components,WEIGHTS,WEIGHT_SHA


def main():
    root=Path('outputs/task013');deterministic()
    if not torch.cuda.is_available() or '4050' not in torch.cuda.get_device_name(0):raise RuntimeError('RTX4050 CUDA required')
    with BackendLease():
        m=json.loads((TASK/'manifest.json').read_text());entry=m['experiments']['bottle/patchcore'];names=entry['train']
        print('Fitting-only pilot inputs',names[:4],flush=True)
        import torchvision.models as tv
        from torchvision.models.feature_extraction import create_feature_extractor
        left=backbone().eval().cuda();right=tv.wide_resnet50_2(weights=None)
        right.load_state_dict(torch.load(WEIGHTS,map_location='cpu',weights_only=True),strict=True);right.eval().cuda()
        x=torch.from_numpy(load_image(SOURCE/'dataset',names[0],256)).unsqueeze(0).cuda()
        with torch.inference_mode():
            a=left(x);b=right(x)
            maximum=float((a-b).abs().max());torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-5)
            lf=create_feature_extractor(left,return_nodes={'layer2':'layer2','layer3':'layer3'})(x)
            rf=create_feature_extractor(right,return_nodes={'layer2':'layer2','layer3':'layer3'})(x)
            differences={k:float((lf[k]-rf[k]).abs().max()) for k in lf}
            for k in lf:torch.testing.assert_close(lf[k],rf[k],atol=1e-5,rtol=1e-5)
        del left,right,x,lf,rf,a,b;torch.cuda.empty_cache()
        atomic_json(root/'backbone-compatibility.json',{'backbone_sha256':WEIGHT_SHA,'full_logit_max_abs_difference':maximum,'feature_max_abs_differences':differences,'strict_full_state_load':True,'representative_input':names[0],'device':'cuda:0'})
        deterministic(training=True);module=build().cuda();training_mode(module);opt,scheduler=optimizer(module)
        original={k:v.detach().clone() for k,v in module.model.segdec.named_parameters()}
        results=[];batch=1;free,total=torch.cuda.mem_get_info();floor=1024**3
        capacity=free+torch.cuda.memory_reserved()-floor
        # At most B=1,2,4,8,16,32 and two updates per candidate. Conservative
        # linear extrapolation with 1.5x workspace allowance rejects unsafe B.
        while batch<=32:
            if results:
                predicted=results[-1]['peak_reserved_bytes']*2*1.5
                if predicted>capacity:break
            torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
            images=torch.from_numpy(np.stack([load_image(SOURCE/'dataset',names[i%len(names)],256) for i in range(batch)])).cuda()
            losses=[]
            for _ in range(2):
                opt.zero_grad(set_to_none=True);loss,parts,meta=loss_components(module,images);loss.backward()
                if not all(p.grad is None or torch.isfinite(p.grad).all() for p in module.parameters()):raise FloatingPointError('Nonfinite gradient')
                opt.step();torch.cuda.synchronize();losses.append({'total':loss.item(),**{k:v.item() for k,v in parts.items()},**meta})
            peak=torch.cuda.max_memory_reserved();elapsed=time.perf_counter()-started
            results.append({'batch':batch,'updates':2,'wall_seconds':elapsed,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':peak,'losses':losses})
            print('PILOT',batch,elapsed,peak,flush=True)
            del images,loss,parts;opt.zero_grad(set_to_none=True);torch.cuda.empty_cache()
            if peak>capacity or torch.cuda.mem_get_info()[0]<floor:raise MemoryError('Pilot headroom exceeded')
            batch*=2
        changes={k:float((v.detach()-original[k]).abs().max()) for k,v in module.model.segdec.named_parameters()}
        if not all(np.isfinite(v) for v in changes.values()) or not any(v>0 for v in changes.values()):raise RuntimeError('No meaningful trained-head update')
        atomic_json(root/'backbone-pilot.json',{'at_utc':datetime.datetime.now(datetime.UTC).isoformat(),'cuda_device':torch.cuda.get_device_name(0),
            'backbone_sha256':WEIGHT_SHA,'backbone_bytes':WEIGHTS.stat().st_size,'full_logit_max_abs_difference':maximum,'feature_max_abs_differences':differences,
            'state_mapping':'All full timm keys strictly loaded from existing torchvision V1 state; no missing/unexpected keys',
            'pilot_source':'bottle fitting normals only','pilot_input_paths':names[:32],'results':results,'selected_batch':results[-1]['batch'],
            'head_parameter_max_abs_changes':changes,'trainable_parameters':sum(p.numel() for p in module.parameters() if p.requires_grad),'all_parameters':sum(p.numel() for p in module.parameters()),
            'selection':'largest bounded batch actually completing two finite forward/backward/AdamW updates under 1GiB floor and conservative1.5x projected allocation rule; pilot weights discarded before seeded training'})
        del module,opt,scheduler,original;torch.cuda.empty_cache()
        print('BACKBONE AND FITTING-ONLY PILOT PASSED',results[-1]['batch'],flush=True)


if __name__=='__main__':main()
