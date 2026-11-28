"""Discarded four-fitting-image CUDA checkpoint round trip before the main study."""
import gc,json,time
from pathlib import Path
import numpy as np
import torch
from baseline.data import load_image
from dashboard.lease import BackendLease
from inspection.registry import SOURCE,TASK
from multicategory.state import atomic_file,atomic_json,digest
from supersimple.model import build,deterministic,training_mode,optimizer,loss_components
import supersimple.state as state
import supersimple.train as training


def produce(probe,manifest,names):
    deterministic(training=True);module=build().cuda();training_mode(module);opt,scheduler=optimizer(module);parameters=dict(module.model.named_parameters());layout=manifest['model_layout'];keys=layout['probe_parameters'];probes={k:parameters[n].detach().flatten()[:2048].cpu().clone() for k,n in keys.items()}
    for k in probes:torch.testing.assert_close(probes[k],torch.tensor(layout['initial_probes'][k]),rtol=0,atol=0)
    gradients={k:0. for k in keys};x=None;last=None
    for offset in range(0,4,2):
        x=torch.from_numpy(np.stack([load_image(SOURCE/'dataset',n,256) for n in names[offset:offset+2]])).cuda();opt.zero_grad(set_to_none=True);loss,parts,meta=loss_components(module,x);loss.backward()
        for k,n in keys.items():gradients[k]=max(gradients[k],float(parameters[n].grad.detach().abs().max()))
        opt.step();torch.cuda.synchronize()
    scheduler.step();delta={k:float((parameters[n].detach().flatten()[:2048].cpu()-probes[k]).abs().max()) for k,n in keys.items()}
    payload={'schema':1,'owner':state.owner('bottle','train'),'epoch':1,'updates':2,'model':module.model.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'rng':training.rng_state(),'history':[{'epoch':1,'updates':2,'cumulative_updates':2,'parameter_probe_max_changes':delta}],'initial_probes':probes,'initial_backbone_sha256':layout['frozen_feature_sha256'],'gradient_max':gradients,'training_seconds':0.}
    module.eval()
    with torch.inference_mode():out=module.model(x[:1])
    expected={'score':out.pred_score.cpu().clone(),'map':out.anomaly_map.cpu().clone(),'tensor_sha256':training.tensor_hash(module.model.state_dict())}
    atomic_file(probe/'checkpoint.pt',lambda f:torch.save(payload,f));return expected


def main():
    root=Path('outputs/task013');probe=root/'checkpoint-probe';probe.mkdir(exist_ok=False)
    names=json.loads((TASK/'manifest.json').read_text())['experiments']['bottle/patchcore']['train'][:4]
    manifest={'scope':'Discarded fitting-only serialization diagnostic, not a completed experiment/model','batch_size':2,'categories':{'bottle':{'train':names}},'model_layout':json.loads((root/'model-layout.json').read_text())}
    atomic_json(probe/'manifest.json',manifest);state.ROOT=probe;training.ROOT=probe
    with BackendLease():
        expected=produce(probe,manifest,names);gc.collect();torch.cuda.empty_cache()
        payload=training.load_payload(probe/'checkpoint.pt','bottle');deterministic();module=build();module.model.load_state_dict(payload['model'],strict=True);module.cuda().eval();opt,scheduler=optimizer(module);opt.load_state_dict(payload['optimizer']);scheduler.load_state_dict(payload['scheduler']);training.restore_rng(payload['rng'])
        x=torch.from_numpy(load_image(SOURCE/'dataset',names[2],256)).unsqueeze(0).cuda()
        with torch.inference_mode():out=module.model(x)
        score_error=float((out.pred_score.cpu()-expected['score']).abs().max());map_error=float((out.anomaly_map.cpu()-expected['map']).abs().max())
        torch.testing.assert_close(out.pred_score.cpu(),expected['score'],rtol=0,atol=0);torch.testing.assert_close(out.anomaly_map.cpu(),expected['map'],rtol=0,atol=0)
        assert training.tensor_hash(module.model.state_dict())==expected['tensor_sha256']
        atomic_json(root/'checkpoint-probe.json',{'passed':True,'fitting_only':True,'paths':names,'updates':2,'epochs':1,'discarded_for_main_training':True,'not_a_completed_model':True,'strict_weights_only_reload':True,'optimizer_scheduler_rng_validated':True,'score_max_abs_difference':score_error,'map_max_abs_difference':map_error,'checkpoint_sha256':digest(probe/'checkpoint.pt')})
        del module,opt,scheduler,payload,x,out;gc.collect();torch.cuda.empty_cache();print('REAL CUDA FITTING-ONLY CHECKPOINT ROUNDTRIP PASSED',flush=True)


if __name__=='__main__':main()
