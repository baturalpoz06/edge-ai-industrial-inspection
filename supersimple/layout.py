"""Freeze the exact installed model state layout and immutable backbone tensors."""
import torch
from supersimple.model import build,deterministic,optimizer
from supersimple.train import tensor_hash
from multicategory.state import atomic_json

PROBES={'adaptor':'adaptor.projection.weight','segmentation':'segdec.seg_head.0.weight','classification_conv':'segdec.cls_conv.0.weight','classification_fc':'segdec.cls_fc.weight'}


def main():
    deterministic(training=True);m=build();parameters=dict(m.model.named_parameters());opt,scheduler=optimizer(m)
    atomic_json('outputs/task013/model-layout.json',{'state_layout':{k:{'shape':list(v.shape),'dtype':str(v.dtype)} for k,v in m.model.state_dict().items()},
        'frozen_feature_sha256':tensor_hash(m.model.feature_extractor.state_dict()),'probe_parameters':PROBES,
        'initial_probes':{k:parameters[name].detach().flatten()[:2048].tolist() for k,name in PROBES.items()},
        'optimizer_parameter_names':[[n for n,p in parameters.items() if any(p is q for q in group['params'])] for group in opt.param_groups],
        'scope':'Installed architecture state schema and seed42 initial head probes; constructor shape probes only, no data/model quality inference'})
    print('Exact installed model layout recorded',flush=True)


if __name__=='__main__':main()
