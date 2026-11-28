"""Installed SuperSimpleNet with the strictly verified local timm V1 backbone."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_DATASETS_OFFLINE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import random
import numpy as np
import torch
from inspection.registry import SOURCE
from multicategory.state import digest

WEIGHTS=SOURCE/'weights/wide_resnet50_2-95faca4d.pth'
WEIGHT_SHA='95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8'
BACKBONE='wide_resnet50_2.tv_in1k'


def deterministic(seed=42,training=False):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    # CUDA adaptive-max-pool backward is nondeterministic in this installed build.
    # Keep deterministic alternatives where available, disclose training's limit.
    torch.use_deterministic_algorithms(True,warn_only=training)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.fp32_precision='ieee';torch.backends.cudnn.conv.fp32_precision='ieee'


def backbone():
    import timm
    if digest(WEIGHTS)!=WEIGHT_SHA:raise ValueError('Local backbone hash mismatch')
    model=timm.create_model(BACKBONE,pretrained=False)
    state=torch.load(WEIGHTS,map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    return model


def build():
    from anomalib.models import Supersimplenet
    # The installed extractor supports nn.Module, avoiding its string branch's
    # implicit pretrained=True. Every backbone tensor is strictly loaded first.
    model=Supersimplenet(backbone=backbone(),layers=['layer2','layer3'],
        supervised=False,adapt_cls_features=False,perlin_threshold=0.2,
        pre_processor=False,post_processor=False,evaluator=False,visualizer=False)
    model.model.feature_extractor.requires_grad_(False)
    return model


def training_mode(module):
    module.train();module.model.feature_extractor.eval()


def optimizer(module,epochs=300):
    opt=torch.optim.AdamW([
        {'params':module.model.adaptor.parameters(),'lr':1e-4},
        {'params':module.model.segdec.parameters(),'lr':2e-4,'weight_decay':1e-5}])
    scheduler=torch.optim.lr_scheduler.MultiStepLR(opt,[int(.8*epochs),int(.9*epochs)],gamma=.4)
    return opt,scheduler


def loss_components(module,images):
    labels=torch.zeros(len(images),device=images.device,dtype=torch.float32)
    pred_map,pred_score,masks,targets=module.model(images,masks=None,labels=labels)
    values={'map_focal':module.loss.focal_loss(pred_map,masks),
        'map_truncated_l1':module.loss.trunc_l1_loss(pred_map,masks),
        'score_focal':module.loss.focal_loss(pred_score,targets)}
    # Installed trunc_l1 uses a CPU scalar zero when a synthetic class is absent;
    # scalar arithmetic follows installed PyTorch behavior without loss changes.
    loss=sum(values.values())
    if not all(torch.isfinite(v).all() for v in [pred_map,pred_score,masks,targets,loss,*values.values()]):raise FloatingPointError('Nonfinite training output/loss')
    return loss,values,{'synthetic_batch':len(targets),'synthetic_anomalous':int(targets.sum()),'synthetic_positive_pixels':int(masks.sum())}
