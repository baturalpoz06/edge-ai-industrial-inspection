"""Compact decoder and controlled input/loss ablations."""
import torch
from torch import nn
import torch.nn.functional as F

INPUTS={
    'rgb':('rgb',),
    'map':('pc',),
    'fusion':('rgb','pc'),
    'features':('rgb','feature'),
    'residual':('rgb','pc','feature'),
    'dino_hybrid':('rgb','pc','dino'),
}
CHANNELS={'rgb':3,'pc':1,'feature':16,'dino':2}


def unit(incoming,outgoing,stride=1):
    return nn.Sequential(nn.Conv2d(incoming,outgoing,3,stride,1,bias=False),
                         nn.GroupNorm(4,outgoing),nn.SiLU(),
                         nn.Conv2d(outgoing,outgoing,3,1,1,bias=False),nn.GroupNorm(4,outgoing),nn.SiLU())


class Decoder(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        channels=sum(CHANNELS[k] for k in INPUTS[mode])
        self.fine=unit(channels,12)
        self.mid=unit(12,20,2)
        self.low=unit(20,28,2)
        self.merge_mid=unit(48,20)
        self.merge_fine=unit(32,12)
        self.out=nn.Conv2d(12,1,1)

    def forward(self,x):
        a=self.fine(x)
        b=self.mid(a)
        low=self.low(b)
        merged=self.merge_mid(torch.cat([F.interpolate(low,size=b.shape[-2:],mode='nearest'),b],dim=1))
        fine=self.merge_fine(torch.cat([F.interpolate(merged,size=a.shape[-2:],mode='nearest'),a],dim=1))
        logits=self.out(fine)
        return logits+2*(x[:,3:4]-1) if self.mode=='residual' else logits


def make_input(batch, mode, side=256):
    pieces=[]
    for key in INPUTS[mode]:
        t=batch[key].to(device='cuda',dtype=torch.float32)
        if key=='rgb':
            t=t/127.5-1
        if t.shape[-2:]!=(side,side):
            t=F.interpolate(t,size=(side,side),mode='bilinear',align_corners=False)
        pieces.append(t)
    return torch.cat(pieces,dim=1)


def segmentation_loss(logits,target,kind):
    bce=F.binary_cross_entropy_with_logits(logits,target,reduction='none')
    p=logits.sigmoid()
    if kind=='focal':
        weight=(target*.65+(1-target)*.35)*(1-(p*target+(1-p)*(1-target)))**2
        return (weight*bce).mean()
    tp=(p*target).sum((-2,-1))
    fp=(p*(1-target)).sum((-2,-1))
    fn=((1-p)*target).sum((-2,-1))
    if kind=='tversky':
        t=1-(tp+1)/(tp+.30*fp+.70*fn+1)
        return .4*bce.mean()+t.mean()
    dice=1-(2*tp+1)/(2*tp+fp+fn+1)
    return bce.mean()+dice.mean()
