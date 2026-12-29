"""Correct high-risk regions; prediction uses only P0 inference tensors."""
import torch
from torch import nn
import torch.nn.functional as F

def encoder():
    return nn.Sequential(nn.Conv2d(4,12,3,padding=1),nn.SiLU(),
                         nn.Conv2d(12,12,3,padding=1),nn.SiLU(),
                         nn.Conv2d(12,8,3,padding=2,dilation=2),nn.SiLU())

def signals(p,a,m,v,s,logs,w,ok):
    valid=ok[:,None,None,None]
    m=torch.where(valid,m,0.)
    score=torch.where(valid,logs[:,0:1],logs[:,1:2])
    score=(score+5.)/2.
    h,l=score.shape[-2:]
    rank=score.flatten(1).topk(h*l//4).indices
    region=torch.zeros_like(score.flatten(1)).scatter_(1,rank,1.).reshape_as(score)
    gate=F.avg_pool2d(region,3,1,1,count_include_pad=False)*region
    # Color alternatives and local texture. Do not use a target-dependent gate.
    live=m[:,13:14]
    inside=m[:,11:12]*live
    edges=lambda x:(x-F.avg_pool2d(x,3,1,1,count_include_pad=False))
    features=torch.cat([
        (p-.45)*3, (a-p)*4, (m[:,:3]-p)*live*4, (m[:,3:6]-p)*inside*4,
        edges(p)*8, v.float(),w, (logs[:,1:]-logs[:,:1]).clamp(-3,3)*valid,
        m[:,6:14],s.expand(-1,-1,h,l),score,region,gate,
        F.avg_pool2d(v.float(),9,1,4,count_include_pad=False)],1)
    return features.clamp(-4,4)

def unit(i,o,dilation=1,stride=1):
    return nn.Sequential(nn.Conv2d(i,o,3,stride,padding=dilation,dilation=dilation),nn.GroupNorm(4,o),nn.SiLU())

class Repair(nn.Module):
    def __init__(self,transfer=False):
        super().__init__()
        self.shared=encoder().requires_grad_(False)
        self.transfer=transfer
        self.local=nn.Sequential(unit(44,28),unit(28,24))
        self.context=nn.Sequential(unit(24,32,stride=2),unit(32,32),unit(32,32,2),unit(32,24,3),unit(24,24))
        self.head=nn.Sequential(unit(48,24),unit(24,16),nn.Conv2d(16,3,1))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)

    def forward(self,x):
        # x: 36 channels. 32 risk log, 33 mask, 34 feathered gate, 35 local visibility.
        if self.transfer:
            e=self.shared(torch.cat([x[:,:3]/.75,x[:,33:34]],1))
        else:
            e=x.new_zeros(len(x),8,*x.shape[2:])
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=x.is_cuda):
            local=self.local(torch.cat([x,e],1).contiguous(memory_format=torch.channels_last))
            context=F.interpolate(self.context(local),size=x.shape[-2:],mode='bilinear',align_corners=False)
            delta=self.head(torch.cat([local,context],1)).float()
        return .26*delta.tanh()*x[:,34:35]
