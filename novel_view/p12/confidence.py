"""Input-only confidence inputs for each of the final three candidates."""
import torch
from torch import nn
from torch.nn import functional as F

def features(a,m,v,s,p,w):
    b,c=m[:,:3],m[:,3:6]
    def detail(x):
        return (F.avg_pool2d(x,3,1,1,count_include_pad=False)-x).abs().mean(1,keepdim=True)
    def energy(x):
        return x.square().mean(1,keepdim=True).clamp_min(1e-9).sqrt()
    diffs=torch.cat([energy(a-b),energy(a-c),energy(b-c),detail(p),detail(a),detail(b),detail(c)],1)
    h,l=a.shape[2:]
    y,x=torch.meshgrid(torch.linspace(-1,1,h,device=a.device),torch.linspace(-1,1,l,device=a.device),indexing='ij')
    edge=torch.maximum(x.abs(),y.abs())[None,None].expand(len(a),1,h,l)
    return torch.cat([diffs,F.avg_pool2d(diffs,7,1,3,count_include_pad=False),w,v.float(),m[:,6:14],
                      F.avg_pool2d(v.float(),9,1,4,count_include_pad=False),edge,p.mean(1,keepdim=True),
                      F.avg_pool2d(w,9,1,4,count_include_pad=False)],1).clamp(-3,3)

def estimator():
    return nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,4))
