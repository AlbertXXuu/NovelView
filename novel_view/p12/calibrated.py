"""Calibrate gain and confidence on previously held-out source groups.
Route towards a repaired prediction when input evidence is insufficient. Two optional
spatial averages trade detail for robustness at uncertain boundaries."""
import torch
from torch import nn
from torch.nn import functional as F
from .fallback import Judge,mac_net,apple_scores,features,proposals,expand

def dictionary(opts):
    base=opts[:,0]
    blur=lambda k:F.avg_pool2d(base,k,1,k//2,count_include_pad=False)-base
    return torch.cat([opts[:,1:]-opts[:,:1],blur(3)[:,None],blur(7)[:,None]],1)

def controls(x,z,g):
    # Probability and gain calibration is local; pooled context accounts for scene-wide disagreement.
    f=x[:,0:1]
    mac=x[:,51::2];util=x[:,52::2]
    prob=(z/1.2).sigmoid()
    cheap=(x[:,23:51:7]/3.5)
    score=(g/(cheap+.12)).clamp(-1.5,1.5)
    def central(x):return x-x.mean((2,3),keepdim=True)
    def avg(x):return x.mean(1,True)
    signals=[x[:,4:5]-.7,x[:,11:12]-.65,x[:,12:13]-.45,
        x[:,13:14]-.6,x[:,3:4]-.5,x[:,10:11]-.3,(x[:,1:2]+x[:,2:3])*.5-.5,
        x[:,20:23].abs().mean(1,True),x[:,16:17]-.25,
        (prob-.5)*3,score,central(score),central(prob)*4,
        mac*.6,util*2,(cheap-.1)*1.5]
    return torch.cat([torch.ones_like(f),*signals],1).clamp(-2,2),prob,score

def decision(basis,flag,calibration,config,variant='full'):
    # clamp each lane and retain the convex-mixture budget; two blur lanes have a separate cap.
    if variant=='no_confidence':
        basis=basis.clone();basis[:,10:14]=0;basis[:,22:26]=0
    if variant=='no_gain':
        basis=basis.clone();basis[:,14:22]=0
    if variant=='static':
        basis=basis.clone();basis[:,1:]=0
    raw=F.conv2d(basis,calibration[:,:, :,None,None].flatten(0,1))
    raw=raw[:,6:]*flag+raw[:,:6]*(1-flag)
    # The same anchor is in the bank twice if a map matched.
    alt=raw[:,:4].clamp(0,1)
    cap=raw.new_tensor(config['cap'])[None,:,None,None]
    alt=alt*cap
    alt[:,3:4]*=1-flag
    alt=alt/alt.sum(1,True).clamp_min(1.)
    blur=raw[:,4:].clamp(0,1)
    blur=blur/blur.sum(1,True).clamp_min(1.)
    blur=blur*(config['blur_map']*flag+config['blur_free']*(1-flag))
    if variant=='no_blur':blur=blur*0
    if variant=='no_router':alt=alt*0
    return torch.cat([alt,blur],1)

def render(base,residual,weights):
    return (base+(expand(weights)[:,:,None]*residual).sum(1)).clamp(0,1)

class Selective(nn.Module):
    def __init__(self,pack):
        super().__init__()
        self.judge=Judge();self.judge.load_state_dict(pack['judge'])
        self.mac=mac_net();self.mac.load_state_dict(pack['prior'])
        self.register_buffer('calibration',pack['calibration'])
        self.config=pack['config']
    def forward(self,bank,valid,pose,weights,d,explain=False,variant='full'):
        opts=proposals(bank,valid,d)
        x=torch.cat([features(opts,valid,pose,weights,d),apple_scores(self.mac,opts,d)],1)
        if variant=='no_mac':x[:,51:]=0
        z,g=self.judge(x)
        basis,p,u=controls(x,z,g)
        w=decision(basis,x[:,:1,:1,:1],self.calibration,self.config,variant)
        image=render(opts[:,0],dictionary(opts),w)
        return image,dict(options=opts,w=w,p=p,gain=u,basis=basis) if explain else None
