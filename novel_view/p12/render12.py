"""Align a learned field to the source, render the target and project source texture."""
import torch
from torch import nn
from torch.nn import functional as F
from .gauss12 import splat,project
from .scene_memory import pixel_grid,rays,true_ray
from .direct import solve,move

def avg(x,k=3):return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
def mac_net():
    return nn.Sequential(nn.Conv2d(13,10,3,padding=1),nn.SiLU(),nn.Conv2d(10,10,3,padding=1),
                         nn.SiLU(),nn.Conv2d(10,3,3,padding=1))
def student(net,a,b,m):
    x=torch.cat([(a-.45)*3,(b-a)*8,(a-avg(a))*12,(b-avg(b))*12,m],1).clamp(-4,4)
    return (a+.18*net(x).tanh()).clamp(0,1)

def render(field,src,ks,kt,pose,loc,adjust=True):
    h,w=src.shape[-2:]
    s=splat(field,loc,ks,h,w)
    if adjust:
        ref=s.new_zeros(1,14,h,w)
        ref[0,:3]=s[:3]
        ref[0,7]=s[4]
        ref[0,9]=s[3]*.5
        ref[0,13]=(s[4]>.19)
        p,score=solve(src[None],ks[None],ref,damping=55.,schedule=(5,5,3,3,1,1,1))
        loc=move(loc[None],p)[0]
        s=splat(field,loc,ks,h,w)
    t=splat(field,pose@loc,kt,h,w)
    # Transport the observed source colours and their agreement with the Gaussian field.
    tpoints=true_ray(rays(kt,pixel_grid(src))[:,:2])*t[3].reshape(-1,1)
    source=(tpoints-pose[:3,3])@pose[:3,:3]
    xy=project(ks,source)
    grid=(xy+.5)*2/src.new_tensor([w,h])-1
    support=(s[4:5]/1.2).clamp(0,1)
    bias=((src-s[:3]).clamp(-.15,.15)*support).sum((1,2))/support.sum().clamp_min(1)
    a,b,d,m=F.grid_sample(torch.cat([src,s])[None],grid.view(1,h,w,2),align_corners=False,padding_mode='border')[0].split([3,3,1,1])
    keep=((grid.abs()<1).all(1)&(source[:,2]>.1)).reshape(1,h,w)
    agree=(1+((d-source[:,2].view(1,h,w))/(.035+.025*d)).square()).reciprocal()
    vis=keep*agree*(m/.7).clamp(0,1)
    ca=(t[:3]+bias[:,None,None]).clamp(0,1)
    return torch.cat([t[:3],ca,a,b,vis,t[4:],t[3:4]])
