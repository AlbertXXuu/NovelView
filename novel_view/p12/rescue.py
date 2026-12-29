"""Verify a weak sparse pose by rendering it into the *input* camera, independent of target RGB."""
import torch
from torch.nn import functional as F
def plausible(reg):
    if reg is None:return False
    _,n,spread,err=reg[:4]
    return n>=10 and spread>=8 and err<=1.45
def evidence(src,mp):
    # Include only genuine multi-view overlap, ignore out-of-frame and low-support points.
    valid=mp[13]*(mp[7]>.045)*(mp[6]<.18)
    def avg(v):return (v*valid).sum()/valid.sum().clamp_min(1)
    def edge(a):
        y=a.mean(0)
        return y-F.avg_pool2d(y[None],7,1,3,count_include_pad=False)[0]
    u,v=edge(src),edge(mp[:3])
    mae=avg((mp[:3]-src).abs().mean(0))
    corr=avg(u*v)/((avg(u*u)*avg(v*v)).sqrt()+1e-6)
    return torch.stack([valid.mean(),mae,corr])
def source_ok(stats):
    coverage,mae,corr=stats
    return bool((coverage>.32)&(mae<.12)&(corr>.35))
def target_ok(mp):
    inside=mp[11]*mp[13]*(mp[7]>.05)
    error=(mp[:3]-mp[3:6]).abs().mean(0)
    return bool((inside.mean()>.21)&((error*inside).sum()/inside.sum().clamp_min(1)<.145))
def retry(mem,src,ks,kt,pose,reg):
    if not plausible(reg):return None
    ref=mem.draw(src,ks,ks,torch.eye(4,device=src.device),reg,views=48,probe=True)
    if ref is None or not source_ok(evidence(src,ref)):return None
    mp=mem.draw(src,ks,kt,pose,reg,views=105,probe=True)
    if mp is None or not target_ok(mp):return None
    return mp
