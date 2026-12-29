"""Ground-truth-free P5 inference shared by the course model and paired measurement."""
import torch
from .trust import features

def refine(m,src,dep,ks,kt,pose,base,old,vis,ok,first,signal,pred,poses,explain=False):
    motion=m.shift(pose)
    active=(motion.sum(1,keepdim=True)/.04).clamp(0,1)
    result=base.clone()
    debug={}
    if explain:
        debug={'prior':base,'layers':src.new_zeros(len(src),15,*src.shape[-2:]),
               'probability':src.new_zeros(len(src),1,src.shape[-2]//4,src.shape[-1]//4),
               'amount':torch.zeros_like(vis)}
    for valid,flag in [(True,ok),(False,~ok)]:
        if not flag.any():continue
        fields=None
        if valid:
            f=signal[flag]
            ref=f[:,:3]/3+.45
            fields=torch.cat([f[:,22:30],ref+f[:,6:9]*.25,ref+f[:,9:12]*.25],1)
        x=(*(q[flag] for q in (src,dep,ks,kt,pose,base,old,vis)),fields)
        z,aux=m.continuous(*x)
        weight,prob=m.calibration.mix(features(x,z,aux),valid)
        if not valid:weight=weight*m.free_gain
        weight=weight*active[flag]
        result[flag]=base[flag].lerp(z,weight)
        if explain:
            debug['layers'][flag]=aux
            debug['amount'][flag]=weight
            debug['probability'][flag]=prob
    return torch.where(torch.isfinite(result),result.clamp(0,1),base),debug
