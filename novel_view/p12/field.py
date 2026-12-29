"""A temporary, source-conditioned scene. Only its copies of extrinsics change."""
import torch
from torch import nn
from .direct import move
from .bundle import group,Local
from .surface import draw

class Extra(nn.Module):
    def __init__(self,state):
        super().__init__()
        for k,v in state.items():self.register_buffer(k,v.float() if v.is_floating_point() else v)

def extend(mem,extra):
    local=Local(mem,torch.cat([mem.T,extra.T]))
    for key in ('K','rgb','z'):setattr(local,key,torch.cat([getattr(mem,key),getattr(extra,key)]))
    return local

def calibrate(mem,src,K,pose,reg,num,desc,mode,damp):
    loc=reg[0]
    ids,p,quality=group(mem,src,K,pose,loc,num,desc,mode,damp)
    T=mem.T.clone()
    T[ids]=torch.linalg.inv(loc)@move(loc@T[ids],p)
    return Local(mem,T),quality
PROFILES={'standard':(.30,1.8,1.6,1.,0.),'light':(.23,.6,.8,1.6,0.),'wide':(.17,.0,.35,1.5,0.),
          'consistent':(.30,1.8,1.6,1.,32.),'combined':(.21,.6,.7,1.5,24.)}

def adapt(m,src,ks,kt,pose,reg,count,motion,base):
    # The sparse registration and current source, never the target image, anchor the solve.
    if float(motion.sum())<.04 or reg is None or count==0:
        return base,None
    bank=extend(m.memory,m.extra)
    n=min(len(bank.T),count*2)
    mode='rgb' if bool(motion[0,0,0]>motion[1,0,0]) else 'both'
    field,stats=calibrate(bank,src,ks,pose,reg,n,m.matching,mode,8.)
    proposal=draw(field,PROFILES[m.profile],src,ks,kt,pose,reg,views=n)
    if proposal is None or not torch.isfinite(proposal).all():
        return base,None
    return proposal,(mode,stats)
