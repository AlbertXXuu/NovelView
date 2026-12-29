"""Continuous write area with compact support and optional reflection averaging."""
import torch
from torch.nn import functional as F
from .adaptive import coords
from .policy import proposed
def reflect(model,x,c,flips):
    grid=coords(x)
    values=[]
    for dim in [(),(-1,),(-2,),(-1,-2)][:flips]:
        # The image and its position grid undergo the same transform as during training.
        val=proposed(*model(x.flip(dim),c,grid.flip(dim)))[0]
        values.append(val.flip(dim))
    return torch.stack(values).mean(0)

def smooth(x,old,dynamic,stable,cfg,geometry=None,rotation=None):
    t,r=x[:,30:31,:1,:1],x[:,31:32,:1,:1]
    lateral=((t-r)/(.08+t+r)*1.8+.5).clamp(0,1)
    matched=x[:,29:30].amax((2,3),keepdim=True)
    if geometry is not None:
        orientation=(lateral*matched+1.-matched).clamp(0.,1.)
        add=geometry*orientation+rotation*(1.-orientation)
        portion=cfg['portion']*(1.-orientation)+orientation/3.
        stable=stable*(1.-portion)+add*portion
    def avg(z):return F.avg_pool2d(z,5,1,2,count_include_pad=False)
    distance=avg((dynamic-stable).abs().mean(1,keepdim=True))
    excess=(distance/(.025+avg(dynamic.abs().mean(1,keepdim=True)))).clamp(0,1)
    shift=cfg.get('protection',0.)*matched*lateral
    w=(cfg['context']+(.35*(1-matched)+.12)*lateral-.18*(1-lateral)-.22*excess-shift*.55).clamp(.06,1.)
    d=dynamic*w+(1-w)*stable
    trust=(cfg['keep']+.18*excess-.22*(1-matched)*lateral+shift).clamp(0,.78)
    d=d*(1-trust*x[:,33:34])+old*trust
    # A continuous smoothstep with zero derivative at both ends.
    mag=avg(d.abs().mean(1,keepdim=True))
    risk=.55*x[:,32:33]+.45*(.001+35*mag).log()
    lo=cfg['level']+.30*(1-lateral)+.12*excess
    u=((risk-lo)/1.35).clamp(0.,1.)
    gate=u.square()*(3.-2.*u)
    scale=cfg['scale']*(1.+.10*lateral-.07*(1-lateral))
    # Small corrections are often uncertain, particularly across sharp occlusion edges.
    limit=cfg.get('edge',0.)
    if limit:
        agree=(dynamic*stable).mean(1,keepdim=True)
        power=(dynamic.square()+stable.square()).mean(1,keepdim=True)
        scale=scale*(1+limit*(2*agree/(power+.0003)-.30))
    return d*gate*scale,gate,w
