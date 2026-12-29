"""Small, shared set of band gains. No input-specific parameters."""
import torch
from .tone import smooth,avg,adjust
def layers(a,g,p):
    rgb,c,s,b,v,m,z=g.split([3,3,3,3,1,1,1],1)
    valid=(m/.55).clamp(0,1)
    bias,_=adjust(g)
    col=(c+bias).clamp(0,1)
    diff=(col-a)*valid
    gap=diff*(1-v)
    low=smooth(gap,5)
    broad=smooth(gap,11)
    transport=(s-a)*v*valid
    est=p-a
    edge=a-avg(a)
    structure=(avg(edge.abs().mean(1,True),5)/.04).clamp(0,1)
    # All layers are corrections to the same prediction. Zero disables the layer.
    return torch.stack([est,low,broad,transport,transport-avg(transport),edge*structure,
        edge*(1-v),diff*v,low-avg(low),est-smooth(est,5),smooth(torch.where(v<.4,gap,0.),5)-low],1)
def mix(a,values,coeff):
    return (a+(values*coeff[:,:,None,None,None]).sum(1)).clamp(0,1)
