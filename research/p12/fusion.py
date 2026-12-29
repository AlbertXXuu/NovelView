"""Trust depth at disocclusions. Prefer the source texture under reprojection consistency."""
from torch import nn
import torch
if __package__:
    from novel_view.p12.decoder12 import Shader
    from novel_view.p12.render12 import render,student,avg,mac_net
else:
    from decoder12 import Shader
    from render12 import render,student,avg,mac_net

def geometric(a,g):
    rgb,c,s,b,v,m,z=g.split([3,3,3,3,1,1,1],1)
    valid=(m/.58).clamp(0,1)
    # Compare low-frequency colour independently of the source high frequencies.
    residual=avg((c-a)*valid,5)/avg(valid,5).clamp_min(.01)
    low=avg(valid,5)*residual
    ref=(s-b).abs().mean(1,True)
    consistency=(1+((ref/.115).square())).reciprocal()
    occ=1-v
    diff=(c-a)*valid
    transport=(s-a)*valid*v
    gap=((1-v)*valid)
    return {
        'bias':diff,
        'project':transport,
        'simple':a.lerp(c.lerp(s,v*.8),valid)-a,
        'unseen':diff*occ,
        'adaptive':(.65*diff+.35*low)*occ+.17*transport*consistency,
        'soft':(.38*diff+.62*low)*(1-.92*v)+.21*transport*consistency,
        'low':low*occ,
        'boundary':diff*gap+.25*transport*consistency,
    }
def motion(pose):
    tr=pose[:,:3,3].norm(dim=1)
    rot=((pose[:,:3,:3].diagonal(dim1=1,dim2=2).sum(1)-1)*.5).clamp(-1,1).acos()
    return tr*7>rot*3
