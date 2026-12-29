"""Estimate whether the continuous rendering beats the prior in a 4x4 RGB patch."""
import torch
from torch import nn
import torch.nn.functional as F
def pool(x):return F.avg_pool2d(x,4,4)
def gradient(x):return (x-F.avg_pool2d(x,3,1,1,count_include_pad=False)).abs().mean(1,True)
def features(x,z,aux):
    src,dep,ks,kt,pose,b,o,v,mp=x
    mode=torch.full_like(v,float(mp is not None))
    shift=pose[:,:3,3].norm(dim=1)
    angle=((pose[:,:3,:3].diagonal(dim1=1,dim2=2).sum(1)-1)*.5).clamp(-1,1).acos()
    mot=torch.stack([shift*7,angle*3],1)[:,:,None,None].expand(-1,-1,*v.shape[-2:])
    return pool(torch.cat([aux,(b-.45)*2,(z-b)*12,(z-b).abs()*12,(b-o).abs()*12,v,mode,mot,
            gradient(b)*12,gradient(z)*12,gradient(z-b)*20],1).clamp(-4,4))
class Confidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(34,24,1),nn.SiLU(),nn.Conv2d(24,24,3,padding=1),nn.SiLU(),
              nn.Conv2d(24,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,2,1))
        self.register_buffer('slopes',torch.tensor([[1.,0.],[1.,0.]]))
    def forward(self,s):
        values=self.net(s)
        return values[:,:1],values[:,1:2].sigmoid()
    def mix(self,s,mapped,strength=1.):
        raw,gain=self(s)
        a,b=self.slopes[int(mapped)]
        prob=(raw*a+b).sigmoid()
        # Lower the correction where the expected RGB improvement is less likely.
        amount=(gain*(prob*2).clamp(.1,1.2)*strength).clamp(0,1)
        return F.interpolate(amount,scale_factor=4,mode='bilinear',align_corners=False),prob
