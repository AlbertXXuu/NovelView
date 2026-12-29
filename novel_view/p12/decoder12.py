"""Learn a multi-scale decoder that can use the field outside the observed frustum."""
import torch
from torch import nn
from torch.nn import functional as F
from .render12 import avg

def feat(a,g):
    rgb,c,s,b,v,m,z=g.split([3,3,3,3,1,1,1],1)
    w=(m/.65).clamp(0,1)
    return torch.cat([(a-.45)*3,(c-a)*w*6,(s-a)*v*7,(s-b)*v*5,(c-rgb)*w*12,
        (a-avg(a))*12,(c-avg(c))*w*9,(s-avg(s))*v*10,v,w,m.clamp_max(4)/4,z*.6,
        (z-avg(z))*4,avg(w,7),avg(v,7),avg((c-a)*w,7).abs().mean(1,True)*9],1).clamp(-4,4)
def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.SiLU(),nn.Conv2d(b,b,3,padding=1),nn.SiLU())
class Shader(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        n=width
        self.local=block(32,n)
        self.mid=block(n,n+16)
        self.far=block(n+16,n+32)
        self.pool=block(2*n+48,n+16)
        self.final=nn.Sequential(block(n+n+16,n),nn.Conv2d(n,12,3,padding=1))
        nn.init.zeros_(self.final[-1].weight)
        nn.init.zeros_(self.final[-1].bias)
    def forward(self,a,g):
        x=self.local(feat(a,g))
        y=self.mid(F.avg_pool2d(x,2,ceil_mode=True))
        z=self.far(F.avg_pool2d(y,2,ceil_mode=True))
        def cat(a,b):
            return torch.cat([a,F.interpolate(b,size=a.shape[2:],mode='bilinear',align_corners=False)],1)
        u=self.pool(cat(y,z))
        raw=self.final(cat(x,u)).float()
        return shade(a,g,raw)
def shade(a,g,raw):
    rgb,c,s,b,v,m,z=g.split([3,3,3,3,1,1,1],1)
    sup=(m/.57).clamp(0,1)
    wl,ws,gain,sigma,base,tint,delta=raw.split([1,1,1,1,2,3,3],1)
    # Interpolate the Gaussian colours after learning a local subpixel sampling displacement.
    h,w=z.shape[-2:]
    y,x=torch.meshgrid(torch.arange(h,device=a.device),torch.arange(w,device=a.device),indexing='ij')
    unit=a.new_tensor([w,h])
    grid=(torch.stack([x,y],2)+.5+base.tanh().permute(0,2,3,1)*1.7)*2/unit-1
    col=F.grid_sample(torch.cat([c*sup,sup],1),grid,padding_mode='border',align_corners=False)
    conf=col[:,3:]
    col=col[:,:3]/conf.clamp_min(.01)
    weight=conf*(wl-.42-1.3*v).sigmoid()
    projection=v*sup*(ws-1.8).sigmoid()
    low=avg((c-a)*sup,7)/avg(sup,7).clamp_min(.02)
    coarse=avg(sup,7)*low*gain.tanh()*.52
    fine=.21*delta.tanh()+.095*avg(tint.tanh(),5)
    shift=weight*(col-a)+projection*(s-a)+coarse
    return (a+shift+fine).clamp(0,1),weight,sigma,shift
