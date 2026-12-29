"""Single-view residual and uncertainty heads. The extra inputs of the teacher are never exported."""
import torch
from torch import nn
from torch.nn import functional as F

def avg(x,k=3):return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
def parts11(x):return x.split([3,3,3,3,3,1,3,3,1,1,1,1,1,1,2],1)
def inputs(x):
    a,b,c,d,ref,m,front,back,gap,near,far,hole,edge,ok,motion=parts11(x)
    h=avg(a)
    return torch.cat([(a-.45)*3,(b-a)*20,(c-a)*18,(d-a)*14,(ref-a)*m*7,m,(front-a)*6,(back-a)*6,
                     gap,near,far,hole,edge,ok,motion,(a-h)*15,(h-avg(a,7))*10],1).clamp(-4,4)
def measured_features(a,truth):
    u,v,mask,hole,edge,gap=truth.split([3,3,1,1,1,1],1)
    return torch.cat([(u-a)*mask*8,(v-a)*mask*8,mask,hole,edge,gap],1).clamp(-4,4)
def prior11():
    return nn.Sequential(nn.Conv2d(13,8,3,padding=1),nn.SiLU(),nn.Conv2d(8,8,3,padding=1),
                         nn.SiLU(),nn.Conv2d(8,2,3,padding=1))
def apple11(net,a,b,m):
    z=torch.cat([(a-.45)*3,(b-a)*12,(a-avg(a))*14,(b-avg(b))*14,m],1).clamp(-4,4)
    return net(z).float().sigmoid().split(1,1)

class Recover(nn.Module):
    def __init__(self,teacher=False):
        super().__init__()
        self.teacher=teacher
        c=32 if teacher else 24
        self.local=nn.Sequential(nn.Conv2d(46 if teacher else 36,c,3,padding=1),nn.SiLU(),nn.Conv2d(c,c,3,padding=1),nn.SiLU())
        self.context=nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.SiLU(),nn.Conv2d(c,c,3,padding=2,dilation=2),nn.SiLU())
        self.pred=nn.Sequential(nn.Conv2d(c*2,c,3,padding=1),nn.SiLU(),nn.Conv2d(c,12,1))
        nn.init.zeros_(self.pred[-1].bias)
    def forward(self,x,depth=None):
        a=x[:,:3]
        z=inputs(x)
        if self.teacher:
            assert depth is not None
            z=torch.cat([z,measured_features(a,depth)],1)
        else:assert depth is None
        local=self.local(z)
        broad=F.interpolate(self.context(F.avg_pool2d(local,2)),size=a.shape[-2:],mode='bilinear',align_corners=False)
        output=self.pred(torch.cat([local,broad],1)).float()
        rgb,texture,coefs,logits=output.split([3,3,3,3],1)
        low=.135*avg(rgb.tanh(),5)
        hi=texture.tanh()
        detail=.09*(hi-avg(hi,5))
        # Jointly predict local band scale and the corrections of projected colours.
        u,v,w=coefs.tanh().split(1,1)
        base,other,c,d,ref,m,cf,cb,gap,n,f,hole,edge,ok,motion=parts11(x)
        fine=.46*u*(a-avg(a))+.27*v*(avg(a)-avg(a,7))
        align=.25*w*((cf-a)*edge+(ref-a)*(1-edge)*m)
        return low,detail,fine,align,logits

def heads(out):
    return out[-1].sigmoid().split(1,1)
def estimated(x,out):
    occ,gain,risk=heads(out)
    return (x[:,:3]+sum(out[:4])*(.45+.9*gain)).clamp(0.,1.)
