"""P9: calibrated utility for changing a conservative prediction. Never receives a target."""
import torch
from torch import nn
from torch.nn import functional as F
def pool(x):return F.avg_pool2d(x,4,4)
def dot(a,b):return pool((a*b).mean(1,True))
def edge(a):return a-F.avg_pool2d(a,3,1,1,count_include_pad=False)
def mag(x):return dot(x,x).clamp_min(1.e-10).sqrt()
def mac_net():
    return nn.Sequential(nn.Conv2d(12,8,3,padding=1),nn.SiLU(),nn.Conv2d(8,8,3,padding=1),nn.SiLU(),nn.Conv2d(8,2,1))

def proposals(bank,valid,d):
    # anchor (P8, no direct colour); conservative default = previous weights plus detail.
    old=d['baseline']
    stable=(old+d['delta']).clamp(0,1)
    anchor=(d['coarse']+d['delta']).clamp(0,1)
    photo=.1*(1-valid.float().view(-1,1,1,1))*d['mask']*(d['reference']-old)
    return torch.stack([stable,old,anchor,bank[:,2],(anchor+photo).clamp(0,1)],1)

def apple_inputs(a,b,ref,mask):
    distance=lambda x:(x-ref).abs().mean(1,True)*mask
    return torch.cat([(a-.45)*3,(b-.45)*3,(b-a)*10,8*distance(a),8*distance(b),mask],1).clamp(-4,4)
def apple_scores(net,choices,d):
    reference,mask=d['reference'],d['mask']
    a=choices[:,0]
    return torch.cat([pool(net(apple_inputs(a,b,reference,mask))) for b in choices[:,1:].unbind(1)],1)

def features(choices,valid,pose,w,d):
    a=choices[:,0]
    n,_,h,b=a.shape
    ref,mask=d['reference'],d['mask']
    expected=mask*(ref-a)
    contour=edge(a)
    scalar=lambda v:v.reshape(n,-1,1,1).expand(-1,-1,h//4,b//4)
    f=scalar(valid.float())
    angle=((pose[:,:3,:3].diagonal(dim1=1,dim2=2).sum(1)-1)*.5).clamp(-1,1).acos()*3.
    translation=pose[:,:3,3].norm(dim=1)*7.
    texture=mag(contour)
    block=pool(a)
    x=[f,scalar(translation),scalar(angle),scalar(translation/(angle+translation+.05)),pool(mask),
       (block-.45)*3,(pool(a.square())-block.square()).clamp_min(0).sqrt()*7,
       texture*20,mag(expected)*9,mag(edge(ref)*mask)*16,d['prior'],w,(w-d['prior'])*4]
    length=mag(expected)
    for proposal in choices[:,1:].unbind(1):
        r=proposal-a
        scale=mag(r)
        corr=lambda x,y,l:dot(x,y)/(.00003+scale*l)
        x.extend([scale*35,mag(edge(r))*32,mag(edge(proposal))*20,corr(r,expected,length),
                 corr(r,contour,texture),pool(r.mean(1,True))*45,dot(r,expected)*220])
    return torch.cat(x,1).clamp(-5,5)

def expand(w):return F.interpolate(w,scale_factor=4,mode='bilinear',align_corners=False)
def blend(choices,w):return (choices*expand(w)[:,:,None]).sum(1).clamp(0,1)

class Judge(nn.Module):
    """A probability of improvement and a signed, normalized gain for each of four changes."""
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(59,32,1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU())
        self.context=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(32,24,1),nn.SiLU(),nn.Conv2d(24,32,1))
        self.head=nn.Sequential(nn.Conv2d(32,32,3,padding=2,dilation=2),nn.SiLU(),nn.Conv2d(32,8,1))
        nn.init.zeros_(self.head[-1].bias)
    def forward(self,x):
        z=self.stem(x.clamp(-5,5))
        t=self.head(z+self.context(z))
        return t[:,:4].clamp(-7,7),t[:,4:].clamp(-3.,3.)
