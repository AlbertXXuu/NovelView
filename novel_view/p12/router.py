"""P7 spatial routing. Input is the three frozen RGB predictions and input-side measurements only."""
import torch
from torch import nn
from torch.nn import functional as F

def mac_prior():
    return nn.Sequential(nn.Conv2d(9,12,3,padding=1),nn.SiLU(),
                         nn.Conv2d(12,12,3,padding=1),nn.SiLU(),nn.Conv2d(12,1,1))

def pool(x):
    return F.avg_pool2d(x,4,4)

def contour(x):
    return x-F.avg_pool2d(x,3,1,1,count_include_pad=False)

def evidence(prior,a,b):
    raw=prior(torch.cat([(a-.45)*3,(b-.45)*3,(b-a)*10],1).clamp(-4,4))
    return pool(raw).clamp(-8,8)/2

def inputs(images,valid,src,z,ks,kt,pose,visible,prior):
    base,geo,transport=images.unbind(1)
    n,_,h,w=base.shape
    def dot(a,b):
        return pool((a*b).mean(1,True))
    def length(a):
        return dot(a,a).clamp_min(1e-9).sqrt()
    def agree(a,b):
        return dot(a,b)/(.00012+length(a)*length(b))
    g=geo-base
    t=transport-base
    gy=F.pad(base[:,:,1:,:]-base[:,:,:-1,:],(0,0,0,1))
    gx=F.pad(base[:,:,:,1:]-base[:,:,:,:-1],(0,1))
    f=contour(base)
    flag=valid.float().view(n,1,1,1)
    shape=(n,1,h//4,w//4)
    def spread(x):return x.reshape(n,-1,1,1).expand(-1,-1,h//4,w//4)
    z=z.reshape(n,1,h,w).float().clamp(.1,10)
    src_feature=contour(src)
    yy,xx=torch.meshgrid(torch.arange(h//4,device=src.device),torch.arange(w//4,device=src.device),indexing='ij')
    pix=torch.stack([4*xx+1.5,4*yy+1.5,torch.ones_like(xx)]).float().reshape(1,3,-1)
    R=pose[:,:3,:3]
    tr=pose[:,:3,3:]
    point=ks@R.transpose(1,2)
    rot=point@torch.linalg.solve(kt,pix.expand(n,-1,-1))
    def uv(x):return x[:,:2]/x[:,2:].clamp_min(.05)
    def reshape(x):return x.reshape(n,2,h//4,w//4)
    far=reshape(uv(rot)-pix[:,:2])
    near=reshape(uv(rot-point@tr)-uv(rot))
    xy=(pix[:,:2]+.5)*src.new_tensor([2/w,2/h])[None,:,None]-1
    rotmag=(((R.diagonal(dim1=-2,dim2=-1).sum(1)-1)*.5).clamp(-1,1).acos()*3)
    transmag=tr.flatten(1).norm(dim=1)*7
    motion=spread(torch.stack([transmag,rotmag,transmag/(rotmag+transmag+.01)],1))
    texture=spread(torch.cat([src_feature.abs().mean((1,2,3))[:,None]*26,src.mean((1,2,3))[:,None],
                              z.mean((1,2,3))[:,None]/2,z.std((1,2,3))[:,None]],1))
    mean=pool(base)
    features=[(mean-.45)*3,(pool(base.square())-mean.square()).clamp_min(0).sqrt()*7,
              length(f)*22,length(gx)*10,length(gy)*10,agree(gx,gy),pool(visible.float().view(n,1,h,w)),flag.expand(shape),
              length(g)*16,length(t)*35,agree(g,t),motion,texture,
              far/16,near/16,reshape(xy.expand(n,-1,-1)),pool(z)/2,length(contour(z))*5]
    for change in [g,t]:
        features.extend([pool(change)*25,agree(change,f),agree(change,gx),agree(change,gy),
                         length(contour(change))*27,length(contour(base+change))*20])
    features.extend([evidence(prior,base,geo)*flag,evidence(prior,base,transport)])
    result=torch.cat(features,1).clamp(-4,4)
    return result,flag

class Region(nn.Module):
    def __init__(self,channels,width=32):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(channels,width,1),nn.SiLU(),nn.Conv2d(width,width,3,padding=1),nn.SiLU())
        self.local=nn.Sequential(nn.Conv2d(width,width,3,padding=2,dilation=2),nn.SiLU(),nn.Conv2d(width,width,1))
        self.view=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(width,width,1),nn.SiLU(),nn.Conv2d(width,width,1))
        self.score=nn.Sequential(nn.SiLU(),nn.Conv2d(width,2,1))
        nn.init.normal_(self.score[-1].weight,std=.02)
        nn.init.zeros_(self.score[-1].bias)
    def forward(self,x):
        f=self.stem(x)
        return self.score(f+self.local(f)+self.view(f)).clamp(-9,9)

def probabilities(logits,flag):
    geo,trans=logits.split(1,1)
    geo=torch.where(flag.bool(),geo,torch.full_like(geo,-1e4))
    return torch.cat([torch.zeros_like(geo),geo,trans],1).softmax(1)

def expand(weights):
    return F.interpolate(weights,scale_factor=4,mode='bilinear',align_corners=False)

def mix(candidates,weights):
    return (candidates*expand(weights)[:,:,None]).sum(1).clamp(0,1)
