"""Depth-distribution feature projection given only a source RGB, monocular z and cameras."""
import torch
from torch import nn
import torch.nn.functional as F
from .feature_splat import block,encoder,sample,project

def hypotheses(src,z,ks,kt,pose,features,scales):
    n,_,h,w=src.shape
    # Forward visibility, texture and first two moments of target inverse depth.
    rgb,feat,uv,mu,sigma,area,far,direction,xy=project(src,z,ks,kt,pose,features)
    support=(area>.0001).float()
    local=F.avg_pool2d(torch.cat([mu,support],1),11,1,5)
    prior=(local[:,:1]+.008)/(local[:,1:]+.01)
    centre=torch.where(support.bool(),mu,prior).clamp(.18,3.)
    inv=centre*scales
    rays=torch.linalg.solve(kt,F.pad(xy.flatten(2),(0,0,0,1),value=1.))
    rot=pose[:,:3,:3].transpose(1,2)
    ray=(rot@rays).reshape(n,3,h,w)
    t=(rot@pose[:,:3,3:]).reshape(n,3,1,1)
    # Backwards camera transform at every hypothesis, including the z component of t.
    p=ray[:,:,None]-t[:,:,None]*inv[:,None]
    camera=(ks@p.flatten(2)).reshape_as(p)
    coords=camera[:,:2]/camera[:,2:].clamp_min(.03)
    x,y=coords.unbind(1)
    valid=((x>=0)&(x<=w-1)&(y>=0)&(y<=h-1)&(p[:,2]>.05)).float()
    donor=sample(torch.cat([src,features,z.reshape(n,1,h,w)],1),coords.flatten(2,3)).view(n,12,-1,h,w)
    # Signed depth consistency distinguishes a surface from an occluder.
    diff=(p[:,2]/inv.clamp_min(.02)-donor[:,11])/(donor[:,11]+.2)
    feats=torch.cat([rgb,feat,mu,sigma.clamp_max(1),area.clamp_max(2),support,(uv-xy)/24,direction/16,centre],1)
    return feats,donor[:,:3],donor[:,3:11],valid,diff.clamp(-1,1),coords

class Planes(nn.Module):
    def __init__(self,scales=(.56,.78,1.,1.25,1.62)):
        super().__init__()
        k=len(scales)
        self.register_buffer('scales',torch.tensor(scales).view(1,k,1,1))
        self.encoder=encoder()
        self.reduce=nn.Sequential(nn.Conv2d(13*k,24,1),nn.SiLU())
        self.stem=nn.Sequential(block(57,32),block(32,28))
        self.halfres=nn.Sequential(block(28,36,2),block(36,36))
        self.coarse=nn.Sequential(block(36,48,2),block(48,48),block(48,48,1,2),block(48,36,1,3))
        self.back=nn.Sequential(block(72,36),block(36,28))
        self.head=nn.Sequential(block(56,32),block(32,20),nn.Conv2d(20,k+6,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        with torch.no_grad():self.head[-1].bias[0]=3.3
    def forward(self,src,z,ks,kt,pose,base,vis,mode='all'):
        desc=self.encoder((src-.45)/.25)
        if mode=='rgb':desc=torch.zeros_like(desc)
        geo,rgb,feat,valid,diff,uv=hypotheses(src,z,ks,kt,pose,desc,self.scales)
        n,_,h,w=base.shape
        k=len(self.scales[0])
        bank=torch.cat([(rgb-base[:,:,None])*valid[:,None]*4,feat*valid[:,None],diff[:,None],valid[:,None]],1)
        rot=pose[:,:3,:3]
        motion=torch.cat([pose[:,:3,3]*7,torch.stack([rot[:,0,2],rot[:,1,2],rot[:,0,1]],1)*4],1)
        g=torch.cat([(base-.45)*3,(base-F.avg_pool2d(base,3,1,1,count_include_pad=False))*8,vis.float(),
                     (geo[:,:3]-base)*4,geo[:,3:],motion[:,:,None,None].expand(-1,-1,h,w)],1).clamp(-4,4)
        def up(a,b):
            return F.interpolate(a,size=b.shape[2:],mode='bilinear',align_corners=False)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=src.is_cuda):
            bank=self.reduce(bank.flatten(1,2).contiguous(memory_format=torch.channels_last))
            a=self.stem(torch.cat([g,bank],1).contiguous(memory_format=torch.channels_last))
            mid=self.halfres(a)
            b=self.back(torch.cat([mid,up(self.coarse(mid),mid)],1))
            out=self.head(torch.cat([a,up(b,a)],1)).float()
        logits=out[:,:k+1]
        gates=torch.cat([logits[:,:1],logits[:,1:]-(1-valid)*20],1).softmax(1)
        shift=1.5*out[:,k+1:k+3].tanh()
        if mode=='fixed':shift=torch.zeros_like(shift)
        color=sample(src,(uv+shift[:,:,None]).flatten(2,3)).reshape(n,3,k,h,w)
        combined=base+((color-base[:,:,None])*gates[:,None,1:]).sum(2)
        residual=.135*out[:,k+3:].tanh()
        if mode=='pure':residual=torch.zeros_like(residual)
        if mode=='no_mix':combined=base
        return (combined+residual).clamp(0,1),gates,shift
