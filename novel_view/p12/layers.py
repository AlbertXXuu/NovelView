"""Two continuous log-inverse-depth components, ordered 3-D samples, alpha compositing."""
import torch
from torch import nn
import torch.nn.functional as F
from .feature_splat import sample,project,block,encoder
from .scene_memory import true_ray,distort

def layer_evidence(src,z,ks,kt,pose,base,old,vis,fields,desc):
    n,_,h,w=src.shape
    rgb,feat,uv,mu,sigma,area,far,step,xy=project(src,z,ks,kt,pose,desc)
    live=(area>.0001).float()
    blur=F.avg_pool2d(torch.cat([mu,live],1),13,1,6)
    prior=torch.where(live.bool(),mu,(blur[:,:1]+.008)/(blur[:,1:]+.01)).clamp(.16,3.6)
    mapped=fields is not None
    if mapped:
        # Visibility, support, inverse warp disagreement and map depth moments.
        stats,ref,warp=fields.split([8,3,3],1)
        covered=stats[:,7:8]*(stats[:,3:4]>.08)
        center=torch.where(covered.bool(),(2*stats[:,3:4]).clamp(.25,6).reciprocal(),prior)
        ambiguity=(stats[:,4:5]*.42+stats[:,0:1]*.32+stats[:,6:7]*.25).clamp(0,.5)
        side=torch.cat([stats,(ref-base)*4,(warp-base)*4],1)
    else:
        center=prior
        ambiguity=(sigma*.5+.18*(1-live)).clamp(0,.55)
        side=src.new_zeros(n,14,h,w)
    # Local inverse-depth intervals allow a background component behind a foreground edge.
    near=F.max_pool2d(center,5,1,2)
    deep=-F.max_pool2d(-center,5,1,2)
    jump=((near-deep)/center).clamp(0,1)
    edge=(base-F.avg_pool2d(base,3,1,1,count_include_pad=False))
    rot=pose[:,:3,:3]
    mot=torch.cat([pose[:,:3,3]*7,torch.stack([rot[:,0,2],rot[:,1,2],rot[:,0,1]],1)*4],1)
    g=torch.cat([(base-.45)*3,(base-old)*12,edge*8,(rgb-base)*4,feat,center,ambiguity,jump,mu,
                 sigma,area.clamp_max(2),live,vis.float(),(uv-xy)/24,step/16,side,mot[:,:,None,None].expand(-1,-1,h,w)],1)
    return g.clamp(-4,4),center,near,deep,jump,ambiguity,xy

def gather(src,z,ks,kt,pose,desc,inv,xy,calibrated,offset):
    n,k,h,w=inv.shape
    pix=F.pad(xy.flatten(2),(0,0,0,1),value=1.)
    rays=torch.linalg.solve(kt,pix)
    if calibrated:rays=true_ray(rays[:,:2].transpose(1,2)).transpose(1,2)
    rot=pose[:,:3,:3].transpose(1,2)
    r=(rot@rays).reshape(n,3,h,w)
    t=(rot@pose[:,:3,3:]).reshape(n,3,1,1)
    p=r[:,:,None]-t[:,:,None]*inv[:,None]
    norm=p[:,:2]/p[:,2:].clamp_min(.03)
    if calibrated:
        u=distort(norm.permute(0,2,3,4,1))
        u=(u*u.new_tensor([517.3,516.5])-u.new_tensor([.9,-15.8]))/525
        norm=u.permute(0,4,1,2,3)
    uv=(ks[:,:2,:2]@norm.flatten(2)+ks[:,:2,2:]).reshape_as(norm)+offset[:,:,None]
    x,y=uv.unbind(1)
    valid=((x>=0)&(x<=w-1)&(y>=0)&(y<=h-1)&(p[:,2]>.05)).float()
    sampled=sample(torch.cat([src,desc,z.reshape(n,1,h,w)],1),uv.flatten(2,3)).view(n,12,k,h,w)
    diff=((p[:,2]/inv-sampled[:,11])/(sampled[:,11]+.2)).clamp(-1,1)
    return sampled[:,:3],sampled[:,3:11],valid,diff

class Continuous(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=encoder().requires_grad_(False)
        self.local=nn.Sequential(block(52,32),block(32,24))
        self.ctx=nn.Sequential(block(24,36,2),block(36,36,1,2),block(36,36,1,3),block(36,24))
        self.profile=nn.Sequential(block(48,28),nn.Conv2d(28,7,1))
        self.reduce=nn.Sequential(nn.Conv2d(78,24,1),nn.SiLU())
        self.color=nn.Sequential(block(72,32),block(32,24),block(24,20),nn.Conv2d(20,11,1))
        for q in [self.profile,self.color]:
            nn.init.zeros_(q[-1].weight);nn.init.zeros_(q[-1].bias)
        with torch.no_grad():self.color[-1].bias[7]=-2.25
    def forward(self,src,z,ks,kt,pose,base,old,vis,fields=None,mode='all'):
        n,_,h,w=src.shape
        desc=self.encoder((src-.45)/.25)
        g,center,near,deep,jump,ambiguity,xy=layer_evidence(src,z,ks,kt,pose,base,old,vis,fields,desc)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=src.is_cuda):
            a=self.local(g.contiguous(memory_format=torch.channels_last))
            b=F.interpolate(self.ctx(a),size=(h,w),mode='bilinear',align_corners=False)
            core=torch.cat([a,b],1)
            control=self.profile(core).float()
        if mode=='fixed':control=torch.zeros_like(control)
        center_gain=.14 if fields is not None else .40
        width=(.045+.24*jump+.35*ambiguity) if fields is not None else (.13+.25*jump+.35*ambiguity)
        mu=center.log()+center_gain*control[:,:1].tanh()
        spread=(.15+1.7*control[:,1:2].sigmoid())*width
        balance=control[:,2:3].sigmoid()
        front=mu+spread*balance+.22*(near/center).log().clamp(0,1)
        back=mu-spread*(1-balance)+.22*(deep/center).log().clamp(-1,0)
        means=torch.cat([front,back],1)
        widths=(.10+.68*control[:,3:5].sigmoid())*width
        if mode=='single':
            means=mu.repeat(1,2,1,1);widths=widths.mean(1,True).expand_as(widths)
        # Three-point Gauss-Hermite integration of each continuous normal component.
        nodes=means.new_tensor([1.73205080757,0.,-1.73205080757])[None,None,:,None,None]
        inv=(means[:,:,None]+widths[:,:,None]*nodes).flatten(1,2).exp().clamp(.1,5.)
        shift=.9*control[:,5:7].tanh()
        rgb,feat,valid,diff=gather(src,z,ks,kt,pose,desc,inv,xy,fields is not None,shift)
        colors=(rgb-base[:,:,None])*valid[:,None]
        bank=torch.cat([colors*4,feat*valid[:,None],diff[:,None],valid[:,None]],1).flatten(1,2)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=src.is_cuda):
            c=self.reduce(bank.contiguous(memory_format=torch.channels_last))
            o=self.color(torch.cat([core,c],1)).float()
        bias=o.new_tensor([0.,1.38629436,0.])[None,None,:,None,None]
        logits=o[:,:6].reshape(n,2,3,h,w)+bias
        support=valid.reshape(n,2,3,h,w)
        visibility=diff.clamp_min(0).reshape_as(support)
        if mode=='flat':visibility=visibility*0.
        w=(logits-20*(1-support)-2*visibility).softmax(2)*support
        occlusion=(w*visibility).sum(2)
        alpha=(o[:,6:7]+1.7*(occlusion[:,1:2]-occlusion[:,:1])).sigmoid()
        if mode=='flat':alpha=torch.full_like(alpha,.5)
        blend=torch.cat([alpha,1-alpha],1)[:,:,None]*w
        vote=(colors*blend.flatten(1,2)[:,None]).sum(2)
        gate=o[:,7:8].sigmoid()
        correction=.12*o[:,8:].tanh()
        znew=(base+vote*gate+correction).clamp(0,1)
        aux=torch.cat([center,jump,ambiguity,means.exp(),widths,alpha,gate,occlusion,w.sum(2),shift],1)
        return znew,aux
