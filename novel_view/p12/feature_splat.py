"""CPU-compatible feature splatting and pose-conditioned image reconstruction.

Project the RGB, joint descriptor, source coordinates and inverse depth moments
with the same camera. The decoder samples only the source photograph.
"""
import torch
from torch import nn
import torch.nn.functional as F


def encoder():
    return nn.Sequential(nn.Conv2d(3,12,3,padding=1),nn.GroupNorm(3,12),nn.SiLU(),
                         nn.Conv2d(12,8,3,padding=1),nn.GroupNorm(2,8),nn.SiLU())


def sample(source, coords):
    h,w=source.shape[-2:]
    mult=source.new_tensor((2/w,2/h))[None,:,None,None]
    grid=((coords+.5)*mult-1).permute(0,2,3,1)
    return F.grid_sample(source,grid,padding_mode="border",align_corners=False)


def project(source, z, ks, kt, pose, features):
    b,_,h,w=source.shape
    p=h*w
    yy,xx=torch.meshgrid(torch.arange(h,device=z.device),torch.arange(w,device=z.device),indexing='ij')
    pixels=torch.stack([xx,yy,torch.ones_like(xx)]).reshape(1,3,p).float().expand(b,-1,-1)
    rotation=pose[:,:3,:3]
    translation=pose[:,:3,3:]
    xyz=rotation @ (torch.linalg.solve(ks,pixels)*z.reshape(b,1,p))+translation
    xyz1=kt @ xyz
    depth=xyz[:,2:3].clamp_min(.05)
    xy=xyz1[:,:2]/depth
    floor=xy.floor()
    uv=floor.long()
    dx,dy=(xy-floor).unbind(1)
    x,y=uv.unbind(1)
    corner_x=torch.stack([x,x+1,x,x+1],1)
    corner_y=torch.stack([y,y,y+1,y+1],1)
    valid=((corner_x>=0)&(corner_y>=0)&(corner_x<w)&(corner_y<h)&
           (xyz[:,2:3]>.05)&(z.reshape(b,1,p)>0))
    idx=(corner_x+corner_y*w).clamp(0,p-1)
    area=torch.stack([(1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy],1)*valid
    inv=depth.reciprocal().clamp_max(5)
    # Soft visibility: nearer points contribute more, but keep the spread of
    # competing depths and the raw total support as separate evidence.
    importance=(3.0*inv.clamp_max(3)).exp()
    values=torch.cat([source.flatten(2),features.flatten(2),pixels[:,:2],inv,inv.square(),
                      torch.ones_like(inv)],1)
    acc=source.new_zeros((b,values.shape[1],p))
    for edge in range(4):
        ids=idx[:,edge:edge+1].expand_as(values)
        acc.scatter_add_(2,ids,values*(importance*area[:,edge:edge+1]))
    area_sum=source.new_zeros((b,1,p)).scatter_add_(2,idx.reshape(b,1,-1),area.reshape(b,1,-1))
    rendered=(acc[:,:-1]/acc[:,-1:].clamp_min(1.e-8)).view(b,-1,h,w)
    area_sum=area_sum.view(b,1,h,w)
    color,feat,coords,mu,second=torch.split(rendered,[3,8,2,1,1],dim=1)
    sigma=(second-mu.square()).clamp_min(0).sqrt()
    # An uncovered ray defaults to one metre. Infinite-depth reprojection is
    # the anchor for the epipolar direction.
    rays=torch.linalg.solve(kt,pixels)
    q=ks @ rotation.transpose(1,2)
    r=q @ rays
    t=q @ translation
    def pixel(x):
        return (x[:,:2]/x[:,2:3].clamp_min(.03)).reshape(b,2,h,w)
    far=pixel(r)
    unit=pixel(r-t)
    flow=unit-far
    support=(area_sum>.0001)
    coords=torch.where(support,coords,unit)
    return color,feat,coords,mu,sigma,area_sum,far,flow,pixels[:,:2].reshape(b,2,h,w)


def block(n,m,stride=1,dilation=1):
    return nn.Sequential(nn.Conv2d(n,m,3,stride,padding=dilation,dilation=dilation,bias=False),
                         nn.GroupNorm(4,m),nn.SiLU())


class FeatureSplat(nn.Module):
    def __init__(self, use_features=True):
        super().__init__()
        self.use_features=use_features
        self.encoder=encoder()
        self.encoder.requires_grad_(False)
        self.stem=nn.Sequential(block(32,32),block(32,32))
        self.halfres=nn.Sequential(block(32,48,2),block(48,48))
        self.context=nn.Sequential(block(48,64,2),block(64,64),block(64,64,dilation=2),
                                   block(64,64,dilation=3),block(64,48))
        self.decode=nn.Sequential(block(96,48),block(48,32))
        self.finish=nn.Sequential(block(64,32),block(32,24),nn.Conv2d(24,11,1))
        nn.init.zeros_(self.finish[-1].weight)
        nn.init.zeros_(self.finish[-1].bias)
        with torch.no_grad():
            self.finish[-1].bias[4:8].copy_(torch.tensor([3.,0.,-1.,-1.]))

    def geometry(self,source,z,ks,kt,pose,base,vis,stored=None):
        if self.use_features:
            desc=self.encoder((source-.45)/.25) if stored is None else stored.expand(len(source),-1,-1,-1)
        else:
            desc=source.new_zeros((len(source),8,*source.shape[-2:]))
        color,feature,coords,mu,sigma,area,far,flow,xy=project(source,z,ks,kt,pose,desc)
        rgb=sample(source,coords)
        rotation=sample(source,far)
        unit=sample(source,far+flow)
        reliable=(area>.0001).float()
        values=torch.cat([base-.45,(color-base)*reliable,(rgb-base),(rotation-base),(unit-base),
                          feature,(coords-xy)/32,flow/16,mu*.5,sigma.clamp_max(1),
                          area.clamp_max(2),vis.float(),reliable],1)
        return values,coords,flow,base,source

    def predict_from_geometry(self,values,coords,flow,base,source):
        def up(x,t):
            return F.interpolate(x,size=t.shape[-2:],mode='bilinear',align_corners=False)
        def join(a,b):
            return torch.cat([a,up(b,a)],1)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=values.is_cuda):
            skip=self.stem(values.contiguous(memory_format=torch.channels_last))
            mid=self.halfres(skip)
            f=self.decode(join(mid,self.context(mid)))
            head=self.finish(join(skip,f)).float()
        # Reprojection sampling tracks depth uncertainty along the epipolar line.
        step=flow/(1+flow.square().sum(1,keepdim=True)/256).sqrt()
        centre=coords+2.0*head[:,:2].tanh()
        low=centre+step*(.40*head[:,2:3].tanh()-.16)
        high=centre+step*(.40*head[:,3:4].tanh()+.16)
        pos=torch.cat([centre,low,high],dim=2)
        donors=sample(source,pos).chunk(3,dim=2)
        prob=head[:,4:8].softmax(1)
        rgb=sum(prob[:,i:i+1]*v for i,v in enumerate((base,*donors)))
        return (rgb+.22*head[:,8:11].tanh()).clamp(0,1)

    def forward(self,source,z,ks,kt,pose,base,vis):
        return self.predict_from_geometry(*self.geometry(source,z,ks,kt,pose,base,vis))
