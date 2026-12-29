"""Local confidence between a single-image prediction, map render and inverse warp."""
import torch
from torch import nn
from torch.nn import functional as F


def unit(a,b,stride=1,dilation=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride,dilation,dilation=dilation,bias=False),nn.GroupNorm(4,b),nn.SiLU())


class MapBlend(nn.Module):
    def __init__(self,encoder=None,control=False):
        super().__init__()
        self.encoder=encoder
        self.control=control
        self.enc=nn.Sequential(unit(32 if encoder is None else 40,24),unit(24,24))
        self.context=nn.Sequential(unit(24,32,2),unit(32,40,2),unit(40,40),unit(40,32,1,2),unit(32,24))
        self.final=nn.Sequential(unit(48,32),unit(32,16),nn.Conv2d(16,6,1))
        nn.init.zeros_(self.final[-1].weight)
        nn.init.zeros_(self.final[-1].bias)
        with torch.no_grad():
            self.final[-1].bias[:3].copy_(torch.tensor([1.,0.,0.]))

    def forward(self,anchor,maps,visible,shift,details=False):
        mapped=maps[:,:3]
        warp=maps[:,3:6]
        coverage=maps[:,13:14]
        inside=maps[:,11:12]
        def grad(x):
            v=x.mean(1,keepdim=True)
            return (v-F.avg_pool2d(v,3,1,1,count_include_pad=False)).abs()*8.
        vd=(warp-mapped)
        inputs=torch.cat([maps[:,6:],anchor-.45,mapped-anchor,warp-anchor,vd.abs(),
                         grad(anchor),grad(warp),grad(mapped),visible,shift.expand(-1,-1,*anchor.shape[-2:]),
                         F.avg_pool2d(vd,7,1,3,count_include_pad=False)],1)
        if self.encoder is not None:
            # Describe the appearance retrieved along the estimated source
            # ray. Out-of-frame samples are replaced with the single view.
            geometry=self.encoder(((anchor+(warp-anchor)*inside*coverage)-.45)/.25)
            if self.control:
                geometry=torch.zeros_like(geometry)
            inputs=torch.cat([inputs,geometry],1)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=anchor.is_cuda):
            x=self.enc(inputs.contiguous(memory_format=torch.channels_last))
            z=F.interpolate(self.context(x),size=x.shape[-2:],mode='bilinear',align_corners=False)
            out=self.final(torch.cat([x,z],1)).float()
        mask=torch.cat([torch.ones_like(coverage),coverage,coverage*inside],1)
        weights=out[:,:3].masked_fill(mask==0,-1e4).softmax(1)
        fused=anchor+weights[:,1:2]*(mapped-anchor)+weights[:,2:3]*(warp-anchor)
        corrected=(fused+.11*out[:,3:].tanh()*coverage).clamp(0,1)
        return (corrected,weights,fused) if details else corrected


def shifts(pose):
    trans=pose[:,:3,3].norm(dim=1)
    rot=((pose[:,0,0]+pose[:,1,1]+pose[:,2,2]-1)*.5).clamp(-1,1).acos()
    return torch.stack([trans*7,rot*3],1)[:,:,None,None]


def reliable(maps):
    inside=maps[:,11]*maps[:,13]*(maps[:,7]>.05)
    energy=(maps[:,:3]-maps[:,3:6]).abs().mean(1)
    agreement=(energy*inside).sum((1,2))/inside.sum((1,2)).clamp_min(1)
    return ((maps[:,14,0,0]>=.305)&(agreement<.18)&(inside.mean((1,2))>.18))


def trust(shift,mode):
    if mode=='full':return 1.
    if mode=='half':return .5
    ratio=(shift[:,:1]/7)/(shift[:,1:2]/3+.025)
    return .5+.5*((ratio-.25)/.55).clamp(0.,1.)
