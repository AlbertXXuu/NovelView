"""Pixel-wise experts for view correction. All routing inputs are available at inference."""
import torch
from torch import nn
import torch.nn.functional as F
from .local_repair import encoder,unit

def camera(pose):
    # Signed inverse-view motion. Rotation is unscaled and separated from translation.
    t=pose[:,:3,3]*6
    r=pose[:,:3,:3]
    return torch.cat([t,torch.stack([r[:,0,2],r[:,1,2],r[:,0,1]],1)*4],1).clamp(-3,3)

def coords(x):
    h,w=x.shape[-2:]
    u=torch.linspace(-1,1,w,device=x.device)[None,None,None].expand(len(x),1,h,w)
    v=torch.linspace(-1,1,h,device=x.device)[None,None,:,None].expand_as(u)
    return torch.cat([u,v,u.abs(),v.abs()],1)

def weights_mask(x,risk,mode):
    # Smooth the local risk estimate to avoid tiny islands. A loose floor and
    # ceiling stop noisy risk maps from forcing all pixels on or off.
    if mode=='fixed':return x[:,33:34].float()
    val=risk.flatten(1)
    n=val.shape[1]
    if mode=='all':return torch.ones_like(risk)
    threshold=float(mode)
    ordered=val.sort(dim=1,descending=True).values
    cutoff=torch.full_like(val[:,:1],threshold)
    cutoff=torch.maximum(ordered[:,int(.72*n):int(.72*n)+1],torch.minimum(ordered[:,int(.12*n):int(.12*n)+1],cutoff))
    return (val>cutoff).view_as(risk).float()

def apply_bank(x,res,logits,mode,uniform=False,strength=1.):
    # res [B,experts,3,H,W], logits [B,experts,H,W]. Equal routing is for ablation only.
    alpha=logits.softmax(1) if not uniform else torch.full_like(logits,1./logits.shape[1])
    delta=(res*alpha[:,:,None]).sum(1)
    rough=x[:,32:33].float()
    size=delta.abs().mean(1,keepdim=True)
    risk=rough*.64+(.001+F.avg_pool2d(size,5,1,2,count_include_pad=False)*32).log()*.36
    gate=weights_mask(x,risk,mode)
    soft=gate*(.65+.35*F.avg_pool2d(gate,3,1,1,count_include_pad=False))
    return delta*soft*strength,gate,alpha

class Experts(nn.Module):
    def __init__(self,use_encoder=True):
        super().__init__()
        self.use_encoder=use_encoder
        self.shared=encoder().requires_grad_(False)
        self.local=nn.Sequential(unit(54,32),unit(32,32))
        self.down=nn.Sequential(unit(32,40,stride=2),unit(40,40))
        self.broad=nn.Sequential(unit(40,56,stride=2),unit(56,56,2),unit(56,56,3),unit(56,40))
        self.up=nn.Sequential(unit(80,40),unit(40,32))
        self.fuse=nn.Sequential(unit(64,32),unit(32,24))
        # Different receptive fields and output limits for the three specialists.
        self.micro=nn.Conv2d(32,3,1)
        self.hole=nn.Conv2d(32,3,1)
        self.align=nn.Conv2d(24,3,1)
        self.route=nn.Conv2d(24,3,1)
        for head in [self.micro,self.hole,self.align,self.route]:
            nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
    def forward(self,x,cam,grid=None):
        grid=coords(x) if grid is None else grid
        if getattr(self,'no_pose',False):
            grid=torch.zeros_like(grid)
            cam=torch.zeros_like(cam)
        e=self.shared(torch.cat([x[:,:3]/.75,x[:,33:34]],1)) if self.use_encoder else x.new_zeros(len(x),8,*x.shape[2:])
        z=torch.cat([x,e,grid,cam[:,:,None,None].expand(-1,-1,*x.shape[2:])],1)
        def up(y,like):return F.interpolate(y,size=like.shape[-2:],mode='bilinear',align_corners=False)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=x.is_cuda):
            a=self.local(z.contiguous(memory_format=torch.channels_last))
            b=self.down(a)
            c=self.up(torch.cat([b,up(self.broad(b),b)],1))
            d=self.fuse(torch.cat([a,up(c,a)],1))
            small=self.micro(a).float()
            large=up(self.hole(c),a).float()
            fine=self.align(d).float()
            router=self.route(d).float()
        return torch.stack([.105*small.tanh(),.40*large.tanh(),.27*fine.tanh()],1),router
