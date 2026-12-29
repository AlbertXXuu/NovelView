"""Test calibrated source features on a five-plane target-depth posterior."""
import torch
from torch import nn
import torch.nn.functional as F
from .feature_splat import sample,block
from .scene_memory import true_ray,distort

def evidence_bank(x,base,src,ks,kt,pose,enc):
    n,_,h,w=x.shape
    y,u=torch.meshgrid(torch.arange(h,device=x.device),torch.arange(w,device=x.device),indexing='ij')
    pix=torch.stack([u,y,torch.ones_like(u)]).reshape(1,3,h*w).float().expand(n,-1,-1)
    rays=true_ray(torch.linalg.solve(kt,pix)[:,:2].transpose(1,2))
    dep=x[:,25:26]*2.
    # Sample more widely at uncertain depth boundaries, less on coherent surfaces.
    width=(.045+.35*x[:,26:27]+.10*x[:,22:23]).clamp(.045,.32)
    depths=dep*(1+width*x.new_tensor([-2.,-1.,0.,1.,2.])[None,:,None,None])
    xyz=(rays[:,None]*depths.flatten(2)[:,:,:,None]-pose[:,None,None,:3,3])@pose[:,None,:3,:3]
    coords=distort(xyz[...,:2]/xyz[...,2:].clamp_min(.1))
    original=(coords*coords.new_tensor([517.3,516.5])-coords.new_tensor([.9,-15.8]))/525
    uv=original@ks[:,None,:2,:2].transpose(-1,-2)+ks[:,None,None,:2,2]
    valid=((uv>=0)&(uv<=uv.new_tensor([w-1,h-1]))).all(3)&(xyz[...,2]>.1)
    live=valid.reshape(n,5,h,w)*x[:,29:30]
    desc=enc((src-.45)/.25)
    donor=sample(torch.cat([src,desc],1),uv.permute(0,3,1,2).reshape(n,2,5*h,w)).reshape(n,11,5,h,w)
    rgb,feat=donor[:,:3],donor[:,3:]
    res=(rgb-base[:,:,None])*live[:,None]
    mean=(feat*live[:,None]).mean(2)
    disagreement=feat.std(2,correction=0)
    return torch.cat([x,(base-.45)*3,mean,disagreement,live,res.flatten(1,2)*4],1).clamp(-4,4)

class Mapped(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(block(75,28),block(28,24))
        self.ctx=nn.Sequential(block(24,32,2),block(32,32),block(32,32,1,2),block(32,24,1,3))
        self.finish=nn.Sequential(block(48,28),block(28,20),nn.Conv2d(20,10,1))
        nn.init.zeros_(self.finish[-1].weight);nn.init.zeros_(self.finish[-1].bias)
        with torch.no_grad():self.finish[-1].bias[0]=4.
    def forward(self,pack,base):
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=pack.is_cuda):
            a=self.stem(pack.contiguous(memory_format=torch.channels_last))
            b=F.interpolate(self.ctx(a),size=pack.shape[-2:],mode='bilinear',align_corners=False)
            v=self.finish(torch.cat([a,b],1)).float()
        w=v[:,:6].softmax(1)
        donors=pack[:,-15:].reshape(len(pack),3,5,*pack.shape[2:])*.25
        color=(donors*w[:,None,1:]).sum(2)
        delta=.08*v[:,6:9].tanh()
        return color,delta
