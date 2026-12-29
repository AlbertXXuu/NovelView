"""Online refinement of a local RGB-D map. The training archive is immutable."""
import torch
from torch.nn import functional as F
from .direct import warp,blur,move,feat
from .scene_memory import pixel

class Local:
    def __init__(self,mem,T):
        self.mem=mem
        self.T=T
    def __getattr__(self,k):return getattr(self.mem,k)

def step(mem,src,K,loc,ids,desc=None,mode='rgb',damping=60.,stride=3):
    """Per-view robust Gauss-Newton, constrained to the input camera. No target RGB."""
    n=len(ids)
    h,w=src.shape[-2:]
    # Interleave sampling locations across keyframes.
    t=torch.arange(n,device=src.device)
    sy,sx=t%stride,(t//stride)%stride
    sub=(torch.arange(h//stride,device=src.device)[None,:,None]*stride+sy[:,None,None])*w
    sub=(sub+torch.arange(w//stride,device=src.device)[None,None,:]*stride+sx[:,None,None]).flatten(1)
    sel=sub+w*h*t[:,None]
    z=mem.z[ids].reshape(-1)[sel]
    rel=loc@mem.T[ids]
    xyz=(mem.bearing[sub]*z[...,None])@rel[:,:3,:3].transpose(1,2)+rel[:,None,:3,3]
    uv=pixel(K,xyz,mem.calibrated).transpose(1,2)
    good=(z>.18)&(z<5)&(xyz[:,:,2]>.2)&(uv[:,0]>4)&(uv[:,1]>4)&(uv[:,0]<w-5)&(uv[:,1]<h-5)
    uv=uv.clamp(-10,w+10)
    J=warp(uv,xyz[:,:,2],K[None].expand(n,-1,-1))
    quality=good.float()
    obs=feat(src[None],desc,mode)
    rgb=mem.rgb[ids].float()/255
    ref=feat(rgb,desc,mode)
    unit=src.new_tensor([w,h])
    M=torch.eye(6,device=src.device)
    p=src.new_zeros(n,6)
    start=None
    for k,it in [(5,3),(3,2),(1,2),(5,1)]:
        v=blur(obs,k)
        gx=F.pad((v[:,:,:,2:]-v[:,:,:,:-2])*.5,(1,1))
        gy=F.pad((v[:,:,2:]-v[:,:,:-2])*.5,(0,0,1,1))
        pack=torch.cat([v,gx,gy],1)
        target=torch.gather(blur(ref,k).flatten(2),2,sub[:,None].expand(-1,ref.shape[1],-1))
        for _ in range(it):
            delta=torch.einsum('bnik,bk->bni',J,p)
            grid=(uv.transpose(1,2)+delta+.5)*2/unit-1
            inp,dx,dy=F.grid_sample(pack,grid[None],align_corners=False,padding_mode='border')[0].permute(1,0,2).chunk(3,1)
            err=inp-target
            cost=err.square().mean(1)
            score=(quality*cost.clamp_max(.025)).sum(1)/quality.sum(1).clamp_min(1)
            if start is None:start=score
            if k==5 and it==1:break
            robust=quality/(1+cost/(.062+.005*k)**2).square()
            prod=lambda a,b:(a*b).mean(1)*robust
            cross=prod(dx,dy)
            H=torch.stack([prod(dx,dx),cross,cross,prod(dy,dy)],2).unflatten(-1,(2,2))
            g=torch.stack([prod(dx,err),prod(dy,err)],2)
            A=J.reshape(n,-1,6).transpose(1,2)
            normal=A@(H@J).reshape(n,-1,6)
            grad=(A@g.reshape(n,-1,1))[:,:,0]
            q=torch.linalg.solve(normal+damping*M,-grad-damping*p)
            q=q/(q.abs().amax(1,keepdim=True)/.014).clamp_min(1)
            p=(p+q*.92).clamp(-.04,.04)
    gain=1-score/start.clamp_min(1e-7)
    rms=((delta.square().sum(2)*quality).sum(1)/quality.sum(1).clamp_min(1)).sqrt()
    valid=(quality.mean(1)>.10)&torch.isfinite(p).all(1)&(gain>0)&(rms<5)
    return torch.where(valid[:,None],p,0.),torch.stack([start,score,gain,rms,valid.float()],1)

def group(mem,src,K,pose,loc,count,desc=None,mode='rgb',damping=60.):
    target=pose@loc@mem.T
    merit=target[:,2,2]-1.02*target[:,:3,3].norm(dim=1)
    ids=merit.topk(count).indices
    p,info=step(mem,src,K,loc,ids,desc,mode,damping)
    return ids,p,info

def redraw(mem,src,K,Kt,pose,reg,count,ids,p,alpha=1.):
    loc=reg[0]
    T=mem.T.clone()
    T[ids]=torch.linalg.inv(loc)@move(loc@T[ids],p*alpha)
    return type(mem).draw(Local(mem,T),src,K,Kt,pose,reg,views=count)
