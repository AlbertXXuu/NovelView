"""Dense RGB/feature alignment of rendered training surfaces to a single observed camera."""
import torch
import torch.nn.functional as F
from torch import nn

def descriptor():
    return nn.Sequential(nn.Conv2d(3,12,3,padding=1),nn.SiLU(),nn.Conv2d(12,12,3,padding=1),nn.SiLU(),nn.Conv2d(12,6,1))

def skew(p):
    x,y,z=p.unbind(-1);o=torch.zeros_like(x)
    return torch.stack([o,-z,y,z,o,-x,-y,x,o],-1).unflatten(-1,(3,3))

def exp_rotation(omega):
    t=omega.norm(dim=1).clamp_min(1e-7)[:,None,None]
    cross=skew(omega)
    return torch.eye(3,device=omega.device)+cross*(t.sin()/t)+cross@cross*(.5*(torch.sinc(t/(2*torch.pi))).square())

def warp(xy,depth,ks):
    # Pixel-coordinate Jacobian for a left increment to the input's world-to-camera pose.
    cam=ks[:,:2,:2]
    center=ks[:,:2,2:3]
    q=torch.linalg.solve(cam,xy-center)
    x,y=q.unbind(1)
    o=torch.zeros_like(x)
    z=depth.flatten(1).clamp(.28,4.).reciprocal()
    j=torch.stack([-x*y,1+x*x,-y,z,o,-x*z,-1-y*y,x*y,x,o,z,-y*z],1).view(len(q),2,6,-1)
    return torch.einsum('bij,bjkn->bnik',cam,j)

def blur(x,k):return F.avg_pool2d(x,k,1,k//2,count_include_pad=False) if k>1 else x
def feat(a,d,mode):
    if mode=='rgb':return a
    if mode=='contrast':
        return torch.cat([a*.65,(a-blur(a,13))*.9],1)
    q=F.normalize(d((a-.45)/.25),dim=1,eps=1e-5)
    return torch.cat([a*.7,q*.33],1) if mode=='both' else q*.43

def solve(src,ks,ref,descriptor=None,mode='rgb',damping=90.,schedule=(7,7,5,3,3,1,1)):
    """Robust inverse-compositional steps. Images have shape N,3,H,W."""
    n,_,h,w=src.shape
    yy,xx=torch.meshgrid(torch.arange(h,device=src.device),torch.arange(w,device=src.device),indexing='ij')
    xy=torch.stack([xx,yy]).float().flatten(1).expand(n,-1,-1)
    J=warp(xy,ref[:,9]*2,ks)
    quality=ref[:,13]*(ref[:,9]>.11)*(ref[:,9]<1.49)*(ref[:,7].clamp(0,.35)/.35)
    quality=quality/(1+((ref[:,6]+ref[:,10]*.06)/.12).square())
    inside=((xx>3)&(yy>3)&(xx<w-4)&(yy<h-4))
    quality=quality*inside
    rgb=ref[:,:3]
    # Correct only the global additive illumination offset for the registration loss.
    bias=((src-rgb)*quality[:,None]).sum((2,3),keepdim=True)/quality.sum((1,2)).clamp_min(1)[:,None,None,None]
    fixed=feat((rgb+bias.clamp(-.08,.08)).clamp(0,1),descriptor,mode)
    moving=feat(src,descriptor,mode)
    p=src.new_zeros(n,6)
    unit=src.new_tensor([w,h])
    M=torch.eye(6,device=src.device)
    start=None
    prev=None
    for k in (*schedule,0):
        level=k if k else schedule[0]
        if level!=prev:
            f=blur(fixed,level)
            v=blur(moving,level)
            dx=F.pad((v[:,:,:,2:]-v[:,:,:,:-2])*.5,(1,1))
            dy=F.pad((v[:,:,2:]-v[:,:,:-2])*.5,(0,0,1,1))
            pack=torch.cat([v,dx,dy],1)
            prev=level
        delta=torch.einsum('bnik,bk->bni',J,p)
        grid=(xy.transpose(1,2)+delta+.5)*2/unit-1
        inp,gx,gy=F.grid_sample(pack,grid.reshape(n,h,w,2),align_corners=False,padding_mode='border').chunk(3,1)
        diff=inp-f
        cost=diff.square().mean(1)
        score=(quality*cost.clamp_max(.025)).sum((1,2))/quality.sum((1,2)).clamp_min(1)
        if start is None:start=score
        if not k:break
        robust=(quality/(1+cost/(.07+.005*k)**2)).flatten(1)
        # Reduce channels analytically before forming the 6 x 6 normal equation.
        prod=lambda a,b:(a*b).mean(1).flatten(1)*robust
        uv=prod(gx,gy)
        H=torch.stack([prod(gx,gx),uv,uv,prod(gy,gy)],2).unflatten(-1,(2,2))
        g=torch.stack([prod(gx,diff),prod(gy,diff)],2)
        A=J.reshape(n,-1,6).transpose(1,2)
        normal=A@(H@J).reshape(n,-1,6)
        grad=(A@g.reshape(n,-1,1))[:,:,0]
        step=torch.linalg.solve(normal+damping*M,-grad-damping*p)
        step=step/((step.abs().amax(1,keepdim=True)/.014).clamp_min(1))
        p=(p+step*.87).clamp(-.045,.045)
    gain=1-score/start.clamp_min(1e-7)
    rms=delta.square().sum(2).mean(1).sqrt()
    valid=(quality.mean((1,2))>.025)&torch.isfinite(p).all(1)&(gain>0)&(rms<5)
    return torch.where(valid[:,None],p,0.),torch.stack([start,score,gain,rms,valid.float()],1)

def move(loc,p):
    R=exp_rotation(p[:,:3])
    out=loc.clone()
    out[:,:3]=R@loc[:,:3]
    out[:,:3,3]+=p[:,3:]
    return out
