"""RGB-D Gaussian field. Ellipsoids are continuous in metres, with a soft visibility sum."""
import torch
from torch import nn
from torch.nn import functional as F

def project(K,q):
    x,y=(q[:,:2]/q[:,2:].clamp_min(.1)).unbind(1)
    r=(x*x+y*y).clamp_max(.92)
    s=1+r*(.2624+r*(-.9531+1.1633*r))
    d=torch.stack([x*s-.0108*x*y+.0026*(r+2*x*x),y*s-.0054*(r+2*y*y)+.0052*x*y],1)
    # Freiburg RGB calibration, after rescaling to the supplied intrinsics.
    f=q.new_tensor([517.3/525,516.5/525])
    xy=(d*f-q.new_tensor([.9/525,-15.8/525]))@K[:2,:2].T+K[:2,2]
    return xy

def splat(field,cam,K,h,w):
    xyz,L,opacity,rgb=field
    R=cam[:3,:3]
    t=xyz@R.T+cam[:3,3]
    with torch.no_grad():
        z=t[:,2]
        sel=torch.where((z>.15)&(t[:,0].abs()<z*.83)&(t[:,1].abs()<z*.7))[0]
    uv=project(K,t[sel])
    with torch.no_grad():
        valid=((uv[:,0]>-1.5)&(uv[:,0]<w+.5)&(uv[:,1]>-1.5)&(uv[:,1]<h+.5)).nonzero().flatten()
    ids=sel[valid]
    uv=uv[valid]
    q=t[ids]
    z=q[:,2]
    # Perspective linearization of the factor L, Cov_world=L L^T.
    A=(L[ids].reshape(-1,3)@R.T).reshape(-1,3,3)
    J=(A[:,:,:2]-A[:,:,2:]*(q[:,:2]/z[:,None])[:,None,:])@K[:2,:2].T/z[:,None,None]
    j,k=J.unbind(2)
    a=j.square().sum(1)+.082
    b=(j*k).sum(1)
    c=k.square().sum(1)+.082
    det=(a*c-b*b).clamp_min(1.e-5)
    off=uv.new_tensor([[-1,-1],[0,-1],[1,-1],[-1,0],[0,0],[1,0],[-1,1],[0,1],[1,1]])
    center=uv.detach().round()[:,None]+off[None]
    dx,dy=(center-uv[:,None]).unbind(2)
    e=(c[:,None]*dx.square()-2*b[:,None]*dx*dy+a[:,None]*dy.square())/det[:,None]
    x,y=center.long().unbind(2)
    idx=(x+y*w).clamp(0,h*w-1)
    ok=(x>=0)&(x<w)&(y>=0)&(y<h)
    alpha=(-.5*e).exp()*opacity[ids,None]*ok
    # Front surface, with low-support tails excluded from occlusion.
    with torch.no_grad():
        near=z.new_full((h*w,),8.).scatter_reduce_(0,idx.flatten(),
            torch.where(alpha>.125,z[:,None],8.).flatten(),reduce='amin')
        front=near[idx]
        front=torch.where(front<7,front,z[:,None])
    gap=(z[:,None]-front).relu()/(.021+.017*z[:,None])
    weight=alpha/(1+gap.square()*1.45)
    values=torch.cat([rgb[ids],z[:,None],torch.ones_like(z[:,None])],1)
    sums=z.new_zeros(h*w,5).index_add_(0,idx.flatten(),(values[:,None,:]*weight[:,:,None]).reshape(-1,5))
    density=sums[:,4:]
    image=torch.cat([sums[:,:4]/density.clamp_min(.0001),density],1)
    return image.T.reshape(5,h,w)
