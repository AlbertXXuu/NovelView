"""Local consensus after pose correction. Same features as the frozen scene renderer."""
import torch
from torch.nn import functional as F
from .scene_memory import pixel_grid,rays,pixel,true_ray
def draw(self,profile,src,ks,kt,pose,result,allowed=None,views=None,probe=False):
    if views is None:views=self.views
    if result is None:return None
    loc,n,spread,err,_=(*result[:4],None)
    if probe:
        if n<10 or spread<8 or err>1.45:return None
    elif n<25 or spread<9 or err>1.7:return None
    target=pose@loc
    h,w=src.shape[-2:]
    p=h*w
    grid=pixel_grid(src)
    relative=target@self.T
    dist=relative[:,:3,3].norm(dim=1)
    similarity=relative[:,2,2]
    merit=similarity-1.02*dist
    if allowed is not None:
        merit[~allowed]=-100
    subset=merit.topk(views).indices
    # Pick neighbouring training views from a range of camera positions.
    z=self.z[subset].flatten(1)
    cam=relative[subset]
    ref=self.bearing if self.calibrated else rays(self.K[subset],grid)
    xyz=ref*z.unsqueeze(-1)
    target_xyz=xyz@cam[:,:3,:3].transpose(1,2)+cam[:,None,:3,3]
    d=target_xyz[:,:,2]
    uv=pixel(kt,target_xyz,self.calibrated)
    center=uv.round()
    x,y=center.long().unbind(-1)
    ok=(x>=0)&(x<w)&(y>=0)&(y<h)&(d>.12)&(d<6)&(z>.12)&(z<5)
    idx=(x+w*y).clamp(0,p-1)
    # Z-buffer per keyframe, followed by a cross-keyframe surface consensus.
    buf=torch.full_like(z,10.).scatter_reduce_(1,idx,torch.where(ok,d,10.),reduce='amin')
    visible=ok & (d<=buf.gather(1,idx)+.035)
    num=(buf<9).sum(0)
    order=buf.sort(0).values
    q,angular,spatial,scale,check=profile
    near=order.gather(0,((num*q).long())[None])[0]
    lo=order.gather(0,(num//8)[None])[0]
    hi=order.gather(0,((num*3)//4)[None])[0]
    # Background pixels receive lower weights at a depth discontinuity.
    diff=(d-near[idx]).abs()
    weights=visible.float()/(1+(diff/(scale*(.026+.025*d.abs()))).square())
    weights*=torch.exp(angular*(merit[subset,None]-merit.max())-spatial*(uv-center).square().sum(2))
    values=self.rgb[subset].flatten(2).transpose(1,2).float()/255
    if check:
        # Test the colour attached to a reference observation against the actual input.
        # Far outside the visible source, keep the unconditioned reference weight.
        source_xyz=(target_xyz-pose[None,None,:3,3])@pose[:3,:3]
        source_uv=pixel(ks,source_xyz,self.calibrated)
        obs=F.grid_sample(src[None],((source_uv+.5)*2/src.new_tensor([w,h])-1)[None],padding_mode='border',align_corners=False)[0].permute(1,2,0)
        active=((source_uv>=0)&(source_uv<=src.new_tensor([w-1,h-1]))).all(-1)&(source_xyz[:,:,2]>.12)
        error=(obs-values).square().mean(2)
        weights*=torch.where(active,(1+check*error).reciprocal()*.9+.1,1.)
    fields=torch.cat([values,values.square(),d[:,:,None],torch.ones_like(d[:,:,None])],2)
    sums=torch.zeros(p,8).index_add_(0,idx.flatten(),(fields*weights[:,:,None]).reshape(-1,8))
    strength=sums[:,-1:]
    stats=sums[:,:-1]/strength.clamp_min(.00001)
    color=stats[:,:3]
    sigma=(stats[:,3:6]-color.square()).clamp_min(0).mean(1,keepdim=True).sqrt()
    # Inverse sampling of the actual input under the estimated target depth.
    zt=stats[:,6:7]
    target_rays=rays(kt,grid)
    if self.calibrated:
        target_rays=true_ray(target_rays[:,:2])
    inverse=(target_rays*zt-pose[:3,3])@pose[:3,:3]
    coords=pixel(ks,inverse,self.calibrated)
    inside=((coords>=0)&(coords<=src.new_tensor([w-1,h-1]))).all(1,keepdim=True)&(inverse[:,2:]>.1)
    normalized=(coords+.5)*2/src.new_tensor([w,h])-1
    original=F.grid_sample(src[None],normalized.reshape(1,h,w,2),align_corners=False,
                           padding_mode='border')[0].reshape(3,-1).T
    # Flag target points hidden behind other surfaces in the input.
    a,b=coords.round().long().unbind(1)
    j=(a+w*b).clamp(0,p-1)
    back=torch.full((p,),10.).scatter_reduce_(0,j,torch.where(inside[:,0],inverse[:,2],10.),reduce='amin')
    delta=(inverse[:,2]-back[j]).clamp(0,1)
    support=(strength>.01).float()
    constants=color.new_tensor([min(n/130,1.),spread/36.,err/2.]).expand(p,3)
    extras=torch.cat([color,original,sigma,strength.clamp_max(10)/10,(num.float()/views)[:,None],
                      zt.clamp_max(3)/2,(hi-lo).clamp(0,1)[:,None],inside.float(),delta[:,None],
                      support,constants],1)
    return extras.T.reshape(-1,h,w)
