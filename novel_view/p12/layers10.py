"""Project real source RGB and the model's own depth. Separate front and rear surfaces in target coordinates."""
import torch
from torch.nn import functional as F

def average(x,k=3):return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
def layers(source,depth,ks,kt,pose):
    n,_,h,w=source.shape
    device=source.device
    u,v=torch.meshgrid(torch.arange(w,device=device),torch.arange(h,device=device),indexing='xy')
    p=torch.stack([u,v,torch.ones_like(v)],0).to(source).view(1,3,-1).expand(n,3,-1)
    z=depth.float().reshape(n,1,h*w)
    xyz=pose[:,:3,:3]@(torch.linalg.solve(ks,p)*z)+pose[:,:3,3:4]
    tz=xyz[:,2:]
    xy=(kt@xyz)[:,:2]/tz.clamp_min(.05)
    lo=xy.floor().long()
    x=lo[:,0:1]+lo.new_tensor([0,1,0,1]).view(1,4,1)
    y=lo[:,1:]+lo.new_tensor([0,0,1,1]).view(1,4,1)
    valid=(z>.05)&(tz>.05)&(tz<60)&(x>=0)&(x<w)&(y>=0)&(y<h)
    a=((1-(x-xy[:,:1]).abs())*(1-(y-xy[:,1:]).abs())).clamp(0,1)*valid
    index=(x+y*w).clamp(0,h*w-1).flatten(1)
    def band(mode,fill):
        d=tz.new_full((n,h*w),fill).scatter_reduce_(1,index,torch.where(a>.012,tz,fill).flatten(1),reduce=mode)
        return d.view(n,1,h,w)
    first,last=band('amin',100.),band('amax',0.)
    near=-F.max_pool2d(-first,5,1,2)
    far=F.max_pool2d(last,5,1,2)
    gap=((far-near)/(.05+near)).clamp_min(0)
    cut=(near*far).clamp_min(1e-5).sqrt()
    # A depth slope below 4% is one surface; otherwise aggregate two disjoint splats.
    split=torch.where(gap>.04,cut,100.)
    border=split.flatten(1).gather(1,index).reshape_as(a)
    front=tz<=border
    def paint(area):
        weighted=source.flatten(2)[:,:,None]*area[:,None]
        vals=torch.cat([weighted,area[:,None]],1).flatten(2)
        support=source.new_zeros(n,4,h*w).scatter_add_(2,index[:,None].expand(-1,4,-1),vals)
        return support.view(n,4,h,w)
    f,b=paint(a*front),paint(a*(~front))
    # Extend far evidence into disocclusions without borrowing the nearer surface colour.
    def complete(t):
        neighbourhood=average(t,5)
        merged=t+neighbourhood*(.09+(1-t[:,3:].clamp_max(1))*.75)
        valid=merged[:,3:]>.01
        return (merged[:,:3]/merged[:,3:].clamp_min(.01)).clamp(0,1),valid
    cf,vf=complete(f);cb,vb=complete(b)
    overlap=torch.minimum(f[:,3:],b[:,3:]).clamp_max(1)
    hole=(1-(f[:,3:]+b[:,3:]).clamp(0,1))
    edge=(((gap-.035)*5).clamp(0,1)*vb*vf+overlap).clamp(0,1)
    return cf,cb,(gap*2).clamp(0,1),f[:,3:].clamp(0,1),b[:,3:].clamp(0,1),hole,edge,vf,vb

def package(base,transfer,bank,flag,src,z,ks,kt,pose,d):
    cf,cb,gap,nr,fr,hole,edge,vf,vb=layers(src,z,ks,kt,pose)
    ref,mask=d['reference'],d['mask']
    cf=torch.where(vf,cf,base)
    cb=torch.where(vb,cb,base)
    a=(pose[:,:3,:3].diagonal(dim1=1,dim2=2).sum(1)*.5-.5).clamp(-1,1).acos()
    t=pose[:,:3,3].norm(dim=1)
    motion=torch.stack([flag.float().reshape(-1),t*5,a*3.5],1)[:,:,None,None].expand(-1,-1,*src.shape[-2:])
    return torch.cat([base,transfer,ref,mask,cf,cb,gap,nr,fr,hole,edge,motion],1).clamp(0,1)

def parts(v):
    return v.split([3,3,3,1,3,3,1,1,1,1,1,1,2],1)
