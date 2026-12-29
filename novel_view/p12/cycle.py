"""Differentiable colour checks with a front surface depth test. No target view or target depth."""
import torch
from torch import nn
from torch.nn import functional as F

def pool(t):return F.avg_pool2d(t,4,4)

def sample(field,pixels):
    n,c,h,w=field.shape
    grid=((pixels+.5)*pixels.new_tensor([2/w,2/h])[None,:,None]-1).transpose(1,2)
    return F.grid_sample(field,grid.reshape(n,h,w,2),align_corners=False,padding_mode='border').reshape(n,c,-1)

def mac_net():
    return nn.Sequential(nn.Conv2d(12,12,3,padding=1),nn.SiLU(),
                         nn.Conv2d(12,12,3,padding=1),nn.SiLU(),nn.Conv2d(12,1,1))

def project_cycle(src,depth,ks,kt,pose,bank):
    n,_,h,w=src.shape
    count=h*w
    yy,xx=torch.meshgrid(torch.arange(h,device=src.device),torch.arange(w,device=src.device),indexing='ij')
    pix=torch.stack([xx,yy,torch.ones_like(xx)]).reshape(1,3,count).to(src).expand(n,3,count)
    z=depth.reshape(n,1,count).float()
    rot,t=pose[:,:3,:3],pose[:,:3,3:]
    def xy(x):
        return x[:,:2]/x[:,2:].clamp_min(.05)
    def inside(q):
        return ((q[:,:1]>=-.001)&(q[:,:1]<=w-1+.001)&(q[:,1:]>=-.001)&(q[:,1:]<=h-1+.001))
    # Forward project, then resolve the closest target surface separately for each neighbour.
    pts=rot@(torch.linalg.solve(ks,pix)*z)+t
    proj=xy(kt@pts)
    tz=pts[:,2:]
    uv=proj.floor().long()
    u,v=uv.unbind(1)
    x=torch.stack([u,u+1,u,u+1],1)
    y=torch.stack([v,v,v+1,v+1],1)
    idx=(x+y*w).clamp(0,count-1)
    valid=(z>.05)&(tz>.05)&(x>=0)&(x<w)&(y>=0)&(y<h)
    area=((1-(x-proj[:,:1]).abs())*(1-(y-proj[:,1:]).abs())).clamp(0,1)*valid
    index=idx.flatten(1)
    def accumulate(v):
        return z.new_zeros(n,count).scatter_add_(1,index,v.flatten(1)).unsqueeze(1)
    nearest=z.new_full((n,count),1e3).scatter_reduce_(1,index,torch.where(area>.018,tz,1000.).flatten(1),reduce='amin')
    visible=tz<=nearest.gather(1,index).reshape_as(area)+.015+.024*tz
    a=area*visible
    support=accumulate(a)
    smooth=a/(support.gather(2,index[:,None]).reshape_as(a)+1e-6)
    # Interpolate inverse depth at the target, not the nearest source pixel address.
    td=accumulate(smooth/tz.clamp_min(.05)).clamp_min(.025).reciprocal()
    td=torch.where(support>.01,td,torch.ones_like(td))
    tgt= torch.linalg.solve(kt,pix)*td
    home=rot.transpose(1,2)@(tgt-t)
    back=xy(ks@home)
    zs=sample(z.reshape(n,1,h,w),back)
    src_xyz=torch.linalg.solve(ks,torch.cat([back,pix[:,2:]],1))*zs
    end=rot@src_xyz+t
    drift=(xy(kt@end)-pix[:,:2]).norm(dim=1,keepdim=True)
    rel=(home[:,2:]-zs).abs()/(.05+zs.abs())
    ok=inside(back)&(home[:,2:]>.05)&(end[:,2:]>.05)&(zs>.05)&(support>.06)&(rel<.14)&(drift<2.)
    certainty=ok.float()*support.clamp_max(1)/(1+(drift/.75)**2+(rel/.045)**2)
    rgb=sample(src,back)
    # Independently return the three predicted target images to the source raster.
    # A source point hidden in the target does not receive a vote.
    returning=sample(bank.flatten(1,2),proj).view(n,3,3,count)
    residual=(returning-src.reshape(n,1,3,count)).abs().mean(2)
    distance=(tz-sample(td.view(n,1,h,w),proj)).abs()/(tz.abs()+.05)
    confident=(inside(proj)&(distance<.12)&(tz>.05)&(z>.05)).float()/(1+(distance/.05)**2)
    conf=sample(confident.reshape(n,1,h,w),back)
    penalty=sample((residual*confident).reshape(n,3,h,w),back)*certainty
    def image(v):return v.reshape(n,-1,h,w)
    color=image(rgb)
    mask=image(certainty)
    cost=(bank-color[:,None]).abs().mean(2)*mask
    return color,mask,cost,image(penalty),image(drift.clamp_max(3)),image(rel.clamp_max(.5)),image(conf),image(td)

def mac_compare(net,bank,mask,cost):
    n=bank.shape[0]
    base=bank[:,0].repeat(2,1,1,1)
    alt=torch.cat([bank[:,1],bank[:,2]])
    evidence=torch.cat([torch.cat([cost[:,:1],cost[:,j:j+1],mask],1) for j in [1,2]])
    x=torch.cat([(base-.45)*3,(alt-.45)*3,(alt-base)*10,8*evidence[:,:2],evidence[:,2:]],1)
    a,b=net(x.clamp(-4,4)).split(n)
    return pool(torch.cat([a,b],1)).clamp(-7,7)

def summarize(bank,measure):
    color,mask,cost,penalty,drift,rel,conf,depth=measure
    def scalar(x):return x.mean(1,True)
    signals=[mask,conf,drift*.7,rel*10,depth.clamp_max(5)*.5,cost*8,penalty*8,
             (cost[:,:1]-cost[:,1:])*25,(penalty[:,:1]-penalty[:,1:])*40]
    for alt in (1,2):
        offset=bank[:,alt]-bank[:,0]
        diff=color-bank[:,0]
        corr=scalar(offset*diff)/(.0002+scalar(offset.square()).sqrt()*scalar(diff.square()).sqrt())
        signals.extend([mask*corr,mask*scalar(offset*diff)*150,mask*scalar(offset.square())*100])
    return pool(torch.cat(signals,1).clamp(-4,4))
