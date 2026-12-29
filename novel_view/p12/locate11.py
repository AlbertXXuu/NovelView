"""Try independent camera hypotheses; verify against the observed RGB view before using the training map."""
import torch,math
from torch.nn import functional as F
from .scene_memory import features,estimate,true_ray,rays,pixel_grid
from .rescue import evidence,target_ok
from .polish import polish

ANGLES=[(0.,1.),(18.,1.),(-18.,1.),(36.,1.),(-36.,1.),(0.,.75),(0.,1.35),(23.,.76),(-23.,.76),(24.,1.31),(-24.,1.31)]
def queries(src,ks,hyp):
    h,w=src.shape[-2:]
    center=src.new_tensor([w-1,h-1])*.5
    matrices=[]
    for angle,scale in hyp:
        r=math.radians(angle)
        c=math.cos(r)*scale;s=math.sin(r)*scale
        matrices.append([[c,s],[-s,c]])
    R=src.new_tensor(matrices)
    uv=(pixel_grid(src)-center)@R+center
    grid=((uv+.5)/src.new_tensor([w,h])*2-1).view(-1,h,w,2)
    images=F.grid_sample(src[None].expand(len(hyp),-1,-1,-1),grid,padding_mode='border',align_corners=False)
    pix,keys=features(images,420)
    orig=(pix-center)@R+center
    valid=((orig>=4)&(orig<=src.new_tensor([w-5,h-5]))).all(-1)
    obs=(true_ray(rays(ks,orig)[:,:,:2])@ks.T)[:,:,:2]
    return obs,keys,valid
def votes(mem,pix,q,valid,ks,bank=None):
    desc=mem.keys if bank is None else bank
    sim=desc@q.to(desc).T
    sim.masked_fill_(mem.invalid.to(sim.device).bool()[:,:,None],-1)
    sim.masked_fill_((~valid).to(sim.device)[None,None,:],-1)
    mx,pos=sim.max(2)
    mutual=sim.argmax(1).gather(1,pos)==torch.arange(mx.shape[1],device=mx.device)
    mx,pos,mutual=[v.cpu() for v in (mx,pos,mutual)]
    merit=(mx-.69).relu().square()*mutual
    order=merit.sum(1).argsort(descending=True)
    def trial(refs):
        i,j=torch.where(mutual[refs]&(mx[refs]>.71))
        frame=refs[i];point=pos[frame,j];w=merit[frame,j]
        peak=torch.zeros(len(pix)).scatter_reduce_(0,point,w,reduce='amax')
        ids=torch.where(w==peak[point])[0]
        keep=ids[w[ids].argsort(descending=True)[:220]]
        return estimate(mem.world[frame[keep],j[keep]],pix[point[keep]],.36+10*w[keep],ks)
    return trial(order[:10])
def measure(mem,src,ks,loc):
    if loc is None or loc[1]<10 or loc[2]<8 or loc[3]>1.45:return None
    im=mem.draw(src,ks,ks,torch.eye(4),loc,views=18,probe=True)
    if im is None:return None
    cov,mae,corr=evidence(src,im)
    score=float(corr+.42*cov-1.8*mae)
    return [score,float(cov),float(mae),float(corr)]
def alternatives(mem,src,ks,bank=None):
    pix,allkeys,valid=queries(src,ks,ANGLES)
    trials=[]
    for j,(p,q,v) in enumerate(zip(pix,allkeys,valid)):
        reg=votes(mem,p,q,v,ks,bank)
        stats=measure(mem,src,ks,reg)
        if stats is not None:
            trials.append((stats,j,reg))
    return sorted(trials,key=lambda t:t[0][0],reverse=True)
def choose(mem,src,ks,kt,pose,trials):
    for stats,j,reg in trials[:2]:
        s,c,e,r=stats
        if c<.23 or e>.17 or r<.16 or s<.095:continue
        p=polish(mem,src,ks,reg)
        z=measure(mem,src,ks,p)
        if z is not None and z[0]>s:
            stats=z;reg=p
        ref=mem.draw(src,ks,ks,torch.eye(4),reg,views=48,probe=True)
        cov,mae,corr=evidence(src,ref)
        if not (cov>.32 and mae<.14 and corr>.23):continue
        proj=mem.draw(src,ks,kt,pose,reg,views=105,probe=True)
        if not target_ok(proj):continue
        return proj,reg,stats,j
    return None
