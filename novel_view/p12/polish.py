"""Use a dense, local geometric consensus to test weak poses; no target RGB."""
import torch
from torch.nn import functional as F
from .scene_memory import features,refine,rays,true_ray,errors
from .rescue import evidence,plausible,target_ok

def polish(mem,src,ks,reg):
    if not plausible(reg):return None
    loc=reg[0]
    uv,keys=features(src[None],450)
    pix=(true_ray(rays(ks,uv[0])[:,:2])@ks.T)[:,:2]
    rel=loc@mem.T
    ids=(rel[:,2,2]-rel[:,:3,3].norm(dim=1)).topk(26).indices
    world=mem.world[ids].flatten(0,1)
    descriptors=mem.keys[ids].flatten(0,1)
    valid=~mem.invalid[ids].flatten().bool()
    xyz=world@loc[:3,:3].T+loc[:3,3]
    pt=xyz@ks.T
    xy=pt[:,:2]/pt[:,2:].clamp_min(.1)
    valid=valid&(xyz[:,2]>.1)&(xy[:,0]>-6)&(xy[:,0]<src.shape[-1]+6)&(xy[:,1]>-6)&(xy[:,1]<src.shape[-2]+6)
    if int(valid.sum())<50:return None
    world=world[valid]
    scores=descriptors[valid]@keys[0].T
    q=loc[None,:3].clone()
    for radius in [5.,3.25]:
        xyz=world@q[0,:,:3].T+q[0,:,3]
        pt=xyz@ks.T
        xy=pt[:,:2]/pt[:,2:].clamp_min(.1)
        distance=torch.cdist(xy,pix)
        # One distinct source keypoint and world landmark per vote.
        similarity=scores-.09*(distance/radius).square()
        peak,index=similarity.max(0)
        use=(peak>.725)&(similarity.argmax(1)[index]==torch.arange(len(pix),device=src.device))
        if int(use.sum())<18:return None
        pts=world[index[use]];ref=pix[use]
        q=refine(q,pts,ref,ks,((peak[use]-.68)*4).square())
    _,_,sq=errors(q,pts,ref,ks)
    keep=sq[0]<2.25**2
    if int(keep.sum())<16:return None
    spread=float(ref[keep].std(0).prod().sqrt())
    if spread<9:return None
    result=loc.clone();result[:3]=q[0]
    return result,int(keep.sum()),spread,float(sq[0,keep].median().sqrt())
def select(mem,src,ks,kt,pose,reg,trace=None):
    second=polish(mem,src,ks,reg)
    if second is None:return None
    ref=mem.draw(src,ks,ks,torch.eye(4),second,views=48,probe=True)
    if ref is None:return None
    cov,mae,corr=evidence(src,ref)
    if trace is not None:trace.update(n=second[1],coverage=float(cov),mae=float(mae),corr=float(corr))
    if not (cov>.38 and mae<.15 and corr>.17):return None
    mp=mem.draw(src,ks,kt,pose,second,views=105,probe=True)
    if mp is None or not target_ok(mp):return None
    return mp
