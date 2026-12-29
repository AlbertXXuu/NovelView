"""Fit continuous 3D Gaussian means, factors, opacities, colours and camera residuals jointly."""
from .data import *
from novel_view.p12.gauss12 import splat
from novel_view.p12.direct import move
from torch.nn import functional as F
from torch import nn
import math
def frames():
    from novel_view.p12.scene_memory import SceneMemory
    mem=SceneMemory(load("memory",WEIGHTS),calibrated=True)
    other=load("online",WEIGHTS)["extra"]
    rgb,z,K,T=[torch.cat([getattr(mem,k),other[k].to(getattr(mem,k))]).cuda().float() for k in ("rgb","z","K","T")]
    assert len(rgb)==209 and (K==K[0]).all()
    return rgb/255,z,K,torch.linalg.inv(T),mem.bearing.cuda()
def init(rgb,z,K,cam,rays,voxel):
    T=torch.linalg.inv(cam)
    xyz=(rays*z.flatten(1)[:,:,None])@T[:,:3,:3].transpose(1,2)+T[:,None,:3,3]
    good=(z>.15)&(z<5.)
    data=torch.cat([xyz.view(*z.shape,3)[good],rgb.permute(0,2,3,1)[good],z[good][:,None]],1)
    x,y,t=(data[:,:3]/voxel).round().long().unbind(1)
    key=(x*8192+y)*8192+t
    ids,ix,cnt=torch.unique(key,return_counts=True,return_inverse=True)
    val=data.new_zeros(len(ids),7).index_add_(0,ix,data)/cnt[:,None]
    keep=cnt>=2
    xyz,c,d=val[keep].split([3,3,1],1)
    rad=(.0032+.0016*d).clamp(.0038,.009)
    alpha=(cnt[keep].float()/10).clamp(.18,.86)
    return xyz,c,rad,torch.logit(alpha)
class Field(nn.Module):
    def __init__(self,base,cam):
        super().__init__()
        self.base=base
        self.cam=cam
        self.raw=nn.Parameter(torch.zeros(len(base[0]),13,device='cuda'))
        self.poses=nn.Parameter(torch.zeros(len(cam),9,device='cuda'))
    def field(self):
        xyz,c,r,a=self.base
        d,t,s,g,o=self.raw.split([3,3,3,3,1],1)
        scale=r*(.25+1.5*s.sigmoid())
        l=scale.diag_embed()
        k,m,n=(g.tanh()*r*.66).unbind(1)
        l[:,0,1]=k;l[:,0,2]=m;l[:,1,2]=n
        return (xyz+.018*d.tanh(),l,(a+o[:,0]*2.).sigmoid(),(c+.44*t.tanh()).clamp(0,1))
    def forward(self,i,K):
        p=self.poses[i:i+1].tanh()
        cam=move(self.cam[i:i+1],p[:,:6]*.028)
        image=splat(self.field(),cam[0],K,120,160)
        return image[:3]+.085*p[0,6:,None,None],image[3],image[4]
def metric(z,y):
    a,b,c,d,e=F.avg_pool2d(torch.cat([z,y,z*z,y*y,z*y]),5,1,2,count_include_pad=False).chunk(5)
    return 1-(2*a*b+.0001)*(2*(e-a*b)+.0009)/((a*a+b*b+.0001)*(c+d-a*a-b*b+.0009))
def savefield(m,name):
    st=[q.detach().cpu() for q in m.field()]
    assert all(torch.isfinite(v).all() for v in st)
    return store(name,st,CACHE)
def main():
    torch.set_num_threads(3);torch.manual_seed(23112)
    start=time.monotonic()
    rgb,z,K,cam,rays=frames()
    base=init(rgb,z,K,cam,rays,.011)
    model=Field(base,cam)
    stable='stable' in sys.argv
    prefix='stable' if stable else ''
    log=dict(start=now(),frames=len(z),primitives=len(base[0]),parameters=sum(p.numel() for p in model.parameters()),
        voxel=.011,device=torch.cuda.get_device_name(),metrics=[],hashes={'init':savefield(model,prefix+'init')})
    print(log,flush=True)
    opt=torch.optim.Adam([dict(params=[model.raw],lr=.014 if stable else .052),dict(params=[model.poses],lr=.0011 if stable else .055)],fused=True)
    epochs=12
    for ep in range(epochs):
        stats=[]
        for i in torch.randperm(len(z)).tolist():
            opt.zero_grad(set_to_none=True)
            col,d,m=model(i,K[i])
            mask=(m.detach()>.12).float()
            depth=((z[i]>.15)&(z[i]<5.)).float()*mask
            error=(col-rgb[i])*mask
            mse=error.square().sum()/(3*mask.sum())
            ssim=(metric(col*mask,rgb[i]*mask)*mask).mean()
            dz=((d-z[i])*depth).abs()
            geom=(.055*torch.log1p((dz/.055).square())).mean()
            reg=model.raw.square().mean()*.00035+model.poses[i].square().mean()*.002
            cov=(((.42-m).relu())*(z[i]>.15)).mean()
            loss=(error.square()+.0001).sqrt().mean()+mse*1.4+.095*ssim+.24*geom+.04*cov+reg
            loss.backward()
            opt.step()
            stats.append(torch.stack([loss,mse,ssim,geom,mask.mean()]).detach())
        for g in opt.param_groups:g['lr']*=.78 if ep>=5 else .956
        loss,mse,ssim,geo,covered=torch.stack(stats).mean(0).tolist()
        info=dict(epoch=ep+1,sec=round(time.monotonic()-start,1),loss=loss,supported_db=-10*math.log10(mse),dssim5=ssim,geo=geo,covered=covered)
        print(info,flush=True);log['metrics'].append(info)
        if ep+1 in [3,7,epochs]:
            tag=prefix+'field'+str(ep+1)
            log['hashes'][tag]=savefield(model,tag)
    log['end']=now()
    log['calibration']=store(prefix+'poses',model.poses.detach().cpu(),CACHE)
    save(log,prefix+'fit.json')
if __name__=='__main__':main()
