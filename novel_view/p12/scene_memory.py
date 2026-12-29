"""Registration of a single input to RGB-D keyframes from the training split.
All matches, geometry and verification are computed from the source only.
"""
import torch
from torch import nn
from torch.nn import functional as F


def pixel_grid(x):
    h,w=x.shape[-2:]
    y,z=torch.meshgrid(torch.arange(h,device=x.device),torch.arange(w,device=x.device),indexing='ij')
    return torch.stack((z,y),-1).reshape(-1,2).to(x)


def rays(cam,uv):
    return F.pad(uv,(0,1),value=1.) @ torch.linalg.inv(cam).transpose(-1,-2)


def features(rgb,n):
    # Multi-scale cell histograms at the strongest corners. Each cell also
    # carries contrast-normalised chroma, useful on repetitive indoor edges.
    gray=rgb[:,0:1]*.299+rgb[:,1:2]*.587+rgb[:,2:]*.114
    dx=F.pad(gray[:,:,:,2:]-gray[:,:,:,:-2],(1,1))
    dy=F.pad(gray[:,:,2:]-gray[:,:,:-2],(0,0,1,1))
    a,b,c=F.avg_pool2d(torch.cat([dx*dx,dy*dy,dx*dy],1),5,1,2).unbind(1)
    response=(a*b-c.square()-.04*(a+b).square()).clamp_min(0)
    peaks=F.max_pool2d(response,5,1,2)
    response=torch.where(peaks==response,response,.0001*response)
    response[:,:5]=0
    response[:,-5:]=0
    response[:,:,:5]=0
    response[:,:,-5:]=0
    ids=response.flatten(1).topk(n).indices
    uv=pixel_grid(rgb)[ids]
    u=torch.cat([dx,dy,.7071*(dx+dy),.7071*(dx-dy)],1)
    bins=torch.cat([u,-u],1).relu()
    bins=(bins-.7*(dx.square()+dy.square()).sqrt()).relu()
    inputs=torch.cat([bins,rgb],1)
    desc=[]
    for step in (3,5):
        offset=(torch.arange(4,dtype=rgb.dtype)-1.5)*step
        cells=torch.cartesian_prod(offset,offset)
        xy=uv[:,:,None,:]+cells
        scale=cpu_tensor(rgb,[rgb.shape[-1],rgb.shape[-2]])
        grid=(xy+.5)*2/scale-1
        pooled=F.avg_pool2d(inputs,2*step-1,1,step-1,count_include_pad=False)
        patch=F.grid_sample(pooled,grid,padding_mode='border',align_corners=False).permute(0,2,1,3)
        d=F.normalize(patch[:,:,:8].flatten(2),dim=2).clamp_max(.23)
        col=patch[:,:,8:]
        centered=col-col.mean(-1,keepdim=True)
        desc.extend([F.normalize(d,dim=2),.62*F.normalize(centered.flatten(2),dim=2),
                     .22*F.normalize(col.mean(-1),dim=2)])
    return uv,F.normalize(torch.cat(desc,2),dim=2)


def cpu_tensor(image,values):
    return image.new_tensor(values)


def triples(world,pix,cam,samples):
    # Use three bearing vectors and the three observed interpoint distances.
    # Newton updates recover positive distances along the rays. The resulting
    # triangle frames give rigid pose hypotheses, verified against all matches.
    x=world[samples]
    u=F.normalize(rays(cam,pix[samples]),dim=-1)
    lengths=(x-x.roll(-1,1)).norm(dim=2)
    chords=(u-u.roll(-1,1)).norm(dim=2)
    good=(chords.min(1).values>.10)&(lengths.min(1).values>.05)
    x,u,lengths,chords=[v[good] for v in (x,u,lengths,chords)]
    if not len(x):
        return None
    cosine=(u*u.roll(-1,1)).sum(2)
    radii=(lengths/chords).median(1,keepdim=True).values.expand(-1,3).clamp(.25,6)
    for i in range(8):
        r=radii.roll(-1,1)
        f=.5*(radii.square()+r.square()-2*radii*r*cosine-lengths.square())
        a=radii-r*cosine
        b=r-radii*cosine
        det=a.prod(1,keepdim=True)+b.prod(1,keepdim=True)
        delta=(f*a.roll(1,1)*a.roll(-1,1)-b*f.roll(-1,1)*a.roll(1,1)+b*b.roll(-1,1)*f.roll(1,1))
        radii=(radii-(delta/torch.where(det.abs()<1e-9,torch.ones_like(det),det)).clamp(-.4,.4)).clamp(.15,9)
    y=u*radii[:,:,None]
    def frame(points):
        v=F.normalize(points[:,1]-points[:,0],dim=1)
        w=F.normalize(torch.linalg.cross(v,points[:,2]-points[:,0]),dim=1)
        return torch.stack([v,torch.linalg.cross(w,v),w],2)
    rot=frame(y)@frame(x).transpose(1,2)
    t=(y-x@rot.transpose(1,2)).mean(1)
    return torch.cat([rot,t[:,:,None]],2)


def cross(x):
    a,b,c=x.unbind(-1)
    z=torch.zeros_like(a)
    return torch.stack([z,-c,b,c,z,-a,-b,a,z],-1).unflatten(-1,(3,3))


def errors(mat,world,pixels,cam):
    xyz=world@mat[:,:,:3].transpose(1,2)+mat[:,:,3].unsqueeze(1)
    v=xyz@cam.T
    err=v[:,:,:2]/v[:,:,2:].clamp_min(.1)-pixels
    return xyz,err,err.square().sum(-1)


def refine(P,world,pixels,cam,quality):
    # Reweighted reprojection least squares in the source camera.
    P=P.double()
    cam=cam.double()
    for width in [6.,4.,3.,2.5,2.,1.8,1.6,1.4]:
        xyz,err,dist=errors(P,world.double(),pixels.double(),cam)
        z=xyz[:,:,2:].clamp_min(.1)
        weight=quality*(xyz[:,:,2]>.1)/(1+dist/width**2)**2
        mat=torch.cat([torch.eye(2,dtype=P.dtype).expand(*xyz.shape[:2],2,2),(-xyz[:,:,:2]/z).unsqueeze(3)],3)
        proj=mat*cam.diag()[:2,None]/z.unsqueeze(3)
        J=torch.cat([-proj@cross(xyz),proj],3).reshape(len(P),-1,6)
        JT=(J*weight.repeat_interleave(2,dim=1).unsqueeze(-1)).transpose(1,2)
        change=torch.linalg.solve(JT@J+.1*torch.eye(6,dtype=P.dtype),-JT@err.reshape(len(P),-1,1))
        r=torch.matrix_exp(cross(change[:,:3,0].clamp(-.2,.2)))
        P=r@P
        P[:,:,3:]+=change[:,3:].clamp(-.2,.2)
    return P.float()


def estimate(world,pixels,quality,cam):
    n=len(world)
    if n<18:return None
    rng=torch.Generator().manual_seed(934)
    # Prioritise distinct landmarks; duplicates cannot count as independent support.
    picks=torch.cat([torch.randint(min(m,n),(1200,3),generator=rng) for m in (36,100,300)])
    poses=triples(world,pixels,cam,picks)
    if poses is None or len(poses)<8:return None
    parts=[]
    for block in poses.split(192):
        xyz,_,sq=errors(block,world,pixels,cam)
        parts.append(((1-sq/16).relu()*quality*(xyz[:,:,2]>.1)).sum(1))
    score=torch.cat(parts)
    best=poses[score.topk(8).indices]
    best=refine(best,world,pixels,cam,quality)
    xyz,err,sq=errors(best,world,pixels,cam)
    i=(((1-sq/9).relu()*quality*(xyz[:,:,2]>.1)).sum(1)).argmax()
    keep=(sq[i]<2.5**2)&(xyz[i,:,2]>.1)
    if int(keep.sum())<6:return None
    M=torch.eye(4)
    M[:3]=best[i]
    return M,int(keep.sum()),float(pixels[keep].std(0).prod().sqrt()),float(sq[i,keep].median().sqrt())


def distort(u):
    # Freiburg 1 RGB calibration, TUM RGB-D file formats, Brown-Conrady order.
    x,y=u.unbind(-1)
    r=(x*x+y*y).clamp_max(.92)
    scale=1+r*(.2624+r*(-.9531+1.1633*r))
    return torch.stack((x*scale-.0108*x*y+.0026*(r+2*x*x),
                        y*scale-.0054*(r+2*y*y)+.0052*x*y),-1)


def true_ray(normalized):
    target=(normalized*525+normalized.new_tensor([.9,-15.8]))/normalized.new_tensor([517.3,516.5])
    u=target
    for _ in range(5):
        u=u+(target-distort(u))
    return F.pad(u,(0,1),value=1.)


def pixel(cam,xyz,calibrated):
    z=xyz[...,2:].clamp_min(.1)
    if not calibrated:
        return (xyz@cam.T)[...,:2]/z
    xy=distort(xyz[...,:2]/z)
    original=(xy*xy.new_tensor([517.3,516.5])-xy.new_tensor([.9,-15.8]))/525
    return original@cam[:2,:2].T+cam[:2,2]


class SceneMemory(nn.Module):
    def __init__(self,state,calibrated=False,views=32):
        super().__init__()
        self.calibrated=calibrated
        self.views=views
        for k,v in state.items():
            self.register_buffer(k,v.float() if v.is_floating_point() else v)
        if calibrated:
            xyz=(self.world-self.T[:,None,:3,3])@self.T[:,:3,:3]
            points=true_ray(xyz[:,:,:2]/xyz[:,:,2:].clamp_min(.1))*xyz[:,:,2:]
            self.world=points@self.T[:,:3,:3].transpose(1,2)+self.T[:,None,:3,3]
            self.register_buffer('bearing',true_ray(rays(self.K[0],pixel_grid(self.rgb.float()))[:,:2]))

    def locate(self,src,ks,allowed=None):
        uv,keys=features(src[None],360)
        uv=uv[0]
        sim=self.keys@keys[0].T
        sim[self.invalid.bool()]=-1
        if allowed is not None:
            sim[~allowed]=-1
        mx,pos=sim.max(2)
        mutual=sim.argmax(1).gather(1,pos)==torch.arange(len(self.keys[0]))
        merit=(mx-.68).relu().square()*mutual
        refs=merit.sum(1).topk(14).indices
        i,j=torch.where(mutual[refs]&(mx[refs]>.705))
        frame=refs[i]
        q=pos[frame,j]
        w=merit[frame,j]
        # Deduplicate source keypoints before fitting.
        peak=torch.zeros(len(uv)).scatter_reduce_(0,q,w,reduce='amax')
        rank=torch.where(w==peak[q])[0]
        top=rank[w[rank].argsort(descending=True)[:240]]
        observed=uv[q[top]]
        if self.calibrated:
            observed=(true_ray(rays(ks,observed)[:,:2])@ks.T)[:,:2]
        return estimate(self.world[frame[top],j[top]],observed,(.4+10*w[top]),ks)

    def draw(self,src,ks,kt,pose,result,allowed=None,views=None,probe=False):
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
        near=order.gather(0,((num*3)//10)[None])[0]
        lo=order.gather(0,(num//8)[None])[0]
        hi=order.gather(0,((num*3)//4)[None])[0]
        # Background pixels receive lower weights at a depth discontinuity.
        diff=(d-near[idx]).abs()
        weights=visible.float()/(1+(diff/(.026+.025*d.abs())).square())
        weights*=torch.exp(1.8*(merit[subset,None]-merit.max())-1.6*(uv-center).square().sum(2))
        values=self.rgb[subset].flatten(2).transpose(1,2).float()/255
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
