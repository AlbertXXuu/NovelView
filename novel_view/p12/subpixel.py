"""Subpixel registration. Match only source and training-map evidence."""
import torch
from torch import nn
import torch.nn.functional as F

def aligner():
    return nn.Sequential(nn.Conv2d(6,12,3,padding=1),nn.SiLU(),nn.Conv2d(12,12,3,padding=1),nn.SiLU(),
                         nn.Conv2d(12,8,3,padding=2,dilation=2),nn.SiLU(),nn.Conv2d(8,2,1))

def grid(like):
    n,_,h,w=like.shape
    y,x=torch.meshgrid(torch.arange(h,device=like.device),torch.arange(w,device=like.device),indexing='ij')
    return torch.stack([x,y],0).float()[None].expand(n,-1,-1,-1)

def cubic(source,coords):
    h,w=source.shape[-2:]
    mul=source.new_tensor([2./w,2./h])
    return F.grid_sample(source,(coords.permute(0,2,3,1)+.5)*mul-1,mode='bicubic',
                         padding_mode='border',align_corners=False).clamp(0.,1.)

def fit_field(x,m,warp,mac=None,kind='photo'):
    # Under a small camera error the screen-space displacement is smooth,
    # except for parallax (modelled by inverse depth and its image moments).
    n,_,h,w=m.shape
    g=grid(m)
    xx,yy=(g/g.new_tensor([w-1,h-1])[None,:,None,None]*2.-1.).split(1,1)
    dep=(2*x[:,25:26]).clamp(.4,3)
    v=(1./dep-1).clamp(-.75,1.2)
    basis=torch.cat([torch.ones_like(xx),xx,yy,v,xx*v,yy*v],1)
    valid=x[:,27:28]*x[:,29:30]*(dep>.405)
    valid=-F.max_pool2d(-valid,3,1,1)
    conf=valid/(1.+(x[:,28:29]*15)**2+(x[:,22:23]*5)**2)
    diff=(warp-m).abs().mean(1,keepdim=True)
    conf=conf/(1.+(diff/.18)**2)
    b=basis.flatten(2)
    eye=torch.eye(6,device=m.device)[None]
    if kind=='learned':
        offset=mac(torch.cat([warp,m],1).sub(.45).div(.25)).tanh()*2.
        high=(m-F.avg_pool2d(m,3,1,1,count_include_pad=False)).abs().mean(1,keepdim=True)
        wt=(conf*(high*50).clamp_max(1)).flatten(2)
        for i in range(2):
            left=b*wt
            co=torch.linalg.solve(left@b.transpose(1,2)+10*eye,left@offset.flatten(2).transpose(1,2))
            fit=(co.transpose(1,2)@b).reshape_as(g)
            wt=wt/(1+((fit-offset).square().sum(1,keepdim=True)/.25).flatten(2))
        return fit.clamp(-1.5,1.5)
    def norm(c):
        # Suppress global differences of illumination.
        y=c.mean(1,keepdim=True)
        return y-.7*F.avg_pool2d(y,9,1,4,count_include_pad=False)
    def gradient(t):
        a=F.pad(t,(1,1,1,1),mode='replicate')
        return torch.cat([a[:,:,1:-1,2:]-a[:,:,1:-1,:-2],a[:,:,2:,1:-1]-a[:,:,:-2,1:-1]],1)*.5
    ref=norm(warp)
    donor=norm(m)
    grad=gradient(donor)
    grad0=gradient(ref)
    off=torch.zeros_like(g)
    penalty=torch.eye(12,device=m.device)[None]*.12
    for i in range(3):
        uv=g+off
        def fetch(t):
            return F.grid_sample(t,(uv.permute(0,2,3,1)+.5)*g.new_tensor([2/w,2/h])-1,mode='bilinear',padding_mode='border',align_corners=False)
        residual=ref-fetch(donor)
        jac=(.7*fetch(grad)+.3*grad0).flatten(2)
        j=(jac[:,:,None]*b[:,None]).reshape(n,12,-1)
        wt=(conf/(1+(residual/.065)**2)).flatten(2)
        left=j*wt
        inc=torch.linalg.solve(left@j.transpose(1,2)+penalty,left@residual.flatten(2).transpose(1,2))
        off=off+.75*(inc.view(n,2,6)@b).reshape_as(off).clamp(-1,1)
    return off.clamp(-2,2)

def fields(mp,mac):
    x=F.pad(mp[:,6:14],(0,0,0,0,22,0))
    return [fit_field(x,mp[:,:3],mp[:,3:6],mac,k) for k in ('photo','learned')]

def mix(fields,motion,weights):
    a,b,c,d=weights
    p,m=fields
    rot=motion[:,0:1]<=motion[:,1:2]
    return torch.where(rot,p*c+m*d,p*a+m*b).clamp(-3,3)

def resample(mp,flow,stats=True):
    uv=grid(mp)+flow
    q=mp.clone()
    norm=(uv.permute(0,2,3,1)+.5)*uv.new_tensor([2./mp.shape[3],2./mp.shape[2]])-1
    info=F.grid_sample(mp[:,6:14],norm,padding_mode='border',align_corners=False)
    cover=info[:,7:8]*mp[:,13:14]
    q[:,:3]=mp[:,:3].lerp(cubic(mp[:,:3],uv),cover)
    if stats:q[:,6:11]=mp[:,6:11].lerp(info[:,:5],cover)
    return q

def register(mp,motion,mac):
    flow=mix(fields(mp,mac),motion,(.75,.35,.25,1.))
    # Estimate the residual in a temporary image but sample the original map only once.
    correction=mix(fields(resample(mp,flow),mac),motion,(.4,.6,0.,1.3))
    total=flow+correction
    return resample(mp,total),total

from .feature_splat import block

class Fine(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(block(47,28),block(28,24))
        self.wide=nn.Sequential(block(24,32,2),block(32,32,1,2),block(32,32,1,3),block(32,24))
        self.head=nn.Sequential(block(48,24),block(24,16),nn.Conv2d(16,2,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
    def forward(self,x,b,flow,cam):
        diff=b-(x[:,:3]/3+.45)
        f=torch.cat([x,diff*8,flow,cam[:,:,None,None].expand(-1,-1,*x.shape[-2:])],1)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=x.is_cuda):
            a=self.stem(f.contiguous(memory_format=torch.channels_last))
            c=F.interpolate(self.wide(a),size=b.shape[-2:],mode='bilinear',align_corners=False)
            r=self.head(torch.cat([a,c],1)).float()
        off=.85*r[:,:2].tanh()

        return cubic(b,grid(b)+off),off
