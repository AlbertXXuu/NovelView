"""A shallow error field in the target image plane, front/back alpha and a Laplacian residual."""
import torch
from torch import nn
from torch.nn import functional as F
from .layers10 import parts,average

def mac_net():
    return nn.Sequential(nn.Conv2d(13,8,3,padding=1),nn.SiLU(),
                         nn.Conv2d(8,8,3,padding=1),nn.SiLU(),nn.Conv2d(8,3,3,padding=1))

def bands(x):
    fine=average(x,3)
    return x-fine,fine-average(x,7)
def prior_features(a,b,m):
    h,l=bands(a)
    return torch.cat([(a-.45)*3,(b-a)*8,h*16,l*10,m],1).clamp(-4,4)
def warp(image,offset):
    n,c,h,w=image.shape
    y,x=torch.meshgrid(torch.arange(h,device=image.device),torch.arange(w,device=image.device),indexing='ij')
    p=torch.stack([x,y],0)[None]+offset
    grid=((p+.5)*p.new_tensor([2./w,2./h])[None,:,None,None]-1).permute(0,2,3,1)
    return F.grid_sample(image,grid,mode='bilinear',padding_mode='border',align_corners=False)

class Reconstruction(nn.Module):
    def __init__(self):
        super().__init__()
        # channels: a, cross, cycle, front, rear, flags and two image bands
        self.fine=nn.Sequential(nn.Conv2d(30,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,24,3,padding=1),nn.SiLU())
        self.coarse=nn.Sequential(nn.Conv2d(24,24,3,padding=1),nn.SiLU(),
             nn.Conv2d(24,24,3,padding=2,dilation=2),nn.SiLU(),nn.Conv2d(24,16,1),nn.SiLU())
        self.field=nn.Conv2d(16,2,3,padding=1)
        self.visibility=nn.Conv2d(40,3,1)
        self.texture=nn.Sequential(nn.Conv2d(46,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,9,3,padding=1))
        nn.init.normal_(self.field.weight,std=.015)
        nn.init.zeros_(self.field.bias)
        nn.init.zeros_(self.visibility.bias)
        nn.init.zeros_(self.texture[-1].bias)
    def forward(self,v):
        a,b,ref,mask,cf,cb,gap,front,back,hole,edge,flag,motion=parts(v)
        h,l=bands(a)
        x=torch.cat([(a-.45)*3,(b-a)*24,(ref-a)*mask*8,mask,(cf-a)*7,(cb-a)*7,
                      gap,front,back,hole,edge,flag,motion,h*16,l*10],1)
        fine=self.fine(x.clamp(-4,4))
        half=self.coarse(F.avg_pool2d(fine,2))
        up=lambda m:F.interpolate(m,size=a.shape[2:],mode='bilinear',align_corners=False)
        field=up(self.field(half).float()).tanh()*1.75
        feat=torch.cat([fine,up(half)],1)
        vis=self.visibility(feat).float()
        # Use alternate colour only near a supported depth discontinuity.
        alpha=(vis[:,:1]+2*(front-back)).sigmoid()
        coverage=edge*(1-.45*hole)
        opacity=(vis[:,1:2]-1.45).sigmoid()*coverage
        projected=cb.lerp(cf,alpha)
        geom=opacity*(projected-a)
        confidence=(vis[:,2:]+.9).sigmoid()
        # Grid is indexed in predicted target pixels, not ground truth correspondences.
        shifted=warp(a,field)
        geometric=confidence*(shifted-a)
        detail=self.texture(torch.cat([feat,(h*16).clamp(-4,4),(l*10).clamp(-4,4)],1)).float()
        low,mid,high=detail.tanh().chunk(3,1)
        # Distinct octave supports maintain a zero response to constant high-band signals.
        coarse_band=.105*average(low,5)
        middle_band=.09*(average(mid,3)-average(mid,7))
        fine_band=.085*(high-average(high,3))
        residual=coarse_band+middle_band+fine_band
        return geom,geometric,residual,field,alpha,opacity,confidence,coarse_band,middle_band,fine_band
