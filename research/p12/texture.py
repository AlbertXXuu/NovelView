"""Frozen P10 texture feature transform and SSIM from the original MPS experiment."""
import torch
from torch import nn
from torch.nn import functional as F

def network():
    return nn.Sequential(nn.Conv2d(13,8,3,padding=1),nn.SiLU(),nn.Conv2d(8,8,3,padding=1),
                         nn.SiLU(),nn.Conv2d(8,3,3,padding=1))


def low(x,k):
    return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)


def texture_features(a,b,m):
    a3=low(a,3)
    return torch.cat(((a-.45)*3,(b-a)*8,(a-a3)*16,(a3-low(a,7))*10,m),1).clamp(-4,4)


def enhance(model,a,b,m):
    return (a+.15*torch.tanh(model(texture_features(a,b,m)))).clamp(0,1)


class RGBSSIM(nn.Module):
    """Channel-wise valid Gaussian SSIM, 11x11 and sigma 1.5."""
    def __init__(self):
        super().__init__()
        index=torch.arange(11,dtype=torch.float32)-5
        gaussian=torch.exp(-index.square()/(2*1.5**2))
        gaussian/=gaussian.sum()
        self.register_buffer("horizontal",gaussian.reshape(1,1,1,11).repeat(15,1,1,1))
        self.register_buffer("vertical",gaussian.reshape(1,1,11,1).repeat(15,1,1,1))

    def forward(self,result,target):
        fields=torch.cat((result,target,result.square(),target.square(),result*target),dim=1)
        moments=F.conv2d(F.conv2d(fields,self.horizontal,groups=15),self.vertical,groups=15)
        mx,my,exx,eyy,exy=moments.split(3,dim=1)
        vx,vy=(exx-mx.square()).clamp_min(0),(eyy-my.square()).clamp_min(0)
        cov=exy-mx*my
        numerator=(2*mx*my+.01**2)*(2*cov+.03**2)
        denominator=(mx.square()+my.square()+.01**2)*(vx+vy+.03**2)
        return (numerator/denominator).clamp(-1,1).mean((1,2,3))
