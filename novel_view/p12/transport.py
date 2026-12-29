"""Learn a local RGB-preserving resampling kernel. Runs after prediction, without the target."""
import torch
from torch import nn
from torch.nn import functional as F

class Transport(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(nn.Conv2d(25,32,1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),
                nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU())
        self.global_branch=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(32,24,1),nn.SiLU(),nn.Conv2d(24,32,1))
        self.head=nn.Sequential(nn.Conv2d(32,24,1),nn.SiLU(),nn.Conv2d(24,8,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @staticmethod
    def inputs(b,ks,kt,pose):
        n,_,h,w=b.shape
        avg=lambda x:F.avg_pool2d(x,8,8)
        y,x=torch.meshgrid(torch.arange(4,h,8,device=b.device),torch.arange(4,w,8,device=b.device),indexing='ij')
        pos=torch.stack([x-.5,y-.5,torch.ones_like(x)]).view(1,3,-1).expand(n,-1,-1)
        r=pose[:,:3,:3]
        t=pose[:,:3,3:4]
        p=ks@r.transpose(1,2)
        rotated=p@torch.linalg.solve(kt,pos)
        moved=rotated-p@t
        def flow(q):
            return ((q[:,:2]/q[:,2:].clamp_min(.1)-pos[:,:2])/18).view(n,2,h//8,w//8)
        angle=torch.stack([r[:,0,2],r[:,1,2],r[:,0,1]],1)
        a=torch.cat([angle*8,t.squeeze(-1)*10],1)
        u=flow(rotated)
        v=flow(moved)-u
        d=b.mean(1,True)
        gx=F.pad(d[:,:,:,1:]-d[:,:,:,:-1],(0,1))
        gy=F.pad(d[:,:,1:,:]-d[:,:,:-1,:],(0,0,0,1))
        high=d-F.avg_pool2d(d,3,1,1,count_include_pad=False)
        edges=avg(torch.cat([gx.abs(),gy.abs(),gx,gy,high.abs(),gx*gy*8],1))
        mean=avg(b)
        std=(avg(b.square())-mean.square()).clamp_min(0).sqrt()
        return torch.cat([(mean-.45)*3,std*7,edges*14,u,v,
                    a[:,:,None,None].expand(-1,-1,h//8,w//8),a.norm(dim=1,keepdim=True)[:,:,None,None].expand(-1,-1,h//8,w//8),
                    (pos[:,:2].view(n,2,h//8,w//8)+.5)*b.new_tensor([2/w,2/h])[None,:,None,None]-1],1).clamp(-4,4)

    @staticmethod
    def differences(b):
        h,w=b.shape[-2:]
        padded=F.pad(b,(1,1,1,1),mode='replicate')
        return torch.stack([padded[:,:,i:i+h,j:j+w]-b for i in range(3) for j in range(3) if (i,j)!=(1,1)],1)

    def coefficients(self,inputs):
        f=self.local(inputs)
        return .22*self.head(f+self.global_branch(f)).tanh()

    def forward(self,b,ks,kt,pose):
        c=self.coefficients(self.inputs(b,ks,kt,pose))
        c=F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False)
        shift=(self.differences(b)*c[:,:,None]).sum(1)
        return (b+shift).clamp(0,1)
