"""Local routing and pixel-wise risk. All decisions use inference inputs only."""
import torch
from torch import nn
from .confidence import estimator,features

def budget(reg,motion):
    if reg is None or reg[1]<40 or reg[2]<9 or reg[3]>1.7:return 0
    t,r=motion.flatten().tolist()
    if t+r>=1.35:return 105
    return 48 if reg[1]<65 else 76

class Risk(nn.Module):
    def __init__(self,state):
        super().__init__()
        self.net=estimator()
        self.register_buffer('mean',state[:32].clone())
        self.register_buffer('std',state[32:64].clone())
        with torch.no_grad():
            idx=64
            for param in self.net.parameters():
                param.copy_(state[idx:idx+param.numel()].view_as(param))
                idx+=param.numel()
            assert idx==len(state) and self.std.min()>0
    def forward(self,a,m,v,s,p,w):
        x=features(a,m,v,s,p,w).permute(0,2,3,1)
        return self.net((x-self.mean)/self.std).permute(0,3,1,2).clamp(-12,2)

def adjust(p,m,a,w,log,alpha):
    q=w*(-alpha*log[:,1:]).exp()
    q=q/q.sum(1,keepdim=True).clamp_min(1e-8)
    return (p+(q[:,1:2]-w[:,1:2])*(m[:,:3]-a)+(q[:,2:3]-w[:,2:3])*(m[:,3:6]-a)).clamp(0,1)
def route(slow,fast,x):
    a,m,v,s=x
    translate=(s[:,0,0,0]>s[:,1,0,0])
    p=a.clone();w=torch.zeros_like(a);w[:,0]=1.
    for net,valid in [(slow,~translate),(fast,translate)]:
        if valid.any():
            p[valid],w[valid],_=net(*(i[valid] for i in x),details=True)
    return p,w
