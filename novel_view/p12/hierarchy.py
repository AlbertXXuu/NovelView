"""A per-input scene decision, plus a mean-free spatial residual. No test-time updates."""
import torch
from torch import nn
from torch.nn import functional as F
from .router import probabilities,mix

class DualGate(nn.Module):
    def __init__(self,c=74):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(c,32,1),nn.SiLU(),nn.Conv2d(32,24,3,padding=1),nn.SiLU())
        # Both mean and contrast of the correspondence features survive spatial pooling.
        self.scene=nn.Sequential(nn.Linear(2*c+24,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))
        self.area=nn.Sequential(nn.Conv2d(26,24,3,dilation=2,padding=2),nn.SiLU(),nn.Conv2d(24,2,1))
        for layer in (self.scene[-1],self.area[-1]):
            nn.init.zeros_(layer.bias);nn.init.normal_(layer.weight,std=.012)
    def forward(self,x):
        x=x.clamp(-4,4)
        f=self.encoder(x)
        m=x.mean((2,3))
        dev=(x-m[:,:,None,None]).abs().mean((2,3))
        scene=self.scene(torch.cat([m,dev,f.mean((2,3))],1)).view(-1,2,1,1).clamp(-4,4)
        t=self.area(torch.cat([f,scene.expand(-1,2,*x.shape[2:])],1))
        return scene,(t-t.mean((2,3),keepdim=True)).clamp(-5,5)

def hierarchy(x,scene,area,global_strength,local_strength,mac_strength=0.):
    prior=x[:,69:72].clamp_min(.0001)
    logits=prior[:,1:].log()-prior[:,:1].log()
    delta=global_strength*scene+local_strength*area+mac_strength*x[:,72:74]
    return probabilities(logits+delta,x[:,11:12,:1,:1])
