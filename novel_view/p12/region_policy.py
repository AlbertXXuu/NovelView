"""Calibrated region weights. Flexible mixture, masked for unavailable geometry."""
import torch
from torch import nn
from torch.nn import functional as F
from .router import inputs,probabilities,mix,mac_prior,Region

def calibrate(logits,x,flag,config):
    # Center the network's local judgement to reduce scene-wide score offsets.
    mean=logits.mean((2,3),keepdim=True)
    local=logits-mean
    scores=config['local']*local+config['global']*mean.clamp(-1.5,1.5)
    scores=scores+config['mac']*x[:,-2:]*2
    stability=x[:,12:14]
    # Each residual is reported in its own colour units, to distinguish minor from risky changes.
    scores=scores-config['risk']*stability.clamp(0,2)
    scores=scores+scores.new_tensor(config['bias'])[None,:,None,None]
    scores[:,1:2]+=config['free']*(1-flag)
    if 'motion' in config:
        # Under weak parallax there is no reason to prefer a projective hypothesis for texture.
        frac=x[:,17:18]
        scores[:,1:2]+=config['motion']*(1-flag)*(.5-frac)
        # Temperature rises for uncertain scenes. Large shifts in relation to edge contrast
        # should not displace a confident reference projection.
        ratio=x[:,13:14]/(.06+x[:,7:8]+x[:,8:9])
        scores[:,1:2]-=config['drift']*flag*ratio.clamp_max(2)
        scores[:,0:1]+=config['diversity']*(x[:,12:13].clamp_max(1)-.35)
    return probabilities(scores,flag)

class Gate(nn.Module):
    def __init__(self,pack):
        super().__init__()
        self.mac=mac_prior()
        self.mac.load_state_dict(pack['prior'])
        self.router=Region(pack['channels'])
        self.router.load_state_dict(pack['gate'])
        self.config=pack['config']
    def forward(self,candidates,valid,src,depth,ks,kt,pose,vis):
        x,flag=inputs(candidates,valid,src,depth,ks,kt,pose,vis,self.mac)
        logits=self.router(x)
        w=calibrate(logits,x,flag,self.config)
        return mix(candidates,w),w
