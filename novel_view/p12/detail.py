"""Source projection residuals. The correction is shared across scenes, without scene IDs."""
import torch
from torch import nn
from torch.nn import functional as F

class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(13,24,3,padding=1),nn.SiLU(),
            nn.Conv2d(24,24,3,padding=1),nn.SiLU(),
            nn.Conv2d(24,24,3,padding=2,dilation=2),nn.SiLU(),
            nn.Conv2d(24,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,3,1))
        nn.init.zeros_(self.layers[-1].bias)
    def forward(self,a,ref,mask):
        def high(x):return x-F.avg_pool2d(x,3,1,1,count_include_pad=False)
        signals=torch.cat([(a-.45)*3,high(a)*14,(ref-a)*mask*8,high(ref)*mask*10,mask],1)
        return .18*self.layers(signals.clamp(-4,4)).float().tanh()
