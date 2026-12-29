"""Mix according to motion, never to image identity or dataset membership."""
import torch
from torch import nn


def fraction(pose):
    angle = ((pose[:,0,0] + pose[:,1,1] + pose[:,2,2] - 1) * .5).clamp(-1,1).acos()
    lateral = torch.linalg.vector_norm(pose[:,:2,3],dim=1)
    ratio = lateral / (angle+.025)
    parallax = ((ratio-.25)/.55).clamp(0,1)
    # Reduce the influence of appearance priors at large relative parallax.
    # Fade the correction out at the identity pose.
    ramp = ((angle+torch.linalg.vector_norm(pose[:,:3,3],dim=1))/.02).clamp(0,1)
    return (ramp*(.5-.3*parallax))[:,None,None,None]


class MotionBlend(nn.Module):
    def __init__(self, members):
        super().__init__()
        self.members=nn.ModuleList(members)

    def forward(self,source,z,ks,kt,pose,base,vis):
        raw=torch.stack([m(source,z,ks,kt,pose,base,vis) for m in self.members]).mean(0)
        return base.lerp(raw,fraction(pose)).clamp(0,1)
