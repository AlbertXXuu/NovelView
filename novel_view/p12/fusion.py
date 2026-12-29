"""Trust depth at disocclusions. Prefer the source texture under reprojection consistency."""
from torch import nn
import torch
from .decoder12 import Shader
from .render12 import render,student,avg,mac_net

def motion(pose):
    tr=pose[:,:3,3].norm(dim=1)
    rot=((pose[:,:3,:3].diagonal(dim1=1,dim2=2).sum(1)-1)*.5).clamp(-1,1).acos()
    return tr*7>rot*3
