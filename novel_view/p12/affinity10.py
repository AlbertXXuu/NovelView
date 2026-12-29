"""Weight transfer by appearance support from source views of the training map. No target values."""
import torch
from torch.nn import functional as F
def descriptor(x):
    grey=x.mean(1,True)
    cells=F.adaptive_avg_pool2d(x,(6,8))
    edge=(grey-F.avg_pool2d(grey,5,1,2,count_include_pad=False)).abs()
    sharp=F.adaptive_avg_pool2d(edge,(6,8))
    # Normalise luminance, retain local chromaticity and edge support.
    centered=cells-cells.mean((1,2,3),True)
    chroma=cells-cells.mean(1,True)
    detail=sharp-sharp.mean((2,3),True)
    return F.normalize(torch.cat([centered,chroma*2.2,detail*3],1).flatten(1),dim=1)
def affinity(x,anchors):
    return (descriptor(x)@anchors.T).topk(3,dim=1).values.mean(1)
