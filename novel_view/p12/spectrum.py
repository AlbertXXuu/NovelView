"""Separate low spatial frequencies from local structure before mixing estimates."""
from .fusion import *
def smooth(x,radius):
    # Use two separable box filters so the corrected image has no block edges.
    def mean(x,k):
        fn=torch.nn.functional.avg_pool2d
        return fn(fn(x,(k,1),1,(k//2,0),count_include_pad=False),(1,k),1,(0,k//2),count_include_pad=False)
    return mean(mean(x,radius),radius//2*2-1 if radius>1 else 1)
