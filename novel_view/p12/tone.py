import torch
from .spectrum import smooth,avg
def adjust(g):
    rgb,c,s,b,v,m,z=g.split([3,3,3,3,1,1,1],1)
    # Robust source-referenced affine colour fit per channel, no target supervision here.
    valid=(m/.6).clamp(0,1)
    diff=s-b
    residual=diff-(c-rgb)
    w=v*valid/(1+(residual/.105).square())
    mean=lambda x:(w*x).sum((2,3),keepdim=True)/(w.sum((2,3),keepdim=True)+1.e-6)
    mx=mean(b)
    slope=(mean((b-mx)*residual)/(mean((b-mx).square())+.006)).clamp(-.4,.4)
    bias=mean(residual).clamp(-.12,.12)
    return ((rgb-mx)*slope+bias),diff
