import torch
if __package__:
    from .spectrum import smooth,avg
else:
    from spectrum import smooth,avg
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
def channels(a,g,p):
    rgb,c,s,b,v,m,z=g.split([3,3,3,3,1,1,1],1)
    valid=(m/.55).clamp(0,1)
    hidden=valid*(1-v)
    bias,_=adjust(g)
    aligned=(c+bias).clamp(0,1)
    diff=(aligned-a)*valid
    corr=diff*(1-v)
    d=smooth(corr,5)
    big=smooth(corr,11)
    fine=(p-a)
    carry=(s-a)*v*valid
    detail=a-avg(a)
    # Source-guided confidence: downweight a direct correction when local details disagree.
    noise=(diff-avg(diff)).abs().mean(1,True)
    high=1/(1+(avg(noise,5)/.029).square())
    noedge=(d-avg(d))
    return dict(decoder=fine,low=d,projection=carry,
        detail=detail,broad=big,sharp=carry-avg(carry),
        raw=smooth((c-a)*hidden,5),unscaled=smooth((rgb-a)*hidden,5),
        colouronly=fine*(1-v),boundary=detail*(1-v),hi=diff*high*(1-v),
        texture=detail*valid*v,visible=diff*v,boost=diff*(1-v)-d,
        neural=fine-smooth(fine,5),protect=noedge)
