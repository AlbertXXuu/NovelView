"""Separate low spatial frequencies from local structure before mixing estimates."""
if __package__:
    from .fusion import *
else:
    from fusion import *
def smooth(x,radius):
    # Use two separable box filters so the corrected image has no block edges.
    def mean(x,k):
        fn=torch.nn.functional.avg_pool2d
        return fn(fn(x,(k,1),1,(k//2,0),count_include_pad=False),(1,k),1,(0,k//2),count_include_pad=False)
    return mean(mean(x,radius),radius//2*2-1 if radius>1 else 1)
def bands(a,g,p,radius):
    rgb,c,s,b,v,m,z=g.split([3,3,3,3,1,1,1],1)
    valid=(m/.55).clamp(0,1)
    dist=valid*(1-v)
    support=smooth(dist,radius)
    diff=(c-a)*valid
    # Estimate a coarse colour correction using target-only surfaces where possible.
    residual=smooth(diff*(1-v),radius)
    fb=smooth(diff,radius)
    invisible=residual/support.clamp_min(.25)
    low=fb*(1-v)
    conf=(1+((s-b).abs().mean(1,True)/.08).square()).reciprocal()
    transport=(s-a)*v*valid
    net=p-a
    return dict(plain=residual,coarse=invisible*support.sqrt(),edge=invisible*(1-v)*valid,soft=low,
        broad=fb*support.sqrt(),slow=fb,carry=transport,sharp=transport-avg(transport),trusted=transport*conf,
        base=net,detail=net-smooth(net,radius),local=net-avg(net,3),occ=net*(1-v),color=net*(1-.7*v),
        blend=diff*(1-v),texture=a-avg(a),source=(s-avg(s))*v*valid,energy=(a-avg(a))*(1-v))
