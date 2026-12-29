"""Additive multiscale reconstruction. All masks depend on the query alone."""
import torch
from torch import nn
from .refine10 import Reconstruction,mac_net,prior_features,parts,average,bands
from .layers10 import package
from .affinity10 import affinity

def corrections(v,p,raw,transfer=False):
    a,b,ref,m,cf,cb,gap,n,f,hole,edge,flag,motion=parts(v)
    geom,shift,_,field,alpha,opacity,confidence,low,mid,high=p
    t,r=motion.split(1,1)
    # Rotation dominates when angle (rad) clearly exceeds translation (metres)
    # at indoor depths. The smooth transition avoids a hard camera threshold.
    spin=((r-.86*t+.14)*1.8).clamp(0,1)
    trans=1-spin
    free=1-flag
    stable=trans*flag
    direct=(a-ref)*m
    support=direct.abs().mean(1,True)
    quiet=(1+7*support).reciprocal()
    # Restore learned high frequencies where the near/far surfaces agree.
    h,l=bands(a)
    unsharp=(.115*h+.10*l)
    faint=1/(1+30*average((h.abs()+l.abs()).mean(1,True),5))
    fine=(.65*mid+.52*high+.27*low)
    win=(.85*stable+.14*free)*fine+.17*flag*spin*low
    texture=unsharp*(.3+.7*quiet)*(.45+.55*faint)
    # The MPS network was fitted on two sensor-depth projections.
    # Remove its colour drift before transferring on a registered view.
    coarse=average(raw,5)
    prior=(raw-coarse)*(.07+.46*spin+.08*free)+coarse*(.34*trans+.07*spin)*free
    boundary=(.12*stable+1.8*spin*flag+1.4*free)*(geom)
    drift=(.3*stable+.45*spin*flag+1.55*free)*shift
    # Bounded correction towards reliable observations in disocclusions.
    cycle=(ref-a)*m
    adjust=(free*trans*(.083+.54*hole)+flag*spin*.04-stable*.062)*cycle
    blend=(b-a)*(flag*spin*.97-free*trans*.36)
    if transfer:
        blend=flag*spin*(b-a)
        adjust=adjust*flag
        prior=prior*flag+free*(.40*raw+.18*(raw-coarse))
        win=win*flag+free*(.66*low+.65*mid+.58*high)
    return (boundary,drift,win,prior,texture,adjust,blend)

def tuned(v,p,raw,transfer):
    a,b,ref,m,cf,cb,gap,n,f,hole,edge,flag,motion=parts(v)
    geom,shift,_,field,alpha,opacity,confidence,low,mid,high=p
    t,r=motion.split(1,1)
    spin=((r-.86*t+.14)*1.8).clamp(0,1)
    trans=1-spin
    free=1-flag
    stable=trans*flag
    cycle=(ref-a)*m
    quiet=(1+7*cycle.abs().mean(1,True)).reciprocal()
    h,l=bands(a)
    detail=(.115*h+.10*l)
    # Non-registered images: let a little of the prior correct colour.
    # At sharp camera turns remove the low frequencies before combining.
    coarse=average(raw,5)
    prior=(raw-coarse)*(.09+.21*spin+.25*free*trans)+coarse*(.53*trans+.055*spin)*free
    win=stable*(.75*mid+.48*high+.42*low)+flag*spin*(.35*low+.12*high)
    texture=detail*(.20+.8*quiet)*(.8*trans+.16*spin)
    boundary=(.15*stable+1.97*spin*flag+1.25*free)*geom
    drift=(.26*stable+.42*spin*flag+1.45*free)*shift
    adjust=(free*trans*(.062+.64*hole)+flag*spin*.069-stable*.082)*cycle
    blend=(b-a)*(flag*spin*.78-free*trans*.43)
    if transfer:
        # Preserve the original P9 cross-scene policy off-map. Limit the
        # amount of detail restored in holes with no colour observations.
        blend=blend*flag+free*(b-a)
        adjust=adjust*flag
        prior=prior*flag+free*(.25*raw+.12*(raw-coarse))
        win=win*flag+free*(.55*low+.64*mid+.68*high)*(1-.45*hole)
        texture=texture*(1-.65*free)
    return boundary,drift,win,prior,texture,adjust,blend

def terms(v,p,raw,cfg):
    fn=tuned if cfg.get('tuned') else corrections
    return dict(zip(('boundary','field','bands','mac','contrast','cycle','transfer'),
                    [d*w for d,w in zip(fn(v,p,raw,cfg['cross']),cfg['weights'])]))

class Restoration(nn.Module):
    def __init__(self,weights,other):
        super().__init__()
        self.other=other
        self.reconstruct=Reconstruction()
        self.reconstruct.load_state_dict(weights['model'])
        self.mac=mac_net()
        self.mac.load_state_dict(weights['mac'])
        self.config=weights['config']
        self.register_buffer('anchors',weights.get('anchors'))
    def details(self,v):
        a,b,_,m,*_=parts(v)
        p=self.reconstruct(v)
        raw=.15*torch.tanh(self.mac(prior_features(a,b,m)))
        return p,raw
    def apply_terms(self,v,p,raw,source,explain=False):
        ds=terms(v,p,raw,self.config)
        trust=v.new_ones(len(v),1,1,1)
        if self.anchors is not None:
            support=affinity(source,self.anchors)[:,None,None,None]
            trust=torch.maximum(v[:,21:22,:1,:1],((support-.39)/.17).clamp(0.,1.))
            alt=terms(v,p,raw,self.config['fallback'])
            ds={k:alt[k].lerp(y,trust) for k,y in ds.items()}
        output=(v[:,:3]+sum(ds.values())).clamp(0,1)
        if not explain:return output,None
        return output,dict(input=v,changes=ds,offset=p[3],alpha=p[4],opacity=p[5],confidence=p[6],trust=trust)
    def forward(self,a,bank,valid,src,z,ks,kt,pose,w,d,explain=False):
        b,_=self.other(bank,valid,pose,w,d,False)
        v=package(a,b,bank,valid,src,z,ks,kt,pose,d)
        return self.apply_terms(v,*self.details(v),src,explain)
