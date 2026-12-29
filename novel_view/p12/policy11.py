"""Port two students and the MPS reliability prior. No measured depth or RGB target at inference."""
import torch
from torch import nn
from .student11 import Recover,prior11,heads,parts11,apple11,avg

def proposal(x,mapped,free,registered):
    a,b,c,d,ref,m,cf,cb,gap,n,f,hole,edge,ok,motion=parts11(x)
    t,r=motion.split(1,1)
    spin=((r-.86*t+.14)*1.8).clamp(0,1)
    present=registered[:,None,None,None].float()
    # Do not extrapolate large low-frequency colour corrections on registered surfaces.
    low,detail,fine,align,_=mapped
    delta=align*(.83-.24*spin)+(.31*detail+.24*fine)*(1-.4*spin)+.105*low
    target=(a+delta).clamp(0,1)
    elsewhere=(a+sum(free[:4])).clamp(0,1)
    output=target*present+(1-present)*elsewhere
    occ,gain,risk=[p*present+q*(1-present) for p,q in zip(heads(mapped),heads(free))]
    return output,occ,gain,risk

def correction(x,registered,prop,apple,cfg,omit=''):
    a,b,c,d,ref,m,cf,cb,gap,n,f,hole,edge,ok,motion=parts11(x)
    z,occ,gain,risk=prop
    preference,danger=apple
    combined=.65*risk+.35*danger
    # Reduce the amount of editing when both proposed colours are unreliable.
    benefit=7*(gain-.5)+1.8*(preference-.5)
    confidence=(benefit-2.4*(combined-.35)).sigmoid()
    if omit=='no_mac':
        confidence=(7*(gain-.5)-2.4*(risk-.35)).sigmoid()
    if omit=='no_gate':confidence=torch.full_like(confidence,.5)
    if omit=='no_occ':occ=occ*0
    present=registered[:,None,None,None].float()
    # Pose-matched and unregistered streams use the same pixel evidence,
    # but fall back to their corresponding P10 alternatives.
    registered_weight=cfg['map']*(.45+occ*.45)*(.28+1.3*confidence)
    other_weight=cfg['free']*(.74+.43*occ)*(.35+1.08*confidence)
    weight=(present*registered_weight+(1-present)*other_weight).clamp(0,1)
    base=a+(b-a)*(1-present)*cfg['cross']
    if omit=='no_student':weight=weight*0
    out=base.lerp(z,weight).clamp(0,1)
    return out,weight,confidence,combined

class Guard(nn.Module):
    def __init__(self,pack):
        super().__init__()
        self.primary=Recover()
        self.general=Recover()
        self.mac=prior11()
        for net,tag in [(self.primary,'mapped'),(self.general,'student'),(self.mac,'mac')]:
            net.load_state_dict(pack[tag])
        self.config=pack['config']
    def evidence(self,x,registered):
        flag=x[:,27:28]
        specialist=torch.cat([x[:,:27],torch.ones_like(flag),x[:,28:]],1)
        return proposal(x,self.primary(specialist),self.general(x),registered)
    def apply_input(self,x,registered,explain=False):
        prop=self.evidence(x,registered)
        apple=apple11(self.mac,x[:,:3],prop[0],x[:,15:16])
        z,wt,prob,unc=correction(x,registered,prop,apple,self.config)
        return z,dict(x=x,proposal=prop[0],occ=prop[1],gain=prop[2],risk=prop[3],vote=apple[0],
                  macrisk=apple[1],confidence=prob,uncertainty=unc,weight=wt) if explain else None
    def forward(self,stage,bank,flag,source,z,ks,kt,pose,w,d,base,registered,explain):
        from .rebuild10 import terms
        from .layers10 import package
        other,_=stage.other(bank,flag,pose,w,d,False)
        v=package(base,other,bank,flag,source,z,ks,kt,pose,d)
        features=stage.details(v)
        cross,tr=stage.apply_terms(v,*features,source,explain)
        main=(base+sum(terms(v,*features,stage.config).values())).clamp(0,1)
        x=torch.cat([main,cross,v],1)
        image,info=self.apply_input(x,registered,explain)
        return image,tr,info,x[:,12:15],x[:,15:16]
