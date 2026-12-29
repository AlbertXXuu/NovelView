"""CPU-usable forward pass. The field and both decoders are registered under the predicting network."""
import torch
from torch import nn
from .fusion import motion,render,Shader,avg,mac_net,student
from .options import layers,mix

def mac_delta(net,a,b,mask):
    other=a.lerp(b,mask)
    proposal=student(net,a,other,mask)
    delta=proposal-a
    return delta
def temper(delta,scale):
    low=avg(delta,5)
    return (delta-low)*scale[:,0,None,None,None]+low*scale[:,1,None,None,None]
def combine(models,coeff,a,g,pose,explain=False):
    predicted=[m(a,g) for m in models]
    p=(predicted[0][0]+predicted[1][0])*.5
    controls=coeff[motion(pose).long()]
    bands=layers(a,g,p)
    z=mix(a,bands,controls)
    return z,dict(decoded=p,field=g,coverage=g[:,13:14],gate=predicted[0][1],low=bands[:,1]) if explain else None
class Radiance(nn.Module):
    def __init__(self,pack):
        super().__init__()
        self.field=nn.ParameterList([nn.Parameter(q,requires_grad=False) for q in pack['field']])
        self.models=nn.ModuleList([Shader(),Shader()])
        for m,key in zip(self.models,['rgb','robust']):m.load_state_dict(pack[key])
        self.mac=mac_net()
        self.mac.load_state_dict(pack['mac'])
        self.register_buffer('coeff',pack['coeff'])
        self.register_buffer('gains',pack['gains'])
        self.register_buffer('retry',pack['retry'])
    def forward(self,a,s,ks,kt,pose,regs,first,valid,b,mask,explain=False):
        x=a.clone()
        gs=None
        ids=[i for i in torch.where(valid)[0].tolist() if regs[i] is not None]
        if ids:
            g=torch.stack([render(self.field,s[i],ks[i],kt[i],pose[i],regs[i][0]) for i in ids])
            z,gs=combine(self.models,self.coeff,a[ids],g,pose[ids],explain)
            strength=torch.where(first[ids],1.,self.retry[motion(pose[ids]).long()])
            x[ids]=a[ids].lerp(z,strength[:,None,None,None])
        delta=mac_delta(self.mac,x,b,mask)
        adjustment=temper(delta,self.gains[valid.long()])
        out=(x+adjustment).clamp(0,1)
        return out,dict(p11=a,gaussian=x,delta=adjustment,gs=gs,ids=ids) if explain else None
