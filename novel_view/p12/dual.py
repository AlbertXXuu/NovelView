"""P8 scene and regional gates with a forward/reverse visibility check."""
import torch
from torch import nn
from .cycle import project_cycle,summarize,mac_compare,mac_net
from .hierarchy import DualGate,mix,probabilities
from .detail import Correction

class P8(nn.Module):
    def __init__(self,state):
        super().__init__()
        self.region=DualGate()
        self.prior=mac_net()
        self.detail=Correction()
        for key in ('region','prior','detail'):
            getattr(self,key).load_state_dict(state[key])
        self.config=state['config']

    def route(self,bank,x,ref,mask,variant='p8',explain=False):
        f=x[:,11:12,:1,:1]
        w=x[:,69:72]
        if variant in ('no_mac','no_cycle'):
            x=x.clone()
            x[:,72:]=0
            if variant=='no_cycle':
                x[:,48:69]=0
                mask=torch.zeros_like(mask)
        scene,area=self.region(x)
        g=self.config
        # Use the map confidence to limit both corrections; an unavailable expert never votes.
        logits=w[:,1:].clamp_min(1e-8).log()-w[:,:1].clamp_min(1e-8).log()
        s=scene.clamp(-1.5,1.5)*(g['scene']*f+g['other']*(1-f))
        a=area*g['area']
        forward=x[:,59:61]
        inverse=x[:,61:63]
        trust=f*g['known']+(1-f)*g['novel']
        camera=(forward+inverse)*trust
        apple=x[:,72:]*((1-f)*g['mac']+f*g['map_mac'])
        score=logits+camera+apple
        if variant!='no_scene':score=score+s
        if variant!='no_area':score=score+a
        weights=probabilities(score,f)
        coarse=mix(bank,weights)
        base=mix(bank,w)
        strength=f*g['detail']+(1-f)*g['free_detail']
        delta=self.detail(base,ref,mask)*strength
        photo=(1-f)*mask*g['photo']*(ref-base)
        result=(coarse+delta+photo).clamp(0,1)
        if variant=='no_detail':result=(coarse+photo).clamp(0,1)
        if variant=='no_photo':result=(coarse+delta).clamp(0,1)
        if variant=='gate_only':result=coarse
        if variant=='no_gate':result=(base+delta+photo).clamp(0,1)
        diag=None
        if explain:
            diag=dict(scene=s,area=a,pose=camera,apple=apple,baseline=base,coarse=coarse,
                      mask=mask,photo=photo,delta=delta,prior=w,reference=ref)
        return result,weights,diag
    def forward(self,old,bank,valid,src,z,ks,kt,pose,v,explain=False):
        from .router import inputs
        from .region_policy import calibrate
        x,flag=inputs(bank,valid,src,z,ks,kt,pose,v,old.mac)
        w=calibrate(old.router(x),x,flag,old.config)
        cycle=project_cycle(src,z,ks,kt,pose,bank)
        ref,mask,cost=cycle[:3]
        evidence=mac_compare(self.prior,bank,mask,cost)
        features=torch.cat([x,summarize(bank,cycle),w,evidence],1)
        return self.route(bank,features,ref,mask,explain=explain)
