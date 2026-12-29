"""Adaptive writeback. Uses only the input prediction, visibility, motion and expert proposals."""
import torch
import torch.nn.functional as F

def proposed(raw,log,enabled=True):
    w=log.softmax(1) if enabled else torch.full_like(log,1./log.shape[1])
    return (w[:,:,None]*raw).sum(1),w

def decision(x,old,dynamic,stable,policy,area='adaptive'):
    # Relative rotation, availability of map evidence and model disagreement.
    # Correct with the contextual expert where parallax is dominant.
    t,r=x[:,30:31,:1,:1],x[:,31:32,:1,:1]
    lateral=((t-r)/(.08+t+r)*1.8+.5).clamp(0,1)
    matched=x[:,29:30].amax((2,3),keepdim=True)
    core=x[:,33:34]
    def mean(z):return F.avg_pool2d(z,5,1,2,count_include_pad=False)
    disagree=mean((dynamic-stable).abs().mean(1,keepdim=True))
    move=mean(dynamic.abs().mean(1,keepdim=True))
    excess=(disagree/(.025+move)).clamp(0,1)
    if policy['route']=='flat':blend=torch.full_like(excess,.5)
    else:
        rho=policy['context']
        blend=(rho+(.35*(1-matched)+.12)*lateral-.18*(1-lateral)-.22*excess).clamp(.06,1.)
    delta=blend*dynamic+(1-blend)*stable
    if policy['route']=='flat':trust=torch.full_like(blend,policy['keep'])
    else:trust=(policy['keep']+.18*excess-.22*(1-matched)*lateral).clamp(0,.78)
    delta=delta*(1-trust*core)+old*trust
    mag=mean(delta.abs().mean(1,keepdim=True))
    # Programmed risk, proposed correction magnitude, texture and motion.
    risk=x[:,32:33]*.55+(.001+mag*35).log()*.45
    rank=risk.flatten(1)
    if area=='adaptive':
        cutoff=policy['level']+.30*(1-lateral)+.12*excess
        selection=(risk>cutoff).float()
        n=selection.flatten(1).sum(1).long().clamp(int(rank.size(1)*.18),int(rank.size(1)*.70))
    elif area=='all':
        n=torch.full((len(x),),rank.size(1),device=x.device)
    else:
        n=torch.full((len(x),),round(float(area)*rank.size(1)),device=x.device)
    # Exact integer budget, with separate spatial ranking of the best locations.
    indices=rank.argsort(1,descending=True)
    chosen=(torch.arange(rank.shape[1],device=x.device)[None,:]<n[:,None])
    region=torch.zeros_like(rank).scatter_(1,indices,chosen.to(rank)).reshape_as(risk)
    gate=region*(.67+.33*F.avg_pool2d(region,3,1,1,count_include_pad=False))
    scale=policy['scale']
    if policy['route']!='flat':
        scale=scale*(1.+.10*lateral-.07*(1-lateral))
    return delta*gate*scale,region,blend
