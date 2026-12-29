"""Transfer a paired scene prior with bounded risk. ROI confidence is an estimate, not ground truth."""
import torch
from torch import nn
from torch.nn import functional as F
from .fallback import Judge,mac_net,apple_scores,features,proposals,expand,blend,pool

def vote(x,z,g,cfg,ablate=''):
    f=x[:,:1,:1,:1]
    logit=x[:,51::2]
    score=x[:,52::2]
    magnitude=x[:,23:51:7]/3.5
    def centered(v):return v-v.mean((2,3),keepdim=True)
    # Separate thresholds for sensor-depth cues and the TUM reconstruction cues.
    a=z/1.2
    if ablate=='no_win':a,g=0*z,0*g
    if ablate=='no_gain':g,score=g*0,score*0
    if ablate=='no_confidence':a,logit=a*0,logit*0
    norm=(g/(.14+magnitude)).clamp(-1.,1.)
    gain=(score/(.015+magnitude.square())).clamp(-1,1)
    judge=(a+.55*norm).clamp(-3.,3.)
    prior=(logit+.32*gain).clamp(-3.,3.)
    vote=cfg['apple']*prior+cfg['local']*centered(judge)
    disagreement=(prior-judge).abs()
    if ablate=='static':vote=vote*0;disagreement=disagreement*0
    # The map registration branch is only trusted when geometry exists.
    delta=vote[:,1:2]
    reg=((.55+1.8*delta+.65*f)-.25*disagreement[:,1:2]).sigmoid()
    mix_photo=(vote[:,3:4]*1.5+cfg['photo']-.45*disagreement[:,3:4]).sigmoid()*(1-f)
    old=(1.7*vote[:,:1]-3.5).sigmoid()*.65
    # Large colour jumps require simultaneous evidence of improvement.
    carry=vote[:,2:3]-cfg['guard']*magnitude[:,2:3].clamp_max(1.8)-.25*disagreement[:,2:3]
    transport=(2*carry-1.8).sigmoid()*(cfg['free']*(1-f)+cfg['mapped']*f)
    extra=(1-old-transport).clamp_min(0)
    weights=torch.cat([extra*(1-reg)*(1-mix_photo),old,extra*reg*(1-mix_photo),transport,extra*mix_photo],1)
    if ablate=='no_fallback':
        weights=weights*0;weights[:,2:3]=f;weights[:,4:]=1-f
    # Local disagreement and uncertain motion determine a bounded low-pass correction.
    risk=(.35+(1-x[:,4:5])*.7+.36*disagreement.mean(1,True)+.24*magnitude[:,2:3]).clamp(.25,1.4)
    blur=(risk*(cfg['blur_map']*f+cfg['blur_free']*(1-f))).clamp(0,.75)
    if ablate=='no_blur':blur=blur*0
    return weights,blur,a.sigmoid(),logit.sigmoid(),vote

def combine_votes(x,z,g,config,calibration=None,ablate=''):
    w,blur,p,q,v=vote(x,z,g,config,ablate)
    if calibration is not None and ablate not in ['no_transfer','no_fallback']:
        from .calibrated import controls,decision
        f=x[:,:1,:1,:1]
        basis,_,_=controls(x,z,g)
        cfg=dict(cap=[.45,1.,1.,0.],blur_free=.2,blur_map=0.)
        alt=decision(basis,f,calibration,cfg,ablate)
        prob=alt[:,:4]
        other=torch.cat([1-prob.sum(1,True),prob],1)
        # This transfer is available only without registered map evidence.
        agree=(1.-(p[:,2:3]-q[:,2:3]).abs()).clamp(0,1)
        r=config['transfer']*(1-f)*agree
        w=w.lerp(other,r)
    return w,blur,p,q,v

def sharpened_mask(img,blur,cfg):
    # Preserve low-contrast texture where a box average can erase a real thin structure.
    if not cfg.get('contrast'):return expand(blur)
    lum=img.mean(1,True)
    mean=lambda a:F.avg_pool2d(a,7,1,3,count_include_pad=False)
    variance=(mean(lum.square())-mean(lum).square()).clamp_min(0.)
    support=variance/(variance+cfg['contrast']**2)
    return expand(blur)*support-cfg['fine']*(1-support)

def output(opts,w,blur,cfg=None):
    img=blend(opts,w)
    avg=F.avg_pool2d(img,3,1,1,count_include_pad=False)
    return img.lerp(avg,sharpened_mask(img,blur,cfg or {})).clamp(0,1)

class Trust(nn.Module):
    def __init__(self,pack):
        super().__init__()
        self.judge=Judge();self.judge.load_state_dict(pack['judge'])
        self.mac=mac_net();self.mac.load_state_dict(pack['prior'])
        self.config=pack['config']
        self.register_buffer('calibration',pack.get('calibration'))
    def forward(self,bank,valid,pose,weights,d,explain=False):
        opts=proposals(bank,valid,d)
        x=torch.cat([features(opts,valid,pose,weights,d),apple_scores(self.mac,opts,d)],1)
        z,g=self.judge(x)
        w,blur,p,q,v=combine_votes(x,z,g,self.config,self.calibration)
        image=output(opts,w,blur,self.config)
        return image,dict(options=opts,w=w,p=p,q=q,gain=g,vote=v,blur=blur) if explain else None
