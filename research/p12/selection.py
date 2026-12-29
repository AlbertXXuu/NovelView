from .bands import *
from novel_view.p12.policy12 import mac_delta,temper,combine

import itertools
def control():
    cal=read('calibration.json')
    # Keep a margin for SSIM on both kinds of motion.
    return torch.tensor([[.68*a+.32*b for a,b in zip(*[cal[k]['configs'][s]['weights'] for s in ['26','55']])] for k in ['spin','shift']])
def render_cache(tag='stablefield12',retries=True):
    a=load('dev-'+tag,CACHE)
    d=dev()
    out=a.new_zeros(len(d['y']),*a.shape[1:])
    out[d['first']]=a
    if retries:
        mask,_,extra,_=load('retry',CACHE)
        assert (mask==(d['reg']&~d['first'])).all()
        out[mask]=extra
    return out
def direct(models,coeff,d,g):
    z=d['out'].cuda()
    for ids in torch.where(d['reg'])[0].split(9):
        p=d['pose'][ids].cuda()
        scaled=torch.where(d['first'][ids].cuda()|motion(p),1.,.5)
        val,_=combine(models,coeff,z[ids],g[ids].cuda(),p)
        z[ids]=z[ids].lerp(val,scaled[:,None,None,None])
    return z
@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    sim=WindowSSIM().cuda()
    mac=mac_net().cuda().eval()
    mac.load_state_dict(load('mac'))
    d=dev()
    g=render_cache()
    coeff=control().cuda()
    x=direct(getmodels(),coeff,d,g)
    y=d['y'].cuda()
    reg=d['reg'].cuda()
    print('all p11 +gs',metrics(d['out'].cuda(),y,sim),metrics(x,y,sim),flush=True)
    log=dict(coeff=coeff.tolist(),retry=[.5,1.],trials={},gains=[])
    x0,y0=validation('hold')
    guard=frozen_guard().cuda()
    for key in ('hold','field'):
        if key=='hold':
            b,m=x0[:,12:15].cuda(),x0[:,15:16].cuda()
            base=torch.cat([guard.apply_input(q.cuda(),torch.zeros(len(q),device='cuda',dtype=torch.bool))[0] for q in x0.split(10)])
            t=y0
        else:
            b,m=d['b'].cuda()[reg],d['mask'].cuda()[reg]
            base=x[reg];t=y[reg]
        # Use the student as a bounded band correction. The original prediction is a valid choice.
        q=torch.cat([mac_delta(mac,base[j],b[j],m[j]) for j in torch.arange(len(t)).split(15)])
        ref=metrics(base,t,sim)
        trials=[]
        for v,w in itertools.product([0.,.14,.32,.56,.85,1.],[0.,.2,.5,1.]):
            z=(base+temper(q,base.new_tensor([[v,w]]))).clamp(0,1)
            score=metrics(z,t,sim)
            trials.append(dict(gains=[v,w],metrics=score,delta=[score[j]-ref[j] for j in range(2)]))
        best=max([r for r in trials if min(r['delta'])>=0],key=lambda v:v['delta'][0]+20*v['delta'][1])
        log['trials'][key]=dict(base=ref,n=len(t),trials=trials,best=best)
        log['gains'].append(best['gains'])
        print(key,ref,best,'full',trials[-1],flush=True)
    save(log,'selection.json')
if __name__=='__main__':run()
