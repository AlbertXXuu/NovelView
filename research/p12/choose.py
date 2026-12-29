from .selection import *
@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    sim=WindowSSIM().cuda()
    mac=mac_net().cuda().eval()
    key=sys.argv[1]
    mac.load_state_dict(load('adapt-'+key))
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
        for v,w in itertools.product([0.,.32,.65,1.],[0.,.32,.65,1.]):
            z=(base+temper(q,base.new_tensor([[v,w]]))).clamp(0,1)
            score=metrics(z,t,sim)
            trials.append(dict(gains=[v,w],metrics=score,delta=[score[j]-ref[j] for j in range(2)]))
        best=max([r for r in trials if min(r['delta'])>=0],key=lambda v:v['delta'][0]+20*v['delta'][1])
        log['trials'][key]=dict(base=ref,n=len(t),trials=trials,best=best)
        log['gains'].append(best['gains'])
        print(key,ref,best,'full',trials[-1],flush=True)
    save(log,'selection-'+sys.argv[1]+'.json')
if __name__=='__main__':run()
