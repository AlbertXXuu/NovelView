from .bands import *
from novel_view.p12.options import layers,mix
def optimize(a,y,q,sim,ref,ix,weight):
    w=ref.clone().requires_grad_()
    opt=torch.optim.Adam([w],lr=.045,betas=(.85,.97))
    scale=a.new_tensor([.7,.55,.38,.26,.3,.32,.45,.1,.8,.55,.20])
    for j in range(110):
        if j==55 or j==85:opt.param_groups[0]['lr']*=.38
        k=ix[torch.randint(len(ix),(16,),device=a.device)]
        z=mix(a[k],q[k],w.expand(len(k),-1))
        err=(z-y[k]).square().mean((1,2,3))
        score=sim(z,y[k]).mean((1,2,3))
        loss=4.343*err.mean()/(a[k]-y[k]).square().mean()-weight*score.mean()+.003*(((w-ref)/scale)**2).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return w.detach()
def main():
    torch.set_num_threads(3)
    d=dev();f=d['first']
    a,t,y=[d[k][f].cuda() for k in ['out','trans','y']]
    gs=load('dev-stablefield12',CACHE).cuda()
    sim=WindowSSIM().cuda()
    p=sum(infer(m,a,gs)[0]*.5 for m in getmodels())
    log={}
    for label,i,prior in [('shift',t,[.66,.35,.07,.16,.01,-.08,-.22,0,-.45,0,0]),
            ('spin',~t,[.76,.19,.06,0,.07,-.04,-.12,0,-.4,0,0])]:
        x=a[i];gt=y[i]
        q=layers(x,gs[i],p[i]).detach()
        base=metrics(x,gt,sim)
        log[label]=dict(base=base,configs={})
        ids=torch.arange(len(q),device=a.device)
        for penalty in [8,26,55]:
            torch.manual_seed(812)
            held=torch.zeros_like(x)
            ref=a.new_tensor(prior)
            weights=[]
            for j in range(3):
                test=(ids//5)%3==j
                w=optimize(x,gt,q,sim,ref,ids[~test],penalty)
                weights.append(w)
                held[test]=mix(x[test],q[test],w.expand(int(test.sum()),-1))
            w=torch.stack(weights).mean(0)
            z=mix(x,q,w.expand(len(q),-1))
            score=metrics(z,gt,sim)
            val=metrics(held,gt,sim)
            entry=dict(weights=w.tolist(),score=score,blocks=val,base=base)
            log[label]['configs'][str(penalty)]=entry
            print(label,penalty,*[round(v-b,6) for v,b in zip(score+val,base+base)],[round(a,3) for a in w.tolist()],flush=True)
    save(log,'calibration.json')
if __name__=='__main__':main()
