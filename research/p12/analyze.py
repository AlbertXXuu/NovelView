from .bands import *
from .tone import channels
@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    d=dev();f=d['first']
    a,t,y=[d[k][f].cuda() for k in ['out','trans','y']]
    gs=load('dev-stablefield12',CACHE).cuda()
    sim=WindowSSIM().cuda()
    p=sum(infer(m,a,gs)[0]*.5 for m in getmodels())
    rec={}
    for label,i in [('shift',t),('spin',~t)]:
        ref=metrics(a[i],y[i],sim)
        outcome=rec[label]={}
        dic=channels(a[i],gs[i],p[i])
        h=p[i]+dic['low']*(.46 if label=='shift' else .31)
        if label=='shift':h+=.15*dic['projection']
        print(label,ref,metrics(h.clamp(0,1),y[i],sim))
        for k,q in dic.items():
            l=float(((y[i]-h)*q).mean()/q.square().mean().clamp_min(1.e-9))
            l=max(-1.,min(1.6,round(l,3)))
            m=metrics((h+l*q).clamp(0,1),y[i],sim)
            s=metrics((h+.5*l*q).clamp(0,1),y[i],sim)
            outcome[k]=[l,*m,*s]
            print(k,l,*[round(v-base,5) for v,base in zip(m+s,ref+ref)])
    save(rec,'tone.json')
if __name__=='__main__':run()
