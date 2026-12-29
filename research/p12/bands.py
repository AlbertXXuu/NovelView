from .compare import *
from .spectrum import bands
def getmodels():
    models=[]
    for name in ['rgb','robust']:
        m=Shader().cuda().eval();m.load_state_dict(load(name));models.append(m)
    return models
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
        rb=metrics(p[i],y[i],sim)
        print(label,ref,rb,flush=True)
        outcome=rec[label]={}
        for r in [3,5,9,15,23]:
            dic=bands(a[i],gs[i],p[i],r)
            for k,q in dic.items():
                if r!=5 and k not in ('plain','coarse','edge','soft','broad','slow','detail'):continue
                h=p[i] if k not in ('base','detail','local','color','occ') else a[i]
                l=float(((y[i]-h)*q).mean()/q.square().mean().clamp_min(1.e-9))
                l=max(-1.,min(1.6,l))
                l=round(l,3)
                m=metrics((h+l*q).clamp(0,1),y[i],sim)
                s=metrics((h+.57*l*q).clamp(0,1),y[i],sim)
                outcome[k+str(r)]=[l,*m,*s]
                print(k+str(r),l,*[round(v-base,5) for v,base in zip(m+s,ref+ref)])
    save(rec,'bands.json')
if __name__=='__main__':run()
