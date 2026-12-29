from .train import *
from .fusion import *
@torch.inference_mode()
def trials(tag,models):
    data=dev()
    f=data['first']
    a,y,t=[data[k][f].cuda() for k in ('out','y','trans')]
    print('motion diff',int((t.cpu()!=motion(data['pose'][f])).sum()))
    g=load('dev-'+tag,CACHE).cuda()
    sim=WindowSSIM().cuda()
    props=geometric(a,g)
    sections={'shift':t,'spin':~t}
    for model in models:
        m=Shader().cuda().eval()
        m.load_state_dict(load(model))
        z,w,v,d=infer(m,a,g)
        props[model]=z-a
        props[model+'_conf']=(z-a)*(.35+1.25*v.sigmoid())
        props[model+'_warp']=d
        props[model+'_occ']=(z-a)*(1-.65*g[:,12:13])
    if len(models)>1:props['ens']=(props['rgb']+props['robust'])*.5
    out={}
    for group,i in sections.items():
        base=metrics(a[i],y[i],sim)
        rec=out[group]=dict(n=int(i.sum()),base=base,alternatives={})
        print(group,base,flush=True)
        for k,d in props.items():
            l=float(((y[i]-a[i])*d[i]).mean()/d[i].square().mean().clamp_min(.000001))
            l=max(0,min(1.35,round(l,3)))
            z=(a[i]+d[i]*l).clamp(0,1)
            m=metrics(z,y[i],sim)
            rec['alternatives'][k]=[l,*m]
            print(k,l,round(m[0]-base[0],5),round(m[1]-base[1],6),flush=True)
    save(out,'probe-'+tag+('-nets' if models else '')+'.json')
if __name__=='__main__':
    torch.set_num_threads(3)
    trials(sys.argv[1],sys.argv[2:])
