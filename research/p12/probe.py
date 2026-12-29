from .data import *
from novel_view.p12.render12 import render,avg,student,mac_net
from .structural import WindowSSIM
@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    data=dev()
    flags=data['first']
    d={k:v[flags].cuda() for k,v in data.items()}
    a,y=d['out'],d['y']
    t=d['trans']
    def test(b):
        mse=lambda x: (x-y).square().mean((1,2,3))
        v=mse(b)
        gain=(a-b)*(a-y)
        energy=(a-b).square()
        return [round(w,5) for f in [t,~t] for w in [db(v[f]),float(gain[f].mean()/energy[f].mean().clamp_min(1.e-12))]]
    print('baseline',int(t.sum()),int((~t).sum()),test(a))
    for name in sys.argv[1:]:
        start=time.monotonic()
        field=[v.cuda() for v in load(name.replace('-raw',''),CACHE)]
        args=[d[k] for k in ('src','ks','kt','pose','loc')]
        out=torch.stack([render(field,*q,not name.endswith('-raw')) for q in zip(*args)])
        h=store('dev-'+name,out.cpu(),CACHE)
        rgb,c,src,b,vis,s,depth=out.split([3,3,3,3,1,1,1],1)
        mask=(s/1.2).clamp(0,1)
        corr=(c+(src-b-(c-rgb)).clamp(-.14,.14)*vis*.65).clamp(0,1)
        scores={k:test(a.lerp(pred,w)) for k,pred,w in [('colour',rgb,mask),('bias',c,mask),('project',src,mask*vis),
            ('blend',c.lerp(src,vis*.74),mask),('corr',corr,mask),('low',a+avg((c-a)*mask,7),1.)]}
        print(name,round(time.monotonic()-start,1),float(mask.mean()),scores,flush=True)
        save(dict(scores=scores,hash=h,field=sha256(CACHE/(name.replace('-raw','')+'.pt'))),'dev-'+name+'.json')
if __name__=='__main__':run()
