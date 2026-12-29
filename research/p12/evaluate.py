"""Research comparisons on cached development tensors, independent of course tools."""
from .data import *
from .structural import WindowSSIM
from .selection import render_cache
from novel_view.p12.policy12 import combine, temper, mac_delta
from novel_view.p12.model import ViewSynthesizer

def measure(image,truth):
    err=image-truth
    sim=WindowSSIM()
    ssim=torch.cat([sim(a,b).mean((1,2,3)) for a,b in zip(image.split(12),truth.split(12))])
    return dict(mse=float(err.square().mean()),mae=float(err.abs().mean()),psnr_db=db(err.square()),ssim=float(ssim.mean()))

def score(z,y):
    base=z['p11']
    err=lambda v:(v-y).square().mean((1,2,3))
    diff=err(base)-err(z['p12'])
    return dict(n=len(y),metrics={k:measure(a,y) for k,a in z.items()},wins=int((diff>0).sum()),losses=int((diff<0).sum()),
                ties=int((diff==0).sum()),delta_mse=diff.tolist())

def grouped(values,y,labels):
    return {name:score({k:x[mask] for k,x in values.items()},y[mask]) for name,mask in labels.items()}
def apply(model,z,b,m,reg):
    return (z+temper(mac_delta(model.mac,z,b,m),model.gains[reg.long()])).clamp(0,1)
@torch.inference_mode()
def dev_check(net):
    d=dev();x=d['out'];y=d['y'];r=d['reg'];f=d['first']
    m=net.radiance
    out=x.clone();decoded=x.clone()
    for tag in ['init','stablefield12-raw','stablefield12']:
        gs=render_cache(tag,tag=='stablefield12')
        valid=r if tag=='stablefield12' else f
        a=x.clone();pose=d['pose']
        for j in torch.where(valid)[0].split(8):
            v,info=combine(m.models,m.coeff,x[j],gs[j],pose[j],True)
            w=torch.where(f[j]|d['trans'][j],1.,.5)
            a[j]=x[j].lerp(v,w[:,None,None,None])
            if tag=='stablefield12':decoded[j]=info['decoded']
        if tag=='init':init=a
        elif tag=='stablefield12-raw':un=a
        else:out=a
    final=apply(m,out,d['b'],d['mask'],r)
    controls=dict(p11=x,p12=out,init=init,no_align=un,decoder=decoded)
    group=grouped(controls,y,{'first':f,'shift':f&d['trans'],'spin':f&~d['trans']})
    z=dict(p11=x,gaussian=out,p12=final)
    splits=grouped(z,y,{'translation_holdout':slice(98),'official_val':slice(98,None),'retry':r&~f,'unmatched':~r})
    full=score(z,y)

    save(dict(ablations=group,splits=splits,all=full,
              hash=store('decoded',[init,un,decoded,out,final],CACHE)),'dev-results.json')
    print('development',full['metrics'],flush=True)
if __name__=="__main__":
    torch.set_num_threads(2)
    model=ViewSynthesizer()
    model.load_model(WEIGHTS/"model.pt")
    dev_check(model.network)
