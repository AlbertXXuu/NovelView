"""Fit missing-time-block fields for training the decoder. Every pair excludes both endpoint neighborhoods."""
from .fit import *
from novel_view.p12.render12 import render
@torch.inference_mode()
def inputs():
    # Earlier geometry/registration caches are external. Each group keeps the
    # same ordering and endpoint exclusion mask as its original capture.
    guard=frozen_guard().cuda()
    for key in ("fit","fit-desk"):
        payload=load("pairs-"+key,CACHE)
        src,ks,kt,pose,loc,y,allow=[payload[k] for k in ("src","ks","kt","pose","loc","y","allow")]
        meta=previous_groups()[key]
        name="full-"+key
        if sha256(P11_CACHE/(name+".pt"))!=meta["sha"]:
            raise ValueError("P11 tensor hash mismatch")
        rows=load(name,P11_CACHE)
        assert torch.equal(rows[:,:,:,40:].permute(0,3,1,2),(y.float()/255).half())
        flags=torch.ones(len(y),dtype=torch.bool,device="cuda")
        base=torch.cat([guard.apply_input(q[:,:,:,:30].permute(0,3,1,2).float().cuda(),flags[:len(q)])[0].cpu() for q in rows.split(10)])
        yield [src.float()/255,ks,kt,pose,loc,y.float()/255,allow,base,torch.tensor([v=="cal" for v in meta["split"]])]
def main():
    torch.set_num_threads(3);torch.manual_seed(13121)
    start=time.monotonic()
    src,ks,kt,pose,loc,y,allow,a,cal=[torch.cat(x) for x in zip(*list(inputs()))]
    print('prepared',len(y),int(cal.sum()),db((a-y).square()),flush=True)
    rgb,z,K,cam,rays=frames()
    # Sort by time along the 209-frame trajectory (the two halves are interleaved).
    timecode=torch.cat([torch.arange(0,len(z),2),torch.arange(1,len(z),2)])
    center=(timecode*(~allow)).sum(1)/(~allow).sum(1).clamp_min(1)
    data=[v.cuda() for v in [src,ks,kt,pose,loc]]
    bank=torch.zeros(len(y),15,120,160,dtype=torch.half)
    log=dict(start=now(),folds=[],exclusion_s=.65)
    for fold,idx in enumerate(center.argsort().chunk(6)):
        k=allow[idx].all(0)
        assert allow[idx][:,k].all() and k.sum()>=65
        ids=torch.where(k)[0].cuda()
        base=init(rgb[ids],z[ids],K[ids],cam[ids],rays,.011)
        m=Field(base,cam[ids])
        opt=torch.optim.Adam([dict(params=[m.raw],lr=.014),dict(params=[m.poses],lr=.0011)],fused=True)
        hist=[]
        print('fold',fold,'views',len(ids),len(base[0]),flush=True)
        for ep in range(6):
            stats=[]
            for i in torch.randperm(len(ids)).tolist():
                j=ids[i]
                opt.zero_grad(set_to_none=True)
                col,d,mass=m(i,K[j])
                mask=(mass.detach()>.12).float()
                depth=((z[j]>.15)&(z[j]<5.)).float()*mask
                err=(col-rgb[j])*mask
                mse=err.square().sum()/(3*mask.sum())
                ssim=(metric(col*mask,rgb[j]*mask)*mask).mean()
                geo=(.055*torch.log1p(((d-z[j])*depth/.055).square())).mean()
                reg=.00035*m.raw.square().mean()+.002*m.poses[i].square().mean()
                cov=(((.42-mass).relu())*(z[j]>.15)).mean()
                loss=(err.square()+.0001).sqrt().mean()+1.4*mse+.095*ssim+.24*geo+.04*cov+reg
                loss.backward()
                opt.step()
                stats.append(loss.detach())
            hist.append(float(torch.stack(stats).mean()))
            for g in opt.param_groups:g['lr']*=.85
        with torch.no_grad():
            field=m.field()
            rendered=torch.stack([render(field,*[v[i] for v in data]) for i in idx.tolist()])
            assert torch.isfinite(rendered).all()
            bank[idx]=rendered.half().cpu()
        log['folds'].append(dict(indices=idx.tolist(),ref=torch.where(k)[0].tolist(),loss=hist))
        print(hist,round(time.monotonic()-start,2),flush=True)
    log['hash']=store('folds',dict(a=a,gs=bank,cal=cal,y=y,pose=pose),CACHE)
    log['end']=now()
    save(log,'folds.json')
if __name__=='__main__':main()
