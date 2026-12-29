"""Supervise output pixels and learn to predict which changes are useful."""
from .probe import *
from novel_view.p12.decoder12 import Shader,shade
from torch.nn import functional as F
import math
@torch.no_grad()
def infer(m,a,g):
    return [torch.cat(q) for q in zip(*(m(i,j) for i,j in zip(a.split(10),g.split(10))))]
def metrics(pred,y,sim):
    ssim=torch.cat([sim(a,b).mean((1,2,3)) for a,b in zip(pred.split(10),y.split(10))])
    return [round(db((pred-y).square()),6),round(float(ssim.mean()),7)]
def main():
    torch.set_num_threads(3)
    if not sys.argv[1:] or set(sys.argv[1:])-{'rgb','robust'}:raise SystemExit('Specify rgb and/or robust')
    assert sha256(CACHE/'folds.pt')==read('folds.json')['hash']
    split=load('folds',CACHE)
    ids=torch.where(~split['cal'])[0].cuda()
    cal=torch.where(split['cal'])[0].cuda()
    X=torch.cat([split[k].half() for k in ['a','gs','y']],1).permute(0,2,3,1).contiguous().cuda()
    sim=WindowSSIM().cuda()
    va,vg,vy=[q.contiguous() for q in X[cal].float().permute(0,3,1,2).split([3,15,3],1)]
    base=metrics(va,vy,sim)
    print('loaded',len(ids),len(cal),base,flush=True)
    for variant in sys.argv[1:]:
        seed=22212 if variant=='rgb' else 22213
        torch.manual_seed(seed)
        torch.backends.cudnn.allow_tf32=True
        start=time.monotonic()
        m=Shader().cuda().to(memory_format=torch.channels_last)
        epochs,steps,B,side=16,72,28,48
        opt=torch.optim.AdamW(m.parameters(),lr=.0017,weight_decay=.006,fused=True)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00012)
        log=dict(seed=seed,n_fit=len(ids),n_cal=len(cal),start=now(),baseline=base,device=torch.cuda.get_device_name(),
                 variant=variant,parameters=sum(p.numel() for p in m.parameters()),epochs=[],steps=steps,batch=B,crop=side)
        best=-100
        for ep in range(epochs):
            m.train()
            batch=ids[torch.randint(len(ids),(steps,B),device='cuda')]
            off=torch.arange(side,device='cuda')
            h=torch.randint(121-side,(steps,B,1),device='cuda')+off
            w=torch.randint(161-side,(steps,B,1),device='cuda')+off
            stats=[]
            for i in range(steps):
                sample=X[batch[i,:,None,None],h[i,:,:,None],w[i,:,None,:]].float().permute(0,3,1,2)
                if i%2:sample=sample.flip(3)
                if i%4<2:sample=sample.flip(2)
                if i%8<4:sample=sample.transpose(2,3)
                a,g,y=[q.contiguous(memory_format=torch.channels_last) for q in sample.split([3,15,3],1)]
                if variant=='robust' and i%3==0:
                    # Simulate a colour and camera mismatch of the training field across recording sessions.
                    s=g[:,:6].roll((int(i%3)-1,int(i%5>2)),(2,3))
                    g[:,:6]=(s+.04*torch.randn(B,3,1,1,device='cuda').repeat(1,2,1,1)).clamp(0,1)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    z,gate,confidence,_=m(a,g)
                area=(1-g[:,12:13])*g[:,13:14].clamp(0,1)
                yerr=(z-y).square()
                wgt=1+.55*area
                diff=(a-y).square().mean(1,True)
                q=yerr.detach().mean(1,True)
                pred=torch.sigmoid(6*avg(diff-q,5)/(.001+avg(diff+q,5)))
                score=F.binary_cross_entropy_with_logits(confidence,pred)
                mse=(wgt*yerr)[:,:,4:-4,4:-4].mean()
                ssim=(1-sim(z,y)).mean()
                loss=100*mse+ssim*(3.0 if variant=='rgb' else 6.)+.12*score+.4*(z-y).abs().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),.7)
                opt.step()
                stats.append(torch.stack([loss.detach(),mse.detach(),ssim.detach(),score.detach()]))
            schedule.step();m.eval()
            p,*_=infer(m,va,vg)
            val=metrics(p,vy,sim)
            rec=dict(epoch=ep+1,sec=round(time.monotonic()-start,2),cal=val,loss=torch.stack(stats).mean(0).tolist())
            log['epochs'].append(rec)
            rank=val[0]+14*val[1]
            if rank>best:
                best=rank
                log['selected']=ep+1
                weights={k:v.detach().cpu().contiguous().clone() for k,v in m.state_dict().items()}
            print(variant,ep+1,val,rec['sec'],flush=True)
        log['hash']=store(variant,weights)
        log['end']=now()
        save(log,variant+'.json')
if __name__=='__main__':main()
