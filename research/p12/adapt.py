"""Transfer only the 2,363-parameter student. Train with the actual RGB-only inference inputs."""
from .selection import *
import math
@torch.no_grad()
def set_up():
    guard=frozen_guard().cuda()
    train=[];hold=[]
    for name,info in previous_groups().items():
        if set(info['split']).isdisjoint({'train','hold'}):continue
        key='full-'+name
        assert sha256(P11_CACHE/(key+'.pt'))==info['sha']
        raw=load(key,P11_CACHE)
        parts=[]
        for q in raw.split(16):
            x=q.cuda().float().permute(0,3,1,2)
            a=guard.apply_input(x[:,:30],torch.zeros(len(x),device='cuda',dtype=torch.bool))[0]
            parts.append(torch.cat([a,x[:,12:16],x[:,40:43]],1).half().permute(0,2,3,1).contiguous().cpu())
        buf=torch.cat(parts)
        for split,out in [('train',train),('hold',hold)]:
            ix=[j for j,v in enumerate(info['split']) if v==split]
            if ix:out.append(buf[ix])
    return torch.cat(train),torch.cat(hold)
@torch.no_grad()
def check(m,data,sim):
    z=[]
    for v in data.split(20):
        a,b,mask,y=v.cuda().float().permute(0,3,1,2).split([3,3,1,3],1)
        out=(a+mac_delta(m,a,b,mask)).clamp(0,1)
        z.append(torch.stack([(out-y).square().mean((1,2,3)),sim(out,y).mean((1,2,3))],1))
    mse,ss=torch.cat(z).mean(0).tolist()
    return [-10*math.log10(mse),ss]
def train():
    torch.set_num_threads(3)
    train,hold=set_up()
    assert len(train)==5869 and len(hold)==584
    sim=WindowSSIM().cuda()
    print('ready',len(train),len(hold))
    log=dict(device=torch.cuda.get_device_name(),start=now(),train=len(train),hold=len(hold),batch=40,steps_per_epoch=90,seed=120335,
             student_sha=sha256(P/'mac.pt'),variants={})
    models={}
    for name in ['warm','random']:
        torch.manual_seed(log['seed'])
        model=mac_net().cuda()
        if name=='warm':model.load_state_dict(load('mac'))
        opt=torch.optim.AdamW(model.parameters(),lr=.0018,fused=True)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,12,eta_min=.00015)
        rec=log['variants'][name]=dict(initial=check(model,hold,sim),epochs=[])
        best=-1e6
        for ep in range(12):
            model.train()
            inds=torch.randint(len(train),(90,40))
            ii=torch.randint(81,(90,40,1))+torch.arange(40)
            jj=torch.randint(121,(90,40,1))+torch.arange(40)
            stats=[]
            for i in range(90):
                x=train[inds[i,:,None,None],ii[i,:,:,None],jj[i,:,None,:]].cuda().float().permute(0,3,1,2)
                if i%2:x=x.flip(3)
                if i%4<2:x=x.flip(2)
                if i%8<4:x=x.transpose(2,3)
                a,b,mask,y=x.split([3,3,1,3],1)
                pred=a+mac_delta(model,a,b,mask)
                loss=100*(pred-y).square().mean()+3.8*(1-sim(pred,y)).mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                stats.append(loss.detach())
            sch.step()
            model.eval()
            val=check(model,hold,sim)
            rec['epochs'].append(dict(loss=float(torch.stack(stats).mean()),metrics=val))
            print(name,ep+1,val,flush=True)
            score=val[0]+20*val[1]
            if score>best:
                best=score;rec['selected']=ep+1
                models[name]={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        rec['hash']=store('adapt-'+name,models[name])
    log['end']=now()
    save(log,'adapt.json')
if __name__=='__main__':train()
