"""P12 residual novel-view synthesis and RGB-only distillation from a privileged U-Net."""
from base64 import b64encode
from collections import Counter
from hashlib import sha256
import json,math,os,sys
from pathlib import Path
from time import perf_counter,sleep
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
OUT=Path(os.environ.get("NOVELVIEW_MPS_ROOT",Path(__file__).resolve().parents[2]/"outputs/research/mps"))/"p12-real"
P8,P10,P11=[OUT.parent/f"p{i}-real" for i in (8,10,11)]
from . import texture as p10
SEED=2212
BATCH=24
CROP=(64,80)
WARM,FULL,STEPS=6,4,10
FINE_CROP=(40,56)
METHODS=("p10","b","teacher","student","no_distill")

def student_net():
    return nn.Sequential(nn.Conv2d(13,10,3,padding=1),nn.SiLU(),nn.Conv2d(10,10,3,padding=1),
                         nn.SiLU(),nn.Conv2d(10,3,3,padding=1))

def avg(x):
    return F.avg_pool2d(x,3,1,1,count_include_pad=False)

def features(a,b,m):
    return torch.cat([(a-.45)*3,(b-a)*8,(a-avg(a))*12,(b-avg(b))*12,m],1).clamp(-4,4)

def conv(i,o,s=1):
    return nn.Sequential(nn.Conv2d(i,o,3,stride=s,padding=1),nn.SiLU())

class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.res=nn.Sequential(conv(c,c),nn.Conv2d(c,c,3,padding=1))
    def forward(self,x):
        return x+.2*self.res(x)

class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(conv(23,24),Block(24))
        self.d1=nn.Sequential(conv(24,48,2),Block(48))
        self.d2=nn.Sequential(conv(48,96,2),Block(96))
        self.d3=nn.Sequential(conv(96,192,2),Block(192),Block(192))
        self.u2=nn.Sequential(conv(288,96),Block(96))
        self.u1=nn.Sequential(conv(144,48),Block(48))
        self.u0=nn.Sequential(conv(72,24),Block(24))
        self.head=nn.Conv2d(24,3,3,padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
    def forward(self,x):
        def cat(u,v):
            return torch.cat([F.interpolate(u,scale_factor=2,mode="nearest"),v],1)
        v=self.stem(x)
        w=self.d1(v)
        z=self.d2(w)
        y=self.u2(cat(self.d3(z),z))
        return self.head(self.u0(cat(self.u1(cat(y,w)),v)))

def rgb(x):
    return x.float()/255

def pack(items,jitter=None):
    u,b,m,target,ref,inv,edge,a=items
    u,b,target,ref=map(rgb,(u,b,target,ref))
    a,m,inv,edge=map(lambda x:x.float(),(a,m,inv,edge))
    if jitter is not None:
        # Perturb only rendered inputs; true frame never enters either feature set.
        coin=torch.rand((len(a),1,1,1),generator=jitter).to(a.device)
        d1,d2=torch.randint(2,(2,),generator=jitter).tolist()
        def shift(v):
            h,w=v.shape[-2:]
            p=F.pad(v,(1,1,1,1),mode="replicate")
            return p[:,:,d1*2:d1*2+h,d2*2:d2*2+w]
        a=torch.where(coin<.12,.62*a+.38*shift(a),a)
        b=torch.where((coin>=.12)&(coin<.24),.55*b+.45*shift(b),b)
        a=torch.where((coin>=.24)&(coin<.30),.55*a+.45*avg(a),a)
    x=features(a,b,m)
    extra=torch.cat([(u-.45)*3,(ref-.45)*3*m,inv,edge,1-m,((ref-a).abs().mean(1,True)*m*8)],1)
    return a,b,m,target,edge,x,torch.cat((x,extra),1).clamp(-4,4)

def predict(net,a,x,priv,name):
    raw=net(priv if name=="teacher" else x)
    return (a+(.45 if name=="teacher" else .18)*raw.tanh()).clamp(0,1)

def criterion(y,t,edge,m,ssim,soft=None):
    w=1+.65*edge+.35*(1-m)
    err=y-t
    primary=(err.square()*w).mean()/w.mean()
    grad=(torch.diff(err,dim=-1).abs().mean()+torch.diff(err,dim=-2).abs().mean())*.5
    loss=primary+.065*(1-ssim(y,t).mean())+.035*grad
    if soft is not None:
        loss=loss+.55*((y-soft).square()*w).mean()/w.mean()+.035*(y-soft).abs().mean()
    return loss

def read(path):
    return json.loads(path.read_text())


def write(path,value):
    p=path.with_suffix(".tmp")
    p.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    p.replace(path)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def wait_for(path,seconds):
    started=perf_counter()
    while not path.is_file():
        if perf_counter()-started>seconds:
            raise RuntimeError(f"Waiting for {path.name} exceeded its deadline")
        sleep(1)


def filtered_records(old,role):
    index={}
    for row in old:
        if row["role"]==role:
            index.setdefault((row["cache_round"],row["visit"]),set()).add(row["pair"])
    return index


def collect(old,role,new_allowed,seen):
    scopes=filtered_records(old,role)
    scopes.update({("p12-real",v):None for v in new_allowed})
    rows=[]
    pieces=[]
    excluded=0
    for (name,visit),whitelist in sorted(scopes.items()):
        base=OUT.parent/name/"rendered"
        receipt=base/f"{visit}.json"
        if not receipt.is_file():
            if name=="p12-real":
                continue
            raise FileNotFoundError(receipt)
        scene=read(receipt)
        assert scene["role"]==role
        selected=[]
        ids=[]
        for i,pair in enumerate(scene["pairs"]):
            key=pair["pair"]
            if whitelist is not None and key not in whitelist:
                continue
            hashes=set(pair["rgb_hashes"])
            if key in seen["ids"] or hashes&seen["rgb"] or len(hashes)!=2:
                excluded+=1
                continue
            seen["ids"].add(key)
            seen["rgb"].update(hashes)
            ids.append(key)
            selected.append(i)
            rows.append({"role":role,"visit":visit,"cache_round":name,**pair})
        if not selected:
            continue
        data=torch.load(base/f"{visit}.pt",weights_only=True,mmap=True)
        privileged=torch.load((OUT if name=="p12-real" else P11)/"privileged"/f"{name}-{visit}.pt",weights_only=True,mmap=True)
        privileged_index={key:i for i,key in enumerate(privileged["ids"])}
        points=[privileged_index[k] for k in ids]
        a,b,m,t=(data[i][selected] for i in (0,1,4,5))
        ref,inv,edge,checked_mask=(z[points] for z in privileged["tensors"])
        if not torch.equal(m,checked_mask):
            raise ValueError(f"Source reference support mismatch {name}/{visit}")
        pieces.append((a,b,m,t,ref,inv,edge))
    assert pieces
    return tuple(torch.cat(x) for x in zip(*pieces)),rows,excluded


def p10_model(device):
    state=torch.load(P10/"texture_fp32.pt",map_location="cpu",weights_only=True)
    blob=b"".join(v.numpy().astype("<f4",copy=False).tobytes() for v in state.values())
    expect=read(P10/"meta.json")["weight_sha256"]
    assert sha256(blob).hexdigest()==expect and digest(P10/"weights_fp32_le.bin")==expect
    net=p10.network().to(device).eval()
    net.load_state_dict(state,strict=True)
    return net,expect


@torch.inference_mode()
def enhance_cache(data,texture,device,half=False):
    a,b,m=data[:3]
    enhanced=[]
    for off in range(0,len(a),BATCH):
        u,v,k=(x[off:off+BATCH].to(device) for x in (a,b,m))
        value=p10.enhance(texture,rgb(u),rgb(v),k.float())
        enhanced.append(value.half() if half else value)
    return torch.cat(enhanced)


def copy_state(model):
    return {k:v.detach().cpu() for k,v in model.state_dict().items()}


@torch.inference_mode()
def export(model):
    state=copy_state(model)
    blob=b"".join(t.contiguous().numpy().astype("<f4",copy=False).tobytes() for t in state.values())
    assert len(blob)==9452
    carrier=student_net().eval()
    decoded={}
    position=0
    for key,shape in carrier.state_dict().items():
        end=position+4*shape.numel()
        restored=torch.from_numpy(np.frombuffer(blob[position:end],dtype="<f4").copy()).reshape_as(shape)
        assert restored.equal(state[key]) and torch.isfinite(restored).all()
        decoded[key]=restored
        position=end
    assert position==len(blob)
    carrier.load_state_dict(decoded,strict=True)
    synthetic=torch.zeros((1,3,9,11))
    m=torch.zeros((1,1,9,11))
    assert carrier(features(synthetic,synthetic,m)).shape==(1,3,9,11)
    torch.save(decoded,OUT/"student_fp32.pt")
    (OUT/"weights_fp32_le.bin").write_bytes(blob)
    (OUT/"weights.b64").write_text(b64encode(blob).decode("ascii")+"\n")
    return carrier,{"cpu_roundtrip_exact":True,"weight_sha256":sha256(blob).hexdigest(),"weight_bytes":len(blob),
                    "state_keys":list(decoded),"state_shapes":{k:list(v.shape) for k,v in decoded.items()},
                    "student_parameters":len(blob)//4}


def counts(rows):
    return dict(sorted(Counter(row["visit"] for row in rows).items()))


def chunks(data):
    for offset in range(0,len(data[0]),BATCH):
        yield pack(v[offset:offset+BATCH] for v in data)

@torch.no_grad()
def score(model,name,val,ssim):
    model.eval()
    totals=[]
    for a,b,m,t,e,x,priv in chunks(val):
        y=predict(model,a,x,priv,name)
        totals.append(torch.stack([(y-t).square().mean((1,2,3)),ssim(y,t)],1))
    mse,sim=torch.cat(totals).cpu().double().mean(0).tolist()
    return dict(mse=mse,psnr_db=-10*math.log10(mse),ssim=sim,selection=mse+.065*(1-sim))

def train(stage,models,data,val,epochs,lr,targets=None):
    height,width=CROP if stage=="warm" else FINE_CROP
    rng=torch.Generator().manual_seed(SEED+{"warm":1,"full":2,"students":3}[stage])
    opts={k:torch.optim.AdamW(v.parameters(),lr=lr,weight_decay=.0001) for k,v in models.items()}
    schedules=[torch.optim.lr_scheduler.CosineAnnealingLR(o,epochs,eta_min=.18*lr) for o in opts.values()]
    ssim=p10.RGBSSIM().to("mps")
    n=len(data[0])
    hist=[]
    best={}
    step=0
    torch.mps.synchronize()
    start=perf_counter()
    for epoch in range(1,epochs+1):
        for net in models.values():
            net.train()
        running=torch.zeros(len(models),device="mps")
        for ids in torch.randperm(n,generator=rng).split(BATCH):
            j=int(torch.randint(121-height,(),generator=rng))
            i=int(torch.randint(161-width,(),generator=rng))
            indices=ids.to("mps")
            crop=[v[:,:,j:j+height,i:i+width].index_select(0,indices) for v in data]
            a,b,m,t,edge,x,priv=pack(crop,rng)
            soft=None
            if targets is not None:
                soft=targets[:,:,j:j+height,i:i+width].index_select(0,indices).float()
            for col,(name,net) in enumerate(models.items()):
                opts[name].zero_grad(set_to_none=True)
                y=predict(net,a,x,priv,name)
                loss=criterion(y,t,edge,m,ssim,soft if name=="student" else None)
                loss.backward()
                if name=="teacher":
                    torch.nn.utils.clip_grad_norm_(net.parameters(),.15)
                opts[name].step()
                running[col]+=loss.detach()*len(ids)
            step+=1
            if step==50:
                torch.mps.synchronize()
                print(stage,"50 batches",perf_counter()-start,flush=True)
        for sched in schedules:
            sched.step()
        means=(running/n).cpu().tolist()
        assert all(math.isfinite(z) for z in means)
        scores={name:score(net,name,val,ssim) for name,net in models.items()}
        for name,s in scores.items():
            if name not in best or s["selection"]<best[name]["selection"]:
                best[name]={"epoch":epoch,**s}
                torch.save(copy_state(models[name]),OUT/f"{stage}_{name}.pt")
        row=dict(stage=stage,epoch=epoch,steps=step,train_loss=dict(zip(models,means)),validation=scores,seconds=perf_counter()-start)
        hist.append(row)
        write(OUT/f"{stage}_history.json",hist)
        print(json.dumps(row,separators=(",",":")),flush=True)
    for name,net in models.items():
        net.load_state_dict(torch.load(OUT/f"{stage}_{name}.pt",map_location="cpu",weights_only=True))
        net.eval()
    torch.mps.synchronize()
    report=dict(epochs=epochs,steps=step,lr=lr,presentations=n*epochs,seconds=perf_counter()-start,best=best)
    write(OUT/f"{stage}_run.json",report)
    return report

def setup():
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]=="0" and torch.backends.mps.is_available()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    plan=read(OUT/"registration.json")
    for tag,key in (("registration","registration"),("training_validation_pairs","training_validation_pair")):
        assert digest(P11/f"{tag}.json")==plan[f"p11_{key}_sha256"]
    return plan

def datasets(plan,warm):
    old=read(P11/"training_validation_pairs.json")
    fresh={s["visit"] for s in plan["slots"] if s["role"]=="train"}
    blocked=set(plan["new_holdout_visits_locked"]+plan["prior_holdout_visits_excluded"]+plan["fixed_p8_validation_visits"]+read(P8/"registration.json")["blocked_from_training"])
    assert not fresh&(blocked|set(plan["blocked_new_visit_choices"]))
    seen={"ids":set(),"rgb":set()}
    v,vr,vd=collect(old,"validation",set(),seen)
    d,tr,td=collect(old,"train",set() if warm else fresh,seen)
    assert len(old)==12074 and {p["pair"] for p in old}<=seen["ids"]
    assert len(vr)==432 and set(counts(vr))==set(plan["fixed_p8_validation_visits"])
    assert not set(counts(tr))&blocked and len(seen["rgb"])==2*(len(tr)+len(vr))
    assert len(tr)>=11642
    print("visits/pairs",len(counts(tr)),len(tr),"validation",len(vr),"duplicates",td,vd,flush=True)
    if not warm:
        write(OUT/"training_validation_pairs.json",vr+tr)
        write(OUT/"pair_counts_by_visit.json",{"fit":counts(tr),"validation":counts(vr)})
    texture,sha=p10_model("mps")
    def stage(group,half):
        gpu=tuple(t.to("mps") for t in group)
        return gpu+(enhance_cache(gpu,texture,"mps",half),)
    return stage(d,True),stage(v,False),tr,vr,seen,texture,sha,td,vd

def warmup():
    plan=setup()
    fit,val,*_=datasets(plan,True)
    model=Teacher().to("mps",memory_format=torch.channels_last)
    print("Teacher parameters",sum(v.numel() for v in model.parameters()),flush=True)
    train("warm",{"teacher":model},fit,val,WARM,.00075)
@torch.no_grad()
def occlusion(rows):
    """Scoring mask only, hidden target surface from source viewpoint, excluding out-of-frame."""
    # Original P8 renderer is external. Do not execute code inside a data cache.
    import render_cache as rc
    scene_map={}
    result=[]
    for left in range(0,len(rows),BATCH):
        chunk=[]
        for row in rows[left:left+BATCH]:
            root,visit=row["cache_round"],row["visit"]
            if visit not in scene_map:
                scene=read(OUT.parent/root/"pairs"/f"{visit}.json")
                mapping={f"{scene['video']}/{p['source']}/{p['target']}":p for p in scene["pairs"]}
                scene_map[visit]=scene["frames"],mapping
            files,mapping=scene_map[visit]
            p=mapping[row["pair"]]
            _,ds,ks=rc.frame(files[str(p["source"])])
            _,dt,kt=rc.frame(files[str(p["target"])])
            chunk.append((ds,ks,dt,kt,torch.tensor(p["target_from_source"])))
        ds,ks,dt,kt,tr=(torch.stack(z) for z in zip(*chunk))
        ray=torch.linalg.solve(kt,rc.PIXELS.expand(len(dt),-1,-1))
        xyz=tr[:,:3,:3].transpose(1,2)@(ray*dt.flatten(1)[:,None]-tr[:,:3,3:])
        u,v,z=(ks@xyz).unbind(1)
        x,y=[(q/z.clamp_min(.001)).round().long() for q in (u,v)]
        index=y.clamp(0,119)*160+x.clamp(0,159)
        source_z=ds.flatten(1).gather(1,index)
        valid=(x>=0)&(x<160)&(y>=0)&(y<120)&rc.valid_depth(source_z)&rc.valid_depth(dt.flatten(1))
        hidden=valid&((z-source_z)>(.03*z).clamp_min(.04))
        result.append(hidden.view(-1,1,120,160))
    return torch.cat(result)

def ssim_map(pred,t,win):
    values=torch.cat((pred,t,pred.square(),t.square(),pred*t),1)
    raw=F.conv2d(F.conv2d(values,win.horizontal,groups=15),win.vertical,groups=15)
    a,b,aa,bb,ab=raw.split(3,1)
    top=(2*a*b+.0001)*(2*(ab-a*b)+.0009)
    bottom=(a.square()+b.square()+.0001)*((aa-a.square()).clamp_min(0)+(bb-b.square()).clamp_min(0)+.0009)
    return (top/bottom).clamp(-1,1).mean(1,True)

@torch.no_grad()
def evaluate(models,data,rows):
    hidden=occlusion(rows).to("mps")
    win=p10.RGBSSIM().to("mps")
    output=[]
    extra=[]
    names=("full","occlusion","edge","unsupported")
    for j,(a,b,m,t,e,x,priv) in enumerate(chunks(data)):
        preds=[a,b]+[predict(models[k],a,x,priv,k) for k in METHODS[2:]]
        rgb_error=torch.cat([(p-t).square().mean(1,True) for p in preds],1)
        sim=torch.cat([ssim_map(p,t,win) for p in preds],1)
        masks=[torch.ones_like(m),hidden[j*BATCH:(j+1)*BATCH].float(),(e>=.25).float(),1-m]
        record=[]
        for mask in masks:
            center=mask[:,:,5:-5,5:-5]
            record.append(torch.cat([mask.sum((2,3)),center.sum((2,3)),(mask*rgb_error).sum((2,3)),(center*sim).sum((2,3))],1))
        output.append(torch.stack(record,1).cpu().double().numpy())
        out=[((p<a.minimum(b)-1/255)|(p>a.maximum(b)+1/255)).any(1).float().mean((1,2)) for p in preds[2:]]
        extra.append(torch.stack(out,1).cpu().double().numpy())
    values=np.concatenate(output)
    def summary(array):
        h={}
        for region,line in zip(names,array.sum(0)):
            n,nw=line[:2]
            mse=line[2:7]/n
            h[region]=dict(pixel_fraction=n/(len(array)*120*160),pixels=int(n),windows=int(nw),
                           mse=dict(zip(METHODS,mse.tolist())),psnr_db=dict(zip(METHODS,(-10*np.log10(mse)).tolist())),
                           ssim=dict(zip(METHODS,(line[7:]/nw).tolist())))
        return h
    visits=np.array([r["visit"] for r in rows])
    by_visit={v:summary(values[visits==v]) for v in sorted(set(visits))}
    all_results=summary(values)
    comparisons={}
    for left,right in [(2,0),(3,0),(4,0),(3,4)]:
        key=METHODS[left]+"_vs_"+METHODS[right]
        comps=[v["full"]["mse"][METHODS[left]]<v["full"]["mse"][METHODS[right]] for v in by_visit.values()]
        comparisons[key]={"better_visits":int(sum(comps)),"worse_pairs":int((values[:,0,2+left]>values[:,0,2+right]).sum())}
    return {**all_results,"comparisons":comparisons,"by_visit":by_visit,
            "fraction_outside_candidate_rgb_box_by_gt_1_level":dict(zip(METHODS[2:],np.concatenate(extra).mean(0).tolist()))}

def small(results):
    return {k:v for k,v in results.items() if k!="by_visit"}

@torch.no_grad()
def distillation_cache(model,fit):
    output=[]
    torch.mps.synchronize()
    begin=perf_counter()
    for a,b,m,t,e,x,priv in chunks(fit):
        output.append(predict(model,a,x,priv,"teacher").half())
    cache=torch.cat(output)
    torch.mps.synchronize()
    print("teacher targets ready",cache.shape,perf_counter()-begin,flush=True)
    return cache,perf_counter()-begin
def load_model(key):
    net=Teacher() if key=="teacher" else student_net()
    stage="full" if key=="teacher" else "students"
    net.load_state_dict(torch.load(OUT/f"{stage}_{key}.pt",map_location="cpu",weights_only=True))
    return net.to("mps",memory_format=torch.channels_last if key=="teacher" else torch.contiguous_format).eval()

def final():
    plan=setup()
    wait_for(OUT/"privileged_fit_done.json",1000)
    wait_for(OUT/"warm_run.json",1000)
    started=perf_counter()
    assert all(r["passed"] for r in read(OUT/"geometry_pilot.json").values())
    fit,val,tr,vr,seen,texture,sha,td,vd=datasets(plan,False)
    warm=read(OUT/"warm_run.json")
    if not (OUT/"full_run.json").exists():
        teacher=Teacher().to("mps",memory_format=torch.channels_last)
        teacher.load_state_dict(torch.load(OUT/"warm_teacher.pt",map_location="cpu",weights_only=True))
        train("full",{"teacher":teacher},fit,val,FULL,.00028)
    teacher=load_model("teacher")
    full=read(OUT/"full_run.json")
    if not (OUT/"students_run.json").exists():
        soft,seconds=distillation_cache(teacher,fit)
        write(OUT/"soft_labels.json",dict(seconds=seconds,count=len(soft),model=digest(OUT/"full_teacher.pt")))
        torch.manual_seed(SEED+5)
        student=student_net().to("mps")
        nn.init.zeros_(student[-1].weight)
        nn.init.zeros_(student[-1].bias)
        control=student_net().to("mps")
        control.load_state_dict(student.state_dict())
        train("students",{"student":student,"no_distill":control},fit,val,STEPS,.0018,soft)
        del soft
    del fit
    students=read(OUT/"students_run.json")
    models={"teacher":teacher,"student":load_model("student"),"no_distill":load_model("no_distill")}
    cpu,portable=export(models["student"])
    reference=score(cpu,"student",tuple(v.cpu() for v in val),p10.RGBSSIM())
    s=score(models["student"],"student",val,p10.RGBSSIM().to("mps"))
    gap={k:abs(reference[k]-s[k]) for k in ("psnr_db","ssim")}
    assert gap["psnr_db"]<1e-4 and gap["ssim"]<1e-5
    selection="Min full-frame validation MSE + .065*(1-SSIM), per stage, P8 validation only."
    frozen=dict(selection=selection,teacher_warm=warm,teacher_training=full,student_training=students,
                training_validation_pair_sha256=digest(OUT/"training_validation_pairs.json"),
                checkpoints={x:digest(OUT/x) for x in ("full_teacher.pt","students_student.pt","students_no_distill.pt")},
                code_sha256=digest(Path(__file__)),**portable)
    if (OUT/"freeze.json").exists():
        assert frozen==read(OUT/"freeze.json")
    else:
        write(OUT/"freeze.json",frozen)
    print("frozen",portable["weight_sha256"],flush=True)
    v=evaluate(models,val,vr)
    write(OUT/"validation.json",v)
    wait_for(OUT/"privileged_holdout_done.json",150)
    held=set(plan["new_holdout_visits_locked"])
    base,hr,hd=collect([],"holdout",held,seen)
    assert set(counts(hr))==held and not held&(set(counts(tr))|set(counts(vr))|set(plan["prior_holdout_visits_excluded"]))
    assert len(seen["rgb"])==2*(len(tr)+len(vr)+len(hr))
    write(OUT/"locked_external_pairs.json",hr)
    raw=tuple(z.to("mps") for z in base)
    ho=evaluate(models,raw+(enhance_cache(raw,texture,"mps"),),hr)
    write(OUT/"evaluation.json",dict(validation=v,locked_new_holdout=ho))
    acq=read(OUT/"acquisition.json")
    stats=dict(device="mps",fallback=False,torch=str(torch.__version__),seed=SEED,batch=BATCH,warm_crop_hw=list(CROP),
        full_crop_hw=list(FINE_CROP),train_pairs=len(tr),train_visits=len(counts(tr)),independent_train_frames=2*len(tr),
        new_train_visits=len(counts(tr))-668,new_train_pairs=len(tr)-11642,validation_pairs=len(vr),
        validation_visits=len(counts(vr)),independent_validation_frames=len(vr)*2,holdout_pairs=len(hr),
        new_holdout_visits=len(held),independent_holdout_frames=len(hr)*2,train_validation_or_sealed_visit_overlap=0,
        cross_split_frame_overlap=0,prior_holdout_visits_excluded=len(plan["prior_holdout_visits_excluded"]),
        duplicate_pairs_excluded=dict(train=td,validation=vd,holdout=hd),acquisition_bytes=acq["range_or_download_bytes"],
        acquisition_seconds=acq["seconds"],post_acquisition_fit_evaluation_seconds=perf_counter()-started,
        soft_label_seconds=read(OUT/"soft_labels.json")["seconds"],p10_texture_weight_sha256=sha,
        teacher_parameters=sum(t.numel() for t in teacher.parameters()),cpu_mps_validation_difference=gap,
        teacher="23ch 4-scale residual U-Net P10 + .45*tanh(raw). Extra original splat, nearest front RGB, normalized inverse sensor depth, log-depth edge, holes, source-reference error.",
        student="P10 A, smoothed-depth reprojection B, nearest depth support m. Source sensor depth affects all three. No target, teacher, metric depth or edge channels in student.",
        training="668 visits/11642 pairs warm-up then all training visits. Train A cache and frozen full-image teacher labels FP16, compute FP32, validation/test FP32. Candidate-only jitter: 12% A subpixel shift, 12% B shift, 6% A blur.",
        objective="Normalized (1+.65*edge+.35*hole) weighted MSE + .065*(1-SSIM) + .035 gradient L1; student adds .55 weighted MSE and .035 L1 to clean teacher RGB. Matched control.",
        regions="Target surface backprojected inside source, behind measured source by >max(4 cm,3% of z): occlusion proxy scoring only. Edge: projected source depth edge>=.25. Unsupported: m=0. Gaussian RGB SSIM valid 11x11 centers.",
        validation=small(v),locked_new_holdout=small(ho),registration_sha256=digest(OUT/"registration.json"),
        holdout_pair_sha256=digest(OUT/"locked_external_pairs.json"),**frozen)
    write(OUT/"meta.json",stats)
    print(json.dumps({"validation":v["full"],"holdout":ho["full"],"seconds":stats["post_acquisition_fit_evaluation_seconds"]}))

if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="warm":
        warmup()
    else:
        if not (OUT/"warm_run.json").exists() and "--wait-warm" not in sys.argv:
            import subprocess
            subprocess.run([sys.executable,"-B","-u","-m","research.p12.mac_train","warm"],check=True)
        final()
