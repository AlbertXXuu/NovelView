"""Local research paths. Input checkpoints and caches are never fetched."""
from pathlib import Path
import hashlib,json,math,os,sys,time
from datetime import datetime
import torch

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = Path(os.environ.get("NOVELVIEW_P12_WEIGHTS", ROOT/"weights/p12"))
P = Path(os.environ.get("NOVELVIEW_RESEARCH", ROOT/"outputs/research/p12"))
CACHE = P/"cache"
P11_CACHE = P.parent/"p11"
def sha256(f):
    with f.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()
def now():
    return datetime.now().astimezone().isoformat()
def db(error):
    return -10*math.log10(float(error.mean()))
def frozen_guard():
    from novel_view.p12.policy11 import Guard
    return Guard(load("p11", WEIGHTS)).eval()
def previous_groups():
    return json.loads((P11_CACHE/"cache.json").read_text(encoding="utf8"))["groups"]
def validation(role="hold"):
    items=[]
    for k,info in previous_groups().items():
        if role not in info["split"]: continue
        ix=torch.tensor([i for i,q in enumerate(info["split"]) if q==role])
        key="full-"+k
        if sha256(P11_CACHE/(key+".pt"))!=info["sha"]:
            raise ValueError("P11 tensor hash mismatch")
        t=load(key,P11_CACHE)[ix].float().permute(0,3,1,2)
        items.append(torch.cat([t[:,:30],t[:,-3:]],1))
    x=torch.cat(items)
    return x[:,:30],x[:,30:].cuda()
def dev():
    return load("dev",CACHE)
def read(k):return json.loads((P/k).read_text(encoding='utf-8'))
def save(v,k,replace=False):
    P.mkdir(parents=True,exist_ok=True)
    path=P/k
    if path.exists() and not replace:raise FileExistsError(path)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(path)
def load(k,folder=P):return torch.load(folder/(k+'.pt'),map_location='cpu',weights_only=True,mmap=True)
def store(k,v,folder=P):
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/(k+'.pt')
    if path.exists():raise FileExistsError(path)
    temp=path.with_suffix('.part')
    torch.save(v,temp)
    temp.replace(path)
    return sha256(path)
