"""Refit the P12 Gaussian scene and recalibrate its frozen auxiliary networks."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import time
import torch
from torch import nn
from torch.nn import functional as F
from .scene_memory import SceneMemory
from .direct import move
from .gauss12 import splat

from .weights import DEFAULT, verify

CALIBRATION = Path(__file__).with_name("calibration12.json")

def checkpoint(folder, name):
    return torch.load(folder / name, map_location="cpu", weights_only=True)

def frames(dev, folder):
    # Identical to the calibrated training memory used by the original scene fit.
    mem = SceneMemory(checkpoint(folder, "memory.pt"), calibrated=True)
    extra = checkpoint(folder, "online.pt")["extra"]
    bank = {name: getattr(mem, name) for name in ("rgb", "z", "K", "T")}
    rgb, z, K, T = [torch.cat([v, extra[key].to(v)]).to(dev).float()
                    for key, v in bank.items()]
    if len(rgb) != 209 or not (K == K[0]).all():
        raise ValueError("Unexpected RGB-D training memory")
    return rgb / 255, z, K, torch.linalg.inv(T), mem.bearing.to(dev)

def init(rgb,z,K,cam,rays,voxel):
    T=torch.linalg.inv(cam)
    xyz=(rays*z.flatten(1)[:,:,None])@T[:,:3,:3].transpose(1,2)+T[:,None,:3,3]
    good=(z>.15)&(z<5.)
    data=torch.cat([xyz.view(*z.shape,3)[good],rgb.permute(0,2,3,1)[good],z[good][:,None]],1)
    x,y,t=(data[:,:3]/voxel).round().long().unbind(1)
    key=(x*8192+y)*8192+t
    ids,ix,cnt=torch.unique(key,return_counts=True,return_inverse=True)
    val=data.new_zeros(len(ids),7).index_add_(0,ix,data)/cnt[:,None]
    keep=cnt>=2
    xyz,c,d=val[keep].split([3,3,1],1)
    rad=(.0032+.0016*d).clamp(.0038,.009)
    alpha=(cnt[keep].float()/10).clamp(.18,.86)
    return xyz,c,rad,torch.logit(alpha)
class Field(nn.Module):
    def __init__(self,base,cam):
        super().__init__()
        self.base=base
        self.cam=cam
        self.raw=nn.Parameter(torch.zeros(len(base[0]),13,device=cam.device))
        self.poses=nn.Parameter(torch.zeros(len(cam),9,device=cam.device))
    def field(self):
        xyz,c,r,a=self.base
        d,t,s,g,o=self.raw.split([3,3,3,3,1],1)
        scale=r*(.25+1.5*s.sigmoid())
        l=scale.diag_embed()
        k,m,n=(g.tanh()*r*.66).unbind(1)
        l[:,0,1]=k;l[:,0,2]=m;l[:,1,2]=n
        return (xyz+.018*d.tanh(),l,(a+o[:,0]*2.).sigmoid(),(c+.44*t.tanh()).clamp(0,1))
    def forward(self,i,K):
        p=self.poses[i:i+1].tanh()
        cam=move(self.cam[i:i+1],p[:,:6]*.028)
        image=splat(self.field(),cam[0],K,120,160)
        return image[:3]+.085*p[0,6:,None,None],image[3],image[4]
def metric(z,y):
    a,b,c,d,e=F.avg_pool2d(torch.cat([z,y,z*z,y*y,z*y]),5,1,2,count_include_pad=False).chunk(5)
    return 1-(2*a*b+.0001)*(2*(e-a*b)+.0009)/((a*a+b*b+.0001)*(c+d-a*a-b*b+.0009))

def fit(args):
    dev=torch.device(args.device)
    torch.manual_seed(23112)
    start=time.monotonic()
    rgb,z,K,cam,rays=frames(dev, args.weights)
    base=init(rgb,z,K,cam,rays,.011)
    model=Field(base,cam)
    print("scene",dev,len(z),"views",len(base[0]),"primitives",flush=True)
    opt=torch.optim.Adam([dict(params=[model.raw],lr=.014),dict(params=[model.poses],lr=.0011)],fused=dev.type=='cuda')
    epochs=args.epochs
    for ep in range(epochs):
        stats=[]
        for i in torch.randperm(len(z)).tolist():
            opt.zero_grad(set_to_none=True)
            col,d,m=model(i,K[i])
            mask=(m.detach()>.12).float()
            depth=((z[i]>.15)&(z[i]<5.)).float()*mask
            error=(col-rgb[i])*mask
            mse=error.square().sum()/(3*mask.sum())
            ssim=(metric(col*mask,rgb[i]*mask)*mask).mean()
            dz=((d-z[i])*depth).abs()
            geom=(.055*torch.log1p((dz/.055).square())).mean()
            reg=model.raw.square().mean()*.00035+model.poses[i].square().mean()*.002
            cov=(((.42-m).relu())*(z[i]>.15)).mean()
            loss=(error.square()+.0001).sqrt().mean()+mse*1.4+.095*ssim+.24*geom+.04*cov+reg
            loss.backward()
            opt.step()
            stats.append(torch.stack([loss,mse,ssim,geom,mask.mean()]).detach())
        for g in opt.param_groups:g['lr']*=.78 if ep>=5 else .956
        loss,mse,ssim,geo,covered=torch.stack(stats).mean(0).tolist()
        info=dict(epoch=ep+1,sec=round(time.monotonic()-start,1),loss=loss,supported_db=-10*math.log10(mse),dssim5=ssim,geo=geo,covered=covered)
        print(info,flush=True)

    result = [x.detach().cpu() for x in model.field()]
    if not all(torch.isfinite(x).all() for x in result):
        raise ArithmeticError("Non-finite Gaussian field")
    return result

def calibrate():
    # Shared coefficients only. Inputs are aggregate experiments on development
    # and training holdouts, with no public test inputs, labels or identifiers.
    data=json.loads(CALIBRATION.read_text(encoding="utf8"))
    controls=[]
    for mode in ("spin","shift"):
        configs=data["calibration"][mode]["configs"]
        weights=[configs[str(w)]["weights"] for w in (26,55)]
        controls.append([.68*a+.32*b for a,b in zip(*weights)])
    def select(group):
        rows=[x for x in group["trials"] if min(x["delta"])>=0]
        return max(rows,key=lambda r:r["delta"][0]+20*r["delta"][1])
    runs=data["validation"]
    winner=max(runs,key=lambda name:select(runs[name]["hold"])["metrics"][0])
    if winner!="warm":
        raise ValueError("Calibration and frozen student do not match")
    gains=[select(runs[winner][k])["gains"] for k in ("hold","field")]
    dev=data["unmatched"]
    scores=dev["metrics"]
    if dev["wins"]*2<dev["n"] and all(scores["p12"][k]<scores["p11"][k]
                                      for k in ("psnr_db","ssim")):
        gains[0]=[0.,0.]
    print("student",winner,"band gains",gains,flush=True)
    return dict(coeff=torch.tensor(controls),gains=torch.tensor(gains),
                retry=torch.tensor([.5,1.]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, required=True, help="New experiment directory.")
    parser.add_argument("--reuse-field", action="store_true", help="Replay only the calibration.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1 or args.output.resolve().is_relative_to(args.weights.resolve()):
        parser.error("Use a new directory outside the weights folder and a positive epoch count.")
    try:
        verify(args.weights)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    start = time.monotonic()
    print(datetime.now().astimezone().isoformat(), torch.__version__, args, flush=True)
    field = None if args.reuse_field else fit(args)
    frozen = checkpoint(args.weights, "p12.pt")
    params = {"field": frozen["field"] if field is None else field}
    params.update({key: frozen[key] for key in ("mac", "rgb", "robust")})
    params.update(calibrate())
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save(params, args.output / "p12.pt")
    print(datetime.now().astimezone().isoformat(), "seconds", round(time.monotonic()-start, 3), flush=True)


if __name__ == "__main__":
    main()
