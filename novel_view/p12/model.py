"""CPU inference. A small separate residual sees no target data."""

from pathlib import Path
import torch
from torch import nn

from .motion import ViewSynthesizer as Frozen
from .scene_depth import parallax_gate
from .border import BorderNet, pack, correct


class ViewSynthesizer:
    def load_model(self, path):
        base = Frozen()
        base.load_model(path)
        state = torch.load(
            Path(path).with_name("border.pt"), map_location="cpu", weights_only=True
        )
        self.network = Extended(base.network, state).eval()
        from .repair import RayRepair, local_donors, proposals
        patch = torch.load(Path(path).with_name('repair.pt'), map_location="cpu", weights_only=True)
        self.network.repair = RayRepair()
        self.network.repair.load_state_dict(patch['model'])
        self.network.mix = patch['strength']
        self.network.kind = patch['kind']
        self.network.proposals = proposals
        self.network.local_donors = local_donors

        from .feature_splat import FeatureSplat
        checkpoint=torch.load(Path(path).with_name("features.pt"),map_location="cpu",weights_only=True)
        members=[]
        for record in checkpoint["members"]:
            network=FeatureSplat(record["features"])
            network.load_state_dict(record["weights"])
            members.append(network)
        if checkpoint["motion"]:
            from .motion_blend import MotionBlend
            self.network.splat=MotionBlend(members)
        else:
            self.network.splat=members[0]
        self.network.alpha=checkpoint["alpha"]

        from .scene_memory import SceneMemory
        from .map_blend import MapBlend, shifts, reliable, trust
        from .feature_splat import encoder
        folder=Path(path).parent
        record=torch.load(folder/'blend.pt',map_location='cpu',weights_only=True)
        self.network.memory=SceneMemory(torch.load(folder/'memory.pt',map_location='cpu',weights_only=True),
                                        record.get('calibrated',False),record.get('views',32))
        self.network.router=MapBlend(encoder() if record['encoder'] else None,record['encoder']=='zero')
        self.network.router.load_state_dict(record['model'])
        self.network.mode=record['mode']
        self.network.shift=shifts
        self.network.reliable=reliable
        self.network.trust=trust
        from .control import budget, Risk, route, adjust
        config=torch.load(folder/'adaptive.pt',map_location='cpu',weights_only=True)
        self.network.fast=MapBlend()
        self.network.fast.load_state_dict(config['parallax'])
        self.network.risk=Risk(config['risk'])
        self.network.budget=budget
        self.network.route=route
        self.network.adjust=adjust
        from .local_repair import Repair, signals
        self.network.signals=signals
        self.network.restorers=nn.ModuleList()
        for item in torch.load(folder/'repair_p1.pt',map_location='cpu',weights_only=True):
            net=Repair(item['transfer'])
            net.load_state_dict(item['weights'])
            self.network.restorers.append(net)
        from .adaptive import Experts,camera
        from .policy import proposed
        from .smooth import smooth as decision
        cfg=torch.load(folder/'routing.pt',weights_only=True,map_location='cpu')
        self.network.policy=cfg['policy']
        self.network.camera_features=camera
        self.network.propose=proposed
        self.network.decision=decision
        self.network.specialists=nn.ModuleDict()
        for name,spec in cfg['models'].items():
            module=Experts(spec['encoder'])
            module.no_pose=spec['no_pose']
            module.load_state_dict(spec['state'])
            self.network.specialists[name]=module
        from .subpixel import register,aligner,Fine
        self.network.align=aligner()
        self.network.align.load_state_dict(torch.load(folder/'align.pt',map_location='cpu',weights_only=True))
        self.network.register_map=register
        self.network.fine=Fine()
        self.network.fine.load_state_dict(torch.load(folder/'subpixel.pt',map_location='cpu',weights_only=True))
        from .planes import Planes
        from .mapped import Mapped,evidence_bank
        from .polish import select
        heads=torch.load(folder/'multidepth.pt',map_location='cpu',weights_only=True)
        self.network.planes=nn.ModuleList([Planes(),Planes()])
        self.network.layer_heads=nn.ModuleList([Mapped(),Mapped()])
        self.network.planes.load_state_dict(heads['free'])
        self.network.layer_heads.load_state_dict(heads['registered'])
        self.network.evidence_bank=evidence_bank
        self.network.recheck=select
        from .layers import Continuous
        from .trust import Confidence
        from .surface_refine import refine
        layer=torch.load(folder/'continuous.pt',map_location='cpu',weights_only=True)
        self.network.continuous=Continuous()
        self.network.calibration=Confidence()
        self.network.continuous.load_state_dict(layer['depth'])
        self.network.calibration.load_state_dict(layer['trust'])
        self.network.free_gain=layer['free_gain']
        self.network.refine=refine
        from .field import Extra,adapt
        from .direct import descriptor
        state=torch.load(folder/'online.pt',map_location='cpu',weights_only=True)
        self.network.extra=Extra(state['extra'])
        self.network.matching=descriptor()
        self.network.matching.load_state_dict(state['matching'])
        self.network.profile=state['profile']
        self.network.adapt=adapt
        from .region_policy import Gate
        from .transport import Transport
        region=torch.load(folder/'region.pt',weights_only=True,map_location='cpu')
        self.network.region=Gate(region)
        self.network.transport=Transport()
        self.network.transport.load_state_dict(region['transport'])
        from .dual import P8
        self.network.dual=P8(torch.load(folder/'p8.pt',map_location='cpu',weights_only=True))
        from .p9_decision import Trust
        self.network.risk_p9=Trust(torch.load(folder/'p9.pt',map_location='cpu',weights_only=True))
        from .rebuild10 import Restoration
        pack=torch.load(folder/'p10.pt',weights_only=True,map_location='cpu')
        self.network.stage10=Restoration(pack,Trust(pack['other']))
        from .policy11 import Guard
        from .locate11 import alternatives,choose
        self.network.guard=Guard(torch.load(folder/'p11.pt',weights_only=True,map_location='cpu'))
        self.network.hypotheses=alternatives
        self.network.choose11=choose
        from .policy12 import Radiance
        self.network.radiance=Radiance(torch.load(folder/'p12.pt',weights_only=True,map_location='cpu'))
        self.network.eval()

    @torch.inference_mode()
    def prepare_source(self,image,source_intrinsics):
        return self.network.prepare(image,source_intrinsics)

    @torch.inference_mode()
    def render_prepared(self,state,target_intrinsics,target_from_source,explain=False):
        n=len(target_from_source)
        src,ks=state[:2]
        return self.network(src.expand(n,-1,-1,-1),ks.expand(n,-1,-1),
                            target_intrinsics,target_from_source,state,explain)


    def predict(self, images, source_intrinsics, target_intrinsics, target_from_source):
        return self.network(
            images, source_intrinsics, target_intrinsics, target_from_source
        )


class Extended(nn.Module):
    def __init__(self, base, state):
        super().__init__()
        self.base = base
        self.border = BorderNet(detail=True)
        self.border.load_state_dict(state["model"], strict=True)
        self.strength = state["strength"]
        self.feather = state["feather"]

    def prepare(self,source,ks):
        if len(source)!=1 or len(ks)!=1: raise ValueError("Only one source per prepared trajectory")
        source,ks=source.clone(),ks.clone()
        stack=self.base.original.network
        scale=stack.renderer.depth_scale*stack.configs[0]['scale']
        depth=stack.renderer.estimate_depth(source)
        metric=self.base.supervised(source)/scale
        members=getattr(self.splat,'members',[self.splat])
        descriptors=[m.encoder((source-.45)/.25) if m.use_features else None for m in members]
        return source,ks,depth,metric,descriptors,self.memory.locate(source[0],ks[0])

    def forward(self, source, ks, kt, pose, state=None, explain=False):
        frozen = self.base.original
        stack = frozen.network
        depth = stack.renderer.estimate_depth(source) if state is None else state[2].expand(len(pose),-1,-1).clone()
        alpha = self.base.fraction * parallax_gate(pose)
        active = alpha > 0
        if active.any():
            scale = stack.renderer.depth_scale * stack.configs[0]["scale"]
            metric = self.base.supervised(source[active]) / scale if state is None else state[3].expand(len(pose),-1,-1)[active]
            depth[active] = (
                depth[active]
                .reciprocal()
                .lerp(metric.reciprocal(), alpha[active, None, None])
                .reciprocal()
            )
        first, second, visible = stack.members(
            source, depth, (ks, kt, pose), return_visibility=True
        )
        rgb = frozen.finish(
            first.lerp(second, stack.fraction),
            source,
            frozen.sharpness,
            frozen.exposure,
        )
        feat, mask = pack(
            source,
            ks,
            kt,
            pose,
            visible,
            rgb,
            torch.zeros_like(visible, dtype=rgb.dtype),
        )

        image = correct(self.border, feat, rgb, mask, self.strength, self.feather)
        amount = self.mix * parallax_gate(pose)[:, None, None, None]

        if torch.any(amount > 0):
            allowed = ~visible.bool() & ~mask
            if self.kind == 'ray':
                donors = self.proposals(source, ks, kt, pose)
            else:
                donors = self.local_donors(image, visible.bool())
            fixed = self.repair(image, visible.bool(), allowed, *donors)
            image = (image + amount * (fixed - image)).clamp(0, 1)
        metres = depth * (stack.renderer.depth_scale * stack.configs[0]["scale"])
        if state is None:
            pred=self.splat(source,metres,ks,kt,pose,image,visible)
        else:
            members=getattr(self.splat,'members',[self.splat])
            results=[m.predict_from_geometry(*m.geometry(source,metres,ks,kt,pose,image,visible,stored))
                     for m,stored in zip(members,state[4])]
            if hasattr(self.splat,'members'):
                from .motion_blend import fraction
                pred=image.lerp(torch.stack(results).mean(0),fraction(pose)).clamp(0,1)
            else:pred=results[0]
        items=[];counts=[];poses=[]
        motions=self.shift(pose)
        for i in range(len(source)):
            reg=self.memory.locate(source[i],ks[i]) if state is None else state[5]
            views=self.budget(reg,motions[i])
            poses.append(reg)
            counts.append(views)
            packed=self.memory.draw(source[i],ks[i],kt[i],pose[i],reg,views=views) if views else None
            items.append(packed if packed is not None else source.new_zeros((17,*source.shape[-2:])))
        maps=torch.stack(items)
        ok=self.reliable(maps)
        first_pass=ok.clone()
        recovered11=torch.full_like(ok,-1,dtype=torch.long)
        raw_maps=maps.clone()
        refinements=[None]*len(source)
        for i in torch.where(first_pass)[0].tolist():
            maps[i],refinements[i]=self.adapt(self,source[i],ks[i],kt[i],pose[i],poses[i],counts[i],motions[i],maps[i])
            if refinements[i] is not None:
                counts[i]=len(refinements[i][1])
        for i in torch.where(~ok)[0].tolist():
            retry=self.recheck(self.memory, source[i],ks[i],kt[i],pose[i], poses[i])
            if retry is None and (self.guard.config['location']=='both' or motions[i,0,0,0]>motions[i,1,0,0]):
                trial=self.hypotheses(self.memory,source[i],ks[i])
                found=self.choose11(self.memory,source[i],ks[i],kt[i],pose[i],trial)
                if found is not None:
                    retry,poses[i],_,hypothesis=found
                    recovered11[i]=hypothesis
            if retry is not None:
                maps[i]=retry
                counts[i]=105
                ok[i]=True
        # Both rendering branches start from the same source and geometry.
        # Re-use the retry result for failed first-pass matches.
        raw_maps[~first_pass]=maps[~first_pass]
        shared=(source,metres,ks,kt,pose,pred,visible,motions,ok,first_pass,poses)
        base=self._reconstruct(raw_maps,*shared)
        geom=self._reconstruct(maps,*shared) if first_pass.any() else base
        changed=self.transport(base,ks,kt,pose)
        experts=torch.stack([base,geom,changed],1)
        _,weights,diagnostics=self.dual(self.region,experts,first_pass,source,metres,ks,kt,pose,visible,True)
        result,policy=self.risk_p9(experts,first_pass,pose,weights,diagnostics,explain)
        result,info10,info11,reference12,mask12=self.guard(self.stage10,experts,first_pass,source,metres,ks,kt,pose,weights,diagnostics,result,ok,explain)
        result,info12=self.radiance(result,source,ks,kt,pose,poses,first_pass,ok,reference12,mask12,explain)
        # Leave exact zero motion unchanged.
        stable=(motions.sum((1,2,3))<1e-6)
        result=torch.where(stable[:,None,None,None],base,result)
        if explain:
            return result,dict(p12=info12,p11=info11,recovered11=recovered11,p10=info10,p9=policy,p8=diagnostics,weights=weights,experts=experts,valid=ok,first_pass=first_pass,views=counts,
                               held=stable,depth=metres,visible=visible)
        return result

    def _reconstruct(self,maps,source,metres,ks,kt,pose,pred,visible,motions,ok,first_pass,poses):
        if ok.any():
            corrected,displacement=self.register_map(maps[ok],motions[ok],self.align)
            maps[ok]=corrected
        output=pred.clone()
        vis=visible.float()
        weight=torch.zeros_like(pred);weight[:,0]=1.
        rotation=motions[:,0,0,0]<=motions[:,1,0,0]
        if ok.any():
            output[ok],weight[ok]=self.route(self.router,self.fast,(pred[ok],maps[ok],vis[ok],motions[ok]))
        update=rotation & ok
        logs=self.risk(pred,maps,vis,motions,output,weight)
        if update.any():
            output[update]=self.adjust(output[update],maps[update],pred[update],weight[update],logs[update],.5)
        output=output.clamp(0,1)
        f=self.signals(output,pred,maps,vis,motions,logs,weight,ok)
        old=torch.stack([net(f) for net in self.restorers]).mean(0)
        cam=self.camera_features(pose)
        policy=self.policy
        predictions={name:self.propose(*net(f,cam))[0] for name,net in self.specialists.items()}
        def vote(key):
            return torch.stack([predictions[tag] for tag in policy[key].split('+')]).mean(0)
        delta,region,blend=self.decision(f,old,vote('moving'),vote('stable'),policy,vote('geometry'),vote('rotation'))
        image=(output+delta).clamp(0,1)
        moving=ok & ~rotation
        if moving.any():
            image[moving],local=self.fine(f[moving],image[moving],displacement[~rotation[ok]],cam[moving])
        anchor=image.clone()
        if ok.any():
            layer_inputs=self.evidence_bank(f[ok],image[ok],source[ok],ks[ok],kt[ok],pose[ok],self.planes[0].encoder)
            _,res=self.layer_heads[0](layer_inputs,image[ok])
            color,_=self.layer_heads[1](layer_inputs,image[ok])
            image[ok]=(image[ok]+color+res).clamp(0,1)
        missed=~ok
        if missed.any():
            inputs=(source[missed],metres[missed],ks[missed],kt[missed],pose[missed],image[missed],vis[missed])
            votes=[module(*inputs) for module in self.planes]
            proposal=torch.stack([item[0] for item in votes]).mean(0)
            # Do not perturb a static camera. Use a conservative half-weight at ordinary baselines.
            strength=.5*(motions[missed].sum(1,keepdim=True)/.04).clamp(0,1)
            image[missed]=image[missed].lerp(proposal,strength).clamp(0,1)
        image,analysis=self.refine(self,source,metres,ks,kt,pose,image,anchor,vis,ok,first_pass,f,pred,poses,False)
        return image
