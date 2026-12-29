"""CPU inference with a supervised depth blend gated by camera parallax."""

from pathlib import Path

import torch
from torch import nn

from .incumbent import ViewSynthesizer as FrozenView
from .scene_depth import SceneDepth, parallax_gate


class ViewSynthesizer:
    def load_model(self, path):
        path = Path(path)
        state = torch.load(path.with_name("supervised_depth.pt"), map_location="cpu", weights_only=True)
        supervised = SceneDepth()
        supervised.load_state_dict(state["model"], strict=True)
        existing = FrozenView()
        existing.load_model(path)
        self.network = MotionDependentDepth(existing.network, supervised, state["fraction"]).eval()

    def predict(self, images, source_intrinsics, target_intrinsics, target_from_source):
        return self.network(images, source_intrinsics, target_intrinsics, target_from_source)


class MotionDependentDepth(nn.Module):
    def __init__(self, original, supervised, fraction):
        super().__init__()
        self.original = original
        self.supervised = supervised
        self.fraction = fraction

    def forward(self, source, source_k, target_k, pose):
        weight = self.fraction * parallax_gate(pose)
        active = weight > 0.0
        if not torch.any(active):
            return self.original(source, source_k, target_k, pose)
        mixture = self.original.network
        raw_depth = mixture.renderer.estimate_depth(source)
        native_scale = mixture.renderer.depth_scale * mixture.configs[0]["scale"]
        second = self.supervised(source[active]) / native_scale
        blended = raw_depth.clone()
        blended[active] = raw_depth[active].reciprocal().lerp(
            second.reciprocal(), weight[active, None, None],
        ).reciprocal()
        first_prediction, second_prediction = mixture.members(source, blended, (source_k, target_k, pose))
        prediction = first_prediction.lerp(second_prediction, mixture.fraction)
        return self.original.finish(prediction, source, self.original.sharpness, self.original.exposure)
