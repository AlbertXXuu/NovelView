"""CPU inference for a frozen-depth, geometry-and-refinement candidate."""

from pathlib import Path

import torch
from torch import nn

from ..model.model import ViewSynthesizer as FrozenDepth
from .refinement import RegisteredRefiner, ViewRefiner


class ViewSynthesizer:
    def load_model(self, path):
        path = Path(path)
        base = FrozenDepth()
        base.load_model(path)
        state = torch.load(path.with_name("refiner.pt"), map_location="cpu", weights_only=True)
        if state.get("depth_flip", False):
            base.network.depth_model = HorizontalDepth(base.network.depth_model)
        if "models" in state:
            from .fusion_runtime import AveragedRefiners
            network = AveragedRefiners(base.network, state["models"], state["fraction"])
        else:
            refiner = ViewRefiner(state["width"])
            refiner.load_state_dict(state["model"], strict=True)
            if "fusion_config" in state:
                from .fusion_runtime import FusedRenderer
                network = FusedRenderer(base.network, refiner, **state["fusion_config"])
            else:
                network = RegisteredRefiner(
                    base.network, refiner, state["strength"], state.get("hole_strength"),
                    state.get("view_mode", "none"),
                )
        if "finish" in state:
            from .finishing import finish
            network = FinishedRenderer(network, finish, *state["finish"])
        self.network = network.eval()

    def predict(self, images, source_intrinsics, target_intrinsics, target_from_source):
        return self.network(images, source_intrinsics, target_intrinsics, target_from_source)


class FinishedRenderer(nn.Module):
    def __init__(self, network, finish, sharpness, exposure):
        super().__init__()
        self.network = network
        self.finish = finish
        self.sharpness = sharpness
        self.exposure = exposure

    def forward(self, source, source_intrinsics, target_intrinsics, pose):
        prediction = self.network(source, source_intrinsics, target_intrinsics, pose)
        return self.finish(prediction, source, self.sharpness, self.exposure)


class HorizontalDepth(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, images, input_size=280):
        return self.network(images.flip(-1), input_size=input_size).flip(-1)
