from torch import nn

from .inverse_geometry import render_inverse_soft_adaptive
from .refinement import RegisteredRefiner, ViewRefiner, make_features, refine_views


class AveragedRefiners(nn.Module):
    def __init__(self, renderer, states, fraction, incumbent_fraction=None):
        super().__init__()
        configs = [state["fusion_config"] for state in states]
        if (len(configs) not in (2, 3) or any(configs[0]["scale"] != config["scale"] for config in configs)
                or any(config["fusion"] != "input" for config in configs)):
            raise ValueError("Each model must refine the same geometric input.")
        if (len(configs) == 3) != (incumbent_fraction is not None):
            raise ValueError("Three models require an incumbent blend fraction.")
        self.renderer = renderer
        self.models = nn.ModuleList(ViewRefiner(state["width"]) for state in states)
        for model, state in zip(self.models, states):
            model.load_state_dict(state["model"])
        self.configs = configs
        self.fraction = fraction
        self.incumbent_fraction = incumbent_fraction

    def members(self, source, depth, cameras, return_visibility=False):
        metric_depth = depth * (self.configs[0]["scale"] * self.renderer.depth_scale)
        geometry, visible = render_inverse_soft_adaptive(
            source, metric_depth, cameras, self.renderer.plane.depth_metres.item(),
        )
        device = next(self.models.parameters()).device
        features = make_features(geometry, visible, source, *cameras).to(device)
        predictions = []
        for model, config in zip(self.models, self.configs):
            strength = config["strength"]
            if config.get("hole_strength", strength) != strength:
                strength = torch.where(features[:, 6:7] > 0.5, strength, config["hole_strength"])
            predictions.append(features[:, :3].lerp(refine_views(model, features, config["view_mode"]), strength))
        if self.incumbent_fraction is not None:
            incumbent = predictions[0].lerp(predictions[1], self.incumbent_fraction)
            return incumbent, predictions[2]
        if return_visibility:
            return (*predictions, visible)
        return tuple(predictions)

    def forward(self, source, source_k, target_k, pose):
        estimated = self.renderer.estimate_depth(source)
        first, second = self.members(source, estimated, (source_k, target_k, pose))
        return first.lerp(second, self.fraction)
