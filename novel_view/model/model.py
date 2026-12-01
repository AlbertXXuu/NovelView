"""Single-image view synthesis with metric depth and CPU reprojection."""

import math
from pathlib import Path

import torch
from torch import nn

if __package__:
    from .geometry import splat_rgb
    from .metric_depth import MetricDepth
    from .plane import PlaneRenderer
    from .plane_border import plane_outputs
else:
    from geometry import splat_rgb
    from metric_depth import MetricDepth
    from plane import PlaneRenderer
    from plane_border import plane_outputs


class MetricViewRenderer(nn.Module):
    def __init__(self, weights_path, plane_depth_metres, depth_scale=1.0, input_size=280):
        super().__init__()
        if not math.isfinite(plane_depth_metres) or plane_depth_metres <= 0:
            raise ValueError("Plane depth must be finite and positive.")
        if not math.isfinite(depth_scale) or depth_scale <= 0:
            raise ValueError("Depth scale must be finite and positive.")
        if type(input_size) is not int or input_size <= 0:
            raise ValueError("Depth input size must be a positive integer.")
        self.depth_model = MetricDepth(weights_path)
        self.plane = PlaneRenderer(plane_depth_metres)
        self.depth_scale = depth_scale
        self.input_size = input_size

    def estimate_depth(self, images, input_size=None):
        """Estimate unscaled metric depth with bounded depth-network activation memory."""
        size = self.input_size if input_size is None else input_size
        if images.shape[0] <= 4:
            return self.depth_model(images, input_size=size)
        return torch.cat(
            [self.depth_model(batch, input_size=size) for batch in images.split(4)], dim=0
        )

    def render(
        self, images, depths, source_intrinsics, target_intrinsics, target_from_source, *,
        depth_scale=None,
    ):
        """Return the filled RGB prediction and the mask of reprojected pixels."""
        scale = self.depth_scale if depth_scale is None else depth_scale
        rendered, coverage = splat_rgb(
            images, depths * scale, source_intrinsics, target_intrinsics, target_from_source
        )
        fallback = self.plane(images, source_intrinsics, target_intrinsics, target_from_source)
        return torch.where(coverage, rendered, fallback), coverage

    def forward(self, images, source_intrinsics, target_intrinsics, target_from_source):
        depths = self.estimate_depth(images)
        rendered, _ = self.render(
            images, depths, source_intrinsics, target_intrinsics, target_from_source
        )
        return rendered

class BorderPlaneRenderer(PlaneRenderer):
    def forward(self, images, source_intrinsics, target_intrinsics, target_from_source):
        _, border, _ = plane_outputs(
            self, images, source_intrinsics, target_intrinsics, target_from_source
        )
        return border


class ViewSynthesizer:
    def load_model(self, path):
        config_path = Path(path)
        config = torch.load(config_path, map_location="cpu", weights_only=True)
        if not isinstance(config, dict) or set(config) != {
            "plane_depth_metres", "depth_scale", "input_size"
        }:
            raise ValueError("Invalid model configuration.")
        self.network = MetricViewRenderer(
            weights_path=config_path.with_name("depth_weights.pth"), **config
        )
        self.network.plane = BorderPlaneRenderer(config["plane_depth_metres"])
        self.network.eval()

    def predict(self, images, source_intrinsics, target_intrinsics, target_from_source):
        return self.network(images, source_intrinsics, target_intrinsics, target_from_source)
