"""Batched RGB adapter for the official Depth Anything V2 Hypersim Small weights."""

import math

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .vendor_depth_anything_v2.dpt import DepthAnythingV2
else:
    from vendor_depth_anything_v2.dpt import DepthAnythingV2


class MetricDepth(nn.Module):
    def __init__(self, weights_path):
        super().__init__()
        with torch.device("cpu"):
            self.model = DepthAnythingV2(
                encoder="vits",
                features=64,
                out_channels=[48, 96, 192, 384],
                max_depth=20.0,
            )
            self.register_buffer(
                "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False
            )
            self.register_buffer(
                "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False
            )
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.requires_grad_(False).eval()

    def forward(self, images, input_size=280):
        """Predict metres at the input image resolution on the module's device."""
        if input_size <= 0:
            raise ValueError("The lower-bound input size must be positive.")
        height, width = images.shape[-2:]
        scale = input_size / min(height, width)
        minimum_patches = math.ceil(input_size / 14)
        size = tuple(
            14 * max(minimum_patches, round(side * scale / 14)) for side in (height, width)
        )
        resized = F.interpolate(images, size=size, mode="bicubic", align_corners=False)
        depth = self.model((resized - self.mean) / self.std)
        return F.interpolate(
            depth.unsqueeze(1), size=(height, width), mode="bilinear", align_corners=True
        ).squeeze(1)
