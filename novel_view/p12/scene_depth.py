"""Compact RGB-to-metric-depth encoder and residual skip decoder."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def convolution(channels_in, channels_out):
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, 3, padding=1, bias=False),
        nn.GroupNorm(4, channels_out),
        nn.SiLU(inplace=True),
    )


class JoinSkip(nn.Module):
    def __init__(self, incoming, skip, width):
        super().__init__()
        self.fuse = convolution(incoming + skip, width)

    def forward(self, deeper, skip):
        resized = F.interpolate(deeper, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat((resized, skip), dim=1))


class SceneDepth(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.encoder = efficientnet_b0(weights=weights).features[:7]
        self.deep = convolution(192, 72)
        self.join = nn.ModuleList((JoinSkip(72, 112, 56), JoinSkip(56, 40, 40),
                                   JoinSkip(40, 24, 28), JoinSkip(28, 16, 20)))
        self.output = nn.Conv2d(20, 1, 3, padding=1)
        nn.init.normal_(self.output.weight, std=0.01)
        nn.init.zeros_(self.output.bias)
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).reshape(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).reshape(1, 3, 1, 1))

    def forward(self, images, input_size=280):
        value = (images - self.mean) / self.std
        skip = []
        for index, layer in enumerate(self.encoder):
            value = layer(value)
            if index in (1, 2, 3, 5):
                skip.append(value)
        value = self.deep(value)
        for decoder, features in zip(self.join, reversed(skip), strict=True):
            value = decoder(value, features)
        log_relative = self.output(value).tanh()
        log_relative = F.interpolate(log_relative, size=images.shape[-2:], mode="bilinear", align_corners=False)
        return (log_relative[:, 0].float() * 1.95 + 0.25).exp()


def parallax_gate(pose):
    """Compare lateral parallax at a one-metre reference with camera rotation."""
    angle = ((pose[:, 0, 0] + pose[:, 1, 1] + pose[:, 2, 2] - 1) * 0.5).clamp(-1, 1).acos()
    lateral = torch.linalg.vector_norm(pose[:, :2, 3], dim=1)
    ratio = lateral / (angle + 0.025)
    return ((ratio - 0.25) / 0.55).clamp(0.0, 1.0)
