"""A conservative colour residual for target rays outside the source field of view."""

import torch
from torch import nn
from torch.nn import functional as F


def classify(ks, kt, pose, visible):
    # Intersect source frustum halfspaces with a target ray over [0.1,10] m.
    n, _, h, w = visible.shape
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    pix = torch.stack([x, y, torch.ones_like(x)]).double().reshape(3, -1)
    inv = torch.linalg.inv(pose.double())
    a = ks.double() @ inv[:, :3, :3] @ torch.linalg.inv(kt.double()) @ pix
    b = ks.double() @ inv[:, :3, 3:4]
    planes = a.new_tensor(
        [[0, 0, 1], [1, 0, 0.5], [-1, 0, w - 0.5], [0, 1, 0.5], [0, -1, h - 0.5]]
    )
    s, c = planes @ a, planes @ b
    d = -c / s
    lo = torch.where(s > 0, d, -torch.inf).amax(1).clamp_min(0.1)
    hi = torch.where(s < 0, d, torch.inf).amin(1).clamp_max(10)
    impossible = (lo > hi) | ((s == 0) & (c < 0)).any(1)
    m = impossible.reshape(n, 1, h, w) & ~visible.bool()
    # Sample a reflected texture reference at the infinite depth homography.
    uv = (a[:, :2] / a[:, 2:].clamp_min(1e-6)).reshape(n, 2, h, w).float()
    grid = (uv + 0.5) * uv.new_tensor([2 / w, 2 / h])[None, :, None, None] - 1
    return m, grid.permute(0, 2, 3, 1).clamp(-4, 4)


def pack(source, ks, kt, pose, visible, pred, risk):
    mask, grid = classify(ks, kt, pose, visible)
    mirror = F.grid_sample(source, grid, padding_mode="reflection", align_corners=False)
    distance = (grid.abs() - 1).clamp(0, 1).amax(-1).unsqueeze(1)
    # No target or true depth enters the features.
    inputs = torch.cat(
        [
            pred - 0.45,
            mirror - 0.45,
            (pred - mirror).abs(),
            visible.float(),
            mask.float(),
            (risk * 10).clamp(0, 2),
            distance,
        ],
        1,
    )
    return F.avg_pool2d(inputs, 4), mask


class BorderNet(nn.Module):
    def __init__(self, detail=False):
        super().__init__()

        def layer(c, k, stride=1, d=1):
            return nn.Sequential(
                nn.Conv2d(c, k, 3, stride=stride, padding=d, dilation=d),
                nn.GroupNorm(4, k),
                nn.SiLU(),
            )

        self.first = nn.Sequential(layer(13, 24), layer(24, 24))
        self.deep = nn.Sequential(
            layer(24, 40, 2), layer(40, 40), layer(40, 40, d=2), layer(40, 32)
        )
        self.merge = nn.Sequential(
            layer(56, 24), layer(24, 16), nn.Conv2d(16, 4 if detail else 3, 1)
        )
        nn.init.zeros_(self.merge[-1].weight)
        nn.init.zeros_(self.merge[-1].bias)

    def forward(self, x):
        skip = self.first(x)
        mid = F.interpolate(
            self.deep(skip), size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        z = self.merge(torch.cat((skip, mid), 1))
        rgb = 0.35 * torch.tanh(z[:, :3])
        return (
            torch.cat((rgb, torch.sigmoid(z[:, 3:] - 1)), 1) if z.shape[1] == 4 else rgb
        )


def correct(net, x, pred, mask, strength=1.0, feather=False):
    delta = F.interpolate(
        net(x), size=pred.shape[-2:], mode="bilinear", align_corners=False
    )
    if delta.shape[1] == 4:
        low = F.avg_pool2d(pred, 9, stride=1, padding=4, count_include_pad=False)
        delta = delta[:, :3] + delta[:, 3:] * (low - pred)
    if feather:
        density = F.avg_pool2d(
            mask.float(), 9, stride=1, padding=4, count_include_pad=False
        )
        strength = strength * (2 * density - 1).clamp(0, 1)
    return torch.where(mask, (pred + strength * delta).clamp(0, 1), pred)
