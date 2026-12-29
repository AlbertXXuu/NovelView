"""Candidate colour selection for unsupported rays inside the source frustum."""
import torch
from torch import nn
from torch.nn import functional as F


def proposals(source, ks, kt, pose, depths=(0.48, 0.68, 0.92, 1.26, 1.9, 3.8)):
    """Follow a target pixel's epipolar line in the source at fixed target depths."""
    n, _, h, w = source.shape
    y, x = torch.meshgrid(torch.arange(h, device=source.device),
                          torch.arange(w, device=source.device), indexing="ij")
    p = torch.stack((x, y, torch.ones_like(y))).reshape(1, 3, -1).float()
    r = pose[:, :3, :3].transpose(-1, -2)
    a = ks @ r
    # K_s R^T (K_t^-1 p - t / Z) is proportional to the source pixel.
    base = (a @ torch.linalg.inv(kt)) @ p
    shift = a @ pose[:, :3, 3:4]
    uvz = base[:, None] - shift[:, None] / source.new_tensor(depths)[None, :, None, None]
    xy = uvz[:, :, :2] / uvz[:, :, 2:].clamp_min(1e-6)
    grid = ((xy + .5) * source.new_tensor([2/w, 2/h])[None, None, :, None] - 1)
    valid = (grid.abs().amax(2) <= 1) & (uvz[:, :, 2] > 1e-6)
    grid = grid.permute(0, 1, 3, 2).reshape(n, -1, w, 2)
    rgb = F.grid_sample(source, grid, padding_mode="border", align_corners=False)
    return rgb.reshape(n, 3, -1, h, w).transpose(1, 2), valid.view(n, -1, h, w)


def local_donors(base,seen):
    h,w=base.shape[-2:]
    a=F.pad(torch.cat([base,seen],1),(6,6,6,6))
    options=[a[:,:,6+y:6+y+h,6+x:6+x+w] for x,y in
             ((-6,0),(-2,0),(2,0),(6,0),(0,-3),(0,3))]
    stack=torch.stack(options,1)
    return stack[:,:,:3],stack[:,:,3].bool()


class RayRepair(nn.Module):
    """Keep the frozen prediction as one option; change only the allowed pixels."""
    def __init__(self, channels=32):
        super().__init__()
        def layer(i, o, d=1):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=d, dilation=d),
                                 nn.GroupNorm(4, o), nn.SiLU())
        self.local = nn.Sequential(layer(29, channels), layer(channels, channels))
        self.context = nn.Sequential(nn.AvgPool2d(2), layer(channels, 40),
                                     layer(40, 40, 2), layer(40, 40, 4), layer(40, 32))
        self.head = nn.Sequential(layer(channels+32, channels), nn.Conv2d(channels, 10, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        with torch.no_grad():
            self.head[-1].bias[0] = 4.

    def forward(self, base, visible, mask, rgb, valid):
        delta = rgb - base[:, None]
        inputs = torch.cat((base - 0.45, visible.float(), mask.float(),
                            (delta * valid[:, :, None]).flatten(1, 2), valid.float()), 1)
        f = self.local(inputs)
        ctx = F.interpolate(self.context(f), size=f.shape[-2:], mode='bilinear', align_corners=False)
        y = self.head(torch.cat([f, ctx], 1)).float()
        logits = torch.cat((y[:, :1], y[:, 1:7].masked_fill(~valid, -100.)), 1)
        weights = logits.softmax(1)[:, 1:]
        change = (weights[:, :, None] * delta).sum(1) + 0.30 * y[:, 7:].tanh()
        return torch.where(mask, (base + change).clamp(0, 1), base)
