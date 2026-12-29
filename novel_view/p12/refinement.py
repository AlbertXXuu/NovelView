"""Camera-conditioned full-image correction for frozen border renders."""

import torch
from torch import nn
from torch.nn import functional as F


RGB_CHANNELS = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)
FLOW_CHANNELS = ((13, 15), (14, 16))
PLANE_METRES = 0.955


def pixel_grid(height, width, *, dtype, device):
    yy, xx = torch.meshgrid(
        torch.arange(height, dtype=dtype, device=device),
        torch.arange(width, dtype=dtype, device=device),
        indexing="ij",
    )
    return torch.stack((xx, yy, torch.ones_like(xx)))


def normalize_grid(pixels, height, width):
    scale = pixels.new_tensor((2 / width, 2 / height))[:, None, None]
    return ((pixels + 0.5) * scale - 1).permute(0, 2, 3, 1)


def sample(images, pixels):
    height, width = images.shape[-2:]
    return F.grid_sample(
        images, normalize_grid(pixels, height, width),
        mode="bilinear", padding_mode="border", align_corners=False,
    )


def project(source, source_k, target_k, pose, inverse_depth):
    count, _, height, width = source.shape
    pixels = pixel_grid(height, width, dtype=source.dtype, device=source.device)
    rays = torch.linalg.solve(target_k, pixels.flatten(1).expand(count, -1, -1))
    homography = pose[:, :3, :3].clone()
    homography[:, :, 2] += pose[:, :3, 3] * inverse_depth
    estimate, info = torch.linalg.solve_ex(homography, rays)
    projection = (source_k @ estimate).reshape(count, 3, height, width)
    z = projection[:, 2:]
    valid = (z > 1e-6) & torch.isfinite(projection).all(dim=1, keepdim=True)
    valid &= (info == 0).reshape(count, 1, 1, 1)
    xy = torch.where(valid, projection[:, :2] / z.clamp_min(1e-6), pixels[:2]).clamp(-4096, 4096)
    in_view = valid & (xy[:, :1] >= -0.5) & (xy[:, :1] <= width - 0.5)
    in_view &= (xy[:, 1:] >= -0.5) & (xy[:, 1:] <= height - 0.5)
    return sample(source, xy), (xy - pixels[:2]) / 32.0, in_view


def make_features(base_rgb, visible, source, source_k, target_k, pose):
    plane_rgb, plane_displacement, plane_visible = project(source, source_k, target_k, pose, 1 / PLANE_METRES)
    rotation_rgb, rotation_displacement, rotation_visible = project(source, source_k, target_k, pose, 0.0)
    return torch.cat((
        base_rgb, source, visible, plane_rgb, rotation_rgb,
        plane_displacement, rotation_displacement, plane_visible, rotation_visible,
    ), dim=1)


def flip_features(features, axes):
    flipped = features.flip(axes)
    for axis in axes:
        flipped[:, FLOW_CHANNELS[-axis - 1]] *= -1
    return flipped


def refine_views(model, features, mode="none"):
    refit = model(features)
    flips = {"none": (), "horizontal": ((-1,),), "all": ((-1,), (-2,), (-1, -2))}[mode]
    for axes in flips:
        refit = refit + model(flip_features(features, axes)).flip(axes)
    return refit / (1 + len(flips))


def blend_regions(features, refined, strength, hole_strength):
    fractions = torch.where(features[:, 6:7] > 0.5, strength, hole_strength)
    return features[:, :3].lerp(refined, fractions).clamp(0, 1)


class ConvBlock(nn.Sequential):
    def __init__(self, channels_in, channels_out, stride=1):
        super().__init__(
            nn.Conv2d(channels_in, channels_out, 3, padding=1, stride=stride),
            nn.GroupNorm(4, channels_out),
            nn.SiLU(),
            nn.Conv2d(channels_out, channels_out, 3, padding=1),
            nn.GroupNorm(4, channels_out),
            nn.SiLU(),
        )


class ViewRefiner(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        widths = (width, width * 2, width * 3, width * 4)
        self.encoders = nn.ModuleList([
            ConvBlock(19, widths[0]),
            *(ConvBlock(small, large, stride=2) for small, large in zip(widths, widths[1:])),
        ])
        self.decoders = nn.ModuleList(
            ConvBlock(small + large, small)
            for small, large in zip(reversed(widths[:-1]), reversed(widths[1:]))
        )
        self.head = nn.Conv2d(width, 9, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[7:9].fill_(-4.0)

    def forward(self, features):
        features = features.contiguous(memory_format=torch.channels_last)
        encoded = features
        skips = []
        for encoder in self.encoders:
            encoded = encoder(encoded)
            skips.append(encoded)
        for decoder, skip in zip(self.decoders, reversed(skips[:-1])):
            upsampled = F.interpolate(encoded, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            encoded = decoder(torch.cat((upsampled, skip), dim=1))
        controls = self.head(encoded).float()
        base, source = features[:, :3].float(), features[:, 3:6].float()
        height, width = base.shape[-2:]
        pixels = pixel_grid(height, width, dtype=base.dtype, device=base.device)[:2].unsqueeze(0)
        adjusted_base = sample(base, pixels + 5.0 * controls[:, :2].tanh())
        source_shift = 18.0 * controls[:, 2:4].tanh()
        plane = sample(source, pixels + 32.0 * features[:, 13:15] + source_shift)
        rotation = sample(source, pixels + 32.0 * features[:, 15:17] + source_shift)
        blend = controls[:, 7:9].sigmoid()
        corrected = adjusted_base.lerp(plane.lerp(rotation, blend[:, 1:]), blend[:, :1])
        return (corrected + 0.28 * controls[:, 4:7].tanh()).clamp(0, 1)


class RegisteredRefiner(nn.Module):
    def __init__(self, frozen_renderer, refiner, strength=1.0, hole_strength=None, mode="none"):
        super().__init__()
        self.frozen_renderer = frozen_renderer
        self.refiner = refiner
        self.strength = float(strength)
        self.hole_strength = self.strength if hole_strength is None else float(hole_strength)
        self.mode = mode

    def forward(self, source, source_k, target_k, pose):
        depth = self.frozen_renderer.estimate_depth(source)
        base, visible = self.frozen_renderer.render(source, depth, source_k, target_k, pose)
        features = make_features(base, visible, source, source_k, target_k, pose)
        return blend_regions(features, refine_views(self.refiner, features, self.mode), self.strength, self.hole_strength)
