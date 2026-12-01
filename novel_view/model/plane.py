"""Fixed-depth plane reprojection for a single calibrated RGB view."""

import torch
from torch import nn
from torch.nn import functional as F


class PlaneRenderer(nn.Module):
    def __init__(self, depth_metres=1.0):
        super().__init__()
        self.register_buffer("depth_metres", torch.tensor(depth_metres, dtype=torch.float32))

    def forward(self, images, source_intrinsics, target_intrinsics, target_from_source):
        batch, _, height, width = images.shape
        rows, columns = torch.meshgrid(
            torch.arange(height, dtype=images.dtype, device=images.device),
            torch.arange(width, dtype=images.dtype, device=images.device),
            indexing="ij",
        )
        pixels = torch.stack((columns, rows, torch.ones_like(rows))).flatten(1)
        target_rays = torch.linalg.solve(target_intrinsics, pixels.expand(batch, -1, -1))

        # X_target = (R + t n^T / d) X_source for the source plane z = d.
        plane_transform = target_from_source[:, :3, :3].clone()
        plane_transform[:, :, 2] += target_from_source[:, :3, 3] / self.depth_metres
        source_rays, solve_info = torch.linalg.solve_ex(plane_transform, target_rays)
        x, y, z = (source_intrinsics @ source_rays).reshape(batch, 3, height, width).unbind(dim=1)
        in_front = torch.isfinite(z) & (z > 1e-6)
        denominator = torch.where(in_front, z, 1.0)
        grid = torch.stack(
            (
                2.0 * (x / denominator + 0.5) / width - 1.0,
                2.0 * (y / denominator + 0.5) / height - 1.0,
            ),
            dim=-1,
        )
        visible = (
            (solve_info == 0)[:, None, None]
            & in_front
            & (grid.abs() <= 1.0).all(dim=-1)
        )
        sample_grid = torch.where(visible[..., None], grid, 0.0)
        warped = F.grid_sample(
            images, sample_grid, mode="bilinear", padding_mode="border", align_corners=False
        )
        return torch.where(visible[:, None], warped, images).clamp(0.0, 1.0)
