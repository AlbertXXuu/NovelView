"""Compare the frozen inverse plane and boundary extension with one projection solve."""

import torch
from torch.nn import functional as F


def plane_outputs(network, images, source_intrinsics, target_intrinsics, target_from_source):
    """Return original RGB, edge-extended RGB, and the valid out-of-view N1HW mask."""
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
    plane_transform[:, :, 2] += target_from_source[:, :3, 3] / network.depth_metres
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
    solvable = (solve_info == 0)[:, None, None] & in_front
    visible = solvable & (grid.abs() <= 1.0).all(dim=-1)
    outside = solvable & torch.isfinite(grid).all(dim=-1) & ~visible

    sample_grid = torch.where((visible | outside)[..., None], grid.clamp(-1.0, 1.0), 0.0)
    warped = F.grid_sample(
        images, sample_grid, mode="bilinear", padding_mode="border", align_corners=False
    )
    original = torch.where(visible[:, None], warped, images).clamp(0.0, 1.0)
    plane_outside = outside[:, None]
    border = torch.where(plane_outside, warped, original).clamp(0.0, 1.0)
    return original, border, plane_outside
