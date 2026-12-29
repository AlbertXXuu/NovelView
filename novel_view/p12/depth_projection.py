"""Expose the frozen forward projection and its target-view depth buffer."""

import torch


def splat_rgb_with_depth(images, depths, source_intrinsics, target_intrinsics, target_from_source):
    """Return RGB, boolean coverage, and nearest target depth in metres with zero in holes."""
    batch, _, height, width = images.shape
    pixel_count = height * width
    rows, columns = torch.meshgrid(
        torch.arange(height, dtype=images.dtype, device=images.device),
        torch.arange(width, dtype=images.dtype, device=images.device),
        indexing="ij",
    )
    pixels = torch.stack((columns, rows, torch.ones_like(rows))).reshape(3, pixel_count)
    source_rays = torch.linalg.solve(source_intrinsics, pixels.expand(batch, -1, -1))

    depth = depths.reshape(batch, pixel_count)
    valid_depth = torch.isfinite(depth) & (depth > 0)
    source_points = source_rays * torch.where(valid_depth, depth, 0.0).unsqueeze(1)
    rotation = target_from_source[:, :3, :3]
    translation = target_from_source[:, :3, 3:]
    target_points = rotation @ source_points + translation
    target_depth = target_points[:, 2]
    valid_depth &= torch.isfinite(target_depth) & (target_depth > 0)

    projected = target_intrinsics @ target_points
    denominator = torch.where(valid_depth, projected[:, 2], 1.0)
    u = projected[:, 0] / denominator
    v = projected[:, 1] / denominator
    candidate = valid_depth & (u > -1) & (u < width) & (v > -1) & (v < height)
    batch_ids, source_ids = torch.where(candidate)
    u, v = u[candidate], v[candidate]
    left, top = u.floor().long(), v.floor().long()
    du, dv = u - left, v - top

    xs = torch.stack((left, left + 1, left, left + 1), dim=1)
    ys = torch.stack((top, top, top + 1, top + 1), dim=1)
    weights = torch.stack(
        ((1 - du) * (1 - dv), du * (1 - dv), (1 - du) * dv, du * dv),
        dim=1,
    )
    # Omit tiny contributions caused by float32 rounding at integer projections.
    on_canvas = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height) & (weights > 1e-4)
    sample, corner = torch.where(on_canvas)
    batch_ids, source_ids = batch_ids[sample], source_ids[sample]
    destination = batch_ids * pixel_count + ys[sample, corner] * width + xs[sample, corner]
    weights = weights[sample, corner]
    distances = target_depth[batch_ids, source_ids]

    nearest = images.new_full((batch * pixel_count,), float("inf"))
    nearest.scatter_reduce_(0, destination, distances, reduce="amin", include_self=True)
    # Within 1 cm of the nearest surface, keep the bilinear color blend.
    survives = distances <= nearest[destination] + 0.01
    destination, weights = destination[survives], weights[survives]
    batch_ids, source_ids = batch_ids[survives], source_ids[survives]

    coverage = images.new_zeros(batch * pixel_count)
    coverage.scatter_add_(0, destination, weights)
    source_rgb = images.reshape(batch, 3, pixel_count).transpose(1, 2)
    weighted_rgb = source_rgb[batch_ids, source_ids] * weights.unsqueeze(1)
    result = images.new_zeros((batch * pixel_count, 3))
    result.index_add_(0, destination, weighted_rgb)

    visible = coverage > 0
    result /= torch.where(visible, coverage, 1.0).unsqueeze(1)
    rgb = result.reshape(batch, height, width, 3).permute(0, 3, 1, 2).contiguous()
    nearest_depth = torch.where(visible, nearest, 0.0).reshape(batch, 1, height, width)
    return rgb.clamp_(0.0, 1.0), visible.reshape(batch, 1, height, width), nearest_depth
