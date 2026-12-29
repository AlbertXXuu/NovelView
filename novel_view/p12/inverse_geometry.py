"""CPU geometric alternatives to the frozen NovelView border renderer."""

from time import perf_counter

import torch
from torch.nn.functional import grid_sample

from .depth_projection import splat_rgb_with_depth
from ..model.model import BorderPlaneRenderer
from ..model.plane_border import plane_outputs


class InverseProjector:
    """Trace target-camera rays back to the RGB and depth in the source image."""

    def __init__(self, source, source_depth, source_k, target_k, target_from_source):
        self.source_rgbd = torch.cat((source, source_depth.unsqueeze(1)), dim=1)
        self.source_k = source_k
        self.batch, _, self.height, self.width = source.shape
        rows, columns = torch.meshgrid(
            torch.arange(self.height, dtype=source.dtype),
            torch.arange(self.width, dtype=source.dtype),
            indexing="ij",
        )
        pixels = torch.stack((columns, rows, torch.ones_like(rows))).flatten(1)
        target_rays = torch.linalg.solve(target_k, pixels.expand(self.batch, -1, -1))
        source_from_target_r = target_from_source[:, :3, :3].transpose(1, 2)
        self.rays = source_from_target_r @ target_rays
        self.offset = -(source_from_target_r @ target_from_source[:, :3, 3:])
        self.slope = self.rays[:, 2].reshape(self.batch, 1, self.height, self.width)
        self.source_offset = self.offset[:, 2, :, None, None]
        self.in_front = self.slope > 1e-5

    def target_depth(self, source_depth):
        denominator = torch.where(self.in_front, self.slope, 1.0)
        return (source_depth - self.source_offset) / denominator

    def sample(self, target_depth, *, cubic=False):
        points = self.rays * target_depth.reshape(self.batch, 1, -1) + self.offset
        coords = (self.source_k @ points).reshape(self.batch, 3, self.height, self.width)
        source_depth = coords[:, 2:3]
        valid = self.in_front & (target_depth > 0.03) & torch.isfinite(source_depth) & (source_depth > 0.03)
        denominator = torch.where(valid, source_depth, 1.0)
        x = 2 * (coords[:, 0:1] / denominator + 0.5) / self.width - 1
        y = 2 * (coords[:, 1:2] / denominator + 0.5) / self.height - 1
        grid = torch.cat((x, y), dim=1)
        valid = valid & torch.isfinite(grid).all(dim=1, keepdim=True)
        inside = valid & (grid.abs() <= 1).all(dim=1, keepdim=True)
        grid = torch.where(valid, grid.clamp(-1, 1), 0.0).permute(0, 2, 3, 1)
        rgbd = grid_sample(
            self.source_rgbd, grid, mode="bilinear", padding_mode="border", align_corners=False
        )
        sample_difference = (rgbd[:, 3:] - source_depth).abs() / source_depth.clamp_min(0.03)
        color = rgbd[:, :3]
        if cubic:
            color = grid_sample(
                self.source_rgbd[:, :3], grid, mode="bicubic", padding_mode="border", align_corners=False
            )
        return color.clamp(0.0, 1.0), rgbd[:, 3:], sample_difference, valid, inside

    def guided_sample(self, initial_target_depth, steps=3):
        depth = initial_target_depth
        for _ in range(steps):
            _, observed, _, valid, _ = self.sample(depth)
            next_depth = self.target_depth(observed)
            depth = torch.where(valid, 0.25 * depth + 0.75 * next_depth, depth)
        return self.sample(depth)

    def plane_sweep(self, plane_depth):
        best_error = torch.full_like(self.slope, float("inf"))
        selected_depth = self.target_depth(plane_depth)
        for scale in (0.55, 0.72, 0.90, 1.10, 1.35, 1.70, 2.25):
            candidate_depth = self.target_depth(plane_depth * scale)
            _, _, difference, _, inside = self.sample(candidate_depth)
            error = difference + 0.012 * abs(scale - 1.0)
            take = inside & (error < best_error)
            best_error = torch.where(take, error, best_error)
            selected_depth = torch.where(take, candidate_depth, selected_depth)
        refined = self.guided_sample(selected_depth, steps=2)
        image, _, difference, _, inside = refined
        confidence = torch.isfinite(best_error) & (best_error < 0.24) & inside & (difference < 0.12)
        return image, confidence


def frozen_projection(source, source_depth, cameras, plane_depth):
    projected, visible, target_depth = splat_rgb_with_depth(source, source_depth, *cameras)
    frozen_plane = BorderPlaneRenderer(plane_depth)
    _, baseline_fill, plane_outside = plane_outputs(frozen_plane, source, *cameras)
    baseline = torch.where(visible, projected, baseline_fill)
    return projected, visible, target_depth, baseline, plane_outside


def guided_holes(projector, initial, visible, plane_outside):
    guided, _, difference, valid, guided_inside = projector.guided_sample(initial)
    good = ~visible & guided_inside & (difference < 0.12)
    adaptive = (~visible & plane_outside & valid & (difference < 0.12)) | good
    return guided, good, adaptive


def confidence_mix(base, backward_rgb, visible, inside, agreement):
    trust = torch.where(visible & inside, 0.95 * (1 - agreement / 0.08).clamp(0, 1), 0.0)
    return torch.lerp(base, backward_rgb, trust)


def render_inverse_soft_adaptive(source, source_depth, cameras, plane_depth):
    """Render the selected variant. Source depth is already scaled to metres."""
    _, visible, target_depth, baseline, plane_outside = frozen_projection(
        source, source_depth, cameras, plane_depth
    )
    projector = InverseProjector(source, source_depth, *cameras)
    initial = projector.target_depth(plane_depth)
    backward_rgb, _, agreement, _, inside = projector.sample(torch.where(visible, target_depth, initial))
    guided, _, adaptive = guided_holes(projector, initial, visible, plane_outside)
    filled = torch.where(adaptive, guided, baseline)
    return confidence_mix(filled, backward_rgb, visible, inside, agreement), visible
