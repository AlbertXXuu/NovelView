"""Differentiable float32 Gaussian-window RGB SSIM for optimization."""

import torch
from torch import nn
from torch.nn import functional as F


class WindowSSIM(nn.Module):
    def __init__(self):
        super().__init__()
        offsets = torch.arange(11, dtype=torch.float32) - 5
        kernel = torch.exp(-offsets.square() / (2 * 1.5**2))
        kernel /= kernel.sum()
        self.register_buffer("horizontal", kernel.reshape(1, 1, 1, 11).repeat(15, 1, 1, 1))
        self.register_buffer("vertical", kernel.reshape(1, 1, 11, 1).repeat(15, 1, 1, 1))

    def forward(self, prediction, target):
        values = torch.cat((prediction, target, prediction.square(), target.square(),
                            prediction * target), dim=1)
        filtered = F.conv2d(F.conv2d(values, self.horizontal, groups=15), self.vertical, groups=15)
        mean_p, mean_t, second_p, second_t, cross = filtered.split(3, dim=1)
        var_p = (second_p - mean_p.square()).clamp_min(0)
        var_t = (second_t - mean_t.square()).clamp_min(0)
        covariance = cross - mean_p * mean_t
        numerator = (2 * mean_p * mean_t + 0.01**2) * (2 * covariance + 0.03**2)
        denominator = (mean_p.square() + mean_t.square() + 0.01**2) * (var_p + var_t + 0.03**2)
        return (numerator / denominator).clamp(-1, 1)
