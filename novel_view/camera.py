"""Shared 160 by 120 pinhole camera validation."""

import json

import torch


def parse_camera(raw):
    data = json.loads(raw.decode("utf-8"))
    source = torch.as_tensor(data["source_intrinsics"], dtype=torch.float32)
    target = torch.as_tensor(data["target_intrinsics"], dtype=torch.float32)
    transforms = torch.as_tensor(data["target_from_source"], dtype=torch.float32)
    if transforms.shape == (4, 4):
        transforms = transforms.unsqueeze(0)
    if transforms.ndim != 3 or transforms.shape[0] == 0 or transforms.shape[-2:] != (4, 4):
        raise ValueError("target_from_source needs a 4×4 matrix or a nonempty list of them.")
    if source.shape != (3, 3):
        raise ValueError("source_intrinsics needs one 3×3 matrix.")
    if target.shape == (3, 3):
        target = target.expand(len(transforms), -1, -1)
    if target.shape != (len(transforms), 3, 3):
        raise ValueError("target_intrinsics needs a 3×3 matrix for every pose, or one shared matrix.")
    for intrinsics in (source.unsqueeze(0), target):
        if (
            not torch.isfinite(intrinsics).all()
            or not (intrinsics[:, 0, 0] > 0).all()
            or not (intrinsics[:, 1, 1] > 0).all()
            or not torch.allclose(intrinsics[:, 2], intrinsics.new_tensor([0, 0, 1]).expand_as(intrinsics[:, 2]))
            or (torch.linalg.det(intrinsics).abs() <= 1e-12).any()
        ):
            raise ValueError("Intrinsics must be finite invertible pinhole camera matrices.")
    rotation = transforms[:, :3, :3]
    if (
        not torch.isfinite(transforms).all()
        or not torch.allclose(transforms[:, 3], transforms.new_tensor([0, 0, 0, 1]).expand_as(transforms[:, 3]))
        or not torch.allclose(rotation @ rotation.mT, torch.eye(3).expand_as(rotation), atol=1e-4)
        or not torch.allclose(torch.linalg.det(rotation), torch.ones(len(rotation)), atol=1e-4)
    ):
        raise ValueError("target_from_source must contain finite rigid transforms.")
    return source, target.contiguous(), transforms.contiguous()
