from __future__ import annotations

import math

import torch

CAMERA_SCALE_M = 10.0


def invert_se3(transform: torch.Tensor) -> torch.Tensor:
    if transform.shape[-2:] != (4, 4):
        raise ValueError(f"transform must end in (4, 4), got {transform.shape}")
    rotation = transform[..., :3, :3]
    translation = transform[..., :3, 3]
    rotation_t = rotation.transpose(-1, -2)
    inverse = torch.zeros_like(transform)
    inverse[..., :3, :3] = rotation_t
    inverse[..., :3, 3] = -(rotation_t @ translation.unsqueeze(-1)).squeeze(-1)
    inverse[..., 3, 3] = 1
    return inverse


def erp_pixel_grid(
    height: int,
    width: int,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    u = torch.arange(width, dtype=dtype, device=device) + 0.5
    v = torch.arange(height, dtype=dtype, device=device) + 0.5
    longitude = 2.0 * math.pi * (u / width - 0.5)
    latitude = math.pi * (0.5 - v / height)
    return (longitude.unsqueeze(0).expand(height, -1), latitude.unsqueeze(1).expand(-1, width))


def erp_rays(
    height: int,
    width: int,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    (longitude, latitude) = erp_pixel_grid(height, width, dtype=dtype, device=device)
    cos_latitude = torch.cos(latitude)
    return torch.stack(
        (
            cos_latitude * torch.sin(longitude),
            -torch.sin(latitude),
            cos_latitude * torch.cos(longitude),
        ),
        dim=-1,
    )
