import torch
from torch.nn import functional as F


def pool_geometry(
    *,
    depth_m: torch.Tensor,
    transforms: torch.Tensor,
    erp_rays: torch.Tensor,
    patch_grid_size: tuple[int, int],
    depth_discontinuity_ratio: float = 4.0,
    min_valid_fraction: float = 0.5,
    max_depth_m: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool metric world points, rejecting sparse cells and depth discontinuities."""
    (patch_height, patch_width) = patch_grid_size
    (batch, frames) = depth_m.shape[:2]
    patches = patch_height * patch_width
    squeezed = depth_m[..., 0] if depth_m.ndim == 5 and depth_m.shape[-1] == 1 else depth_m
    (height, width) = (squeezed.shape[-2], squeezed.shape[-1])

    def _flatten(value: torch.Tensor) -> torch.Tensor:
        return value.reshape(batch * frames, 1, height, width).float()

    def _pool_sum(value: torch.Tensor) -> torch.Tensor:
        cell = height * width / patches
        pooled = F.adaptive_avg_pool2d(_flatten(value), patch_grid_size) * cell
        return pooled.reshape(batch, frames, patches)

    depth_flat = squeezed.reshape(batch, frames, height, width).float()
    pixel_valid = torch.isfinite(depth_flat) & (depth_flat > 0)
    if max_depth_m is not None:
        pixel_valid = pixel_valid & (depth_flat <= float(max_depth_m))
    weight = pixel_valid.float()
    weight_sum = _pool_sum(weight)
    depth_sum = _pool_sum(depth_flat * weight)
    pooled_depth = depth_sum / weight_sum.clamp_min(1e-06)
    cell_pixels = height * width / patches
    enough = weight_sum >= float(min_valid_fraction) * cell_pixels
    large = torch.where(pixel_valid, depth_flat, depth_flat.new_full((), -float("inf")))
    small = torch.where(pixel_valid, depth_flat, depth_flat.new_full((), float("inf")))
    pooled_max = F.adaptive_max_pool2d(_flatten(large), patch_grid_size).reshape(
        batch, frames, patches
    )
    pooled_min = -F.adaptive_max_pool2d(-_flatten(small), patch_grid_size).reshape(
        batch, frames, patches
    )
    coherent = pooled_max <= pooled_min.clamp_min(1e-06) * float(depth_discontinuity_ratio)
    pooled_valid = enough & coherent & torch.isfinite(pooled_depth)
    rotation = transforms[..., :3, :3].float()
    centers = transforms[..., :3, 3].float()
    rays_pixel = erp_rays.float()
    if rays_pixel.ndim == 3:
        rays_pixel = rays_pixel.view(1, 1, height, width, 3).expand(batch, frames, height, width, 3)
    ray_world_pixel = torch.einsum("bsij,bshwj->bshwi", rotation, rays_pixel)
    point_pixel = centers[:, :, None, None, :] + ray_world_pixel * depth_flat.unsqueeze(-1)

    def _pool_vector(value: torch.Tensor) -> torch.Tensor:
        masked = torch.where(pixel_valid.unsqueeze(-1), value, torch.zeros_like(value))
        return torch.stack(
            [_pool_sum(masked[..., axis]) for axis in range(value.shape[-1])], dim=-1
        )

    denominator = weight_sum.clamp_min(1e-06).unsqueeze(-1)
    world_points = _pool_vector(point_pixel) / denominator
    valid = pooled_valid & (pooled_depth > 0) & torch.isfinite(world_points).all(-1)
    if max_depth_m is not None:
        valid = valid & (pooled_depth <= max_depth_m)
    points = torch.where(valid.unsqueeze(-1), world_points, torch.zeros_like(world_points))
    return points[0], valid[0]
