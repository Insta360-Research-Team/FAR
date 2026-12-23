from __future__ import annotations

import torch
import torch.nn.functional as F

from far.geometry import CAMERA_SCALE_M, erp_rays, invert_se3

_EPS = 1e-06
_CAMERA_X = (1.0, 0.0, 0.0)
_CAMERA_Y = (0.0, 1.0, 0.0)


def average_erp_rays_to_patches(
    rays: torch.Tensor, patch_height: int, patch_width: int
) -> torch.Tensor:
    if patch_height <= 0 or patch_width <= 0:
        raise ValueError(f"patch grid must be positive, got {(patch_height, patch_width)}")
    if rays.shape[-1] != 3:
        raise ValueError(f"rays must end in 3, got {tuple(rays.shape)}")
    if rays.ndim == 3:
        (height, width, _) = rays.shape
        leading: tuple[int, ...] = ()
    elif rays.ndim == 4:
        (_, height, width, _) = rays.shape
        leading = (rays.shape[0],)
    elif rays.ndim == 5:
        (_, _, height, width, _) = rays.shape
        leading = tuple(rays.shape[:2])
    else:
        raise ValueError(f"rays must have 3, 4 or 5 dims, got {tuple(rays.shape)}")
    if height == patch_height and width == patch_width:
        return F.normalize(rays, dim=-1)
    if height % patch_height != 0 or width % patch_width != 0:
        raise ValueError(
            f"ERP size {(height, width)} is not divisible by patch grid {(patch_height, patch_width)}"
        )
    kernel_h = height // patch_height
    kernel_w = width // patch_width
    grouped = rays.reshape(*leading, patch_height, kernel_h, patch_width, kernel_w, 3)
    averaged = grouped.mean(dim=(-4, -2))
    return F.normalize(averaged, dim=-1)


def flatten_patch_rays(rays: torch.Tensor) -> torch.Tensor:
    if rays.shape[-1] != 3 or rays.ndim < 3:
        raise ValueError(f"patch rays must end in (H, W, 3), got {tuple(rays.shape)}")
    return rays.reshape(*rays.shape[:-3], rays.shape[-3] * rays.shape[-2], 3)


def _axis(values: tuple[float, float, float], like: torch.Tensor) -> torch.Tensor:
    return torch.tensor(values, dtype=like.dtype, device=like.device)


def _orthonormal_ray_frame(
    direction: torch.Tensor,
    y_camera_world: torch.Tensor,
    x_camera_world: torch.Tensor,
    *,
    eps: float = _EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dtype = torch.promote_types(
        torch.promote_types(direction.dtype, y_camera_world.dtype), x_camera_world.dtype
    )
    direction = direction.to(dtype)
    y_camera_world = y_camera_world.to(dtype)
    x_camera_world = x_camera_world.to(dtype)
    z_axis = F.normalize(direction, dim=-1).to(dtype)
    primary = torch.linalg.cross(y_camera_world, z_axis)
    fallback = torch.linalg.cross(x_camera_world, z_axis)
    use_primary = primary.norm(dim=-1, keepdim=True) > eps
    x_axis = torch.where(
        use_primary,
        F.normalize(primary, dim=-1, eps=eps).to(dtype),
        F.normalize(fallback, dim=-1, eps=eps).to(dtype),
    )
    y_axis = F.normalize(torch.linalg.cross(z_axis, x_axis), dim=-1, eps=eps).to(dtype)
    x_axis = F.normalize(torch.linalg.cross(y_axis, z_axis), dim=-1, eps=eps).to(dtype)
    return (x_axis, y_axis, z_axis)


def reference_camera_centre(T_world_from_camera_cv: torch.Tensor) -> torch.Tensor:
    if T_world_from_camera_cv.ndim < 3 or T_world_from_camera_cv.shape[-2:] != (4, 4):
        raise ValueError(
            f"T_world_from_camera_cv must have shape [..., S, 4, 4], got {tuple(T_world_from_camera_cv.shape)}"
        )
    return T_world_from_camera_cv[..., 0:1, :3, 3]


def ray_world_transforms(
    T_world_from_camera_cv: torch.Tensor,
    rays_camera: torch.Tensor,
    *,
    scene_scale_m: float = CAMERA_SCALE_M,
    reference_centre: torch.Tensor | None = None,
) -> torch.Tensor:
    if scene_scale_m <= 0:
        raise ValueError(f"scene_scale_m must be positive, got {scene_scale_m}")
    if T_world_from_camera_cv.shape[-2:] != (4, 4):
        raise ValueError(
            f"T_world_from_camera_cv must end in (4, 4), got {tuple(T_world_from_camera_cv.shape)}"
        )
    if rays_camera.shape[-1] != 3:
        raise ValueError(f"rays_camera must end in 3, got {tuple(rays_camera.shape)}")
    with torch.autocast(device_type=T_world_from_camera_cv.device.type, enabled=False):
        return _ray_world_transforms(
            T_world_from_camera_cv.to(_geometry_dtype(T_world_from_camera_cv)),
            rays_camera,
            scene_scale_m=scene_scale_m,
            reference_centre=reference_centre,
        )


def _geometry_dtype(tensor: torch.Tensor) -> torch.dtype:
    if tensor.dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    return tensor.dtype


def _ray_world_transforms(
    T_world_from_camera_cv: torch.Tensor,
    rays_camera: torch.Tensor,
    *,
    scene_scale_m: float,
    reference_centre: torch.Tensor | None,
) -> torch.Tensor:
    rotation = T_world_from_camera_cv[..., :3, :3]
    centres = T_world_from_camera_cv[..., :3, 3]
    if reference_centre is not None:
        if reference_centre.shape[-1] != 3:
            raise ValueError(f"reference_centre must end in 3, got {tuple(reference_centre.shape)}")
        centres = centres - reference_centre.to(dtype=centres.dtype, device=centres.device)
    rays = F.normalize(rays_camera.to(dtype=rotation.dtype), dim=-1)
    x_axis_cam = _axis(_CAMERA_X, rotation)
    y_axis_cam = _axis(_CAMERA_Y, rotation)
    camera_batch = rotation.shape[:-2]
    if rays.shape[:-1] == camera_batch:
        direction = torch.einsum("...ij,...j->...i", rotation, rays)
        x_camera_world = torch.einsum("...ij,j->...i", rotation, x_axis_cam)
        y_camera_world = torch.einsum("...ij,j->...i", rotation, y_axis_cam)
        origin = centres
    elif rays.ndim >= 2 and rays.shape[:-2] == camera_batch:
        direction = torch.einsum("...ij,...pj->...pi", rotation, rays)
        x_camera_world = torch.einsum("...ij,j->...i", rotation, x_axis_cam).unsqueeze(-2)
        y_camera_world = torch.einsum("...ij,j->...i", rotation, y_axis_cam).unsqueeze(-2)
        x_camera_world = x_camera_world.expand_as(direction)
        y_camera_world = y_camera_world.expand_as(direction)
        origin = centres.unsqueeze(-2).expand_as(direction)
    elif rays.ndim == 2:
        direction = torch.einsum("...ij,pj->...pi", rotation, rays)
        x_camera_world = torch.einsum("...ij,j->...i", rotation, x_axis_cam).unsqueeze(-2)
        y_camera_world = torch.einsum("...ij,j->...i", rotation, y_axis_cam).unsqueeze(-2)
        x_camera_world = x_camera_world.expand_as(direction)
        y_camera_world = y_camera_world.expand_as(direction)
        origin = centres.unsqueeze(-2).expand_as(direction)
    else:
        raise ValueError(
            f"rays_camera must be [..., 3], [..., P, 3] matching the camera batch, or [P, 3]; got rays {tuple(rays_camera.shape)} for cameras {tuple(T_world_from_camera_cv.shape)}"
        )
    (x_axis, y_axis, z_axis) = _orthonormal_ray_frame(direction, y_camera_world, x_camera_world)
    transform = T_world_from_camera_cv.new_zeros(direction.shape[:-1] + (4, 4))
    transform[..., :3, :3] = torch.stack((x_axis, y_axis, z_axis), dim=-1)
    transform[..., :3, 3] = origin / scene_scale_m
    transform[..., 3, 3] = 1
    return transform


def ray_to_world_inverse_transforms(
    T_world_from_camera_cv: torch.Tensor,
    rays_camera: torch.Tensor,
    *,
    scene_scale_m: float = CAMERA_SCALE_M,
    reference_centre: torch.Tensor | None = None,
) -> torch.Tensor:
    with torch.autocast(device_type=T_world_from_camera_cv.device.type, enabled=False):
        return invert_se3(
            ray_world_transforms(
                T_world_from_camera_cv,
                rays_camera,
                scene_scale_m=scene_scale_m,
                reference_centre=reference_centre,
            )
        )


def token_T_rw(
    T_world_from_camera_cv: torch.Tensor,
    patch_rays_camera: torch.Tensor,
    *,
    prefix_tokens: int,
    scene_scale_m: float = CAMERA_SCALE_M,
    anchor_reference_centre: bool = True,
) -> torch.Tensor:
    transforms = T_world_from_camera_cv
    if transforms.ndim == 3:
        transforms = transforms.unsqueeze(0)
    if transforms.ndim != 4 or transforms.shape[-2:] != (4, 4):
        raise ValueError(
            f"T_world_from_camera_cv must have shape [S,4,4] or [B,S,4,4], got {tuple(T_world_from_camera_cv.shape)}"
        )
    (batch, frames) = transforms.shape[:2]
    rays = patch_rays_camera
    if rays.ndim == 2:
        rays = rays.view(1, 1, rays.shape[0], 3).expand(batch, frames, -1, -1)
    elif rays.ndim == 3:
        rays = rays.unsqueeze(0).expand(batch, -1, -1, -1)
    if rays.shape[:2] != (batch, frames) or rays.shape[-1] != 3:
        raise ValueError(
            f"patch_rays_camera must broadcast to [B,S,P,3] with B={batch}, S={frames}, got {tuple(patch_rays_camera.shape)}"
        )
    reference = reference_camera_centre(transforms) if anchor_reference_centre else None
    patch_T_rw = ray_to_world_inverse_transforms(
        transforms, rays, scene_scale_m=scene_scale_m, reference_centre=reference
    )
    if prefix_tokens == 0:
        return patch_T_rw
    identity = (
        torch.eye(4, dtype=patch_T_rw.dtype, device=patch_T_rw.device)
        .expand(batch, frames, prefix_tokens, 4, 4)
        .clone()
    )
    return torch.cat((identity, patch_T_rw), dim=2)


def patch_rays_from_views(
    patch_height: int,
    patch_width: int,
    *,
    erp_view_rays: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    if erp_view_rays is None:
        rays = erp_rays(patch_height, patch_width, dtype=dtype, device=device)
        return rays.reshape(patch_height * patch_width, 3)
    averaged = average_erp_rays_to_patches(erp_view_rays, patch_height, patch_width)
    return flatten_patch_rays(averaged)


def apply_se3_to_feature_blocks(features: torch.Tensor, transform: torch.Tensor) -> torch.Tensor:
    if features.shape[-1] % 4 != 0:
        raise ValueError(f"ray features must be divisible by 4, got last dim {features.shape[-1]}")
    if transform.shape[-2:] != (4, 4):
        raise ValueError(f"transform must end in (4, 4), got {tuple(transform.shape)}")
    blocks = features.shape[-1] // 4
    shaped = features.reshape(*features.shape[:-1], blocks, 4, 1)
    matrix = transform.to(dtype=features.dtype).unsqueeze(-3)
    return torch.matmul(matrix, shaped).squeeze(-1).reshape(features.shape)
