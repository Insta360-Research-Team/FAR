from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from .sphereglue import SphereGlueMatcher


@dataclass(frozen=True)
class MetricAnchors:
    source_view: np.ndarray
    pixel: np.ndarray
    depth_m: np.ndarray
    support_pairs: np.ndarray
    pairs_used: int

    def __len__(self) -> int:
        return len(self.depth_m)


def epipolar_normals(
    transform_i: np.ndarray,
    transform_j: np.ndarray,
    pixels: np.ndarray,
    *,
    rays_from_pixels: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    rotation_i = transform_i[:3, :3]
    rotation_j = transform_j[:3, :3]
    epipole = rotation_j.T @ (transform_i[:3, 3] - transform_j[:3, 3])
    epipole_norm = float(np.linalg.norm(epipole))
    if epipole_norm <= 1e-09:
        return np.full((len(pixels), 3), np.nan)
    rays_world = rays_from_pixels(pixels) @ rotation_i.T
    infinity = rays_world @ rotation_j
    crossed = np.cross(np.broadcast_to(epipole, infinity.shape), infinity)
    magnitude = np.linalg.norm(crossed, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        unit = crossed / magnitude
    unit[magnitude[:, 0] <= 1e-09] = np.nan
    return unit


def triangulate_pairs(
    rays_i: np.ndarray, rays_j: np.ndarray, center_i: np.ndarray, center_j: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    baseline = (center_j - center_i).astype(np.float64)
    left = rays_i.astype(np.float64)
    right = rays_j.astype(np.float64)
    cosine = np.clip((left * right).sum(-1), -1.0, 1.0)
    projected_left = left @ baseline
    projected_right = right @ baseline
    denominator = 1.0 - cosine**2
    safe = denominator > 1e-09
    depth_i = np.full(len(left), np.nan)
    depth_j = np.full(len(left), np.nan)
    depth_i[safe] = (projected_left[safe] - projected_right[safe] * cosine[safe]) / denominator[
        safe
    ]
    depth_j[safe] = (projected_left[safe] * cosine[safe] - projected_right[safe]) / denominator[
        safe
    ]
    return (depth_i, depth_j, np.degrees(np.arccos(cosine)))


def _well_conditioned(parallax_deg: np.ndarray, minimum_deg: float) -> np.ndarray:
    floor = float(minimum_deg)
    return (parallax_deg >= floor) & (parallax_deg <= 180.0 - floor)


def build_metric_anchors(
    images: torch.Tensor,
    poses_m: torch.Tensor,
    *,
    matcher: SphereGlueMatcher,
    rays_from_pixels: Callable[[np.ndarray], np.ndarray],
    epipolar_tolerance_deg: float = 0.5,
    min_parallax_deg: float = 2.0,
    max_fit_depth_m: float | None = 200.0,
    min_baseline_m: float = 1.0,
) -> MetricAnchors:
    frames = int(images.shape[0])
    _, _, height, width = images.shape
    poses = poses_m.detach().float().cpu().numpy().astype(np.float64)
    tolerance = math.sin(math.radians(float(epipolar_tolerance_deg)))
    per_frame: list[dict[tuple[int, int], tuple[np.ndarray, list[float]]]] = [
        {} for _ in range(frames)
    ]
    pairs_used = 0
    for index_i in range(frames):
        for index_j in range(frames):
            if index_i == index_j:
                continue
            baseline = float(np.linalg.norm(poses[index_j][:3, 3] - poses[index_i][:3, 3]))
            if baseline < float(min_baseline_m):
                continue

            matched_i, matched_j = matcher.correspondences(
                images[index_i], images[index_j], height=height, width=width
            )
            if len(matched_i) == 0:
                continue
            normals = epipolar_normals(
                poses[index_i], poses[index_j], matched_i, rays_from_pixels=rays_from_pixels
            )
            rays_j = rays_from_pixels(matched_j)
            with np.errstate(invalid="ignore"):
                residual = np.abs(np.einsum("nd,nd->n", rays_j, normals))
            keep = np.isfinite(residual) & (residual < tolerance)
            if not keep.any():
                continue
            (matched_i, matched_j) = (matched_i[keep], matched_j[keep])
            rays_i = rays_from_pixels(matched_i) @ poses[index_i][:3, :3].T
            rays_j_world = rays_from_pixels(matched_j) @ poses[index_j][:3, :3].T
            (depth_i, _, parallax) = triangulate_pairs(
                rays_i, rays_j_world, poses[index_i][:3, 3], poses[index_j][:3, 3]
            )
            conditioned = _well_conditioned(parallax, float(min_parallax_deg))
            usable = conditioned & np.isfinite(depth_i) & (depth_i > 0)
            if max_fit_depth_m is not None:
                within = depth_i <= float(max_fit_depth_m)
                usable = usable & within
            if not usable.any():
                continue
            pairs_used += 1
            for row in np.nonzero(usable)[0]:
                key = (int(round(matched_i[row, 0])), int(round(matched_i[row, 1])))
                # Multiple baselines can triangulate the same source keypoint.
                pixel, estimates = per_frame[index_i].setdefault(key, (matched_i[row], []))
                estimates.append(float(depth_i[row]))
    source, pixels, depths, supports = [], [], [], []
    for frame_index, table in enumerate(per_frame):
        for pixel, estimates in table.values():
            source.append(frame_index)
            pixels.append(pixel)
            depths.append(float(np.median(estimates)))
            supports.append(len(estimates))
    return MetricAnchors(
        np.array(source, dtype=np.int64),
        np.array(pixels, dtype=np.float64).reshape(-1, 2),
        np.array(depths),
        np.array(supports),
        pairs_used,
    )
