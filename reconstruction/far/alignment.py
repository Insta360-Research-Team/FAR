from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .anchors import MetricAnchors, build_metric_anchors
from .geometry import erp_rays
from .sphereglue import SphereGlueMatcher


def sample_raw_depth(depth_raw: torch.Tensor, anchors: MetricAnchors) -> np.ndarray:
    if depth_raw.ndim == 4:
        depth_raw = depth_raw[0]
    (frames, height, width) = depth_raw.shape[-3:]
    columns = np.mod(np.rint(anchors.pixel[:, 0]).astype(np.int64), width)
    rows = np.clip(np.rint(anchors.pixel[:, 1]).astype(np.int64), 0, height - 1)
    views = np.clip(anchors.source_view, 0, frames - 1)
    flat = depth_raw.detach().float().cpu().numpy()
    return flat[views, rows, columns]


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if values.size == 0:
        return float("nan")
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]
    total = float(sorted_weights.sum())
    if total <= 0.0:
        return float(np.median(sorted_values))
    cumulative = np.cumsum(sorted_weights) - 0.5 * sorted_weights
    return float(np.interp(0.5 * total, cumulative / total * total, sorted_values))


def pixels_to_rays(height, width):
    table = erp_rays(height, width).numpy()

    def _rays(pixels: np.ndarray) -> np.ndarray:
        columns = np.asarray(pixels[:, 0], dtype=np.float64)
        rows = np.clip(np.asarray(pixels[:, 1], dtype=np.float64), 0.0, height - 1.0)
        left = np.floor(columns).astype(np.int64)
        top = np.floor(rows).astype(np.int64)
        weight_x = (columns - left)[:, None]
        weight_y = (rows - top)[:, None]
        left_index = np.mod(left, width)
        right_index = np.mod(left + 1, width)
        top_index = np.clip(top, 0, height - 1)
        bottom_index = np.clip(top + 1, 0, height - 1)
        top_row = (
            table[top_index, left_index] * (1.0 - weight_x)
            + table[top_index, right_index] * weight_x
        )
        bottom_row = (
            table[bottom_index, left_index] * (1.0 - weight_x)
            + table[bottom_index, right_index] * weight_x
        )
        blended = top_row * (1.0 - weight_y) + bottom_row * weight_y
        norms = np.linalg.norm(blended, axis=-1, keepdims=True)
        return blended / np.clip(norms, 1e-12, None)

    return _rays


@dataclass(frozen=True)
class Scale:
    log_scale: float
    inliers: int
    mad: float

    @property
    def factor(self):
        # Preserve the checkpoint implementation’s FP32 exponential before voxelization.
        return float(torch.tensor(self.log_scale, dtype=torch.float32).exp())

    def apply(self, raw):
        valid = torch.isfinite(raw) & (raw > 1e-6)
        return torch.where(valid, raw * self.factor, raw)


def fit_scale(raw, anchors, *, min_anchors=10):
    """Fit log σ from triangulated depths, with pair support and MAD trimming."""
    if not len(anchors):
        return None
    predicted = sample_raw_depth(raw, anchors)
    valid = (
        np.isfinite(predicted)
        & (predicted > 0)
        & np.isfinite(anchors.depth_m)
        & (anchors.depth_m > 0)
    )
    ratios = np.log(anchors.depth_m[valid]) - np.log(predicted[valid])
    if ratios.size < min_anchors:
        return None
    weights = np.sqrt(anchors.support_pairs[valid].astype(np.float64))
    estimate = _weighted_median(ratios, weights)
    count = len(ratios)
    for _ in range(3):
        deviation = np.abs(ratios - estimate)
        mad = 1.4826 * float(_weighted_median(deviation, weights))
        if not np.isfinite(mad) or mad <= 1e-9:
            count = len(ratios)
            break
        keep = deviation <= 3 * mad
        if int(keep.sum()) < max(3, min_anchors // 2):
            break
        count = int(keep.sum())
        estimate = _weighted_median(ratios[keep], weights[keep])
    if count < min_anchors or not np.isfinite(mad) or mad > 0.35:
        return None
    return Scale(float(estimate), count, mad)


class MetricAlignment:
    """Match once per window and fit both raw and refined radial depth to the same anchors."""

    def __init__(self, size, source_root, weights, device, *, min_baseline_m, max_fit_depth_m):
        self.rays = pixels_to_rays(*size)
        self.min_baseline_m = min_baseline_m
        self.max_fit_depth_m = max_fit_depth_m
        self.matcher = SphereGlueMatcher(source_root, weights=weights, device=device)

    def anchors(self, images, poses):
        return build_metric_anchors(
            images,
            poses,
            matcher=self.matcher,
            rays_from_pixels=self.rays,
            epipolar_tolerance_deg=0.5,
            min_parallax_deg=2.0,
            max_fit_depth_m=self.max_fit_depth_m,
            min_baseline_m=self.min_baseline_m,
        )
