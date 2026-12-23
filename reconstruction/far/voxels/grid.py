from __future__ import annotations

import torch

KEY_BITS_PER_AXIS = 21
_KEY_STRIDE = 1 << KEY_BITS_PER_AXIS
_KEY_OFFSET = 1 << KEY_BITS_PER_AXIS - 1
MAX_CURVE_BITS = 16
_EPS = 1e-09


def voxel_indices_from_points(points_m: torch.Tensor, voxel_size_m: float) -> torch.Tensor:
    if points_m.shape[-1] != 3:
        raise ValueError(f"points must end in 3 coordinates, got {tuple(points_m.shape)}")
    if voxel_size_m <= 0:
        raise ValueError(f"voxel_size_m must be positive, got {voxel_size_m}")
    return torch.floor(points_m.detach().float() / float(voxel_size_m)).to(torch.int64)


def voxel_linear_keys(indices: torch.Tensor) -> torch.Tensor:
    if indices.shape[-1] != 3:
        raise ValueError(f"indices must end in 3, got {tuple(indices.shape)}")
    if indices.numel() and int(indices.abs().max()) >= _KEY_OFFSET:
        raise ValueError(
            f"voxel index magnitude {int(indices.abs().max())} exceeds the {KEY_BITS_PER_AXIS}-bit packing range; increase voxel_size_m"
        )
    shifted = indices.to(torch.int64) + _KEY_OFFSET
    return (
        shifted[..., 0] * (_KEY_STRIDE * _KEY_STRIDE)
        + shifted[..., 1] * _KEY_STRIDE
        + shifted[..., 2]
    )


def morton_index(indices: torch.Tensor, *, bits: int) -> torch.Tensor:
    _check_curve_input(indices, bits)
    code = torch.zeros(indices.shape[0], dtype=torch.int64, device=indices.device)
    for bit in range(bits):
        for axis in range(3):
            selected = indices[:, axis] >> bit & 1
            code = code | selected << 3 * bit + (2 - axis)
    return code


def hilbert_index(indices: torch.Tensor, *, bits: int) -> torch.Tensor:
    _check_curve_input(indices, bits)
    if indices.shape[0] == 0:
        return torch.zeros(0, dtype=torch.int64, device=indices.device)
    axes = [indices[:, axis].clone() for axis in range(3)]
    quadrant = 1 << bits - 1
    while quadrant > 1:
        low = quadrant - 1
        for axis in range(3):
            selected = axes[axis] & quadrant != 0
            if axis == 0:
                axes[0] = torch.where(selected, axes[0] ^ low, axes[0])
                continue
            exchange = (axes[0] ^ axes[axis]) & low
            axes[0] = torch.where(selected, axes[0], axes[0] ^ exchange)
            axes[axis] = torch.where(selected, axes[axis], axes[axis] ^ exchange)
            axes[0] = torch.where(selected, axes[0] ^ low, axes[0])
        quadrant >>= 1
    for axis in range(1, 3):
        axes[axis] = axes[axis] ^ axes[axis - 1]
    correction = torch.zeros_like(axes[0])
    quadrant = 1 << bits - 1
    while quadrant > 1:
        correction = torch.where(axes[2] & quadrant != 0, correction ^ quadrant - 1, correction)
        quadrant >>= 1
    for axis in range(3):
        axes[axis] = axes[axis] ^ correction
    distance = torch.zeros(indices.shape[0], dtype=torch.int64, device=indices.device)
    for bit in range(bits - 1, -1, -1):
        for axis in range(3):
            distance = distance << 1 | axes[axis] >> bit & 1
    return distance


def _check_curve_input(indices: torch.Tensor, bits: int) -> None:
    if indices.ndim != 2 or indices.shape[-1] != 3:
        raise ValueError(f"curve input must be [N, 3], got {tuple(indices.shape)}")
    if not 1 <= bits <= MAX_CURVE_BITS:
        raise ValueError(f"bits must be in [1, {MAX_CURVE_BITS}], got {bits}")
    if indices.numel() and int(indices.min()) < 0:
        raise ValueError("curve input must be non-negative; re-base to the minimum corner first")
    if indices.numel() and int(indices.max()) >= 1 << bits:
        raise ValueError(f"curve input exceeds {bits} bits per axis")


def kdtree_knn_interpolation(
    query_points_m: torch.Tensor,
    voxel_indices: torch.Tensor,
    voxel_features: torch.Tensor,
    *,
    voxel_size_m: float,
    neighbours: int = 16,
    query_chunk: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    if query_points_m.ndim != 2 or query_points_m.shape[-1] != 3:
        raise ValueError(f"query points must be [N, 3], got {tuple(query_points_m.shape)}")
    if voxel_indices.ndim != 2 or voxel_indices.shape[-1] != 3:
        raise ValueError(f"voxel indices must be [M, 3], got {tuple(voxel_indices.shape)}")
    if voxel_features.ndim != 2 or voxel_features.shape[0] != voxel_indices.shape[0]:
        raise ValueError(
            f"voxel features {tuple(voxel_features.shape)} must be [M, C] matching {voxel_indices.shape[0]} voxels"
        )
    if voxel_size_m <= 0:
        raise ValueError(f"voxel_size_m must be positive, got {voxel_size_m}")
    if neighbours < 1:
        raise ValueError(f"neighbours must be positive, got {neighbours}")
    if query_chunk < 1:
        raise ValueError(f"query_chunk must be positive, got {query_chunk}")
    device = voxel_features.device
    channels = int(voxel_features.shape[-1])
    count = int(query_points_m.shape[0])
    if voxel_indices.shape[0] == 0 or count == 0:
        return (
            torch.zeros(count, channels, dtype=voxel_features.dtype, device=device),
            torch.zeros(count, dtype=voxel_features.dtype, device=device),
        )
    from scipy.spatial import cKDTree

    centers = (
        (voxel_indices.detach().to("cpu", torch.float64) + 0.5) * float(voxel_size_m)
    ).numpy()
    tree = cKDTree(centers)
    take = min(int(neighbours), int(centers.shape[0]))
    queries = query_points_m.detach().to("cpu", torch.float64).numpy()
    (distances, indices) = tree.query(queries, k=take, eps=0.0, workers=-1)
    if take == 1:
        distances = distances.reshape(-1, 1)
        indices = indices.reshape(-1, 1)
    neighbour_index = torch.from_numpy(indices.astype("int64")).to(device)
    squared = torch.from_numpy((distances**2).astype("float64")).to(
        device=device, dtype=voxel_features.dtype
    )
    feature_chunks: list[torch.Tensor] = []
    weight_chunks: list[torch.Tensor] = []
    for start in range(0, count, int(query_chunk)):
        stop = start + int(query_chunk)
        block_index = neighbour_index[start:stop]
        block_squared = squared[start:stop]
        weights = 1.0 / (block_squared + 1e-08)
        weight_sum = weights.sum(dim=-1)
        picked = voxel_features[block_index.reshape(-1)].reshape(
            block_index.shape[0], take, channels
        )
        normalized = weights / weight_sum.clamp_min(_EPS).unsqueeze(-1)
        feature_chunks.append((picked * normalized.unsqueeze(-1).to(picked.dtype)).sum(dim=1))
        weight_chunks.append(weight_sum)
    return (
        torch.cat(feature_chunks, dim=0),
        torch.cat(weight_chunks, dim=0).to(voxel_features.dtype),
    )
