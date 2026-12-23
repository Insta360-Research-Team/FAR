from __future__ import annotations

import torch

SPARSE_DIMS = 3
COORD_COLUMNS = SPARSE_DIMS + 1


def _check_coords(coords: torch.Tensor) -> None:
    if coords.ndim != 2 or coords.shape[-1] != COORD_COLUMNS:
        raise ValueError(
            f"coords must be [M, {COORD_COLUMNS}] as (batch, a1, a2, a3), got {tuple(coords.shape)}"
        )


def _check_shape(shape: torch.Size, coords: torch.Tensor) -> None:
    if len(shape) != COORD_COLUMNS + 1:
        raise ValueError(f"shape must be [B, A1, A2, A3, C], got {tuple(shape)}")
    if coords.numel() == 0:
        return
    limits = torch.tensor(
        [int(shape[index]) for index in range(COORD_COLUMNS)],
        device=coords.device,
        dtype=torch.int64,
    )
    values = coords.to(torch.int64)
    if bool((values < 0).any()) or bool((values >= limits).any()):
        raise ValueError(
            f"coords fall outside the declared sparse shape {tuple(shape[:COORD_COLUMNS])}"
        )


def coordinate_keys(coords: torch.Tensor, shape: torch.Size, *, pad: int = 0) -> torch.Tensor:
    _check_coords(coords)
    if pad < 0:
        raise ValueError(f"pad must be non-negative, got {pad}")
    values = coords.to(torch.int64)
    extents = [int(shape[index + 1]) + 2 * pad for index in range(SPARSE_DIMS)]
    total = int(shape[0])
    for extent in extents:
        total *= extent
    if total >= 2**62:
        raise ValueError(
            f"sparse shape {tuple(shape[:COORD_COLUMNS])} with pad={pad} needs more than 62 bits of key space; reduce the shell resolution"
        )
    key = values[:, 0]
    for index, extent in enumerate(extents):
        key = key * extent + (values[:, index + 1] + pad)
    return key


def kernel_offsets(kernel_size: int, *, device: torch.device | str | None = None) -> torch.Tensor:
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
    radius = kernel_size // 2
    axis = torch.arange(-radius, radius + 1, device=device, dtype=torch.int64)
    return torch.stack(
        torch.meshgrid(*(axis for _ in range(SPARSE_DIMS)), indexing="ij"), dim=-1
    ).reshape(-1, SPARSE_DIMS)


def submanifold_pairs(
    coords: torch.Tensor, shape: torch.Size, *, kernel_size: int = 3
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    _check_coords(coords)
    _check_shape(shape, coords)
    offsets = kernel_offsets(kernel_size, device=coords.device)
    count = int(coords.shape[0])
    radius = kernel_size // 2
    keys = coordinate_keys(coords, shape, pad=radius)
    (sorted_keys, order) = torch.sort(keys)
    values = coords.to(torch.int64)
    target_index = torch.arange(count, device=coords.device)
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for tap in range(offsets.shape[0]):
        candidate = values.clone()
        candidate[:, 1:] = candidate[:, 1:] + offsets[tap].reshape(1, SPARSE_DIMS)
        candidate_keys = coordinate_keys(candidate, shape, pad=radius)
        position = torch.searchsorted(sorted_keys, candidate_keys).clamp_max(count - 1)
        matched = sorted_keys[position] == candidate_keys
        pairs.append((order[position][matched], target_index[matched]))
    return pairs
