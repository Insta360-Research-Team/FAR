from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn

from far.backbone.attention import _safe_scaled_dot_product_attention
from far.voxels.grid import hilbert_index, morton_index

SERIALIZATION_DEPTH = 16
ORDERS = ("z", "z-trans", "hilbert", "hilbert-trans")


def encode_order(
    grid_coord: torch.Tensor, batch: torch.Tensor, *, depth: int, order: str
) -> torch.Tensor:
    if grid_coord.ndim != 2 or grid_coord.shape[-1] != 3:
        raise ValueError(f"grid_coord must be [N, 3], got {tuple(grid_coord.shape)}")
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}, got {order!r}")
    coords = grid_coord.to(torch.int64)
    if order.startswith("z"):
        transposed = coords[:, [1, 0, 2]] if order.endswith("-trans") else coords
        code = morton_index(transposed, bits=depth)
    else:
        transposed = coords[:, [1, 0, 2]] if order.endswith("-trans") else coords
        code = hilbert_index(transposed, bits=depth)
    return batch.to(torch.int64) << depth * 3 | code


class Point(dict):
    @property
    def offset(self) -> torch.Tensor:
        counts = torch.bincount(self["batch"])
        return torch.cumsum(counts, dim=0)

    def serialize(self, *, orders: Sequence[str], depth: int) -> None:
        codes = torch.stack(
            [
                encode_order(self["grid_coord"], self["batch"], depth=depth, order=order)
                for order in orders
            ]
        )
        order_indices = torch.argsort(codes, dim=-1)
        inverse = torch.zeros_like(order_indices).scatter_(
            dim=1,
            index=order_indices,
            src=torch.arange(order_indices.shape[1], device=order_indices.device).repeat(
                order_indices.shape[0], 1
            ),
        )
        self["serialized_code"] = codes
        self["serialized_order"] = order_indices
        self["serialized_inverse"] = inverse
        self["serialized_depth"] = depth


class SubmanifoldConv(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int = 3, *, bias: bool = True
    ) -> None:
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be positive and odd, got {kernel_size}")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        taps = self.kernel_size**3
        self.weight = nn.Parameter(torch.empty(taps, self.in_channels, self.out_channels))
        self.bias = nn.Parameter(torch.zeros(self.out_channels)) if bias else None
        bound = 1.0 / math.sqrt(self.in_channels * taps)
        nn.init.uniform_(self.weight, -bound * math.sqrt(3.0), bound * math.sqrt(3.0))
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(
        self, feats: torch.Tensor, coords: torch.Tensor, spatial_shape: Sequence[int], batch: int
    ) -> torch.Tensor:
        if feats.ndim != 2 or feats.shape[-1] != self.in_channels:
            raise ValueError(f"feats must be [M, {self.in_channels}], got {tuple(feats.shape)}")
        if feats.shape[0] == 0:
            output = feats.new_zeros(0, self.out_channels)
            return output if self.bias is None else output + self.bias
        from far.voxels.sparse import submanifold_pairs

        shape = torch.Size([int(batch), *(int(size) for size in spatial_shape), self.in_channels])
        pairs = submanifold_pairs(coords.to(torch.int64), shape, kernel_size=self.kernel_size)
        output: torch.Tensor | None = None
        for tap, (source, target) in enumerate(pairs):
            if source.numel() == 0:
                continue
            product = feats.index_select(0, source) @ self.weight[tap].to(feats.dtype)
            if output is None:
                output = product.new_zeros(feats.shape[0], self.out_channels)
            output = output.index_add(0, target, product)
        if output is None:
            output = (feats[:0] @ self.weight[0].to(feats.dtype)).new_zeros(
                feats.shape[0], self.out_channels
            )
        if self.bias is not None:
            output = output + self.bias.to(output.dtype)
        return output


class _SerializedAttention(nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        patch_size: int,
        *,
        qkv_bias: bool = True,
        order_index: int = 0,
    ) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels {channels} must divide by num_heads {num_heads}")
        self.channels = int(channels)
        self.num_heads = int(num_heads)
        self.head_dim = self.channels // self.num_heads
        self.patch_size_max = int(patch_size)
        self.order_index = int(order_index)
        self.qkv = nn.Linear(channels, channels * 3, bias=qkv_bias)
        self.proj = nn.Linear(channels, channels)

    def _padding_and_inverse(
        self, offsets: torch.Tensor, patch: int, *, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pad_parts: list[torch.Tensor] = []
        unpad_parts: list[torch.Tensor] = []
        cumulative_pad = 0
        start = 0
        for end in offsets.tolist():
            length = int(end) - start
            if length <= 0:
                start = int(end)
                continue
            local = torch.arange(length, device=device, dtype=torch.int64)
            remainder = length % patch
            if remainder and length > patch:
                missing = patch - remainder
                fill = torch.arange(
                    length - remainder - missing,
                    length - remainder,
                    device=device,
                    dtype=torch.int64,
                )
                padded_local = torch.cat((local, fill))
            elif remainder:
                padded_local = local
            else:
                padded_local = local
            pad_parts.append(padded_local + start)
            unpad_parts.append(local + start + cumulative_pad)
            cumulative_pad += int(padded_local.numel()) - length
            start = int(end)
        if not pad_parts:
            empty = torch.zeros(0, dtype=torch.int64, device=device)
            return (empty, empty)
        return (torch.cat(pad_parts), torch.cat(unpad_parts))

    def forward(self, point: Point) -> Point:
        feat = point["feat"]
        count = feat.shape[0]
        if count == 0:
            return point
        counts = torch.bincount(point["batch"])
        smallest = int(counts[counts > 0].min()) if bool((counts > 0).any()) else count
        patch = max(1, min(self.patch_size_max, smallest))
        order = point["serialized_order"][self.order_index]
        inverse = point["serialized_inverse"][self.order_index]
        qkv = self.qkv(feat)[order]
        (pad, unpad) = self._padding_and_inverse(point.offset, patch, device=feat.device)
        padded = qkv[pad]
        (heads, head_dim) = (self.num_heads, self.head_dim)
        usable = padded.shape[0] // patch * patch
        if usable == padded.shape[0]:
            windows = padded.reshape(-1, patch, 3, heads, head_dim)
            (query, key, value) = (windows[:, :, index].permute(0, 2, 1, 3) for index in range(3))
            attended = (
                _safe_scaled_dot_product_attention(query, key, value)
                .permute(0, 2, 1, 3)
                .reshape(padded.shape[0], self.channels)
            )
        else:
            pieces: list[torch.Tensor] = []
            if usable:
                windows = padded[:usable].reshape(-1, patch, 3, heads, head_dim)
                (query, key, value) = (
                    windows[:, :, index].permute(0, 2, 1, 3) for index in range(3)
                )
                pieces.append(
                    _safe_scaled_dot_product_attention(query, key, value)
                    .permute(0, 2, 1, 3)
                    .reshape(usable, self.channels)
                )
            tail = padded[usable:].reshape(1, -1, 3, heads, head_dim)
            (query, key, value) = (tail[:, :, index].permute(0, 2, 1, 3) for index in range(3))
            pieces.append(
                _safe_scaled_dot_product_attention(query, key, value)
                .permute(0, 2, 1, 3)
                .reshape(padded.shape[0] - usable, self.channels)
            )
            attended = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)
        point["feat"] = self.proj(attended[unpad][inverse])
        return point


def _voxel_group_norm(channels: int, *, eps: float = 0.001) -> nn.GroupNorm:
    channels = int(channels)
    groups = min(32, max(1, channels // 4))
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(num_groups=groups, num_channels=channels, eps=eps)


class _Block(nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        patch_size: int,
        *,
        mlp_ratio: float = 4.0,
        order_index: int = 0,
    ) -> None:
        super().__init__()
        self.cpe_conv = SubmanifoldConv(channels, channels, kernel_size=3, bias=True)
        self.cpe_proj = nn.Linear(channels, channels)
        self.cpe_norm = _voxel_group_norm(channels)
        self.norm1 = nn.LayerNorm(channels)
        self.attn = _SerializedAttention(channels, num_heads, patch_size, order_index=order_index)
        self.norm2 = nn.LayerNorm(channels)
        hidden = int(channels * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden), nn.GELU(), nn.Linear(hidden, channels)
        )

    def forward(self, point: Point) -> Point:
        shortcut = point["feat"]
        conv = self.cpe_conv(
            point["feat"], point["coords4"], point["spatial_shape"], point["batch_size"]
        )
        point["feat"] = shortcut + self.cpe_norm(self.cpe_proj(conv))
        shortcut = point["feat"]
        point["feat"] = self.norm1(point["feat"])
        point = self.attn(point)
        point["feat"] = shortcut + point["feat"]
        point["feat"] = point["feat"] + self.mlp(self.norm2(point["feat"]))
        return point


class _SerializedPooling(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, *, stride: int = 2, reduce: str = "max"
    ) -> None:
        super().__init__()
        if stride not in (2, 4, 8):
            raise ValueError(f"stride must be 2, 4 or 8, got {stride}")
        if reduce not in ("mean", "max"):
            raise ValueError(f"reduce must be 'mean' or 'max', got {reduce!r}")
        self.stride = int(stride)
        self.reduce = reduce
        self.proj = nn.Linear(in_channels, out_channels)
        self.norm = _voxel_group_norm(out_channels)
        self.act = nn.GELU()

    def forward(self, point: Point) -> Point:
        depth_shift = (self.stride - 1).bit_length()
        if depth_shift > point["serialized_depth"]:
            depth_shift = 0
        code = point["serialized_code"] >> depth_shift * 3
        (_, cluster, counts) = torch.unique(
            code[0], sorted=True, return_inverse=True, return_counts=True
        )
        (_, indices) = torch.sort(cluster)
        pointer = torch.cat([counts.new_zeros(1), torch.cumsum(counts, dim=0)])
        head = indices[pointer[:-1]]
        projected = self.proj(point["feat"])[indices]
        pooled = torch.segment_reduce(projected, self.reduce, offsets=pointer, axis=0, unsafe=True)
        coord = torch.segment_reduce(
            point["coord"][indices], "mean", offsets=pointer, axis=0, unsafe=True
        )
        coarse_code = code[:, head]
        order = torch.argsort(coarse_code, dim=-1)
        inverse = torch.zeros_like(order).scatter_(
            dim=1,
            index=order,
            src=torch.arange(order.shape[1], device=order.device).repeat(order.shape[0], 1),
        )
        coarse = Point(
            feat=self.act(self.norm(pooled)),
            coord=coord,
            grid_coord=point["grid_coord"][head] >> depth_shift,
            batch=point["batch"][head],
            batch_size=point["batch_size"],
            pooling_parent=point,
            pooling_inverse=cluster,
        )
        coarse["serialized_code"] = coarse_code
        coarse["serialized_order"] = order
        coarse["serialized_inverse"] = inverse
        coarse["serialized_depth"] = point["serialized_depth"] - depth_shift
        coarse["orders"] = point["orders"]
        grid = coarse["grid_coord"]
        coarse["spatial_shape"] = (
            [int(value) + 1 for value in grid.max(dim=0).values] if grid.numel() else [1, 1, 1]
        )
        coarse["coords4"] = torch.cat((coarse["batch"].reshape(-1, 1), grid), dim=1).to(torch.int32)
        return coarse


class _SerializedUnpooling(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_channels, out_channels), _voxel_group_norm(out_channels), nn.GELU()
        )
        self.proj_skip = nn.Sequential(
            nn.Linear(skip_channels, out_channels), _voxel_group_norm(out_channels), nn.GELU()
        )

    def forward(self, point: Point) -> Point:
        parent = point.pop("pooling_parent")
        inverse = point.pop("pooling_inverse")
        coarse = self.proj(point["feat"])
        parent["feat"] = self.proj_skip(parent["feat"]) + coarse[inverse]
        return parent


class PointTransformerV3Config:
    """PTv3 topology and serialization order from the FAR checkpoint."""

    in_channels = 1024
    order = ORDERS
    stride = (2,) * 4
    enc_depths = (2, 2, 2, 6, 2)
    enc_channels = (128, 128, 128, 256, 512)
    enc_num_head = (2, 4, 8, 16, 32)
    enc_patch_size = (20,) * 5
    dec_depths = (2,) * 4
    dec_channels = (1024, 256, 128, 256)
    dec_num_head = (32, 8, 8, 16)
    dec_patch_size = (20,) * 4
    out_channels = dec_channels[0]
    mlp_ratio = 4.0
    serialization_depth = SERIALIZATION_DEPTH


class PointTransformerV3(nn.Module):
    def __init__(self, config: PointTransformerV3Config | None = None) -> None:
        super().__init__()
        self.config = config or PointTransformerV3Config()
        cfg = self.config
        stages = len(cfg.enc_depths)
        self.embedding_conv = SubmanifoldConv(
            cfg.in_channels, cfg.enc_channels[0], kernel_size=5, bias=False
        )
        self.embedding_norm = _voxel_group_norm(cfg.enc_channels[0])
        self.embedding_act = nn.GELU()
        self.enc_pool = nn.ModuleList()
        self.enc_blocks = nn.ModuleList()
        for stage in range(stages):
            if stage > 0:
                self.enc_pool.append(
                    _SerializedPooling(
                        cfg.enc_channels[stage - 1],
                        cfg.enc_channels[stage],
                        stride=cfg.stride[stage - 1],
                    )
                )
            self.enc_blocks.append(
                nn.ModuleList(
                    [
                        _Block(
                            cfg.enc_channels[stage],
                            cfg.enc_num_head[stage],
                            cfg.enc_patch_size[stage],
                            mlp_ratio=cfg.mlp_ratio,
                            order_index=index % len(cfg.order),
                        )
                        for index in range(cfg.enc_depths[stage])
                    ]
                )
            )
        decoder_channels = list(cfg.dec_channels) + [cfg.enc_channels[-1]]
        self.dec_unpool = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        for stage in reversed(range(stages - 1)):
            self.dec_unpool.append(
                _SerializedUnpooling(
                    decoder_channels[stage + 1], cfg.enc_channels[stage], decoder_channels[stage]
                )
            )
            self.dec_blocks.append(
                nn.ModuleList(
                    [
                        _Block(
                            decoder_channels[stage],
                            cfg.dec_num_head[stage],
                            cfg.dec_patch_size[stage],
                            mlp_ratio=cfg.mlp_ratio,
                            order_index=index % len(cfg.order),
                        )
                        for index in range(cfg.dec_depths[stage])
                    ]
                )
            )

    def forward(self, point: Point) -> Point:
        cfg = self.config
        for required in ("feat", "coord", "grid_coord", "batch"):
            if required not in point:
                raise ValueError(f"Point is missing required key {required!r}")
        grid = point["grid_coord"].to(torch.int64)
        if grid.numel() and int(grid.min()) < 0:
            raise ValueError(
                "grid_coord must be non-negative; re-base on the region's minimum corner before calling (the serialization codes are unsigned)"
            )
        point["batch_size"] = int(point["batch"].max()) + 1 if point["batch"].numel() else 1
        extent = [int(value) + 1 for value in grid.max(dim=0).values] if grid.numel() else [1, 1, 1]
        point["spatial_shape"] = extent
        point["coords4"] = torch.cat((point["batch"].reshape(-1, 1), grid), dim=1).to(torch.int32)
        point["orders"] = cfg.order
        point.serialize(orders=cfg.order, depth=cfg.serialization_depth)
        point["feat"] = self.embedding_act(
            self.embedding_norm(
                self.embedding_conv(
                    point["feat"], point["coords4"], point["spatial_shape"], point["batch_size"]
                )
            )
        )
        stages = len(cfg.enc_depths)
        for stage in range(stages):
            if stage > 0:
                point = self.enc_pool[stage - 1](point)
            for block in self.enc_blocks[stage]:
                point = block(point)
        for index, stage in enumerate(reversed(range(stages - 1))):
            point = self.dec_unpool[index](point)
            for block in self.dec_blocks[index]:
                point = block(point)
        return point
