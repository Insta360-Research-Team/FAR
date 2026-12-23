from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from far.backbone.attention import _safe_scaled_dot_product_attention, rope_apply
from far.geometry import CAMERA_SCALE_M, invert_se3
from far.rays import apply_se3_to_feature_blocks

_HEAD_DIM_MULTIPLE = 8


def _adapter_dim(embed_dim: int, compression: int, num_heads: int) -> int:
    if compression < 1:
        raise ValueError(f"compression must be >= 1, got {compression}")
    if embed_dim % compression != 0:
        raise ValueError(f"embed_dim {embed_dim} must be divisible by compression {compression}")
    adapter_dim = embed_dim // compression
    required = num_heads * _HEAD_DIM_MULTIPLE
    if adapter_dim < required or adapter_dim % required != 0:
        raise ValueError(
            f"adapter dim embed_dim/compression={adapter_dim} must be a positive multiple of num_heads*{_HEAD_DIM_MULTIPLE}={required}, so every head gets an equal ray/RoPE split with 4-divisible blocks"
        )
    return adapter_dim


def rope_head_offsets(num_heads: int, patch_width: int) -> tuple[int, ...]:
    if num_heads < 1:
        raise ValueError(f"num_heads must be positive, got {num_heads}")
    if patch_width < 1:
        raise ValueError(f"patch_width must be positive, got {patch_width}")
    return tuple((head * patch_width // num_heads for head in range(num_heads)))


@dataclass(frozen=True)
class SRAConfig:
    compression: int = 8
    num_heads: int = 2
    scene_scale_m: float = CAMERA_SCALE_M
    rope_base: float = 100.0

    def __post_init__(self) -> None:
        if self.compression < 1:
            raise ValueError(f"compression must be >= 1, got {self.compression}")
        if self.num_heads < 1:
            raise ValueError(f"num_heads must be positive, got {self.num_heads}")
        if self.scene_scale_m <= 0:
            raise ValueError(f"scene_scale_m must be positive, got {self.scene_scale_m}")
        if self.rope_base <= 0:
            raise ValueError(f"rope_base must be positive, got {self.rope_base}")


def pano_rope_angles(
    patch_height: int,
    patch_width: int,
    *,
    head_rope_dim: int,
    num_heads: int,
    rope_base: float = 100.0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if head_rope_dim % 4 != 0:
        raise ValueError(f"head_rope_dim must be divisible by 4, got {head_rope_dim}")
    if patch_height < 1 or patch_width < 1:
        raise ValueError(f"patch grid must be positive, got {(patch_height, patch_width)}")
    frequencies = head_rope_dim // 4
    rows = torch.arange(patch_height, device=device, dtype=dtype) + 0.5
    cols = torch.arange(patch_width, device=device, dtype=dtype) + 0.5
    (grid_y, grid_x) = torch.meshgrid(rows, cols, indexing="ij")
    base_x = grid_x.reshape(-1)
    base_y = grid_y.reshape(-1)
    width = float(patch_width)
    theta = rope_base ** (
        -torch.arange(frequencies, device=device, dtype=dtype) / max(frequencies, 1)
    )
    pieces: list[torch.Tensor] = []
    for offset in rope_head_offsets(num_heads, patch_width):
        shifted_x = torch.remainder(base_x + float(offset), width)
        coords = torch.stack((shifted_x, base_y), dim=-1)
        angles = coords.unsqueeze(-1) * theta.view(1, 1, frequencies)
        pieces.append(angles.flatten(1, 2).tile(2))
    return torch.stack(pieces, dim=0)


def pano_rope_sincos(
    patch_height: int,
    patch_width: int,
    *,
    head_rope_dim: int,
    num_heads: int,
    rope_base: float = 100.0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    angles = pano_rope_angles(
        patch_height,
        patch_width,
        head_rope_dim=head_rope_dim,
        num_heads=num_heads,
        rope_base=rope_base,
        device=device,
        dtype=dtype,
    )
    return (torch.sin(angles), torch.cos(angles))


def expand_rope_to_tokens(
    sin: torch.Tensor, cos: torch.Tensor, *, num_frames: int, layout: str
) -> tuple[torch.Tensor, torch.Tensor]:
    if layout not in {"frame", "global"}:
        raise ValueError(f"layout must be 'frame' or 'global', got {layout!r}")
    if sin.ndim != 3 or cos.ndim != 3:
        raise ValueError(
            f"rope sincos must be [heads, P, d], got {tuple(sin.shape)} / {tuple(cos.shape)}"
        )
    if layout == "frame":
        return (sin, cos)
    if num_frames < 1:
        raise ValueError(f"num_frames must be positive for global layout, got {num_frames}")
    return (sin.repeat(1, num_frames, 1), cos.repeat(1, num_frames, 1))


def split_patch_tokens(
    values: torch.Tensor, *, prefix_tokens: int, num_frames: int, num_tokens: int, layout: str
) -> torch.Tensor:
    if layout == "frame":
        if values.shape[1] != num_tokens:
            raise ValueError(f"expected {num_tokens} tokens on dim 1, got {values.shape[1]}")
        return values[:, prefix_tokens:]
    if layout != "global":
        raise ValueError(f"layout must be 'frame' or 'global', got {layout!r}")
    batch = values.shape[0]
    if values.shape[1] != num_frames * num_tokens:
        raise ValueError(
            f"expected {num_frames * num_tokens} tokens on dim 1, got {values.shape[1]}"
        )
    trailing = values.shape[2:]
    grouped = values.view(batch, num_frames, num_tokens, *trailing)
    patches = grouped[:, :, prefix_tokens:]
    return patches.reshape(batch, num_frames * (num_tokens - prefix_tokens), *trailing)


def scatter_patch_tokens(
    patch_values: torch.Tensor, *, prefix_tokens: int, num_frames: int, num_tokens: int, layout: str
) -> torch.Tensor:
    channels = patch_values.shape[-1]
    patches = num_tokens - prefix_tokens
    if layout == "frame":
        prefix = patch_values.new_zeros(patch_values.shape[0], prefix_tokens, channels)
        return torch.cat((prefix, patch_values), dim=1)
    if layout != "global":
        raise ValueError(f"layout must be 'frame' or 'global', got {layout!r}")
    batch = patch_values.shape[0]
    grouped = patch_values.view(batch, num_frames, patches, channels)
    prefix = patch_values.new_zeros(batch, num_frames, prefix_tokens, channels)
    return torch.cat((prefix, grouped), dim=2).reshape(batch, num_frames * num_tokens, channels)


def reshape_token_transforms(
    T_rw: torch.Tensor, *, layout: str, prefix_tokens: int = 0
) -> torch.Tensor:
    if T_rw.ndim != 5 or T_rw.shape[-2:] != (4, 4):
        raise ValueError(f"T_rw must have shape [B,S,N,4,4], got {tuple(T_rw.shape)}")
    if prefix_tokens:
        T_rw = T_rw[:, :, prefix_tokens:]
    (batch, frames, tokens) = T_rw.shape[:3]
    if layout == "frame":
        return T_rw.reshape(batch * frames, tokens, 4, 4)
    if layout == "global":
        return T_rw.reshape(batch, frames * tokens, 4, 4)
    raise ValueError(f"layout must be 'frame' or 'global', got {layout!r}")


class SRAAttention(nn.Module):
    def __init__(self, embed_dim: int, adapter_dim: int, *, num_heads: int) -> None:
        super().__init__()
        if adapter_dim % num_heads != 0:
            raise ValueError(
                f"adapter_dim {adapter_dim} must be divisible by num_heads {num_heads}"
            )
        head_dim = adapter_dim // num_heads
        if head_dim % _HEAD_DIM_MULTIPLE != 0:
            raise ValueError(f"head_dim {head_dim} must be a multiple of {_HEAD_DIM_MULTIPLE}")
        self.embed_dim = embed_dim
        self.adapter_dim = adapter_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.head_ray_dim = head_dim // 2
        self.head_rope_dim = head_dim - self.head_ray_dim
        self.norm = nn.LayerNorm(embed_dim)
        self.q_proj = nn.Linear(embed_dim, adapter_dim)
        self.k_proj = nn.Linear(embed_dim, adapter_dim)
        self.v_proj = nn.Linear(embed_dim, adapter_dim)
        self.out_proj = nn.Linear(adapter_dim, embed_dim, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _to_heads(self, projected: torch.Tensor) -> torch.Tensor:
        (batch, tokens, _) = projected.shape
        return projected.view(batch, tokens, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self, tokens: torch.Tensor, T_rw: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor
    ) -> torch.Tensor:
        (batch, num_tokens, _) = tokens.shape
        if T_rw.shape[:2] != (batch, num_tokens) or T_rw.shape[-2:] != (4, 4):
            raise ValueError(
                f"T_rw must have shape [{batch}, {num_tokens}, 4, 4], got {tuple(T_rw.shape)}"
            )
        if sin.shape != (self.num_heads, num_tokens, self.head_rope_dim):
            raise ValueError(
                f"RoPE sin must be [{self.num_heads}, {num_tokens}, {self.head_rope_dim}], got {tuple(sin.shape)}"
            )
        if cos.shape != sin.shape:
            raise ValueError(f"RoPE cos {tuple(cos.shape)} must match sin {tuple(sin.shape)}")
        hidden = self.norm(tokens)
        query = self._to_heads(self.q_proj(hidden))
        key = self._to_heads(self.k_proj(hidden))
        value = self._to_heads(self.v_proj(hidden))
        split = (self.head_ray_dim, self.head_rope_dim)
        (query_ray, query_rope) = query.split(split, dim=-1)
        (key_ray, key_rope) = key.split(split, dim=-1)
        (value_ray, value_rope) = value.split(split, dim=-1)
        transform = T_rw.unsqueeze(1)
        inverse = invert_se3(transform)
        query_ray = apply_se3_to_feature_blocks(query_ray, transform.transpose(-1, -2))
        key_ray = apply_se3_to_feature_blocks(key_ray, inverse)
        value_ray = apply_se3_to_feature_blocks(value_ray, inverse)
        sin_b = sin.to(dtype=query_rope.dtype).unsqueeze(0)
        cos_b = cos.to(dtype=query_rope.dtype).unsqueeze(0)
        query_rope = rope_apply(query_rope, sin_b, cos_b)
        key_rope = rope_apply(key_rope, sin_b, cos_b)
        value_rope = rope_apply(value_rope, -sin_b, cos_b)
        query = torch.cat((query_ray, query_rope), dim=-1)
        key = torch.cat((key_ray, key_rope), dim=-1)
        value = torch.cat((value_ray, value_rope), dim=-1)
        attended = _safe_scaled_dot_product_attention(query, key, value)
        (output_ray, output_rope) = attended.split(split, dim=-1)
        output_ray = apply_se3_to_feature_blocks(output_ray, transform)
        output_rope = rope_apply(output_rope, sin_b, cos_b)
        output = torch.cat((output_ray, output_rope), dim=-1)
        output = output.transpose(1, 2).reshape(batch, num_tokens, self.adapter_dim)
        return self.out_proj(output)


class SphericalRayAdapter(nn.Module):
    """Pose-conditioned SRA with local ray frames and panoramic rotary embeddings."""

    def __init__(self, embed_dim: int, depth: int, *, config: SRAConfig = SRAConfig()) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError(f"depth must be positive, got {depth}")
        self.config = config
        self.embed_dim = embed_dim
        self.num_heads = config.num_heads
        self.adapter_dim = _adapter_dim(embed_dim, config.compression, self.num_heads)
        self.head_dim = self.adapter_dim // self.num_heads
        self.head_rope_dim = self.head_dim // 2
        self.layers = nn.ModuleList(
            [
                SRAAttention(embed_dim, self.adapter_dim, num_heads=self.num_heads)
                for _ in range(depth)
            ]
        )

    def rope_sincos(
        self,
        patch_height: int,
        patch_width: int,
        *,
        num_frames: int,
        layout: str,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        (sin, cos) = pano_rope_sincos(
            patch_height,
            patch_width,
            head_rope_dim=self.head_rope_dim,
            num_heads=self.num_heads,
            rope_base=self.config.rope_base,
            device=device,
            dtype=dtype,
        )
        return expand_rope_to_tokens(sin, cos, num_frames=num_frames, layout=layout)

    def residual(
        self,
        tokens: torch.Tensor,
        *,
        layer_index: int,
        T_rw: torch.Tensor,
        patch_height: int,
        patch_width: int,
        prefix_tokens: int,
        num_frames: int,
        layout: str,
    ) -> torch.Tensor:
        if layer_index < 0 or layer_index >= len(self.layers):
            raise IndexError(f"layer_index {layer_index} is outside depth {len(self.layers)}")
        if prefix_tokens < 0:
            raise ValueError(f"prefix_tokens must be non-negative, got {prefix_tokens}")
        num_tokens = prefix_tokens + patch_height * patch_width
        patch_tokens = split_patch_tokens(
            tokens,
            prefix_tokens=prefix_tokens,
            num_frames=num_frames,
            num_tokens=num_tokens,
            layout=layout,
        )
        laid_out = reshape_token_transforms(T_rw, layout=layout, prefix_tokens=prefix_tokens)
        (sin, cos) = self.rope_sincos(
            patch_height,
            patch_width,
            num_frames=num_frames,
            layout=layout,
            device=tokens.device,
            dtype=torch.float32,
        )
        attended = self.layers[layer_index](patch_tokens, laid_out, sin, cos)
        return scatter_patch_tokens(
            attended,
            prefix_tokens=prefix_tokens,
            num_frames=num_frames,
            num_tokens=num_tokens,
            layout=layout,
        )
