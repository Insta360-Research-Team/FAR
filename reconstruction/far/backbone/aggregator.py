# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# License scope for this checkout: reconstruction/LICENSE (FAIR-NC v1) and reconstruction/third_party/DINOv3_LICENSE.md.
from functools import partial

import torch
from torch import nn

from ..rays import patch_rays_from_views, token_T_rw
from .block import SelfAttentionBlock
from .lora import LoRALinear
from .patch_embed import PatchEmbed
from .rope_position_encoding import RopePositionEmbedding


def slice_expand_and_flatten(
    token_tensor: torch.Tensor, batch_size: int, num_frames: int
) -> torch.Tensor:
    first_frame_token = token_tensor[:, 0:1].expand(batch_size, 1, *token_tensor.shape[2:])
    other_frame_tokens = token_tensor[:, 1:].expand(
        batch_size, num_frames - 1, *token_tensor.shape[2:]
    )
    tokens = torch.cat([first_frame_token, other_frame_tokens], dim=1)
    return tokens.view(batch_size * num_frames, *tokens.shape[2:])


def attention_stack(*, adapted):
    blocks = nn.ModuleList()
    for _ in range(24):
        block = SelfAttentionBlock(
            1024, 16, qkv_bias=True, mask_k_bias=True, init_values=1e-5, use_qk_norm=adapted
        )
        if adapted:
            block.attn.qkv = LoRALinear(block.attn.qkv)
            block.attn.proj = LoRALinear(block.attn.proj)
        blocks.append(block)
    return blocks


class PatchEncoder(nn.Module):
    """DINOv3 patch features used by VGGT-Ω."""

    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed()
        self.cls_token = nn.Parameter(torch.empty(1, 1, 1024))
        self.storage_tokens = nn.Parameter(torch.empty(1, 4, 1024))
        self.mask_token = nn.Parameter(torch.empty(1, 1024))
        self.rope_embed = RopePositionEmbedding()
        self.blocks = attention_stack(adapted=False)
        self.norm = nn.LayerNorm(1024)

    def forward(self, images):
        grid = self.patch_embed(images)
        n, h, w, _ = grid.shape
        x = torch.cat(
            (
                self.cls_token.expand(n, -1, -1),
                self.storage_tokens.expand(n, -1, -1),
                grid.flatten(1, 2),
            ),
            dim=1,
        )
        rope = self.rope_embed(H=h, W=w)
        for block in self.blocks:
            x = block(x, rope)
        return self.norm(x)[:, 5:]


class Aggregator(nn.Module):
    """Alternate per-image and cross-image attention, sharing the SRA between passes."""

    patch_size = 16
    patch_token_start = 17

    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEncoder()
        self.rope_embed = RopePositionEmbedding()
        self.frame_blocks = attention_stack(adapted=True)
        self.inter_frame_blocks = attention_stack(adapted=True)
        self.camera_token = nn.Parameter(torch.empty(1, 2, 1, 1024))
        self.register_token = nn.Parameter(torch.empty(1, 2, 16, 1024))
        for name, values in [("mean", [0.485, 0.456, 0.406]), ("std", [0.229, 0.224, 0.225])]:
            self.register_buffer(name, torch.tensor(values).view(1, 1, 3, 1, 1), persistent=False)

    def encode(self, images):
        return self.patch_embed(((images - self.mean) / self.std).flatten(0, 1))

    def forward(self, patches, poses, rays, sra, injection=None):
        b, s, h, w, _ = rays.shape
        grid = (h // self.patch_size, w // self.patch_size)
        start = self.patch_token_start
        if injection is not None:
            patches = patches + injection.token_residual.to(patches.dtype)
        tokens = torch.cat(
            [
                slice_expand_and_flatten(param, b, s)
                for param in (self.camera_token, self.register_token)
            ]
            + [patches],
            dim=1,
        )
        _, n, d = tokens.shape
        rope = self.rope_embed(H=grid[0], W=grid[1])
        patch_rays = patch_rays_from_views(
            *grid, erp_view_rays=rays, dtype=poses.dtype, device=poses.device
        )
        transform = token_T_rw(
            poses, patch_rays, prefix_tokens=start, scene_scale_m=sra.config.scene_scale_m
        ).to(tokens.dtype)
        residual = partial(
            sra.residual,
            T_rw=transform,
            patch_height=grid[0],
            patch_width=grid[1],
            prefix_tokens=start,
            num_frames=s,
        )

        def inject(x, site):
            x = x.view(b * s, n, d)
            if injection is None:
                return x
            patch = x[:, start:] + injection.residual_for(site).to(x.dtype)
            return torch.cat((x[:, :start], patch), dim=1)

        outputs = []
        for i, (local, cross) in enumerate(zip(self.frame_blocks, self.inter_frame_blocks)):
            frame = local(
                inject(tokens, 2 * i), rope, partial(residual, layer_index=i, layout="frame")
            )
            x = inject(frame, 2 * i + 1).view(b, s, n, d)
            if i in (2, 6, 9, 14, 20):
                # Register attention leaves patch tokens in their own frames.
                prefix = cross(x[:, :, :start].reshape(b, s * start, d))
                tokens = torch.cat((prefix.view(b, s, start, d), x[:, :, start:]), dim=2)
            else:
                tokens = cross(
                    x.view(b, s * n, d),
                    ray_residual=partial(residual, layer_index=i, layout="global"),
                ).view(b, s, n, d)
            outputs.append(
                torch.cat((frame.view(b, s, n, d), tokens), dim=-1)
                if i in (4, 11, 17, 23)
                else None
            )
        return outputs
