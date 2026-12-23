# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.
# License scope for this checkout: reconstruction/LICENSE (FAIR-NC v1) and reconstruction/third_party/DINOv3_LICENSE.md.
import math

import torch
from torch import Tensor, nn


class RopePositionEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("periods", 100.0 ** (torch.arange(16, dtype=torch.float32) / 16))

    def forward(self, *, H: int, W: int) -> tuple[Tensor, Tensor]:
        span = max(H, W)
        coords_h = torch.arange(0.5, H, device=self.periods.device, dtype=torch.float32) / span
        coords_w = torch.arange(0.5, W, device=self.periods.device, dtype=torch.float32) / span
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1)
        coords = 2.0 * coords.flatten(0, 1) - 1.0
        angles = 2 * math.pi * coords[:, :, None] / self.periods[None, None, :]
        angles = angles.flatten(1, 2)
        angles = angles.tile(2)
        cos = torch.cos(angles)
        sin = torch.sin(angles)
        return (sin, cos)
