# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# License scope for this checkout: reconstruction/LICENSE (FAIR-NC v1) and reconstruction/third_party/DINOv3_LICENSE.md.
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class LoRAConfig:
    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.05

    def __post_init__(self) -> None:
        if self.rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {self.rank}")
        if self.alpha <= 0:
            raise ValueError(f"LoRA alpha must be positive, got {self.alpha}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"LoRA dropout must be in [0, 1), got {self.dropout}")


class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, config: LoRAConfig = LoRAConfig()) -> None:
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"LoRALinear requires nn.Linear, got {type(base_layer)}")
        self.base_layer = base_layer
        self.rank = config.rank
        self.alpha = float(config.alpha)
        self.scaling = self.alpha / self.rank
        self.checkpoint_dropout = config.dropout
        factory_kwargs = {"device": base_layer.weight.device, "dtype": base_layer.weight.dtype}
        self.lora_a = nn.Linear(base_layer.in_features, self.rank, bias=False, **factory_kwargs)
        self.lora_b = nn.Linear(self.rank, base_layer.out_features, bias=False, **factory_kwargs)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    @property
    def in_features(self) -> int:
        return self.base_layer.in_features

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_output = self.base_layer(inputs)
        device_type = inputs.device.type if inputs.device.type in {"cpu", "cuda"} else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            hidden = F.linear(inputs.float(), self.lora_a.weight.float())
            residual = F.linear(hidden, self.lora_b.weight.float())
        return base_output + residual.to(dtype=base_output.dtype) * self.scaling

    def get_extra_state(self) -> dict[str, float | int]:
        return {
            "version": 1,
            "rank": self.rank,
            "alpha": self.alpha,
            "dropout": self.checkpoint_dropout,
        }

    def set_extra_state(self, state: object) -> None:
        if not isinstance(state, dict):
            raise RuntimeError(f"Invalid LoRA extra state: {state!r}")
        expected = self.get_extra_state()
        if state != expected:
            raise RuntimeError(
                f"LoRA configuration differs from the checkpoint: checkpoint={state!r}, current={expected!r}"
            )
