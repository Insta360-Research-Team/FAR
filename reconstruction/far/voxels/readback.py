import torch
from torch import nn


class ZeroConvBlock(nn.Module):
    """Gated read-back uses a projection initialised to zero during training."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1024, 1024, kernel_size=1)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(1024, 1024, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.act(self.conv1(features)))


class DownBlock(nn.Module):
    """Return features from the double-resolution read grid to the patch grid."""

    def __init__(self):
        super().__init__()
        layers = []
        for stride in (1, 1, 2, 1):
            layers.extend(
                [
                    nn.Conv2d(1024, 1024, 3, stride=stride, padding=1),
                    nn.ReLU(inplace=True),
                    nn.GroupNorm(32, 1024),
                ]
            )
        self.net = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)
