
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalContextAttention(nn.Module):
    """
    Global context attention for Med-AGCNet V2.
    """

    def __init__(
        self,
        channels: int,
        reduction: int = 4,
    ) -> None:

        super().__init__()

        hidden = max(channels // reduction, 1)

        self.spatial_attention = nn.Conv2d(
            channels,
            1,
            kernel_size=1,
        )

        self.channel_transform = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.LayerNorm([hidden, 1, 1]),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        b, c, h, w = x.shape

        attention = self.spatial_attention(x)

        attention = attention.reshape(
            b, 1, h * w
        )

        attention = F.softmax(
            attention,
            dim=-1,
        )

        features = x.reshape(
            b, c, h * w
        )

        context = torch.bmm(
            features,
            attention.transpose(1, 2),
        )

        context = context.reshape(
            b, c, 1, 1
        )

        weights = self.channel_transform(
            context
        )

        output = x * weights

        return output
