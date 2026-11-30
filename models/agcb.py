
from __future__ import annotations

import torch
import torch.nn as nn

from models.layers import ConvBNAct
from models.global_context import GlobalContextAttention
from models.ia_afg import InteractionAwareFusionGate


class AdaptiveGlobalContextBlock(nn.Module):
    """
    Adaptive Global Context Block (AGCB)
    for Med-AGCNet V2.
    """

    def __init__(
        self,
        channels: int,
        large_kernel: int = 7,
    ) -> None:

        super().__init__()

        if channels < 1:
            raise ValueError("channels must be positive")

        if large_kernel not in (7, 9):
            raise ValueError("large_kernel must be 7 or 9")

        self.channels = channels

        # 1. Local feature branch
        self.local_branch = ConvBNAct(
            in_channels=channels,
            out_channels=channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=channels,
        )

        # 2. Large receptive-field branch
        self.large_rf_branch = ConvBNAct(
            in_channels=channels,
            out_channels=channels,
            kernel_size=large_kernel,
            stride=1,
            padding=large_kernel // 2,
            groups=channels,
        )

        # 3. Global context branch
        self.global_branch = GlobalContextAttention(
            channels=channels,
            reduction=4,
        )

        # 4. Interaction-aware adaptive fusion
        self.fusion_gate = InteractionAwareFusionGate(
            channels=channels,
        )

    def forward(
        self,
        x: torch.Tensor,
        return_weights: bool = False,
    ):

        # Preserve original features
        residual = x

        # Extract complementary features
        local_features = self.local_branch(x)

        large_features = self.large_rf_branch(x)

        global_features = self.global_branch(x)

        # Adaptive feature fusion
        fused, weights = self.fusion_gate(
            local_features,
            large_features,
            global_features,
            return_weights=True,
        )

        # Residual connection
        output = residual + fused

        if return_weights:
            return output, weights

        return output
