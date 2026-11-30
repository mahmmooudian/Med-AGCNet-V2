
from __future__ import annotations

import torch
import torch.nn as nn

from models.simple_cnn import SimpleCNN


# =====================================================
# 1. Channel Attention
# =====================================================

class ChannelAttention(nn.Module):

    def __init__(
        self,
        channels: int,
        reduction: int = 16,
    ) -> None:

        super().__init__()

        if channels < 1:
            raise ValueError("Invalid channels")

        if reduction < 1:
            raise ValueError("Invalid reduction")

        hidden_channels = max(
            channels // reduction,
            1,
        )

        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.shared_mlp = nn.Sequential(

            nn.Conv2d(
                channels,
                hidden_channels,
                kernel_size=1,
                bias=False,
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                hidden_channels,
                channels,
                kernel_size=1,
                bias=False,
            ),
        )

        self.sigmoid = nn.Sigmoid()

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        avg_features = self.shared_mlp(
            self.avg_pool(x)
        )

        max_features = self.shared_mlp(
            self.max_pool(x)
        )

        weights = self.sigmoid(
            avg_features + max_features
        )

        return weights


# =====================================================
# 2. Spatial Attention
# =====================================================

class SpatialAttention(nn.Module):

    def __init__(
        self,
        kernel_size: int = 7,
    ) -> None:

        super().__init__()

        if kernel_size not in (3, 7):

            raise ValueError(
                "Kernel size must be 3 or 7"
            )

        self.conv = nn.Conv2d(
            in_channels=2,
            out_channels=1,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False,
        )

        self.sigmoid = nn.Sigmoid()

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        avg_features = torch.mean(
            x,
            dim=1,
            keepdim=True,
        )

        max_features = torch.amax(
            x,
            dim=1,
            keepdim=True,
        )

        combined = torch.cat(
            [
                avg_features,
                max_features,
            ],
            dim=1,
        )

        weights = self.sigmoid(
            self.conv(combined)
        )

        return weights


# =====================================================
# 3. Convolutional Block Attention Module
# =====================================================

class CBAM(nn.Module):

    def __init__(
        self,
        channels: int,
        reduction: int = 16,
        spatial_kernel: int = 7,
    ) -> None:

        super().__init__()

        self.channel_attention = ChannelAttention(
            channels=channels,
            reduction=reduction,
        )

        self.spatial_attention = SpatialAttention(
            kernel_size=spatial_kernel,
        )

    def forward(
        self,
        x: torch.Tensor,
        return_weights: bool = False,
    ):

        # Channel-wise refinement

        channel_weights = (
            self.channel_attention(x)
        )

        refined = x * channel_weights

        # Spatial refinement

        spatial_weights = (
            self.spatial_attention(refined)
        )

        output = refined * spatial_weights

        if return_weights:

            return (
                output,
                channel_weights,
                spatial_weights,
            )

        return output


# =====================================================
# 4. CBAM-CNN Baseline
# =====================================================

class CBAMCNNBaseline(SimpleCNN):
    """
    CBAM-enhanced Simple CNN baseline.

    Reference:
        Woo et al., CBAM: Convolutional Block
        Attention Module, ECCV 2018.

    Adaptations:
        - Single-channel medical images
        - Four convolutional stages
        - CBAM after each convolutional stage
        - Shared CNN macro-architecture
        - Training from scratch
    """

    def __init__(
        self,
        num_classes: int = 2,
        in_channels: int = 1,
        dropout: float = 0.2,
        reduction: int = 16,
        spatial_kernel: int = 7,
    ) -> None:

        super().__init__(
            num_classes=num_classes,
            in_channels=in_channels,
            dropout=dropout,
        )

        self.reduction = reduction
        self.spatial_kernel = spatial_kernel

        # Preserve the original convolutional stages
        # and append a CBAM module to each stage.

        self.stages = nn.ModuleList([

            nn.Sequential(

                stage,

                CBAM(
                    channels=channels,
                    reduction=reduction,
                    spatial_kernel=spatial_kernel,
                ),
            )

            for stage, channels in zip(
                self.stages,
                self.widths,
            )
        ])
