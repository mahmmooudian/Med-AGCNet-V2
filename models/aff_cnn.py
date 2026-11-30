
from __future__ import annotations

import torch
import torch.nn as nn

from models.simple_cnn import SimpleCNN


# =====================================================
# 1. Multi-Scale Channel Attention Module
# =====================================================

class MultiScaleChannelAttention(nn.Module):
    """
    Multi-Scale Channel Attention Module (MS-CAM).

    Reference:
        Dai et al., Attentional Feature Fusion,
        WACV 2021.

    Local context:
        Pointwise convolutions with BatchNorm.

    Global context:
        Global average pooling and pointwise
        convolutions with LayerNorm.

    LayerNorm is used in the global path to
    support single-sample training batches.
    """

    def __init__(
        self,
        channels: int,
        reduction: int = 4,
    ) -> None:

        super().__init__()

        if channels < 1:
            raise ValueError("Invalid channels")

        if reduction < 1:
            raise ValueError("Invalid reduction")

        self.channels = channels
        self.reduction = reduction

        self.hidden_channels = max(
            channels // reduction,
            1,
        )

        # ---------------------------------------------
        # Local attention branch
        # ---------------------------------------------

        self.local_attention = nn.Sequential(

            nn.Conv2d(
                in_channels=channels,
                out_channels=self.hidden_channels,
                kernel_size=1,
                bias=False,
            ),

            nn.BatchNorm2d(
                self.hidden_channels
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                in_channels=self.hidden_channels,
                out_channels=channels,
                kernel_size=1,
                bias=False,
            ),

            nn.BatchNorm2d(channels),
        )

        # ---------------------------------------------
        # Global attention branch
        # ---------------------------------------------

        self.global_attention = nn.Sequential(

            nn.AdaptiveAvgPool2d(1),

            nn.Conv2d(
                in_channels=channels,
                out_channels=self.hidden_channels,
                kernel_size=1,
                bias=False,
            ),

            nn.LayerNorm([
                self.hidden_channels,
                1,
                1,
            ]),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                in_channels=self.hidden_channels,
                out_channels=channels,
                kernel_size=1,
                bias=False,
            ),

            nn.LayerNorm([
                channels,
                1,
                1,
            ]),
        )

        self.sigmoid = nn.Sigmoid()

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        local_features = (
            self.local_attention(x)
        )

        global_features = (
            self.global_attention(x)
        )

        attention_logits = (
            local_features + global_features
        )

        weights = self.sigmoid(
            attention_logits
        )

        return weights


# =====================================================
# 2. Attentional Feature Fusion
# =====================================================

class AttentionalFeatureFusion(nn.Module):
    """
    Adaptive fusion of two feature maps.

    U = X + Y
    W = MS-CAM(U)
    Z = W * X + (1 - W) * Y

    The complementary weights sum to one
    at each channel and spatial position.
    """

    def __init__(
        self,
        channels: int,
        reduction: int = 4,
    ) -> None:

        super().__init__()

        self.channels = channels
        self.reduction = reduction

        self.attention = (
            MultiScaleChannelAttention(
                channels=channels,
                reduction=reduction,
            )
        )

    def compute_weights(
        self,
        first: torch.Tensor,
        second: torch.Tensor,
    ) -> torch.Tensor:

        if first.shape != second.shape:

            raise ValueError(
                "Feature maps must have identical shapes"
            )

        if first.ndim != 4:

            raise ValueError(
                "Expected four-dimensional feature maps"
            )

        if first.shape[1] != self.channels:

            raise ValueError(
                "Unexpected number of feature channels"
            )

        combined = first + second

        weights = self.attention(
            combined
        )

        return weights

    def forward(
        self,
        first: torch.Tensor,
        second: torch.Tensor,
        return_weights: bool = False,
    ):

        weights = self.compute_weights(
            first,
            second,
        )

        complementary_weights = (
            1.0 - weights
        )

        output = (
            weights * first
            + complementary_weights * second
        )

        if return_weights:

            return (
                output,
                weights,
                complementary_weights,
            )

        return output


# =====================================================
# 3. AFF Convolutional Block
# =====================================================

class AFFBlock(nn.Module):
    """
    Two grouped convolution branches followed
    by attentional feature fusion.

    Branch 1:
        Effective receptive field 3 x 3.

    Branch 2:
        Effective receptive field 5 x 5.

    Branch extraction matches the SKNet-CNN
    baseline for controlled comparison.
    """

    def __init__(
        self,
        channels: int,
        reduction: int = 4,
        groups: int = 32,
    ) -> None:

        super().__init__()

        if channels < 1:
            raise ValueError("Invalid channels")

        if reduction < 1:
            raise ValueError("Invalid reduction")

        if groups < 1 or channels % groups != 0:

            raise ValueError(
                "Channels must be divisible by groups"
            )

        self.channels = channels
        self.reduction = reduction
        self.groups = groups
        self.num_branches = 2

        # ---------------------------------------------
        # Branch 1: local feature extraction
        # ---------------------------------------------

        self.branch_1 = nn.Sequential(

            nn.Conv2d(
                in_channels=channels,
                out_channels=channels,
                kernel_size=3,
                stride=1,
                padding=1,
                dilation=1,
                groups=groups,
                bias=False,
            ),

            nn.BatchNorm2d(channels),

            nn.ReLU(inplace=True),
        )

        # ---------------------------------------------
        # Branch 2: larger receptive field
        # ---------------------------------------------

        self.branch_2 = nn.Sequential(

            nn.Conv2d(
                in_channels=channels,
                out_channels=channels,
                kernel_size=3,
                stride=1,
                padding=2,
                dilation=2,
                groups=groups,
                bias=False,
            ),

            nn.BatchNorm2d(channels),

            nn.ReLU(inplace=True),
        )

        # ---------------------------------------------
        # Attentional fusion
        # ---------------------------------------------

        self.fusion = AttentionalFeatureFusion(
            channels=channels,
            reduction=reduction,
        )

    def extract_branches(
        self,
        x: torch.Tensor,
    ):

        first = self.branch_1(x)

        second = self.branch_2(x)

        return first, second

    def forward(
        self,
        x: torch.Tensor,
        return_weights: bool = False,
    ):

        first, second = (
            self.extract_branches(x)
        )

        return self.fusion(
            first,
            second,
            return_weights=return_weights,
        )


# =====================================================
# 4. AFF-based CNN baseline
# =====================================================

class AFFCNNBaseline(SimpleCNN):
    """
    AFF-based CNN for comparison with
    Med-AGCNet V2.

    Preserved macro-architecture:
        - Convolutional stem
        - Four stage widths
        - Spatial downsampling
        - Global average pooling
        - Classification head

    Each original convolutional stage
    is replaced with an AFFBlock.

    Training is performed from scratch.
    """

    def __init__(
        self,
        num_classes: int = 2,
        in_channels: int = 1,
        dropout: float = 0.2,
        reduction: int = 4,
        groups: int = 32,
    ) -> None:

        super().__init__(
            num_classes=num_classes,
            in_channels=in_channels,
            dropout=dropout,
        )

        self.reduction = reduction
        self.groups = groups

        self.stages = nn.ModuleList([

            AFFBlock(
                channels=channels,
                reduction=reduction,
                groups=groups,
            )

            for channels in self.widths
        ])
