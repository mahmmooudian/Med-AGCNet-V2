
from __future__ import annotations

import torch
import torch.nn as nn

from models.simple_cnn import SimpleCNN


# =====================================================
# 1. Selective Kernel Block
# =====================================================

class SelectiveKernelBlock(nn.Module):
    """
    Selective Kernel Block inspired by SKNet.

    Main operations:
        1. Split
        2. Fuse
        3. Select

    Reference:
        Li et al., Selective Kernel Networks,
        CVPR 2019.

    Adaptations:
        - Two grouped convolution branches
        - Effective receptive fields of 3 and 5
        - LayerNorm in the selection bottleneck
        - Channel-wise branch softmax
    """

    def __init__(
        self,
        channels: int,
        reduction: int = 16,
        min_hidden: int = 32,
        groups: int = 32,
    ) -> None:

        super().__init__()

        if channels < 1:
            raise ValueError("Invalid channels")

        if reduction < 1:
            raise ValueError("Invalid reduction")

        if min_hidden < 1:
            raise ValueError("Invalid hidden dimension")

        if groups < 1 or channels % groups != 0:
            raise ValueError(
                "Channels must be divisible by groups"
            )

        self.channels = channels
        self.reduction = reduction
        self.groups = groups
        self.num_branches = 2

        self.hidden_channels = max(
            channels // reduction,
            min_hidden,
        )

        # ---------------------------------------------
        # Branch 1: effective receptive field 3 x 3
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
        # Branch 2: effective receptive field 5 x 5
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
        # Global information aggregation
        # ---------------------------------------------

        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # ---------------------------------------------
        # Shared selection bottleneck
        # ---------------------------------------------

        self.selection_bottleneck = nn.Sequential(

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
        )

        # ---------------------------------------------
        # Branch-specific channel logits
        # ---------------------------------------------

        self.branch_selection = nn.Conv2d(
            in_channels=self.hidden_channels,
            out_channels=channels * self.num_branches,
            kernel_size=1,
            bias=True,
        )

        self.softmax = nn.Softmax(dim=1)

    # =================================================
    # 2. Extract branch features
    # =================================================

    def extract_branches(
        self,
        x: torch.Tensor,
    ):

        features_1 = self.branch_1(x)

        features_2 = self.branch_2(x)

        return features_1, features_2

    # =================================================
    # 3. Calculate adaptive selection weights
    # =================================================

    def compute_selection_weights(
        self,
        features_1: torch.Tensor,
        features_2: torch.Tensor,
    ) -> torch.Tensor:

        # Fuse

        combined = features_1 + features_2

        pooled = self.global_pool(combined)

        descriptor = self.selection_bottleneck(
            pooled
        )

        # Select

        logits = self.branch_selection(
            descriptor
        )

        batch_size = logits.shape[0]

        logits = logits.reshape(
            batch_size,
            self.num_branches,
            self.channels,
            1,
            1,
        )

        # Normalize across branches, not channels.

        weights = self.softmax(logits)

        return weights

    # =================================================
    # 4. Adaptive feature fusion
    # =================================================

    def forward(
        self,
        x: torch.Tensor,
        return_weights: bool = False,
    ):

        features_1, features_2 = (
            self.extract_branches(x)
        )

        weights = self.compute_selection_weights(
            features_1,
            features_2,
        )

        branch_features = torch.stack(
            [
                features_1,
                features_2,
            ],
            dim=1,
        )

        # B x 2 x C x H x W
        # multiplied by
        # B x 2 x C x 1 x 1

        weighted_features = (
            branch_features * weights
        )

        output = weighted_features.sum(dim=1)

        if return_weights:

            return output, weights

        return output


# =====================================================
# 5. SKNet-based CNN baseline
# =====================================================

class SKNetCNNBaseline(SimpleCNN):
    """
    Selective Kernel CNN baseline.

    Uses the macro-architecture of SimpleCNN.

    The standard convolutional stage is replaced
    with a Selective Kernel Block.

    Preserved components:
        - Convolutional stem
        - Four stage widths
        - Spatial downsampling
        - Global average pooling
        - Classification head

    Excluded components:
        - Explicit global context branch
        - Pairwise interaction
        - IA-AFG
    """

    def __init__(
        self,
        num_classes: int = 2,
        in_channels: int = 1,
        dropout: float = 0.2,
        reduction: int = 16,
        min_hidden: int = 32,
        groups: int = 32,
    ) -> None:

        super().__init__(
            num_classes=num_classes,
            in_channels=in_channels,
            dropout=dropout,
        )

        self.reduction = reduction
        self.min_hidden = min_hidden
        self.groups = groups

        # Replace plain convolutional stages
        # with Selective Kernel Blocks.

        self.stages = nn.ModuleList([

            SelectiveKernelBlock(
                channels=channels,
                reduction=reduction,
                min_hidden=min_hidden,
                groups=groups,
            )

            for channels in self.widths
        ])
