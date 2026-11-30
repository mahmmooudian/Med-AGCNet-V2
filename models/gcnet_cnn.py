
from __future__ import annotations

import torch
import torch.nn as nn

from models.simple_cnn import SimpleCNN


# =====================================================
# 1. Global Context Block
# =====================================================

class GlobalContextBlock(nn.Module):
    """
    Additive Global Context Block inspired by GCNet.

    Components:
        1. Attention-based spatial pooling
        2. Channel transformation
        3. Broadcast addition

    Reference:
        Cao et al., GCNet: Non-Local Networks
        Meet Squeeze-Excitation Networks and Beyond,
        ICCV Workshop, 2019.
    """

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

        self.channels = channels
        self.reduction = reduction

        self.hidden_channels = max(
            channels // reduction,
            1,
        )

        # ---------------------------------------------
        # Spatial attention
        # ---------------------------------------------

        self.spatial_attention = nn.Conv2d(
            in_channels=channels,
            out_channels=1,
            kernel_size=1,
            bias=True,
        )

        # ---------------------------------------------
        # Channel transformation
        # ---------------------------------------------

        self.channel_transform = nn.Sequential(

            nn.Conv2d(
                in_channels=channels,
                out_channels=self.hidden_channels,
                kernel_size=1,
                bias=True,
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
                bias=True,
            ),
        )

        self.reset_parameters()

    # =================================================
    # 2. Parameter initialization
    # =================================================

    def reset_parameters(self) -> None:

        nn.init.kaiming_normal_(
            self.spatial_attention.weight,
            mode="fan_in",
        )

        nn.init.zeros_(
            self.spatial_attention.bias
        )

        # Initialize additive transformation
        # as an identity mapping.

        nn.init.zeros_(
            self.channel_transform[-1].weight
        )

        nn.init.zeros_(
            self.channel_transform[-1].bias
        )

    # =================================================
    # 3. Global context aggregation
    # =================================================

    def context_pool(
        self,
        x: torch.Tensor,
    ):

        batch_size, channels, height, width = (
            x.shape
        )

        # B x C x HW

        features = x.reshape(
            batch_size,
            channels,
            height * width,
        )

        # B x 1 x HW

        attention_logits = (
            self.spatial_attention(x)
            .reshape(
                batch_size,
                1,
                height * width,
            )
        )

        # Normalize attention across spatial positions

        attention_weights = torch.softmax(
            attention_logits,
            dim=-1,
        )

        # Weighted spatial aggregation
        # B x C x 1

        context = torch.bmm(
            features,
            attention_weights.transpose(1, 2),
        )

        context = context.reshape(
            batch_size,
            channels,
            1,
            1,
        )

        attention_map = attention_weights.reshape(
            batch_size,
            1,
            height,
            width,
        )

        return context, attention_map

    # =================================================
    # 4. Forward pass
    # =================================================

    def forward(
        self,
        x: torch.Tensor,
        return_weights: bool = False,
    ):

        context, attention_weights = (
            self.context_pool(x)
        )

        transformed_context = (
            self.channel_transform(context)
        )

        # Add global information to input features

        output = x + transformed_context

        if return_weights:

            return (
                output,
                attention_weights,
            )

        return output


# =====================================================
# 5. GCNet-based CNN baseline
# =====================================================

class GCNetCNNBaseline(SimpleCNN):
    """
    Simple CNN enhanced with additive
    Global Context Blocks.

    Shared macro-architecture:
        - Single-channel input
        - Four convolutional stages
        - Identical stage widths
        - Identical spatial downsampling
        - Global average pooling
        - Binary classification head

    One Global Context Block is added
    after each convolutional stage.
    """

    def __init__(
        self,
        num_classes: int = 2,
        in_channels: int = 1,
        dropout: float = 0.2,
        reduction: int = 16,
    ) -> None:

        super().__init__(
            num_classes=num_classes,
            in_channels=in_channels,
            dropout=dropout,
        )

        if reduction < 1:
            raise ValueError("Invalid reduction")

        self.reduction = reduction

        self.stages = nn.ModuleList([

            nn.Sequential(

                stage,

                GlobalContextBlock(
                    channels=channels,
                    reduction=reduction,
                ),
            )

            for stage, channels in zip(
                self.stages,
                self.widths,
            )
        ])
