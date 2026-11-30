
from __future__ import annotations

import torch
import torch.nn as nn

from models.layers import ConvBNAct
from models.agcb import AdaptiveGlobalContextBlock


class MedAGCNetV2(nn.Module):
    """
    Med-AGCNet V2

    Context-aware convolutional neural network
    with interaction-aware adaptive feature fusion.

    Research implementation.
    """

    def __init__(
        self,
        num_classes: int = 2,
        in_channels: int = 1,
        dropout: float = 0.2,
    ) -> None:

        super().__init__()

        if num_classes < 2:
            raise ValueError(
                "num_classes must be at least 2"
            )

        self.num_classes = num_classes
        self.in_channels = in_channels

        self.widths = (32, 64, 128, 256)
        self.large_kernels = (7, 7, 9, 9)

        # 1. Input stem
        self.stem = ConvBNAct(
            in_channels=in_channels,
            out_channels=32,
            kernel_size=7,
            stride=2,
            padding=3,
        )

        # 2. Four AGCB stages
        self.stages = nn.ModuleList([
            AdaptiveGlobalContextBlock(
                channels=channels,
                large_kernel=kernel,
            )
            for channels, kernel in zip(
                self.widths,
                self.large_kernels,
            )
        ])

        # 3. Downsampling transitions
        self.transitions = nn.ModuleList([
            ConvBNAct(
                in_channels=self.widths[i],
                out_channels=self.widths[i + 1],
                kernel_size=3,
                stride=2,
                padding=1,
            )
            for i in range(3)
        ])

        # 4. Global average pooling
        self.pool = nn.AdaptiveAvgPool2d(1)

        # 5. Classification head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(
                self.widths[-1],
                num_classes,
            ),
        )

    def forward_features(
        self,
        x: torch.Tensor,
        return_weights: bool = False,
    ):

        x = self.stem(x)

        fusion_weights = []

        for i, stage in enumerate(self.stages):

            if i > 0:
                x = self.transitions[i - 1](x)

            if return_weights:

                x, weights = stage(
                    x,
                    return_weights=True,
                )

                fusion_weights.append(weights)

            else:
                x = stage(x)

        if return_weights:
            return x, fusion_weights

        return x

    def forward(
        self,
        x: torch.Tensor,
        return_weights: bool = False,
    ):

        if return_weights:

            features, weights = self.forward_features(
                x,
                return_weights=True,
            )

            logits = self.classifier(
                self.pool(features)
            )

            return logits, weights

        features = self.forward_features(x)

        pooled = self.pool(features)

        logits = self.classifier(pooled)

        return logits

    def count_parameters(self) -> int:

        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )
