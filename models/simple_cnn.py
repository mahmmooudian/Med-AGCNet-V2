
from __future__ import annotations

import torch
import torch.nn as nn

from models.layers import ConvBNAct


class SimpleCNN(nn.Module):
    """
    Plain convolutional baseline for
    Med-AGCNet V2 comparison.

    Shared architectural settings:
        - Input channels
        - Stem
        - Stage widths
        - Spatial downsampling
        - Classification head

    Excluded components:
        - AGCB
        - Global Context Attention
        - Pairwise Interaction
        - IA-AFG
    """

    def __init__(
        self,
        num_classes: int = 2,
        in_channels: int = 1,
        dropout: float = 0.2,
    ) -> None:

        super().__init__()

        if num_classes < 2:
            raise ValueError("Invalid number of classes")

        if in_channels < 1:
            raise ValueError("Invalid input channels")

        if not 0 <= dropout < 1:
            raise ValueError("Invalid dropout")

        self.num_classes = num_classes
        self.in_channels = in_channels

        self.widths = (
            32,
            64,
            128,
            256,
        )

        # ---------------------------------------------
        # Convolutional stem
        # ---------------------------------------------

        self.stem = ConvBNAct(
            in_channels=in_channels,
            out_channels=self.widths[0],
            kernel_size=7,
            stride=2,
            padding=3,
        )

        # ---------------------------------------------
        # Plain convolutional stages
        # ---------------------------------------------

        self.stages = nn.ModuleList([
            ConvBNAct(
                in_channels=channels,
                out_channels=channels,
                kernel_size=3,
                stride=1,
                padding=1,
            )

            for channels in self.widths
        ])

        # ---------------------------------------------
        # Spatial downsampling
        # ---------------------------------------------

        self.transitions = nn.ModuleList([
            ConvBNAct(
                in_channels=self.widths[i],
                out_channels=self.widths[i + 1],
                kernel_size=3,
                stride=2,
                padding=1,
            )

            for i in range(
                len(self.widths) - 1
            )
        ])

        # ---------------------------------------------
        # Classification head
        # ---------------------------------------------

        self.pool = nn.AdaptiveAvgPool2d(1)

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
    ) -> torch.Tensor:

        x = self.stem(x)

        for index, stage in enumerate(
            self.stages
        ):

            x = stage(x)

            if index < len(self.transitions):

                x = self.transitions[index](x)

        return x

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        x = self.forward_features(x)

        x = self.pool(x)

        logits = self.classifier(x)

        return logits

    def count_parameters(self) -> int:

        return sum(
            parameter.numel()

            for parameter in self.parameters()

            if parameter.requires_grad
        )
