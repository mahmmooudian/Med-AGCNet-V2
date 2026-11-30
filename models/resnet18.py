
from __future__ import annotations

import torch
import torch.nn as nn

from torchvision.models import resnet18


class ResNet18Baseline(nn.Module):
    """
    ResNet-18 baseline for Med-AGCNet V2.

    The model is trained from scratch.

    Adaptations:
        - Configurable input channels
        - Configurable output classes
        - Dropout before classification

    Standard ResNet-18 residual architecture
    is preserved.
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
                "Invalid number of classes"
            )

        if in_channels < 1:
            raise ValueError(
                "Invalid input channels"
            )

        if not 0 <= dropout < 1:
            raise ValueError(
                "Invalid dropout"
            )

        self.num_classes = num_classes
        self.in_channels = in_channels
        self.dropout = dropout

        # ---------------------------------------------
        # Initialize standard ResNet-18 from scratch
        # ---------------------------------------------

        self.backbone = resnet18(
            weights=None,
        )

        # ---------------------------------------------
        # Adapt the input convolution
        # ---------------------------------------------

        self.backbone.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )

        nn.init.kaiming_normal_(
            self.backbone.conv1.weight,
            mode="fan_out",
            nonlinearity="relu",
        )

        # ---------------------------------------------
        # Extract feature dimension
        # ---------------------------------------------

        self.feature_dim = (
            self.backbone.fc.in_features
        )

        # Remove the original ImageNet classifier
        self.backbone.fc = nn.Identity()

        # ---------------------------------------------
        # Binary classification head
        # ---------------------------------------------

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),

            nn.Linear(
                self.feature_dim,
                num_classes,
            ),
        )

    def forward_features(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract pooled image features.
        """

        return self.backbone(x)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Return raw classification logits.
        """

        features = self.forward_features(x)

        logits = self.classifier(
            features
        )

        return logits

    def count_parameters(self) -> int:
        """
        Count all trainable model parameters.
        """

        return sum(
            parameter.numel()

            for parameter in self.parameters()

            if parameter.requires_grad
        )
