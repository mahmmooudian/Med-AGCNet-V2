
from __future__ import annotations

import torch
import torch.nn as nn

from torchvision.models import efficientnet_b0


class EfficientNetB0Baseline(nn.Module):
    """
    EfficientNet-B0 baseline for Med-AGCNet V2.

    The model is trained from scratch.

    Adaptations:
        - Configurable input channels
        - Configurable output classes
        - Configurable classifier dropout

    The standard EfficientNet-B0 backbone,
    MBConv blocks, squeeze-and-excitation
    modules, and stochastic depth are preserved.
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
        # Initialize EfficientNet-B0 from scratch
        # ---------------------------------------------

        self.backbone = efficientnet_b0(
            weights=None,
        )

        # ---------------------------------------------
        # Adapt the original input convolution
        # ---------------------------------------------

        original_conv = (
            self.backbone.features[0][0]
        )

        self.backbone.features[0][0] = nn.Conv2d(
            in_channels=in_channels,
            out_channels=original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            dilation=original_conv.dilation,
            groups=original_conv.groups,
            bias=original_conv.bias is not None,
        )

        nn.init.kaiming_normal_(
            self.backbone.features[0][0].weight,
            mode="fan_out",
        )

        # ---------------------------------------------
        # Extract feature dimension
        # ---------------------------------------------

        self.feature_dim = (
            self.backbone.classifier[1].in_features
        )

        # Remove original ImageNet classifier
        self.backbone.classifier = nn.Identity()

        # ---------------------------------------------
        # Binary classification head
        # ---------------------------------------------

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),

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

        features = self.backbone(x)

        return features

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Return raw classification logits.
        """

        features = self.forward_features(x)

        logits = self.classifier(features)

        return logits

    def count_parameters(self) -> int:
        """
        Count all trainable parameters.
        """

        return sum(
            parameter.numel()

            for parameter in self.parameters()

            if parameter.requires_grad
        )
