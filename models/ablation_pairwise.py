
from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn as nn

from models.agcb import AdaptiveGlobalContextBlock
from models.ia_afg import InteractionAwareFusionGate
from models.med_agcnet_v2 import MedAGCNetV2


# =====================================================
# 1. Independent branch fusion gate
# =====================================================

class IndependentBranchFusionGate(nn.Module):
    """
    A08: IA-AFG without pairwise interactions.

    Preserved:
        - Three feature branches
        - Global average pooling
        - Shared scoring network
        - Hidden dimension
        - Branch-specific biases
        - Branch-wise softmax

    Removed:
        - Pairwise interaction descriptors
        - Relation encoder
        - Relation inputs to the scoring network
    """

    def __init__(
        self,
        original_gate: InteractionAwareFusionGate,
    ) -> None:

        super().__init__()

        self.channels = original_gate.channels

        self.num_branches = 3

        # Copy the original scoring network.

        self.scoring_network = deepcopy(
            original_gate.scoring_network
        )

        first_layer = self.scoring_network[0]

        if not isinstance(
            first_layer,
            nn.Linear,
        ):

            raise TypeError(
                "Expected a linear scoring input layer"
            )

        if first_layer.in_features <= self.channels:

            raise RuntimeError(
                "Original scoring network does not "
                "contain relation inputs"
            )

        self.hidden = first_layer.out_features

        # The original scoring input is:
        #
        # [branch_descriptor, encoded_relation]
        #
        # Remove all columns corresponding to
        # encoded relation features.

        original_weight = (
            first_layer.weight
        )

        retained_weight = (
            original_weight
            .detach()[:, :self.channels]
            .clone()
        )

        first_layer.weight = nn.Parameter(
            retained_weight,
            requires_grad=original_weight.requires_grad,
        )

        first_layer.in_features = self.channels

        # Preserve the original branch-specific biases.

        self.branch_bias = nn.Parameter(
            original_gate.branch_bias
            .detach()
            .clone(),
            requires_grad=(
                original_gate.branch_bias.requires_grad
            ),
        )

    # =================================================
    # 2. Validate input feature maps
    # =================================================

    def validate_features(
        self,
        local: torch.Tensor,
        large: torch.Tensor,
        global_context: torch.Tensor,
    ) -> None:

        if local.ndim != 4:

            raise ValueError(
                "Expected four-dimensional feature maps"
            )

        if not (
            local.shape
            == large.shape
            == global_context.shape
        ):

            raise ValueError(
                "Feature maps must have identical shapes"
            )

        if local.shape[1] != self.channels:

            raise ValueError(
                "Unexpected number of channels"
            )

        if not (
            local.device
            == large.device
            == global_context.device
        ):

            raise ValueError(
                "Feature maps must use the same device"
            )

        if not (
            local.dtype
            == large.dtype
            == global_context.dtype
        ):

            raise ValueError(
                "Feature maps must use the same dtype"
            )

    # =================================================
    # 3. Independent branch descriptors
    # =================================================

    def compute_descriptors(
        self,
        local: torch.Tensor,
        large: torch.Tensor,
        global_context: torch.Tensor,
    ) -> torch.Tensor:

        self.validate_features(
            local,
            large,
            global_context,
        )

        descriptors = torch.stack(
            [
                local.mean(dim=(2, 3)),
                large.mean(dim=(2, 3)),
                global_context.mean(dim=(2, 3)),
            ],
            dim=1,
        )

        # Shape: B, 3, C

        return descriptors

    # =================================================
    # 4. Independent branch scoring
    # =================================================

    def compute_logits(
        self,
        local: torch.Tensor,
        large: torch.Tensor,
        global_context: torch.Tensor,
    ) -> torch.Tensor:

        descriptors = self.compute_descriptors(
            local,
            large,
            global_context,
        )

        # Linear layers operate independently on
        # the final dimension of each descriptor.
        #
        # No cross-branch interaction is performed.

        logits = self.scoring_network(
            descriptors
        )

        logits = (
            logits
            + self.branch_bias.unsqueeze(0)
        )

        return logits

    # =================================================
    # 5. Normalize weights across branches
    # =================================================

    def compute_weights(
        self,
        local: torch.Tensor,
        large: torch.Tensor,
        global_context: torch.Tensor,
    ) -> torch.Tensor:

        logits = self.compute_logits(
            local,
            large,
            global_context,
        )

        weights = torch.softmax(
            logits,
            dim=1,
        )

        return weights

    # =================================================
    # 6. Feature fusion
    # =================================================

    def forward(
        self,
        local: torch.Tensor,
        large: torch.Tensor,
        global_context: torch.Tensor,
        return_weights: bool = False,
    ):

        weights = self.compute_weights(
            local,
            large,
            global_context,
        )

        features = torch.stack(
            [
                local,
                large,
                global_context,
            ],
            dim=1,
        )

        spatial_weights = (
            weights
            .unsqueeze(-1)
            .unsqueeze(-1)
        )

        output = (
            features * spatial_weights
        ).sum(dim=1)

        if return_weights:

            return output, weights

        return output


# =====================================================
# 7. Complete A08 architecture
# =====================================================

class PairwiseAblationCNN(MedAGCNetV2):
    """
    A08: Med-AGCNet V2 without pairwise interactions.

    All non-fusion components remain identical
    to the original architecture.
    """

    def __init__(
        self,
        ablation_id: str = "A08",
        num_classes: int = 2,
        in_channels: int = 1,
        dropout: float = 0.2,
    ) -> None:

        if ablation_id != "A08":

            raise ValueError(
                f"Unsupported ablation ID: "
                f"{ablation_id}"
            )

        super().__init__(
            num_classes=num_classes,
            in_channels=in_channels,
            dropout=dropout,
        )

        self.ablation_id = ablation_id

        self.fusion_mode = (
            "independent_branch_softmax"
        )

        blocks = [
            module
            for module in self.modules()
            if isinstance(
                module,
                AdaptiveGlobalContextBlock,
            )
        ]

        if len(blocks) != len(self.widths):

            raise RuntimeError(
                "Unexpected number of AGCB blocks"
            )

        for block in blocks:

            original_gate = block.fusion_gate

            block.fusion_gate = (
                IndependentBranchFusionGate(
                    original_gate=original_gate,
                )
            )

        self.replaced_fusion_gates = len(
            blocks
        )
