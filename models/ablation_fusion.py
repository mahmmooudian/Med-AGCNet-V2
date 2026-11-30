
from __future__ import annotations

from types import MappingProxyType

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.agcb import AdaptiveGlobalContextBlock
from models.med_agcnet_v2 import MedAGCNetV2


# =====================================================
# 1. Supported ablation variants
# =====================================================

FUSION_ABLATIONS = MappingProxyType({
    "A05": "mean",
    "A06": "sigmoid",
    "A07": "softmax",
})


# =====================================================
# 2. Controlled fusion gate
# =====================================================

class AblationFusionGate(nn.Module):
    """
    Controlled fusion gate for three feature branches.

    Supported modes:
        mean:
            Fixed uniform weights.

        sigmoid:
            Learned normalized sigmoid weights.

        softmax:
            Learned softmax weights.

    No explicit pairwise interaction descriptors
    are used in these variants.
    """

    def __init__(
        self,
        channels: int,
        mode: str = "softmax",
        reduction: int = 4,
        min_hidden: int = 8,
    ) -> None:

        super().__init__()

        if channels < 1:
            raise ValueError("Invalid channels")

        if mode not in (
            "mean", "sigmoid", "softmax"
        ):
            raise ValueError("Invalid fusion mode")

        if reduction < 1:
            raise ValueError("Invalid reduction")

        if min_hidden < 1:
            raise ValueError("Invalid hidden size")

        self.channels = channels
        self.mode = mode
        self.num_branches = 3
        self.reduction = reduction

        self.hidden = max(
            channels // reduction,
            min_hidden,
        )

        # Mean fusion has no trainable parameters.

        if self.mode == "mean":

            self.scoring_network = None

        else:

            # Identical scoring networks for
            # sigmoid and softmax experiments.

            self.scoring_network = nn.Sequential(

                nn.Linear(
                    self.num_branches * channels,
                    self.hidden,
                ),

                nn.GELU(),

                nn.Linear(
                    self.hidden,
                    self.num_branches * channels,
                ),
            )

    # =================================================
    # 3. Validate feature branches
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

    # =================================================
    # 4. Compute branch descriptors
    # =================================================

    def compute_descriptors(
        self,
        local: torch.Tensor,
        large: torch.Tensor,
        global_context: torch.Tensor,
    ) -> torch.Tensor:

        local_descriptor = local.mean(
            dim=(2, 3)
        )

        large_descriptor = large.mean(
            dim=(2, 3)
        )

        global_descriptor = global_context.mean(
            dim=(2, 3)
        )

        descriptors = torch.cat(
            [
                local_descriptor,
                large_descriptor,
                global_descriptor,
            ],
            dim=1,
        )

        return descriptors

    # =================================================
    # 5. Compute fusion weights
    # =================================================

    def compute_weights(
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

        batch_size = local.shape[0]

        # ---------------------------------------------
        # A05: Fixed mean fusion
        # ---------------------------------------------

        if self.mode == "mean":

            return local.new_full(
                (
                    batch_size,
                    self.num_branches,
                    self.channels,
                ),
                1.0 / self.num_branches,
            )

        descriptors = self.compute_descriptors(
            local,
            large,
            global_context,
        )

        logits = self.scoring_network(
            descriptors
        )

        logits = logits.reshape(
            batch_size,
            self.num_branches,
            self.channels,
        )

        # ---------------------------------------------
        # A06: Normalized sigmoid fusion
        # ---------------------------------------------

        if self.mode == "sigmoid":

            # Numerically stable implementation of:
            #
            # sigmoid(logits)
            # -------------------
            # sum(sigmoid(logits))

            weights = torch.softmax(
                F.logsigmoid(logits),
                dim=1,
            )

        # ---------------------------------------------
        # A07: Standard softmax fusion
        # ---------------------------------------------

        else:

            weights = torch.softmax(
                logits,
                dim=1,
            )

        return weights

    # =================================================
    # 6. Weighted feature fusion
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
# 7. Fusion ablation architecture
# =====================================================

class FusionAblationCNN(MedAGCNetV2):
    """
    Med-AGCNet V2 with a controlled replacement
    of its original interaction-aware fusion gates.

    Preserved components:
        - Stem
        - Local branches
        - Large receptive field branches
        - Global context branches
        - Residual connections
        - Stage widths
        - Downsampling transitions
        - Classification head

    Modified component:
        - Fusion mechanism only
    """

    def __init__(
        self,
        ablation_id: str = "A07",
        num_classes: int = 2,
        in_channels: int = 1,
        dropout: float = 0.2,
        reduction: int = 4,
        min_hidden: int = 8,
    ) -> None:

        if ablation_id not in FUSION_ABLATIONS:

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
            FUSION_ABLATIONS[ablation_id]
        )

        self.fusion_reduction = reduction
        self.fusion_min_hidden = min_hidden

        # Locate all existing AGCB blocks.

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

        # Replace only the original fusion gates.

        for block in blocks:

            block.fusion_gate = AblationFusionGate(
                channels=block.channels,
                mode=self.fusion_mode,
                reduction=reduction,
                min_hidden=min_hidden,
            )

        self.replaced_fusion_gates = len(blocks)
