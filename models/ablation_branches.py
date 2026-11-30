
from __future__ import annotations

from itertools import combinations
from types import MappingProxyType

import torch
import torch.nn as nn

from models.agcb import AdaptiveGlobalContextBlock
from models.ia_afg import InteractionAwareFusionGate
from models.med_agcnet_v2 import MedAGCNetV2


# =====================================================
# 1. Branch ablation configurations
# =====================================================

BRANCH_NAMES = (
    "local",
    "large_rf",
    "global_context",
)

BRANCH_ABLATIONS = MappingProxyType({
    "A01": (0,),
    "A02": (1, 2),
    "A03": (0, 2),
    "A04": (0, 1),
})


# =====================================================
# 2. Interaction-aware fusion of active branches
# =====================================================

class ActiveBranchFusionGate(nn.Module):
    """
    Interaction-aware fusion using only active branches.

    Branch indices:
        0: Local
        1: Large receptive field
        2: Global context

    A single active branch uses identity fusion.

    Multiple active branches preserve the original
    relation encoder and scoring network.

    Returned weights always have shape (B, 3, C).
    Inactive branch weights are exactly zero.
    """

    def __init__(
        self,
        original_gate: InteractionAwareFusionGate,
        active_indices: tuple[int, ...],
    ) -> None:

        super().__init__()

        active_indices = tuple(active_indices)

        if (
            not active_indices
            or len(active_indices) > 3
            or len(set(active_indices))
            != len(active_indices)
            or any(
                index not in (0, 1, 2)
                for index in active_indices
            )
            or active_indices
            != tuple(sorted(active_indices))
        ):

            raise ValueError(
                "Invalid active branch indices"
            )

        self.channels = original_gate.channels

        self.active_indices = active_indices

        self.num_active_branches = len(
            active_indices
        )

        # ---------------------------------------------
        # Identity fusion for one active branch
        # ---------------------------------------------

        if self.num_active_branches == 1:

            self.interaction = None
            self.relation_encoder = None
            self.scoring_network = None

            self.register_parameter(
                "branch_bias",
                None,
            )

        # ---------------------------------------------
        # Reuse original IA-AFG components
        # ---------------------------------------------

        else:

            self.interaction = (
                original_gate.interaction
            )

            self.relation_encoder = (
                original_gate.relation_encoder
            )

            self.scoring_network = (
                original_gate.scoring_network
            )

            # Keep biases of active branches only.

            selected_bias = (
                original_gate.branch_bias
                .detach()[list(active_indices)]
                .clone()
            )

            self.branch_bias = nn.Parameter(
                selected_bias
            )

    # =================================================
    # 3. Validate active feature maps
    # =================================================

    def validate_features(
        self,
        features,
    ) -> None:

        if len(features) != self.num_active_branches:

            raise ValueError(
                "Unexpected number of active features"
            )

        reference = features[0]

        if reference.ndim != 4:

            raise ValueError(
                "Expected feature maps with shape B,C,H,W"
            )

        if reference.shape[1] != self.channels:

            raise ValueError(
                "Unexpected channel count"
            )

        for feature in features:

            if feature.shape != reference.shape:

                raise ValueError(
                    "Feature maps must have identical shapes"
                )

            if feature.device != reference.device:

                raise ValueError(
                    "Feature maps must use the same device"
                )

            if feature.dtype != reference.dtype:

                raise ValueError(
                    "Feature maps must use the same dtype"
                )

    # =================================================
    # 4. Compute active branch weights
    # =================================================

    def compute_active_weights(
        self,
        features,
    ) -> torch.Tensor:

        self.validate_features(features)

        batch_size = features[0].shape[0]

        if self.num_active_branches == 1:

            return features[0].new_ones(
                (
                    batch_size,
                    1,
                    self.channels,
                )
            )

        # Global average pooling for each active branch.

        descriptors = [
            feature.mean(dim=(2, 3))
            for feature in features
        ]

        # Store all incident relations per active branch.

        relations = [
            []
            for _ in descriptors
        ]

        # Pairwise interactions are calculated only
        # between branches that actually exist.

        for i, j in combinations(
            range(self.num_active_branches),
            2,
        ):

            pair_descriptor = self.interaction(
                descriptors[i],
                descriptors[j],
            )

            encoded_relation = (
                self.relation_encoder(
                    pair_descriptor
                )
            )

            relations[i].append(
                encoded_relation
            )

            relations[j].append(
                encoded_relation
            )

        scores = []

        for index, descriptor in enumerate(
            descriptors
        ):

            branch_relation = torch.stack(
                relations[index],
                dim=0,
            ).mean(dim=0)

            scoring_input = torch.cat(
                [
                    descriptor,
                    branch_relation,
                ],
                dim=1,
            )

            score = self.scoring_network(
                scoring_input
            )

            scores.append(score)

        logits = torch.stack(
            scores,
            dim=1,
        )

        logits = (
            logits
            + self.branch_bias.unsqueeze(0)
        )

        # Softmax only over existing branches.

        return torch.softmax(
            logits,
            dim=1,
        )

    # =================================================
    # 5. Restore original three-branch weight layout
    # =================================================

    def expand_weights(
        self,
        active_weights,
    ) -> torch.Tensor:

        batch_size = active_weights.shape[0]

        zero = active_weights.new_zeros(
            batch_size,
            self.channels,
        )

        weight_mapping = {
            branch_index: active_weights[:, i, :]
            for i, branch_index in enumerate(
                self.active_indices
            )
        }

        full_weights = torch.stack(
            [
                weight_mapping.get(index, zero)
                for index in range(3)
            ],
            dim=1,
        )

        return full_weights

    # =================================================
    # 6. Forward fusion
    # =================================================

    def forward(
        self,
        features,
        return_weights: bool = False,
    ):

        features = tuple(features)

        active_weights = (
            self.compute_active_weights(features)
        )

        if self.num_active_branches == 1:

            fused = features[0]

        else:

            stacked_features = torch.stack(
                features,
                dim=1,
            )

            spatial_weights = (
                active_weights
                .unsqueeze(-1)
                .unsqueeze(-1)
            )

            fused = (
                stacked_features * spatial_weights
            ).sum(dim=1)

        if return_weights:

            full_weights = self.expand_weights(
                active_weights
            )

            return fused, full_weights

        return fused


# =====================================================
# 7. Controlled branch ablation block
# =====================================================

class BranchAblationBlock(nn.Module):
    """
    Preserve selected branches of an original AGCB.

    Removed branches are not registered as modules
    and are never evaluated.

    The original residual connection is preserved.
    """

    def __init__(
        self,
        original_block: AdaptiveGlobalContextBlock,
        active_indices: tuple[int, ...],
    ) -> None:

        super().__init__()

        self.channels = original_block.channels

        self.active_indices = tuple(
            active_indices
        )

        self.fusion_gate = ActiveBranchFusionGate(
            original_gate=original_block.fusion_gate,
            active_indices=self.active_indices,
        )

        self.local_branch = (

            original_block.local_branch

            if 0 in self.active_indices

            else None
        )

        self.large_rf_branch = (

            original_block.large_rf_branch

            if 1 in self.active_indices

            else None
        )

        self.global_branch = (

            original_block.global_branch

            if 2 in self.active_indices

            else None
        )

    # =================================================
    # 8. Extract only active features
    # =================================================

    def extract_active_features(
        self,
        x: torch.Tensor,
    ):

        features = []

        branches = (
            self.local_branch,
            self.large_rf_branch,
            self.global_branch,
        )

        for index in self.active_indices:

            branch = branches[index]

            if branch is None:

                raise RuntimeError(
                    "Active branch is missing"
                )

            features.append(
                branch(x)
            )

        return tuple(features)

    # =================================================
    # 9. Forward block
    # =================================================

    def forward(
        self,
        x: torch.Tensor,
        return_weights: bool = False,
    ):

        features = self.extract_active_features(
            x
        )

        fused, weights = self.fusion_gate(
            features,
            return_weights=True,
        )

        # Preserve the original residual connection.

        output = x + fused

        if return_weights:

            return output, weights

        return output


# =====================================================
# 10. Complete branch ablation architecture
# =====================================================

class BranchAblationCNN(MedAGCNetV2):
    """
    Controlled branch ablations of Med-AGCNet V2.

    Supported variants:
        A01: Local branch only
        A02: Without local branch
        A03: Without large receptive field branch
        A04: Without global context branch

    Preserved components:
        - Stem
        - Stage widths
        - Downsampling transitions
        - Classification head
        - Residual connections
        - Initialization of retained parameters
    """

    def __init__(
        self,
        ablation_id: str = "A04",
        num_classes: int = 2,
        in_channels: int = 1,
        dropout: float = 0.2,
    ) -> None:

        if ablation_id not in BRANCH_ABLATIONS:

            raise ValueError(
                f"Unsupported branch ablation ID: "
                f"{ablation_id}"
            )

        super().__init__(
            num_classes=num_classes,
            in_channels=in_channels,
            dropout=dropout,
        )

        self.ablation_id = ablation_id

        self.active_indices = (
            BRANCH_ABLATIONS[ablation_id]
        )

        self.active_branch_names = tuple(
            BRANCH_NAMES[index]
            for index in self.active_indices
        )

        self.removed_branch_names = tuple(
            name
            for index, name in enumerate(
                BRANCH_NAMES
            )
            if index not in self.active_indices
        )

        if len(self.stages) != len(self.widths):

            raise RuntimeError(
                "Unexpected number of AGCB stages"
            )

        # Replace the original blocks without
        # reinitializing retained layers.

        for index in range(len(self.stages)):

            original_block = self.stages[index]

            if not isinstance(
                original_block,
                AdaptiveGlobalContextBlock,
            ):

                raise RuntimeError(
                    "Unexpected stage architecture"
                )

            self.stages[index] = BranchAblationBlock(
                original_block=original_block,
                active_indices=self.active_indices,
            )

        self.replaced_blocks = len(
            self.stages
        )
