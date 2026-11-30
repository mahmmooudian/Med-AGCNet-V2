
from __future__ import annotations

import math
from copy import deepcopy

import torch
import torch.nn as nn

from models.agcb import AdaptiveGlobalContextBlock
from models.ia_afg import InteractionAwareFusionGate
from models.med_agcnet_v2 import MedAGCNetV2


# =====================================================
# 1. Parameter-matched independent fusion gate
# =====================================================

class ParameterMatchedFusionGate(nn.Module):
    """
    A09: Parameter-matched control for IA-AFG.

    Preserved:
        - Relation encoder architecture
        - Scoring network architecture
        - Hidden dimensions
        - Branch-specific biases
        - Branch-wise softmax
        - Exact trainable parameter count

    Modified:
        - Pairwise descriptors are replaced with
          independent nonlinear self-descriptors.

    No cross-branch information is exchanged
    before the softmax normalization.
    """

    def __init__(
        self,
        original_gate: InteractionAwareFusionGate,
        eps: float = 1e-8,
    ) -> None:

        super().__init__()

        if not math.isfinite(eps) or eps <= 0:

            raise ValueError(
                "eps must be positive and finite"
            )

        self.channels = original_gate.channels
        self.num_branches = 3
        self.eps = eps

        self.descriptor_dim = (
            2 * self.channels + 1
        )

        # Preserve the original encoder parameters.

        self.relation_encoder = deepcopy(
            original_gate.relation_encoder
        )

        # Preserve the original scoring parameters.

        self.scoring_network = deepcopy(
            original_gate.scoring_network
        )

        # Preserve branch-specific bias parameters.

        self.branch_bias = nn.Parameter(
            original_gate.branch_bias
            .detach()
            .clone(),
            requires_grad=(
                original_gate.branch_bias.requires_grad
            ),
        )

        # Verify the encoder input dimension.

        first_linear = next(
            (
                module
                for module in (
                    self.relation_encoder.modules()
                )
                if isinstance(module, nn.Linear)
            ),
            None,
        )

        if first_linear is None:

            raise RuntimeError(
                "Relation encoder has no linear layer"
            )

        if (
            first_linear.in_features
            != self.descriptor_dim
        ):

            raise RuntimeError(
                "Unexpected relation descriptor dimension"
            )

        # Verify exact parameter matching.

        original_parameters = sum(
            parameter.numel()
            for parameter in original_gate.parameters()
            if parameter.requires_grad
        )

        matched_parameters = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

        if original_parameters != matched_parameters:

            raise RuntimeError(
                "Parameter matching failed: "
                f"{matched_parameters} != "
                f"{original_parameters}"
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
                "Unexpected channel count"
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

        if not local.is_floating_point():

            raise ValueError(
                "Expected floating-point feature maps"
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
    # 4. Nonlinear self-descriptor
    # =================================================

    def build_self_descriptor(
        self,
        descriptor: torch.Tensor,
    ) -> torch.Tensor:

        if descriptor.shape[-1] != self.channels:

            raise ValueError(
                "Invalid descriptor dimension"
            )

        if not descriptor.is_floating_point():

            raise ValueError(
                "Expected floating-point descriptors"
            )

        # First-order branch information.

        linear_component = descriptor

        # Elementwise nonlinear transformation.

        quadratic_component = descriptor.square()

        # Scalar root mean square.

        epsilon = max(
            self.eps,
            torch.finfo(descriptor.dtype).tiny,
        )

        rms_component = torch.sqrt(
            quadratic_component.mean(
                dim=-1,
                keepdim=True,
            )
            + epsilon
        )

        # Identical dimensionality to the original
        # pairwise descriptor: 2C + 1.

        self_descriptor = torch.cat(
            [
                linear_component,
                quadratic_component,
                rms_component,
            ],
            dim=-1,
        )

        return self_descriptor

    # =================================================
    # 5. Independent parameter-matched scoring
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

        self_descriptors = (
            self.build_self_descriptor(
                descriptors
            )
        )

        scores = []

        # Process branches independently while sharing
        # encoder and scoring network parameters.

        for index in range(self.num_branches):

            encoded = self.relation_encoder(
                self_descriptors[:, index, :]
            )

            scoring_input = torch.cat(
                [
                    descriptors[:, index, :],
                    encoded,
                ],
                dim=-1,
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

        return logits

    # =================================================
    # 6. Normalize branch weights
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
    # 7. Weighted feature fusion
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
# 8. Complete A09 architecture
# =====================================================

class ParameterMatchedAblationCNN(MedAGCNetV2):
    """
    A09: Parameter-matched Med-AGCNet V2
    without explicit pairwise interactions.
    """

    def __init__(
        self,
        ablation_id: str = "A09",
        num_classes: int = 2,
        in_channels: int = 1,
        dropout: float = 0.2,
    ) -> None:

        if ablation_id != "A09":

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
            "parameter_matched_independent"
        )

        original_parameters = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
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

        # Replace only the interaction-aware gates.

        for block in blocks:

            block.fusion_gate = (
                ParameterMatchedFusionGate(
                    original_gate=block.fusion_gate,
                )
            )

        self.replaced_fusion_gates = len(blocks)

        matched_parameters = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

        if matched_parameters != original_parameters:

            raise RuntimeError(
                "Full model parameter matching failed"
            )

        self.original_parameters = (
            original_parameters
        )

        self.matched_parameters = (
            matched_parameters
        )

        self.parameters_match = True
