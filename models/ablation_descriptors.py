
from __future__ import annotations

from types import MappingProxyType

import torch
import torch.nn as nn

from models.agcb import AdaptiveGlobalContextBlock
from models.pairwise_interaction import PairwiseInteraction
from models.med_agcnet_v2 import MedAGCNetV2


# =====================================================
# 1. Supported descriptor ablations
# =====================================================

DESCRIPTOR_ABLATIONS = MappingProxyType({
    "A10": "cosine",
    "A11": "absolute_difference",
    "A12": "hadamard",
})


# =====================================================
# 2. Masked pairwise interaction
# =====================================================

class MaskedPairwiseInteraction(nn.Module):
    """
    Controlled descriptor ablation for IA-AFG.

    A10:
        Remove cosine similarity.

    A11:
        Remove absolute difference.

    A12:
        Remove Hadamard product.

    The original descriptor layout is:

        [cosine, absolute_difference, hadamard]

    Its dimensionality remains 2C + 1.

    Removed components are replaced with zeros.
    All other descriptor values remain unchanged.
    """

    def __init__(
        self,
        original_interaction: PairwiseInteraction,
        channels: int,
        ablation_id: str,
    ) -> None:

        super().__init__()

        if channels < 1:

            raise ValueError(
                "Invalid channel count"
            )

        if ablation_id not in DESCRIPTOR_ABLATIONS:

            raise ValueError(
                f"Unsupported descriptor ablation ID: "
                f"{ablation_id}"
            )

        if not isinstance(
            original_interaction,
            PairwiseInteraction,
        ):

            raise TypeError(
                "Expected PairwiseInteraction"
            )

        self.original_interaction = (
            original_interaction
        )

        self.channels = channels
        self.ablation_id = ablation_id

        self.removed_component = (
            DESCRIPTOR_ABLATIONS[ablation_id]
        )

        self.descriptor_dim = (
            2 * channels + 1
        )

        # Original descriptor layout:
        #
        # Cosine:
        #     [0:1]
        #
        # Absolute difference:
        #     [1:C+1]
        #
        # Hadamard:
        #     [C+1:2C+1]

        component_slices = {
            "cosine": (
                0,
                1,
            ),

            "absolute_difference": (
                1,
                channels + 1,
            ),

            "hadamard": (
                channels + 1,
                2 * channels + 1,
            ),
        }

        self.mask_start, self.mask_end = (
            component_slices[
                self.removed_component
            ]
        )

    # =================================================
    # 3. Validate descriptor inputs
    # =================================================

    def validate_inputs(
        self,
        z_i: torch.Tensor,
        z_j: torch.Tensor,
    ) -> None:

        if z_i.ndim != 2 or z_j.ndim != 2:

            raise ValueError(
                "Expected descriptors with shape B,C"
            )

        if z_i.shape != z_j.shape:

            raise ValueError(
                "Descriptors must have identical shapes"
            )

        if z_i.shape[1] != self.channels:

            raise ValueError(
                "Unexpected channel count"
            )

        if z_i.device != z_j.device:

            raise ValueError(
                "Descriptors must use the same device"
            )

        if z_i.dtype != z_j.dtype:

            raise ValueError(
                "Descriptors must use the same dtype"
            )

        if not z_i.is_floating_point():

            raise ValueError(
                "Expected floating-point descriptors"
            )

    # =================================================
    # 4. Apply component masking
    # =================================================

    def mask_descriptor(
        self,
        descriptor: torch.Tensor,
    ) -> torch.Tensor:

        if descriptor.ndim != 2:

            raise ValueError(
                "Expected a two-dimensional descriptor"
            )

        if (
            descriptor.shape[1]
            != self.descriptor_dim
        ):

            raise ValueError(
                "Unexpected interaction descriptor size"
            )

        start = self.mask_start
        end = self.mask_end

        # Preserve all non-ablated components.
        #
        # zeros_like creates a constant zero tensor
        # for the removed component.

        masked = torch.cat(
            [
                descriptor[:, :start],

                torch.zeros_like(
                    descriptor[:, start:end]
                ),

                descriptor[:, end:],
            ],
            dim=1,
        )

        return masked

    # =================================================
    # 5. Forward interaction
    # =================================================

    def forward(
        self,
        z_i: torch.Tensor,
        z_j: torch.Tensor,
    ) -> torch.Tensor:

        self.validate_inputs(
            z_i,
            z_j,
        )

        # Reuse the original mathematical
        # interaction implementation.

        descriptor = self.original_interaction(
            z_i,
            z_j,
        )

        # Remove exactly one component.

        return self.mask_descriptor(
            descriptor
        )


# =====================================================
# 6. Complete descriptor ablation architecture
# =====================================================

class DescriptorAblationCNN(MedAGCNetV2):
    """
    Controlled descriptor ablations of Med-AGCNet V2.

    Supported variants:

        A10: Without cosine similarity
        A11: Without absolute difference
        A12: Without Hadamard product

    Preserved:
        - All feature extraction branches
        - All original trainable parameters
        - Relation encoder
        - Scoring network
        - Branch-specific biases
        - Softmax fusion
        - Residual connections
        - Classification head
        - Original initialization
    """

    def __init__(
        self,
        ablation_id: str = "A10",
        num_classes: int = 2,
        in_channels: int = 1,
        dropout: float = 0.2,
    ) -> None:

        if ablation_id not in DESCRIPTOR_ABLATIONS:

            raise ValueError(
                f"Unsupported descriptor ablation ID: "
                f"{ablation_id}"
            )

        super().__init__(
            num_classes=num_classes,
            in_channels=in_channels,
            dropout=dropout,
        )

        self.ablation_id = ablation_id

        self.removed_component = (
            DESCRIPTOR_ABLATIONS[ablation_id]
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

        # Replace only the pairwise interaction module.
        #
        # All trainable layers remain unchanged.

        for block in blocks:

            gate = block.fusion_gate

            gate.interaction = (
                MaskedPairwiseInteraction(
                    original_interaction=gate.interaction,
                    channels=block.channels,
                    ablation_id=ablation_id,
                )
            )

        self.replaced_interactions = len(blocks)

        ablation_parameters = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

        if ablation_parameters != original_parameters:

            raise RuntimeError(
                "Descriptor ablation changed "
                "the parameter count"
            )

        self.original_parameters = (
            original_parameters
        )

        self.ablation_parameters = (
            ablation_parameters
        )

        self.parameters_match = True
