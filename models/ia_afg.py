
from __future__ import annotations

import torch
import torch.nn as nn

from models.pairwise_interaction import PairwiseInteraction


class InteractionAwareFusionGate(nn.Module):
    """
    Interaction-Aware Adaptive Fusion Gate (IA-AFG)
    for Med-AGCNet V2.
    """

    def __init__(self, channels: int) -> None:

        super().__init__()

        if channels < 1:
            raise ValueError("channels must be positive")

        self.channels = channels
        self.hidden = max(8, channels // 4)

        self.interaction = PairwiseInteraction()

        # Shared relation encoder
        self.relation_encoder = nn.Sequential(
            nn.Linear(
                2 * channels + 1,
                self.hidden,
            ),
            nn.GELU(),
        )

        # Shared scoring network
        self.scoring_network = nn.Sequential(
            nn.Linear(
                channels + self.hidden,
                self.hidden,
            ),
            nn.GELU(),
            nn.Linear(
                self.hidden,
                channels,
                bias=False,
            ),
        )

        # Learnable branch-specific bias
        self.branch_bias = nn.Parameter(
            torch.zeros(3, channels)
        )

    def forward(
        self,
        local: torch.Tensor,
        large: torch.Tensor,
        global_context: torch.Tensor,
        return_weights: bool = False,
    ):

        branches = (
            local,
            large,
            global_context,
        )

        if local.ndim != 4:
            raise ValueError(
                "Expected feature maps with shape (B, C, H, W)"
            )

        if local.shape[1] != self.channels:
            raise ValueError("Invalid channel count")

        if any(x.shape != local.shape for x in branches):
            raise ValueError("Branch shapes must match")

        # 1. Global average pooling
        z_l = local.mean(dim=(2, 3))
        z_r = large.mean(dim=(2, 3))
        z_g = global_context.mean(dim=(2, 3))

        # 2. Pairwise interactions
        q_lr = self.interaction(z_l, z_r)
        q_lg = self.interaction(z_l, z_g)
        q_rg = self.interaction(z_r, z_g)

        # 3. Shared relation encoding
        h_lr = self.relation_encoder(q_lr)
        h_lg = self.relation_encoder(q_lg)
        h_rg = self.relation_encoder(q_rg)

        # 4. Aggregate relations for each branch
        r_l = (h_lr + h_lg) / 2.0
        r_r = (h_lr + h_rg) / 2.0
        r_g = (h_lg + h_rg) / 2.0

        # 5. Concatenate descriptors and relations
        v_l = torch.cat([z_l, r_l], dim=1)
        v_r = torch.cat([z_r, r_r], dim=1)
        v_g = torch.cat([z_g, r_g], dim=1)

        # 6. Shared branch scoring
        a_l = self.scoring_network(v_l)
        a_r = self.scoring_network(v_r)
        a_g = self.scoring_network(v_g)

        scores = torch.stack(
            [a_l, a_r, a_g],
            dim=1,
        )

        scores = scores + self.branch_bias

        # 7. Normalize across branches
        weights = torch.softmax(
            scores,
            dim=1,
        )

        # 8. Adaptive weighted fusion
        fused = (
            local * weights[:, 0, :, None, None]
            + large * weights[:, 1, :, None, None]
            + global_context * weights[:, 2, :, None, None]
        )

        if return_weights:
            return fused, weights

        return fused
