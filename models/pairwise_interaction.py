
from __future__ import annotations

import torch
import torch.nn as nn


class PairwiseInteraction(nn.Module):
    """
    Explicit pairwise feature interactions
    for Med-AGCNet V2.
    """

    def __init__(
        self,
        eps: float = 1e-8,
    ) -> None:

        super().__init__()

        if eps <= 0:
            raise ValueError("eps must be positive")

        self.eps = eps

    def forward(
        self,
        z_i: torch.Tensor,
        z_j: torch.Tensor,
    ) -> torch.Tensor:

        if z_i.ndim != 2 or z_j.ndim != 2:
            raise ValueError(
                "Inputs must have shape (B, C)"
            )

        if z_i.shape != z_j.shape:
            raise ValueError(
                "Input shapes must be identical"
            )

        # 1. Cosine similarity
        numerator = (z_i * z_j).sum(
            dim=1,
            keepdim=True,
        )

        norm_i = torch.linalg.vector_norm(
            z_i,
            dim=1,
            keepdim=True,
        )

        norm_j = torch.linalg.vector_norm(
            z_j,
            dim=1,
            keepdim=True,
        )

        cosine = numerator / (
            norm_i * norm_j + self.eps
        )

        # 2. Absolute difference
        difference = torch.abs(z_i - z_j)

        # 3. Hadamard product
        product = z_i * z_j

        # 4. Concatenate interaction features
        relation = torch.cat(
            [cosine, difference, product],
            dim=1,
        )

        return relation
