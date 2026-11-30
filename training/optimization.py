
from __future__ import annotations

import torch
import torch.nn as nn

from configs.training_config import TrainingConfig
from datasets.dataloader import compute_class_weights


def build_optimizer(
    model: nn.Module,
    config: TrainingConfig,
) -> torch.optim.Optimizer:

    config.validate()

    parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if not parameters:
        raise ValueError(
            "Model has no trainable parameters"
        )

    optimizer = torch.optim.AdamW(
        parameters,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    return optimizer


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
):

    config.validate()

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.epochs,
            eta_min=config.min_learning_rate,
        )
    )

    return scheduler


def build_criterion(
    config: TrainingConfig,
    train_labels=None,
    device: str | torch.device = "cpu",
) -> nn.CrossEntropyLoss:

    config.validate()

    weights = None

    if config.weighted_loss:

        if train_labels is None:

            raise ValueError(
                "Training labels are required "
                "for weighted loss"
            )

        weights = compute_class_weights(
            train_labels,
            num_classes=config.num_classes,
        )

        weights = weights.to(device)

    criterion = nn.CrossEntropyLoss(
        weight=weights,
        reduction="mean",
    )

    return criterion.to(device)
