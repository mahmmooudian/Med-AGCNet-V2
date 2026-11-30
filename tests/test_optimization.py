
import pytest
import torch
import torch.nn as nn

from configs.training_config import TrainingConfig

from training.optimization import (
    build_optimizer,
    build_scheduler,
    build_criterion,
)


def test_optimizer_creation():

    model = nn.Linear(32, 2)

    config = TrainingConfig()

    optimizer = build_optimizer(
        model, config
    )

    assert isinstance(
        optimizer,
        torch.optim.AdamW,
    )

    assert optimizer.param_groups[0]["lr"] == 1e-4

    assert (
        optimizer.param_groups[0]["weight_decay"]
        == 1e-4
    )


def test_frozen_parameters():

    model = nn.Linear(32, 2)

    model.bias.requires_grad_(False)

    optimizer = build_optimizer(
        model,
        TrainingConfig(),
    )

    parameters = optimizer.param_groups[0]["params"]

    assert len(parameters) == 1
    assert parameters[0] is model.weight


def test_scheduler_creation():

    model = nn.Linear(32, 2)

    config = TrainingConfig()

    optimizer = build_optimizer(
        model, config
    )

    scheduler = build_scheduler(
        optimizer, config
    )

    assert isinstance(
        scheduler,
        torch.optim.lr_scheduler.CosineAnnealingLR,
    )

    assert scheduler.T_max == 50
    assert scheduler.eta_min == 1e-6


def test_scheduler_final_learning_rate():

    model = nn.Linear(32, 2)

    config = TrainingConfig(epochs=5)

    optimizer = build_optimizer(
        model, config
    )

    scheduler = build_scheduler(
        optimizer, config
    )

    for _ in range(config.epochs):

        optimizer.zero_grad()

        loss = model(
            torch.randn(2, 32)
        ).square().mean()

        loss.backward()

        optimizer.step()
        scheduler.step()

    assert scheduler.get_last_lr()[0] == pytest.approx(
        config.min_learning_rate
    )


def test_standard_criterion():

    config = TrainingConfig(
        weighted_loss=False
    )

    criterion = build_criterion(config)

    assert isinstance(
        criterion,
        nn.CrossEntropyLoss,
    )

    assert criterion.weight is None
    assert criterion.reduction == "mean"


def test_weighted_criterion():

    config = TrainingConfig(
        weighted_loss=True
    )

    labels = [0, 0, 1, 1, 1, 1]

    criterion = build_criterion(
        config,
        train_labels=labels,
    )

    expected = torch.tensor(
        [1.5, 0.75]
    )

    assert torch.allclose(
        criterion.weight,
        expected,
    )


def test_missing_training_labels():

    config = TrainingConfig(
        weighted_loss=True
    )

    with pytest.raises(ValueError):

        build_criterion(config)
