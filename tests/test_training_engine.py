
import numpy as np
import pytest
import torch
import torch.nn as nn

from torch.utils.data import (
    DataLoader,
    TensorDataset,
)

from training.engine import (
    train_one_epoch,
    validate_one_epoch,
)


def create_test_components():

    torch.manual_seed(42)

    images = torch.randn(8, 1, 16, 16)

    labels = torch.tensor(
        [0, 1, 0, 1, 0, 1, 0, 1]
    )

    dataset = TensorDataset(
        images,
        labels,
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
    )

    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(256, 2),
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
    )

    return model, loader, criterion, optimizer


def test_training_epoch():

    model, loader, criterion, optimizer = (
        create_test_components()
    )

    result = train_one_epoch(
        model=model,
        loader=loader,
        criterion=criterion,
        optimizer=optimizer,
        device=torch.device("cpu"),
        show_progress=False,
    )

    assert np.isfinite(result.loss)
    assert 0 <= result.accuracy <= 1
    assert 0 <= result.roc_auc <= 1

    assert len(result.labels) == 8
    assert len(result.probabilities) == 8


def test_parameters_update():

    model, loader, criterion, optimizer = (
        create_test_components()
    )

    before = [
        p.detach().clone()
        for p in model.parameters()
    ]

    train_one_epoch(
        model,
        loader,
        criterion,
        optimizer,
        torch.device("cpu"),
        show_progress=False,
    )

    after = list(model.parameters())

    assert any(
        not torch.equal(a, b)
        for a, b in zip(before, after)
    )


def test_validation_epoch():

    model, loader, criterion, _ = (
        create_test_components()
    )

    result = validate_one_epoch(
        model,
        loader,
        criterion,
        torch.device("cpu"),
        show_progress=False,
    )

    assert np.isfinite(result.loss)
    assert 0 <= result.accuracy <= 1
    assert 0 <= result.roc_auc <= 1

    assert model.training is False


def test_validation_does_not_update_parameters():

    model, loader, criterion, _ = (
        create_test_components()
    )

    before = [
        p.detach().clone()
        for p in model.parameters()
    ]

    validate_one_epoch(
        model,
        loader,
        criterion,
        torch.device("cpu"),
        show_progress=False,
    )

    for old, new in zip(
        before,
        model.parameters(),
    ):

        assert torch.equal(old, new)


def test_weighted_loss():

    model, loader, _, _ = (
        create_test_components()
    )

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([2.0, 1.0])
    )

    result = validate_one_epoch(
        model,
        loader,
        criterion,
        torch.device("cpu"),
        show_progress=False,
    )

    images, labels = loader.dataset.tensors

    with torch.no_grad():

        expected = criterion(
            model(images),
            labels,
        ).item()

    assert result.loss == pytest.approx(
        expected,
        abs=1e-6,
    )


def test_probability_range():

    model, loader, criterion, _ = (
        create_test_components()
    )

    result = validate_one_epoch(
        model,
        loader,
        criterion,
        torch.device("cpu"),
        show_progress=False,
    )

    assert np.isfinite(
        result.probabilities
    ).all()

    assert (
        result.probabilities >= 0
    ).all()

    assert (
        result.probabilities <= 1
    ).all()


def test_empty_dataloader():

    model, _, criterion, _ = (
        create_test_components()
    )

    dataset = TensorDataset(
        torch.empty(0, 1, 16, 16),
        torch.empty(0, dtype=torch.long),
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
    )

    with pytest.raises(ValueError):

        validate_one_epoch(
            model,
            loader,
            criterion,
            torch.device("cpu"),
            show_progress=False,
        )
