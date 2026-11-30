
import pytest
import torch
import torch.nn as nn

from training.checkpoint import CheckpointManager


def create_components():

    model = nn.Linear(10, 2)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
    )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=50,
        )
    )

    return model, optimizer, scheduler


def test_checkpoint_creation(tmp_path):

    model, optimizer, scheduler = (
        create_components()
    )

    manager = CheckpointManager(tmp_path)

    improved = manager.update(
        model,
        optimizer,
        scheduler,
        epoch=1,
        score=0.80,
        config={},
        metrics={},
    )

    assert improved is True
    assert manager.best_path.exists()
    assert manager.last_path.exists()


def test_best_score_update(tmp_path):

    model, optimizer, scheduler = (
        create_components()
    )

    manager = CheckpointManager(tmp_path)

    manager.update(
        model, optimizer, scheduler,
        1, 0.80, {}, {},
    )

    manager.update(
        model, optimizer, scheduler,
        2, 0.90, {}, {},
    )

    assert manager.best_score == 0.90
    assert manager.best_epoch == 2


def test_worse_model_not_selected(tmp_path):

    model, optimizer, scheduler = (
        create_components()
    )

    manager = CheckpointManager(tmp_path)

    manager.update(
        model, optimizer, scheduler,
        1, 0.90, {}, {},
    )

    improved = manager.update(
        model, optimizer, scheduler,
        2, 0.85, {}, {},
    )

    assert improved is False
    assert manager.best_epoch == 1
    assert manager.best_score == 0.90

    best = manager.load(model, "best")
    last = manager.load(model, "last")

    assert best["epoch"] == 1
    assert last["epoch"] == 2


def test_restore_weights(tmp_path):

    model, optimizer, scheduler = (
        create_components()
    )

    manager = CheckpointManager(tmp_path)

    original = {
        name: tensor.clone()
        for name, tensor
        in model.state_dict().items()
    }

    manager.update(
        model, optimizer, scheduler,
        1, 0.90, {}, {},
    )

    with torch.no_grad():

        for parameter in model.parameters():
            parameter.add_(10)

    manager.load(model)

    for name, tensor in model.state_dict().items():

        assert torch.equal(
            tensor,
            original[name],
        )


def test_missing_checkpoint(tmp_path):

    model, _, _ = create_components()

    manager = CheckpointManager(tmp_path)

    with pytest.raises(FileNotFoundError):

        manager.load(model)


def test_invalid_score(tmp_path):

    model, optimizer, scheduler = (
        create_components()
    )

    manager = CheckpointManager(tmp_path)

    with pytest.raises(ValueError):

        manager.update(
            model, optimizer, scheduler,
            1, float("nan"), {}, {},
        )


def test_restore_training_state(tmp_path):

    model, optimizer, scheduler = (
        create_components()
    )

    manager = CheckpointManager(tmp_path)

    optimizer.zero_grad()

    loss = model(
        torch.randn(2, 10)
    ).square().mean()

    loss.backward()
    optimizer.step()
    scheduler.step()

    manager.update(
        model, optimizer, scheduler,
        1, 0.90, {}, {},
    )

    new_model, new_optimizer, new_scheduler = (
        create_components()
    )

    checkpoint = manager.load(
        new_model,
        optimizer=new_optimizer,
        scheduler=new_scheduler,
    )

    assert checkpoint["epoch"] == 1

    assert len(new_optimizer.state) > 0

    assert (
        new_scheduler.last_epoch
        == scheduler.last_epoch
    )

    assert (
        new_scheduler.get_last_lr()
        == scheduler.get_last_lr()
    )
