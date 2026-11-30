
import pytest
import torch

from datasets.dataloader import (
    compute_class_weights,
    build_dataloaders,
)


def test_class_weights():

    labels = [0, 0, 1, 1, 1, 1]

    weights = compute_class_weights(labels)

    expected = torch.tensor(
        [1.5, 0.75]
    )

    assert torch.allclose(
        weights, expected
    )


def test_balanced_class_weights():

    labels = [0, 0, 1, 1]

    weights = compute_class_weights(labels)

    assert torch.allclose(
        weights,
        torch.ones(2),
    )


def test_missing_class():

    with pytest.raises(ValueError):

        compute_class_weights(
            [0, 0, 0]
        )


def test_invalid_label():

    with pytest.raises(ValueError):

        compute_class_weights(
            [0, 1, 2]
        )


def test_dataloader_splits():

    loaders = build_dataloaders()

    assert len(loaders["train"].dataset) == 4708
    assert len(loaders["val"].dataset) == 524
    assert len(loaders["test"].dataset) == 624


def test_batch_shape():

    loaders = build_dataloaders()

    images, labels = next(
        iter(loaders["train"])
    )

    assert images.shape == (32, 1, 64, 64)
    assert labels.shape == (32,)

    assert images.dtype == torch.float32
    assert labels.dtype == torch.int64

    assert torch.isfinite(images).all()

    assert images.min() >= 0
    assert images.max() <= 1


def test_reproducible_sampling():

    loaders_a = build_dataloaders(seed=42)
    loaders_b = build_dataloaders(seed=42)

    indices_a = list(loaders_a["train"].sampler)
    indices_b = list(loaders_b["train"].sampler)

    assert indices_a == indices_b
