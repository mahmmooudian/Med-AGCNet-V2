
import random

import numpy as np
import torch
import pytest

from utils.reproducibility import (
    set_seed,
    get_device,
    EXPERIMENT_SEEDS,
)


def test_same_seed():

    set_seed(42)

    python_a = random.random()
    numpy_a = np.random.rand(5)
    torch_a = torch.randn(5)

    set_seed(42)

    python_b = random.random()
    numpy_b = np.random.rand(5)
    torch_b = torch.randn(5)

    assert python_a == python_b
    assert np.array_equal(numpy_a, numpy_b)
    assert torch.equal(torch_a, torch_b)


def test_different_seeds():

    set_seed(42)
    a = torch.randn(10)

    set_seed(1337)
    b = torch.randn(10)

    assert not torch.equal(a, b)


def test_model_initialization():

    set_seed(42)
    model_a = torch.nn.Linear(32, 16)

    set_seed(42)
    model_b = torch.nn.Linear(32, 16)

    for a, b in zip(
        model_a.parameters(),
        model_b.parameters(),
    ):

        assert torch.equal(a, b)


def test_deterministic_mode():

    set_seed(42, deterministic=True)

    assert torch.are_deterministic_algorithms_enabled()


def test_experiment_seeds():

    assert len(EXPERIMENT_SEEDS) == 5
    assert len(set(EXPERIMENT_SEEDS)) == 5


def test_device():

    device = get_device()

    assert device.type in ("cpu", "cuda")


def test_invalid_seed():

    with pytest.raises(ValueError):
        set_seed(-1)
