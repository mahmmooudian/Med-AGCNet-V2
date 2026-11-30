
import numpy as np
import pytest
import torch

from torch import nn
from torch.utils.data import (
    DataLoader,
    TensorDataset,
)

from experiments.final_test_evaluation import (
    EXPECTED_MODELS,
    evaluate_predictions,
    predict_probabilities,
)


def test_expected_models():

    assert len(EXPECTED_MODELS) == 12

    assert "med_agcnet_v2" in EXPECTED_MODELS
    assert "simple_cnn" in EXPECTED_MODELS

    assert "ablation_a11" not in EXPECTED_MODELS
    assert "ablation_a12" not in EXPECTED_MODELS


def test_official_and_deduplicated_metrics():

    labels = np.array([0, 0, 1, 1])

    probabilities = np.array([
        0.1, 0.8, 0.9, 0.7
    ])

    official, filtered = evaluate_predictions(
        labels,
        probabilities,
        threshold=0.5,
        keep_indices=[0, 2, 3],
    )

    assert official["accuracy"] == (
        pytest.approx(0.75)
    )

    assert filtered["accuracy"] == (
        pytest.approx(1.0)
    )

    assert official["threshold"] == 0.5
    assert filtered["threshold"] == 0.5


def test_threshold_remains_fixed():

    official, filtered = evaluate_predictions(
        labels=np.array([0, 0, 1, 1]),
        probabilities=np.array([
            0.1, 0.2, 0.6, 0.9
        ]),
        threshold=0.8,
        keep_indices=[0, 2, 3],
    )

    assert official["threshold"] == 0.8
    assert filtered["threshold"] == 0.8

    assert official["fn"] == 1
    assert filtered["fn"] == 1


def test_reject_duplicate_indices():

    with pytest.raises(
        ValueError,
        match="Duplicate subset indices",
    ):

        evaluate_predictions(
            labels=np.array([0, 1]),
            probabilities=np.array([0.1, 0.9]),
            threshold=0.5,
            keep_indices=[0, 0, 1],
        )


def test_inference_without_gradients():

    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(4, 2),
    ).eval()

    images = torch.randn(
        4, 1, 2, 2
    )

    labels = torch.tensor([
        0, 1, 0, 1
    ])

    loader = DataLoader(
        TensorDataset(images, labels),
        batch_size=2,
        shuffle=False,
    )

    before = [
        p.detach().clone()
        for p in model.parameters()
    ]

    actual, probabilities = (
        predict_probabilities(
            model,
            loader,
        )
    )

    assert np.array_equal(
        actual,
        labels.numpy(),
    )

    assert probabilities.shape == (4,)

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    for old, current in zip(
        before,
        model.parameters(),
    ):

        assert torch.equal(
            old,
            current,
        )

        assert current.grad is None
