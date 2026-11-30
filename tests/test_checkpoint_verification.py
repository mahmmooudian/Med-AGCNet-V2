
import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import (
    DataLoader,
    TensorDataset,
)

from experiments.ablation_audit import sha256_file

from experiments.checkpoint_verification import (
    extract_model_state,
    state_dict_sha256,
    verify_checkpoint,
    compare_replay,
    replay_predictions,
)


def test_extract_model_state():
    state = {
        "weight": torch.ones(2, 3),
        "bias": torch.zeros(2),
    }

    checkpoint = {
        "epoch": 1,
        "model_state_dict": state,
    }

    result = extract_model_state(
        checkpoint
    )

    assert result is state


def test_invalid_model_state():
    with pytest.raises(
        ValueError,
        match="Model state dictionary not found",
    ):
        extract_model_state({
            "epoch": 1,
        })


def test_tensor_hash_is_order_independent():
    first = {
        "weight": torch.ones(2, 3),
        "bias": torch.zeros(2),
    }

    second = {
        "bias": torch.zeros(2),
        "weight": torch.ones(2, 3),
    }

    assert (
        state_dict_sha256(first)
        == state_dict_sha256(second)
    )


def test_tensor_hash_detects_changes():
    first = {
        "weight": torch.ones(2, 3),
    }

    second = {
        "weight": torch.ones(2, 3),
    }

    second["weight"][0, 0] = 2.0

    assert (
        state_dict_sha256(first)
        != state_dict_sha256(second)
    )


def test_tensor_hash_supports_scalar_buffers():
    state = {
        "counter": torch.tensor(
            10,
            dtype=torch.int64,
        ),
        "weight": torch.ones(2),
    }

    digest = state_dict_sha256(
        state
    )

    assert isinstance(digest, str)
    assert len(digest) == 64


def test_verify_checkpoint(tmp_path):
    source = nn.Linear(3, 2)

    path = tmp_path / "best.pt"

    torch.save(
        {
            "epoch": 5,
            "best_epoch": 5,
            "model_state_dict": (
                source.state_dict()
            ),
        },
        path,
    )

    target = nn.Linear(3, 2)

    record = {
        "path": str(path),
        "sha256": sha256_file(path),
    }

    result = verify_checkpoint(
        model=target,
        checkpoint_record=record,
        expected_epoch=5,
        expected_best_epoch=5,
    )

    assert result["strict_load"]
    assert result["epoch"] == 5

    assert (
        state_dict_sha256(
            source.state_dict()
        )
        == state_dict_sha256(
            target.state_dict()
        )
    )


def test_checkpoint_hash_mismatch(tmp_path):
    model = nn.Linear(3, 2)

    path = tmp_path / "best.pt"

    torch.save(
        {
            "epoch": 1,
            "model_state_dict": (
                model.state_dict()
            ),
        },
        path,
    )

    record = {
        "path": str(path),
        "sha256": "0" * 64,
    }

    with pytest.raises(
        ValueError,
        match="Checkpoint file hash changed",
    ):
        verify_checkpoint(
            model=model,
            checkpoint_record=record,
            expected_epoch=1,
        )


def test_checkpoint_epoch_mismatch(tmp_path):
    model = nn.Linear(3, 2)

    path = tmp_path / "best.pt"

    torch.save(
        {
            "epoch": 3,
            "model_state_dict": (
                model.state_dict()
            ),
        },
        path,
    )

    record = {
        "path": str(path),
        "sha256": sha256_file(path),
    }

    with pytest.raises(
        ValueError,
        match="Checkpoint epoch mismatch",
    ):
        verify_checkpoint(
            model=model,
            checkpoint_record=record,
            expected_epoch=5,
        )


def test_identical_replay():
    probabilities = np.array([
        0.1,
        0.3,
        0.9,
    ])

    result = compare_replay(
        probabilities,
        probabilities.copy(),
        threshold=0.5,
    )

    assert result["status"] == "PASSED"

    assert result[
        "exact_probability_match"
    ]

    assert result[
        "prediction_disagreements"
    ] == 0

    assert result[
        "maximum_absolute_difference"
    ] == 0


def test_threshold_boundary_disagreement():
    saved = np.array([
        0.1,
        0.5,
        0.9,
    ])

    replayed = np.array([
        0.1,
        0.5 - 1e-8,
        0.9,
    ])

    result = compare_replay(
        saved,
        replayed,
        threshold=0.5,
    )

    assert (
        result["status"]
        == "REVIEW_REQUIRED"
    )

    assert result[
        "within_tolerance"
    ]

    assert result[
        "threshold_boundary_disagreements"
    ] == 1

    assert result[
        "nonboundary_disagreements"
    ] == 0


def test_probability_replay_failure():
    saved = np.array([
        0.1,
        0.4,
        0.9,
    ])

    replayed = np.array([
        0.1,
        0.7,
        0.9,
    ])

    result = compare_replay(
        saved,
        replayed,
        threshold=0.5,
    )

    assert result["status"] == "FAILED"

    assert result[
        "probabilities_outside_tolerance"
    ] == 1

    assert result[
        "nonboundary_disagreements"
    ] == 1


def test_replay_predictions():
    logits = torch.tensor([
        [3.0, 1.0],
        [1.0, 3.0],
        [0.0, 0.0],
        [2.0, 1.0],
    ])

    targets = torch.tensor([
        [0],
        [1],
        [1],
        [0],
    ])

    dataset = TensorDataset(
        logits,
        targets,
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
    )

    model = nn.Identity()

    labels, probabilities = (
        replay_predictions(
            model,
            loader,
        )
    )

    expected = torch.softmax(
        logits,
        dim=1,
    )[:, 1].numpy()

    assert np.array_equal(
        labels,
        np.array([0, 1, 1, 0]),
    )

    assert np.allclose(
        probabilities,
        expected,
    )
