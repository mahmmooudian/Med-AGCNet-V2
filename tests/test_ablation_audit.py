
import hashlib
import json

import numpy as np
import pytest

from experiments.ablation_audit import (
    RUNS,
    close,
    require,
    sha256_file,
    resolve_run_directory,
    compare_predictions,
)


def test_ablation_count():
    assert len(RUNS) == 14

    assert set(RUNS) == {
        f"A{i:02d}" for i in range(14)
    }


def test_parameter_matching():
    expected = RUNS["A13"][2]

    for ablation_id in [
        "A09",
        "A10",
        "A11",
        "A12",
    ]:
        assert RUNS[ablation_id][2] == expected


def test_require():
    require(True, "valid")

    with pytest.raises(ValueError, match="invalid"):
        require(False, "invalid")


def test_close():
    assert close(0.99, 0.99000000001)
    assert not close(0.99, 0.98)


def test_sha256_file(tmp_path):
    path = tmp_path / "checkpoint.pt"

    content = b"med-agcnet-v2"

    path.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()

    assert sha256_file(path) == expected


def test_resolve_expected_directory(tmp_path):
    directory = (
        tmp_path / "experiment" / "seed_42"
    )

    directory.mkdir(parents=True)

    result = resolve_run_directory(
        tmp_path,
        "ablation_a01",
        "experiment",
    )

    assert result == directory


def test_resolve_fallback_directory(tmp_path):
    directory = (
        tmp_path / "different_name" / "seed_42"
    )

    directory.mkdir(parents=True)

    summary = {
        "model": "ablation_a01",
        "seed": 42,
    }

    (
        directory / "training_summary.json"
    ).write_text(
        json.dumps(summary),
        encoding="utf-8",
    )

    result = resolve_run_directory(
        tmp_path,
        "ablation_a01",
        "missing_name",
    )

    assert result == directory


def test_identical_predictions():
    probabilities = np.array([0.1, 0.3, 0.9])
    predictions = np.array([0, 0, 1])

    result = compare_predictions(
        "A01",
        "A02",
        probabilities,
        probabilities.copy(),
        predictions,
        predictions.copy(),
    )

    assert result["identical_probabilities"]
    assert result["identical_predictions"]
    assert result["prediction_disagreements"] == 0
    assert result[
        "mean_absolute_probability_difference"
    ] == 0

    assert result[
        "spearman_rank_correlation"
    ] == pytest.approx(1.0)


def test_different_predictions():
    first_probabilities = np.array([0.1, 0.4, 0.9])
    second_probabilities = np.array([0.2, 0.6, 0.8])

    first_predictions = np.array([0, 0, 1])
    second_predictions = np.array([0, 1, 1])

    result = compare_predictions(
        "A01",
        "A02",
        first_probabilities,
        second_probabilities,
        first_predictions,
        second_predictions,
    )

    assert not result["identical_probabilities"]
    assert not result["identical_predictions"]
    assert result["prediction_disagreements"] == 1

    assert result[
        "mean_absolute_probability_difference"
    ] == pytest.approx(0.13333333333333333)


def test_constant_probability_correlation():
    result = compare_predictions(
        "A01",
        "A02",
        np.array([0.5, 0.5, 0.5]),
        np.array([0.1, 0.3, 0.9]),
        np.array([1, 1, 1]),
        np.array([0, 0, 1]),
    )

    assert result["spearman_rank_correlation"] is None
