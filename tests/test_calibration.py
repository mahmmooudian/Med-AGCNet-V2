
import numpy as np
import pandas as pd
import pytest

from evaluation.calibration import (
    probabilities_to_logits,
    apply_temperature,
    fit_temperature,
    reliability_bins,
    expected_calibration_error,
    compute_calibration_metrics,
    run_calibration,
)


def test_logit_conversion():

    probabilities = np.array([
        0.1, 0.5, 0.9
    ])

    logits = probabilities_to_logits(
        probabilities
    )

    assert logits[0] < 0
    assert logits[1] == pytest.approx(0)
    assert logits[2] > 0


def test_temperature_identity():

    probabilities = np.array([
        0.01, 0.2, 0.5, 0.8, 0.99
    ])

    result = apply_temperature(
        probabilities,
        temperature=1.0,
    )

    assert np.allclose(
        result,
        probabilities,
    )


def test_temperature_preserves_ranking():

    probabilities = np.array([
        0.1, 0.2, 0.4, 0.7, 0.9
    ])

    result = apply_temperature(
        probabilities,
        temperature=2.0,
    )

    assert np.array_equal(
        np.argsort(probabilities),
        np.argsort(result),
    )

    assert np.array_equal(
        probabilities >= 0.5,
        result >= 0.5,
    )


def test_invalid_temperature():

    with pytest.raises(ValueError):

        apply_temperature(
            [0.1, 0.9],
            temperature=0,
        )


def test_temperature_fitting():

    labels = np.array([
        0, 0, 1, 1, 1, 0
    ])

    probabilities = np.array([
        0.01, 0.01, 0.01,
        0.99, 0.99, 0.99,
    ])

    temperature = fit_temperature(
        labels,
        probabilities,
    )

    calibrated = apply_temperature(
        probabilities,
        temperature,
    )

    before = compute_calibration_metrics(
        labels,
        probabilities,
    )

    after = compute_calibration_metrics(
        labels,
        calibrated,
    )

    assert temperature > 0

    assert (
        after["negative_log_likelihood"]
        < before["negative_log_likelihood"]
    )


def test_reliability_bins():

    labels = np.array([
        0, 0, 1, 1
    ])

    probabilities = np.array([
        0.0, 0.2, 0.8, 1.0
    ])

    records = reliability_bins(
        labels,
        probabilities,
        n_bins=10,
    )

    assert sum(
        row["count"]
        for row in records
    ) == 4


def test_perfect_calibration():

    labels = np.array([
        0, 0, 1, 1
    ])

    probabilities = np.array([
        0.0, 0.0, 1.0, 1.0
    ])

    ece = expected_calibration_error(
        labels,
        probabilities,
    )

    assert ece == pytest.approx(0.0)


def test_calibration_metrics():

    result = compute_calibration_metrics(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
    )

    assert 0 <= result["brier_score"] <= 1
    assert 0 <= result["ece_15_bins"] <= 1
    assert result["roc_auc"] == 1.0
    assert result["accuracy_at_0_5"] == 1.0


def test_complete_calibration_experiment(tmp_path):

    import json

    predictions = pd.DataFrame({
        "sample_index": np.arange(12),

        "true_label": [
            0, 0, 0, 0, 0, 0,
            1, 1, 1, 1, 1, 1,
        ],

        "positive_probability": [
            0.01, 0.1, 0.2,
            0.25, 0.4, 0.8,
            0.2, 0.6, 0.75,
            0.85, 0.9, 0.99,
        ],
    })

    predictions.to_csv(
        tmp_path / "validation_predictions.csv",
        index=False,
    )

    result = run_calibration(
        tmp_path,
        split_seed=42,
    )

    assert result["fit_samples"] == 6

    assert result["evaluation_samples"] == 6

    assert result["test_evaluated"] is False

    assert result["model_weights_modified"] is False

    assert (
        tmp_path / "reliability_diagram.png"
    ).exists()

    assert (
        tmp_path / "calibration_exploration.json"
    ).exists()

    assert (
        tmp_path / "calibration_predictions.csv"
    ).exists()

    split = json.loads(
        (
            tmp_path / "calibration_split.json"
        ).read_text(encoding="utf-8")
    )

    fit_indices = set(
        split["fit_sample_indices"]
    )

    eval_indices = set(
        split["evaluation_sample_indices"]
    )

    assert fit_indices.isdisjoint(
        eval_indices
    )

    assert len(
        fit_indices | eval_indices
    ) == 12
