
import json

import numpy as np
import pandas as pd
import pytest

from evaluation.calibration import (
    compute_calibration_metrics,
)

from evaluation.comparative_calibration import (
    fit_platt_scaling,
    apply_platt_scaling,
    load_calibration_partition,
    run_comparative_calibration,
)


def test_platt_fitting():

    labels = np.array([
        0, 0, 0, 0,
        1, 1, 1, 1,
    ])

    probabilities = np.array([
        0.001, 0.005, 0.01, 0.02,
        0.10, 0.20, 0.40, 0.80,
    ])

    parameters = fit_platt_scaling(
        labels,
        probabilities,
    )

    assert parameters["slope"] > 0

    calibrated = apply_platt_scaling(
        probabilities,
        parameters["slope"],
        parameters["intercept"],
    )

    before = compute_calibration_metrics(
        labels,
        probabilities,
    )

    after = compute_calibration_metrics(
        labels,
        calibrated,
    )

    assert (
        after["negative_log_likelihood"]
        < before["negative_log_likelihood"]
    )


def test_platt_preserves_ranking():

    probabilities = np.array([
        0.01, 0.1, 0.3, 0.7, 0.99
    ])

    calibrated = apply_platt_scaling(
        probabilities,
        slope=1.5,
        intercept=2.0,
    )

    assert np.array_equal(
        np.argsort(probabilities),
        np.argsort(calibrated),
    )


def test_probability_range():

    probabilities = np.array([
        0.0, 0.1, 0.5, 0.9, 1.0
    ])

    calibrated = apply_platt_scaling(
        probabilities,
        slope=1.5,
        intercept=2.0,
    )

    assert np.isfinite(
        calibrated
    ).all()

    assert (
        calibrated >= 0
    ).all()

    assert (
        calibrated <= 1
    ).all()


def test_invalid_slope():

    with pytest.raises(ValueError):

        apply_platt_scaling(
            [0.1, 0.9],
            slope=0,
            intercept=0,
        )


@pytest.fixture
def calibration_directory(tmp_path):

    predictions = pd.DataFrame({
        "sample_index": np.arange(12),

        "true_label": [
            0, 0, 0, 1, 1, 1,
            0, 0, 0, 1, 1, 1,
        ],

        "positive_probability": [
            0.001, 0.01, 0.03,
            0.2, 0.5, 0.9,

            0.002, 0.015, 0.04,
            0.15, 0.6, 0.95,
        ],
    })

    predictions.to_csv(
        tmp_path / "validation_predictions.csv",
        index=False,
    )

    split_information = {
        "split_seed": 42,

        "fit_sample_indices": [
            0, 1, 2, 3, 4, 5
        ],

        "evaluation_sample_indices": [
            6, 7, 8, 9, 10, 11
        ],
    }

    (
        tmp_path / "calibration_split.json"
    ).write_text(
        json.dumps(split_information),
        encoding="utf-8",
    )

    return tmp_path


def test_partition_overlap(
    calibration_directory,
):

    path = (
        calibration_directory
        / "calibration_split.json"
    )

    split_information = json.loads(
        path.read_text(encoding="utf-8")
    )

    split_information[
        "evaluation_sample_indices"
    ].append(0)

    path.write_text(
        json.dumps(split_information),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="overlap",
    ):

        load_calibration_partition(
            calibration_directory
        )


def test_complete_comparative_calibration(
    calibration_directory,
):

    result = run_comparative_calibration(
        calibration_directory
    )

    assert result["fit_samples"] == 6

    assert result["evaluation_samples"] == 6

    assert set(
        result["evaluation_results"]
    ) == {
        "uncalibrated",
        "temperature_scaling",
        "platt_scaling",
    }

    assert result[
        "original_partition_reused"
    ] is True

    assert result[
        "test_evaluated"
    ] is False

    assert result[
        "formal_calibration_method_selected"
    ] is False

    expected_files = [
        "comparative_calibration.json",
        "comparative_calibration_metrics.csv",
        "comparative_calibration_predictions.csv",
        "comparative_reliability_diagram.png",
    ]

    for filename in expected_files:

        assert (
            calibration_directory / filename
        ).exists()


def test_calibration_fit_no_evaluation_leakage(
    calibration_directory,
):

    before = run_comparative_calibration(
        calibration_directory
    )

    path = (
        calibration_directory
        / "validation_predictions.csv"
    )

    predictions = pd.read_csv(
        path,
        float_precision="round_trip",
    )

    mask = (
        predictions["sample_index"] >= 6
    )

    predictions.loc[
        mask, "true_label"
    ] = (
        1 - predictions.loc[
            mask, "true_label"
        ]
    )

    predictions.to_csv(
        path,
        index=False,
        float_format="%.17g",
    )

    after = run_comparative_calibration(
        calibration_directory
    )

    assert before["temperature"] == pytest.approx(
        after["temperature"]
    )

    assert before["platt_parameters"] == pytest.approx(
        after["platt_parameters"]
    )
