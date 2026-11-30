
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import brier_score_loss

from evaluation.metrics import (
    compute_metrics,
    validate_inputs,
)


def expected_calibration_error(
    y_true,
    y_prob,
    n_bins: int = 15,
) -> float:
    """
    Calculate positive-class Expected Calibration Error
    using equal-width probability bins.
    """

    y_true, y_prob = validate_inputs(
        y_true,
        y_prob,
    )

    if n_bins < 1:
        raise ValueError("Invalid number of bins")

    bins = np.linspace(
        0.0,
        1.0,
        n_bins + 1,
    )

    ece = 0.0

    for i in range(n_bins):

        if i == n_bins - 1:

            mask = (
                (y_prob >= bins[i])
                & (y_prob <= bins[i + 1])
            )

        else:

            mask = (
                (y_prob >= bins[i])
                & (y_prob < bins[i + 1])
            )

        if not mask.any():
            continue

        observed_frequency = (
            y_true[mask].mean()
        )

        mean_probability = (
            y_prob[mask].mean()
        )

        bin_weight = mask.mean()

        ece += bin_weight * abs(
            observed_frequency
            - mean_probability
        )

    return float(ece)


def main():

    # -------------------------------------------------
    # 1. Experiment directory
    # -------------------------------------------------

    run_dir = Path(
        "outputs/pilot/v2_full_pilot/seed_42"
    )

    predictions_path = (
        run_dir / "validation_predictions.csv"
    )

    metrics_path = (
        run_dir / "validation_metrics.json"
    )

    if not predictions_path.exists():

        raise FileNotFoundError(
            predictions_path
        )

    if not metrics_path.exists():

        raise FileNotFoundError(
            metrics_path
        )

    # -------------------------------------------------
    # 2. Load predictions with exact float precision
    # -------------------------------------------------

    predictions = pd.read_csv(
        predictions_path,
        engine="c",
        float_precision="round_trip",
    )

    saved_metrics = json.loads(
        metrics_path.read_text(
            encoding="utf-8"
        )
    )

    required_columns = [
        "sample_index",
        "true_label",
        "positive_probability",
        "predicted_label",
    ]

    for column in required_columns:

        if column not in predictions.columns:

            raise ValueError(
                f"Missing column: {column}"
            )

    # -------------------------------------------------
    # 3. Extract validation predictions
    # -------------------------------------------------

    y_true = predictions[
        "true_label"
    ].to_numpy()

    y_prob = predictions[
        "positive_probability"
    ].to_numpy(dtype=np.float64)

    y_true, y_prob = validate_inputs(
        y_true,
        y_prob,
    )

    threshold = float(
        saved_metrics["threshold"]
    )

    if not 0 <= threshold <= 1:

        raise ValueError(
            "Invalid saved threshold"
        )

    stored_predictions = predictions[
        "predicted_label"
    ].to_numpy()

    if not np.isin(
        stored_predictions,
        [0, 1],
    ).all():

        raise ValueError(
            "Invalid stored predictions"
        )

    stored_predictions = (
        stored_predictions.astype(np.int64)
    )

    # -------------------------------------------------
    # 4. Floating-point consistency verification
    # -------------------------------------------------

    reconstructed_predictions = (
        y_prob >= threshold
    ).astype(np.int64)

    mismatches = np.flatnonzero(
        stored_predictions
        != reconstructed_predictions
    )

    exact_threshold_matches = int(
        np.sum(y_prob == threshold)
    )

    mismatch_details = []

    print("=" * 60)
    print("Med-AGCNet V2 — Calibration Audit")
    print("=" * 60)

    print("Validation samples:", len(y_true))
    print("Decision threshold:", repr(threshold))

    print(
        "Prediction mismatches:",
        len(mismatches),
    )

    print(
        "Exact threshold matches:",
        exact_threshold_matches,
    )

    for index in mismatches:

        detail = {
            "sample_index": int(
                predictions.iloc[index]["sample_index"]
            ),

            "true_label": int(
                y_true[index]
            ),

            "probability": repr(
                float(y_prob[index])
            ),

            "threshold": repr(threshold),

            "stored_prediction": int(
                stored_predictions[index]
            ),

            "reconstructed_prediction": int(
                reconstructed_predictions[index]
            ),
        }

        mismatch_details.append(detail)

        print(detail)

    # -------------------------------------------------
    # 5. Default threshold evaluation
    # -------------------------------------------------

    default_metrics = compute_metrics(
        y_true,
        y_prob,
        threshold=0.5,
    )

    # -------------------------------------------------
    # 6. Optimized threshold evaluation
    # -------------------------------------------------

    optimized_metrics = compute_metrics(
        y_true,
        y_prob,
        threshold=threshold,
    )

    # -------------------------------------------------
    # 7. Calibration metrics
    # -------------------------------------------------

    brier_score = float(
        brier_score_loss(
            y_true,
            y_prob,
        )
    )

    ece = expected_calibration_error(
        y_true,
        y_prob,
        n_bins=15,
    )

    # -------------------------------------------------
    # 8. Class probability distributions
    # -------------------------------------------------

    normal_probabilities = (
        y_prob[y_true == 0]
    )

    pneumonia_probabilities = (
        y_prob[y_true == 1]
    )

    quantiles = [
        0.0,
        0.25,
        0.50,
        0.75,
        1.0,
    ]

    # -------------------------------------------------
    # 9. Verify saved evaluation metrics
    # -------------------------------------------------

    metric_differences = {}

    for key, expected in saved_metrics.items():

        if key not in optimized_metrics:

            metric_differences[key] = {
                "saved": expected,
                "recomputed": None,
            }

            continue

        actual = optimized_metrics[key]

        if isinstance(expected, float):

            matches = bool(
                np.isclose(
                    expected,
                    actual,
                    rtol=0.0,
                    atol=1e-12,
                )
            )

        else:

            matches = expected == actual

        if not matches:

            metric_differences[key] = {
                "saved": expected,
                "recomputed": actual,
            }

    matches_saved_metrics = (
        len(metric_differences) == 0
        and len(mismatches) == 0
    )

    # -------------------------------------------------
    # 10. Compile audit results
    # -------------------------------------------------

    result = {
        "model": "med_agcnet_v2",

        "experiment": "v2_full_pilot",

        "seed": 42,

        "split": "validation",

        "samples": int(len(y_true)),

        "normal_samples": int(
            len(normal_probabilities)
        ),

        "pneumonia_samples": int(
            len(pneumonia_probabilities)
        ),

        "decision_threshold": threshold,

        "brier_score": brier_score,

        "ece_15_bins": ece,

        "normal_mean_probability": float(
            normal_probabilities.mean()
        ),

        "pneumonia_mean_probability": float(
            pneumonia_probabilities.mean()
        ),

        "normal_probability_quantiles":
            np.quantile(
                normal_probabilities,
                quantiles,
            ).tolist(),

        "pneumonia_probability_quantiles":
            np.quantile(
                pneumonia_probabilities,
                quantiles,
            ).tolist(),

        "default_threshold_metrics":
            default_metrics,

        "optimized_threshold_metrics":
            optimized_metrics,

        "floating_point_audit": {
            "csv_float_precision": "round_trip",

            "prediction_mismatches": int(
                len(mismatches)
            ),

            "exact_threshold_matches":
                exact_threshold_matches,

            "mismatch_details":
                mismatch_details,
        },

        "metric_differences":
            metric_differences,

        "matches_saved_metrics": bool(
            matches_saved_metrics
        ),

        "test_evaluated": False,
    }

    # -------------------------------------------------
    # 11. Save audit results
    # -------------------------------------------------

    output_path = (
        run_dir / "calibration_audit.json"
    )

    output_path.write_text(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    # -------------------------------------------------
    # 12. Print complete results
    # -------------------------------------------------

    print("=" * 60)

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False,
        )
    )

    print("=" * 60)
    print("CALIBRATION AUDIT SUMMARY")
    print("=" * 60)

    print(
        f"Brier Score: {brier_score:.8f}"
    )

    print(
        f"ECE (15 bins): {ece:.8f}"
    )

    print(
        f"Default Accuracy: "
        f"{default_metrics['accuracy']:.6f}"
    )

    print(
        f"Optimized Accuracy: "
        f"{optimized_metrics['accuracy']:.6f}"
    )

    print(
        "Prediction mismatches:",
        len(mismatches),
    )

    print(
        "Matches saved metrics:",
        matches_saved_metrics,
    )

    print(
        "Test evaluated: False"
    )

    print(
        "Results saved in:",
        output_path,
    )

    if matches_saved_metrics:

        print("AUDIT STATUS: PASSED")

    else:

        print("AUDIT STATUS: FAILED")

    print("=" * 60)

    if not matches_saved_metrics:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
