
from __future__ import annotations

import argparse
import json

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.optimize import minimize_scalar
from scipy.special import expit

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
    accuracy_score,
)

from evaluation.metrics import validate_inputs


EPS = 1e-12
N_BINS = 15


# =====================================================
# 1. Probability to logit conversion
# =====================================================

def probabilities_to_logits(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities")

    if np.any(probabilities < 0) or np.any(
        probabilities > 1
    ):
        raise ValueError("Invalid probabilities")

    probabilities = np.clip(
        probabilities,
        EPS,
        1.0 - EPS,
    )

    return (
        np.log(probabilities)
        - np.log1p(-probabilities)
    )


# =====================================================
# 2. Temperature scaling
# =====================================================

def apply_temperature(
    probabilities,
    temperature: float,
):

    if (
        not np.isfinite(temperature)
        or temperature <= 0
    ):

        raise ValueError("Invalid temperature")

    logits = probabilities_to_logits(
        probabilities
    )

    return expit(
        logits / temperature
    )


# =====================================================
# 3. Fit temperature using negative log-likelihood
# =====================================================

def fit_temperature(
    y_true,
    y_prob,
) -> float:

    y_true, y_prob = validate_inputs(
        y_true, y_prob
    )

    logits = probabilities_to_logits(y_prob)

    def objective(log_temperature):

        temperature = np.exp(
            log_temperature
        )

        scaled_logits = (
            logits / temperature
        )

        loss = np.mean(
            np.logaddexp(
                0.0,
                scaled_logits,
            )
            - y_true * scaled_logits
        )

        return float(loss)

    result = minimize_scalar(
        objective,
        bounds=(
            np.log(0.05),
            np.log(20.0),
        ),
        method="bounded",
        options={
            "xatol": 1e-8,
        },
    )

    if not result.success:

        raise RuntimeError(
            "Temperature optimization failed"
        )

    if objective(result.x) >= objective(0.0):

        return 1.0

    return float(
        np.exp(result.x)
    )


# =====================================================
# 4. Reliability bins
# =====================================================

def reliability_bins(
    y_true,
    y_prob,
    n_bins: int = N_BINS,
) -> list:

    y_true, y_prob = validate_inputs(
        y_true, y_prob
    )

    if n_bins < 1:

        raise ValueError(
            "Invalid number of bins"
        )

    boundaries = np.linspace(
        0.0,
        1.0,
        n_bins + 1,
    )

    records = []

    for i in range(n_bins):

        lower = boundaries[i]
        upper = boundaries[i + 1]

        if i == n_bins - 1:

            mask = (
                (y_prob >= lower)
                & (y_prob <= upper)
            )

        else:

            mask = (
                (y_prob >= lower)
                & (y_prob < upper)
            )

        count = int(mask.sum())

        if count == 0:
            continue

        mean_probability = float(
            y_prob[mask].mean()
        )

        positive_frequency = float(
            y_true[mask].mean()
        )

        gap = abs(
            positive_frequency
            - mean_probability
        )

        records.append({
            "bin": i,
            "lower": float(lower),
            "upper": float(upper),
            "count": count,

            "mean_probability":
                mean_probability,

            "positive_frequency":
                positive_frequency,

            "calibration_gap": float(gap),
        })

    return records


# =====================================================
# 5. Expected calibration error
# =====================================================

def expected_calibration_error(
    y_true,
    y_prob,
    n_bins: int = N_BINS,
) -> float:

    records = reliability_bins(
        y_true,
        y_prob,
        n_bins=n_bins,
    )

    total = sum(
        row["count"]
        for row in records
    )

    return float(
        sum(
            (row["count"] / total)
            * row["calibration_gap"]

            for row in records
        )
    )


# =====================================================
# 6. Calibration metrics
# =====================================================

def compute_calibration_metrics(
    y_true,
    y_prob,
) -> dict:

    y_true, y_prob = validate_inputs(
        y_true, y_prob
    )

    predictions = (
        y_prob >= 0.5
    ).astype(np.int64)

    return {
        "samples": int(len(y_true)),

        "brier_score": float(
            brier_score_loss(
                y_true, y_prob
            )
        ),

        "negative_log_likelihood": float(
            log_loss(
                y_true,
                y_prob,
                labels=[0, 1],
            )
        ),

        "ece_15_bins":
            expected_calibration_error(
                y_true, y_prob
            ),

        "roc_auc": float(
            roc_auc_score(
                y_true, y_prob
            )
        ),

        "accuracy_at_0_5": float(
            accuracy_score(
                y_true,
                predictions,
            )
        ),

        "mean_positive_probability": float(
            y_prob.mean()
        ),

        "observed_positive_frequency": float(
            y_true.mean()
        ),
    }


# =====================================================
# 7. Reliability diagram
# =====================================================

def plot_reliability_diagram(
    y_true,
    raw_probabilities,
    calibrated_probabilities,
    output_path,
):

    raw_bins = reliability_bins(
        y_true,
        raw_probabilities,
    )

    calibrated_bins = reliability_bins(
        y_true,
        calibrated_probabilities,
    )

    raw_metrics = compute_calibration_metrics(
        y_true,
        raw_probabilities,
    )

    calibrated_metrics = (
        compute_calibration_metrics(
            y_true,
            calibrated_probabilities,
        )
    )

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Perfect calibration",
    )

    ax.plot(
        [
            row["mean_probability"]
            for row in raw_bins
        ],
        [
            row["positive_frequency"]
            for row in raw_bins
        ],
        marker="o",
        linewidth=2,
        color="#2563EB",

        label=(
            "Uncalibrated "
            f"(ECE={raw_metrics['ece_15_bins']:.4f})"
        ),
    )

    ax.plot(
        [
            row["mean_probability"]
            for row in calibrated_bins
        ],
        [
            row["positive_frequency"]
            for row in calibrated_bins
        ],
        marker="s",
        linewidth=2,
        color="#16A34A",

        label=(
            "Temperature Scaling "
            f"(ECE={calibrated_metrics['ece_15_bins']:.4f})"
        ),
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.set_aspect(
        "equal",
        adjustable="box",
    )

    ax.set_xlabel(
        "Mean Predicted Probability",
        fontsize=12,
    )

    ax.set_ylabel(
        "Observed Positive Frequency",
        fontsize=12,
    )

    ax.set_title(
        "Med-AGCNet V2\nReliability Diagram",
        fontsize=15,
        fontweight="bold",
    )

    ax.grid(
        alpha=0.2,
        linestyle="--",
    )

    ax.legend(loc="upper left")

    fig.tight_layout()

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# =====================================================
# 8. Complete calibration experiment
# =====================================================

def run_calibration(
    run_dir,
    split_seed: int = 42,
) -> dict:

    run_dir = Path(run_dir)

    predictions_path = (
        run_dir / "validation_predictions.csv"
    )

    if not predictions_path.exists():

        raise FileNotFoundError(
            predictions_path
        )

    predictions = pd.read_csv(
        predictions_path,
        engine="c",
        float_precision="round_trip",
    )

    required_columns = [
        "sample_index",
        "true_label",
        "positive_probability",
    ]

    for column in required_columns:

        if column not in predictions.columns:

            raise ValueError(
                f"Missing column: {column}"
            )

    if predictions["sample_index"].duplicated().any():

        raise ValueError(
            "Duplicate sample indices"
        )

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

    indices = np.arange(
        len(y_true)
    )

    # -------------------------------------------------
    # Separate calibration fitting and evaluation
    # -------------------------------------------------

    fit_indices, eval_indices = (
        train_test_split(
            indices,
            test_size=0.5,
            random_state=split_seed,
            stratify=y_true,
        )
    )

    y_fit = y_true[fit_indices]
    p_fit = y_prob[fit_indices]

    y_eval = y_true[eval_indices]
    p_eval = y_prob[eval_indices]

    # -------------------------------------------------
    # Fit temperature using calibration-fit data only
    # -------------------------------------------------

    temperature = fit_temperature(
        y_fit,
        p_fit,
    )

    calibrated_fit = apply_temperature(
        p_fit,
        temperature,
    )

    calibrated_eval = apply_temperature(
        p_eval,
        temperature,
    )

    # -------------------------------------------------
    # Evaluate calibration
    # -------------------------------------------------

    fit_before = compute_calibration_metrics(
        y_fit,
        p_fit,
    )

    fit_after = compute_calibration_metrics(
        y_fit,
        calibrated_fit,
    )

    eval_before = compute_calibration_metrics(
        y_eval,
        p_eval,
    )

    eval_after = compute_calibration_metrics(
        y_eval,
        calibrated_eval,
    )

    # -------------------------------------------------
    # Calibration improvements
    # Positive values indicate error reduction
    # -------------------------------------------------

    improvements = {
        "brier_score_reduction": (
            eval_before["brier_score"]
            - eval_after["brier_score"]
        ),

        "ece_reduction": (
            eval_before["ece_15_bins"]
            - eval_after["ece_15_bins"]
        ),

        "nll_reduction": (
            eval_before["negative_log_likelihood"]
            - eval_after["negative_log_likelihood"]
        ),

        "roc_auc_change": (
            eval_after["roc_auc"]
            - eval_before["roc_auc"]
        ),
    }

    # -------------------------------------------------
    # Save reliability diagram
    # -------------------------------------------------

    diagram_path = (
        run_dir / "reliability_diagram.png"
    )

    plot_reliability_diagram(
        y_true=y_eval,
        raw_probabilities=p_eval,
        calibrated_probabilities=calibrated_eval,
        output_path=diagram_path,
    )

    # -------------------------------------------------
    # Save calibration evaluation predictions
    # -------------------------------------------------

    evaluation_predictions = pd.DataFrame({
        "sample_index": predictions.iloc[
            eval_indices
        ]["sample_index"].to_numpy(),

        "true_label": y_eval,

        "raw_probability": p_eval,

        "calibrated_probability":
            calibrated_eval,
    })

    evaluation_predictions.to_csv(
        run_dir / "calibration_predictions.csv",
        index=False,
        float_format="%.17g",
    )

    # -------------------------------------------------
    # Save exact data partition
    # -------------------------------------------------

    split_information = {
        "split_seed": int(split_seed),

        "fit_sample_indices": (
            predictions.iloc[fit_indices]
            ["sample_index"]
            .astype(int)
            .tolist()
        ),

        "evaluation_sample_indices": (
            predictions.iloc[eval_indices]
            ["sample_index"]
            .astype(int)
            .tolist()
        ),
    }

    (run_dir / "calibration_split.json").write_text(
        json.dumps(
            split_information,
            indent=4,
        ),
        encoding="utf-8",
    )

    # -------------------------------------------------
    # Final report
    # -------------------------------------------------

    report = {
        "method": "temperature_scaling",

        "status": "exploratory",

        "source_split": "validation",

        "temperature": temperature,

        "temperature_search_bounds": [
            0.05, 20.0
        ],

        "split_seed": int(split_seed),

        "total_samples": int(len(y_true)),

        "fit_samples": int(len(y_fit)),

        "evaluation_samples": int(len(y_eval)),

        "fit_class_distribution": {
            "normal": int(
                (y_fit == 0).sum()
            ),

            "pneumonia": int(
                (y_fit == 1).sum()
            ),
        },

        "evaluation_class_distribution": {
            "normal": int(
                (y_eval == 0).sum()
            ),

            "pneumonia": int(
                (y_eval == 1).sum()
            ),
        },

        "fit_before": fit_before,

        "fit_after": fit_after,

        "evaluation_before": eval_before,

        "evaluation_after": eval_after,

        "improvements": improvements,

        "raw_reliability_bins":
            reliability_bins(
                y_eval,
                p_eval,
            ),

        "calibrated_reliability_bins":
            reliability_bins(
                y_eval,
                calibrated_eval,
            ),

        "reconstructed_logits": True,

        "checkpoint_selected_on_full_validation":
            True,

        "independent_external_evaluation": False,

        "model_weights_modified": False,

        "original_threshold_modified": False,

        "test_evaluated": False,

        "reliability_diagram": str(
            diagram_path
        ),
    }

    output_path = (
        run_dir / "calibration_exploration.json"
    )

    output_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    return report


# =====================================================
# 9. Command line interface
# =====================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Med-AGCNet V2 "
            "Probability Calibration"
        )
    )

    parser.add_argument(
        "--run-dir",
        type=str,
        default=(
            "outputs/pilot/"
            "v2_full_pilot/seed_42"
        ),
    )

    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    report = run_calibration(
        run_dir=args.run_dir,
        split_seed=args.split_seed,
    )

    before = report["evaluation_before"]
    after = report["evaluation_after"]

    print("=" * 60)
    print("Med-AGCNet V2 - Calibration Experiment")
    print("=" * 60)

    print(
        f"Temperature: "
        f"{report['temperature']:.8f}"
    )

    print(
        "Calibration fit samples:",
        report["fit_samples"],
    )

    print(
        "Calibration evaluation samples:",
        report["evaluation_samples"],
    )

    print("-" * 60)

    print(
        f"Brier before: "
        f"{before['brier_score']:.8f}"
    )

    print(
        f"Brier after:  "
        f"{after['brier_score']:.8f}"
    )

    print(
        f"ECE before:   "
        f"{before['ece_15_bins']:.8f}"
    )

    print(
        f"ECE after:    "
        f"{after['ece_15_bins']:.8f}"
    )

    print(
        f"NLL before:   "
        f"{before['negative_log_likelihood']:.8f}"
    )

    print(
        f"NLL after:    "
        f"{after['negative_log_likelihood']:.8f}"
    )

    print(
        f"ROC-AUC before: "
        f"{before['roc_auc']:.8f}"
    )

    print(
        f"ROC-AUC after:  "
        f"{after['roc_auc']:.8f}"
    )

    print(
        f"Accuracy before: "
        f"{before['accuracy_at_0_5']:.8f}"
    )

    print(
        f"Accuracy after:  "
        f"{after['accuracy_at_0_5']:.8f}"
    )

    print("-" * 60)

    print("Model weights modified: False")
    print("Original threshold modified: False")
    print("Test evaluated: False")

    print(
        "Reliability diagram:",
        report["reliability_diagram"],
    )

    print("Calibration experiment completed")

    print("=" * 60)


if __name__ == "__main__":

    main()
