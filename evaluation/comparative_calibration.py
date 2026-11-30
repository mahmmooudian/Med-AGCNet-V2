
from __future__ import annotations

import argparse
import json

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from evaluation.metrics import validate_inputs

from evaluation.calibration import (
    probabilities_to_logits,
    apply_temperature,
    fit_temperature,
    reliability_bins,
    compute_calibration_metrics,
)


# =====================================================
# 1. Platt Scaling
# =====================================================

def fit_platt_scaling(
    y_true,
    y_prob,
) -> dict:

    y_true, y_prob = validate_inputs(
        y_true, y_prob
    )

    logits = probabilities_to_logits(
        y_prob
    ).reshape(-1, 1)

    calibrator = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=2000,
        fit_intercept=True,
    )

    calibrator.fit(
        logits,
        y_true,
    )

    slope = float(
        calibrator.coef_[0, 0]
    )

    intercept = float(
        calibrator.intercept_[0]
    )

    if not np.isfinite([slope, intercept]).all():
        raise RuntimeError(
            "Invalid Platt parameters"
        )

    if slope <= 0:
        raise RuntimeError(
            "Platt scaling requires a positive slope"
        )

    return {
        "slope": slope,
        "intercept": intercept,
        "regularization_c": 1.0,
    }


# =====================================================
# 2. Apply Platt Scaling
# =====================================================

def apply_platt_scaling(
    probabilities,
    slope: float,
    intercept: float,
):

    if not np.isfinite([slope, intercept]).all():
        raise ValueError(
            "Non-finite Platt parameters"
        )

    if slope <= 0:
        raise ValueError(
            "Slope must be positive"
        )

    logits = probabilities_to_logits(
        probabilities
    )

    calibrated_logits = (
        slope * logits + intercept
    )

    return expit(calibrated_logits)


# =====================================================
# 3. Load the original calibration partition
# =====================================================

def load_calibration_partition(
    run_dir,
):

    run_dir = Path(run_dir)

    predictions = pd.read_csv(
        run_dir / "validation_predictions.csv",
        engine="c",
        float_precision="round_trip",
    )

    split_information = json.loads(
        (
            run_dir / "calibration_split.json"
        ).read_text(encoding="utf-8")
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

    fit_ids = split_information[
        "fit_sample_indices"
    ]

    eval_ids = split_information[
        "evaluation_sample_indices"
    ]

    fit_set = set(fit_ids)
    eval_set = set(eval_ids)

    if not fit_ids or not eval_ids:
        raise ValueError(
            "Empty calibration partition"
        )

    if len(fit_ids) != len(fit_set):
        raise ValueError(
            "Duplicate fit indices"
        )

    if len(eval_ids) != len(eval_set):
        raise ValueError(
            "Duplicate evaluation indices"
        )

    if not fit_set.isdisjoint(eval_set):
        raise ValueError(
            "Calibration partition overlap"
        )

    all_ids = set(
        predictions["sample_index"]
    )

    if fit_set | eval_set != all_ids:
        raise ValueError(
            "Calibration partition mismatch"
        )

    indexed = predictions.set_index(
        "sample_index"
    )

    fit_data = indexed.loc[
        fit_ids
    ].reset_index()

    eval_data = indexed.loc[
        eval_ids
    ].reset_index()

    return (
        fit_data,
        eval_data,
        split_information,
    )


# =====================================================
# 4. Compare calibration metrics
# =====================================================

def compare_metrics(
    y_true,
    probabilities_by_method,
) -> dict:

    return {
        method: compute_calibration_metrics(
            y_true,
            probabilities,
        )

        for method, probabilities
        in probabilities_by_method.items()
    }


# =====================================================
# 5. Calibration metric improvements
# =====================================================

def calculate_improvements(
    results,
) -> dict:

    baseline = results["uncalibrated"]

    improvements = {}

    for method in (
        "temperature_scaling",
        "platt_scaling",
    ):

        current = results[method]

        improvements[method] = {
            "brier_reduction": float(
                baseline["brier_score"]
                - current["brier_score"]
            ),

            "ece_reduction": float(
                baseline["ece_15_bins"]
                - current["ece_15_bins"]
            ),

            "nll_reduction": float(
                baseline["negative_log_likelihood"]
                - current["negative_log_likelihood"]
            ),

            "roc_auc_change": float(
                current["roc_auc"]
                - baseline["roc_auc"]
            ),

            "accuracy_change": float(
                current["accuracy_at_0_5"]
                - baseline["accuracy_at_0_5"]
            ),
        }

    return improvements


# =====================================================
# 6. Comparative Reliability Diagram
# =====================================================

def plot_comparative_reliability(
    y_true,
    probabilities_by_method,
    output_path,
):

    styles = {
        "uncalibrated": {
            "label": "Uncalibrated",
            "color": "#2563EB",
            "marker": "o",
        },

        "temperature_scaling": {
            "label": "Temperature Scaling",
            "color": "#16A34A",
            "marker": "s",
        },

        "platt_scaling": {
            "label": "Platt Scaling",
            "color": "#DC2626",
            "marker": "^",
        },
    }

    fig, ax = plt.subplots(
        figsize=(9, 8)
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        linewidth=1.5,
        label="Perfect calibration",
    )

    for method, probabilities in (
        probabilities_by_method.items()
    ):

        bins = reliability_bins(
            y_true,
            probabilities,
        )

        metrics = compute_calibration_metrics(
            y_true,
            probabilities,
        )

        x = [
            row["mean_probability"]
            for row in bins
        ]

        y = [
            row["positive_frequency"]
            for row in bins
        ]

        counts = np.array([
            row["count"]
            for row in bins
        ])

        style = styles[method]

        ax.plot(
            x,
            y,
            linewidth=1.6,
            color=style["color"],
            alpha=0.85,
            label=(
                f"{style['label']} "
                f"(ECE={metrics['ece_15_bins']:.4f})"
            ),
        )

        # Marker size reflects sample count
        ax.scatter(
            x,
            y,
            s=20 + 180 * counts / len(y_true),
            marker=style["marker"],
            color=style["color"],
            zorder=3,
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
        "Med-AGCNet V2\n"
        "Comparative Reliability Diagram",
        fontsize=16,
        fontweight="bold",
    )

    ax.grid(
        alpha=0.2,
        linestyle="--",
    )

    ax.legend(
        loc="lower right",
        fontsize=10,
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# =====================================================
# 7. Complete comparative calibration experiment
# =====================================================

def run_comparative_calibration(
    run_dir,
) -> dict:

    run_dir = Path(run_dir)

    (
        fit_data,
        eval_data,
        split_information,
    ) = load_calibration_partition(
        run_dir
    )

    # -------------------------------------------------
    # Calibration fitting data
    # -------------------------------------------------

    y_fit, p_fit = validate_inputs(
        fit_data["true_label"].to_numpy(),

        fit_data[
            "positive_probability"
        ].to_numpy(dtype=np.float64),
    )

    # -------------------------------------------------
    # Calibration evaluation data
    # -------------------------------------------------

    y_eval, p_eval = validate_inputs(
        eval_data["true_label"].to_numpy(),

        eval_data[
            "positive_probability"
        ].to_numpy(dtype=np.float64),
    )

    # -------------------------------------------------
    # Fit calibration methods on fitting data only
    # -------------------------------------------------

    temperature = fit_temperature(
        y_fit,
        p_fit,
    )

    platt_parameters = fit_platt_scaling(
        y_fit,
        p_fit,
    )

    slope = platt_parameters["slope"]
    intercept = platt_parameters["intercept"]

    # -------------------------------------------------
    # Apply calibration methods to fitting data
    # -------------------------------------------------

    fit_probabilities = {
        "uncalibrated": p_fit,

        "temperature_scaling":
            apply_temperature(
                p_fit,
                temperature,
            ),

        "platt_scaling":
            apply_platt_scaling(
                p_fit,
                slope,
                intercept,
            ),
    }

    # -------------------------------------------------
    # Apply calibration methods to evaluation data
    # -------------------------------------------------

    eval_probabilities = {
        "uncalibrated": p_eval,

        "temperature_scaling":
            apply_temperature(
                p_eval,
                temperature,
            ),

        "platt_scaling":
            apply_platt_scaling(
                p_eval,
                slope,
                intercept,
            ),
    }

    # -------------------------------------------------
    # Calculate metrics
    # -------------------------------------------------

    fit_results = compare_metrics(
        y_fit,
        fit_probabilities,
    )

    evaluation_results = compare_metrics(
        y_eval,
        eval_probabilities,
    )

    improvements = calculate_improvements(
        evaluation_results
    )

    # -------------------------------------------------
    # Descriptive metric winners
    # -------------------------------------------------

    best_by_metric = {}

    for metric in (
        "brier_score",
        "negative_log_likelihood",
        "ece_15_bins",
    ):

        best_by_metric[metric] = min(
            evaluation_results,

            key=lambda method:
                evaluation_results[method][metric],
        )

    # -------------------------------------------------
    # Comparative Reliability Diagram
    # -------------------------------------------------

    diagram_path = (
        run_dir
        / "comparative_reliability_diagram.png"
    )

    plot_comparative_reliability(
        y_eval,
        eval_probabilities,
        diagram_path,
    )

    # -------------------------------------------------
    # Save calibrated evaluation predictions
    # -------------------------------------------------

    predictions = pd.DataFrame({
        "sample_index":
            eval_data["sample_index"],

        "true_label": y_eval,

        "raw_probability":
            p_eval,

        "temperature_probability":
            eval_probabilities[
                "temperature_scaling"
            ],

        "platt_probability":
            eval_probabilities[
                "platt_scaling"
            ],
    })

    predictions.to_csv(
        run_dir / "comparative_calibration_predictions.csv",
        index=False,
        float_format="%.17g",
    )

    # -------------------------------------------------
    # Save tabular metrics
    # -------------------------------------------------

    metrics_table = pd.DataFrame([
        {
            "method": method,
            **metrics,
        }

        for method, metrics
        in evaluation_results.items()
    ])

    metrics_table.to_csv(
        run_dir / "comparative_calibration_metrics.csv",
        index=False,
        float_format="%.17g",
    )

    # -------------------------------------------------
    # Save reliability bins
    # -------------------------------------------------

    reliability_results = {
        method: reliability_bins(
            y_eval,
            probabilities,
        )

        for method, probabilities
        in eval_probabilities.items()
    }

    # -------------------------------------------------
    # Final report
    # -------------------------------------------------

    report = {
        "status": "exploratory",

        "source_split": "validation",

        "split_seed": int(
            split_information["split_seed"]
        ),

        "fit_samples": int(len(y_fit)),

        "evaluation_samples": int(len(y_eval)),

        "temperature": temperature,

        "platt_parameters":
            platt_parameters,

        "fit_results":
            fit_results,

        "evaluation_results":
            evaluation_results,

        "improvements":
            improvements,

        "best_by_metric":
            best_by_metric,

        "reliability_bins":
            reliability_results,

        "original_partition_reused": True,

        "calibrators_fitted_on_fit_split_only":
            True,

        "checkpoint_selected_on_full_validation":
            True,

        "reconstructed_logits": True,

        "formal_calibration_method_selected": False,

        "independent_external_evaluation": False,

        "model_weights_modified": False,

        "original_threshold_modified": False,

        "test_evaluated": False,

        "reliability_diagram":
            str(diagram_path),
    }

    output_path = (
        run_dir
        / "comparative_calibration.json"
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
# 8. Print results
# =====================================================

def print_report(report):

    print("=" * 76)
    print(
        "Med-AGCNet V2 - Comparative Calibration"
    )
    print("=" * 76)

    print(
        "Fit samples:",
        report["fit_samples"],
    )

    print(
        "Evaluation samples:",
        report["evaluation_samples"],
    )

    print(
        f"Temperature: "
        f"{report['temperature']:.8f}"
    )

    parameters = report["platt_parameters"]

    print(
        f"Platt slope: "
        f"{parameters['slope']:.8f}"
    )

    print(
        f"Platt intercept: "
        f"{parameters['intercept']:.8f}"
    )

    print("-" * 76)

    print(
        f"{'Method':<24}"
        f"{'Brier':>10}"
        f"{'ECE':>10}"
        f"{'NLL':>10}"
        f"{'AUC':>10}"
        f"{'Accuracy':>12}"
    )

    print("-" * 76)

    for method, metrics in (
        report["evaluation_results"].items()
    ):

        print(
            f"{method:<24}"
            f"{metrics['brier_score']:>10.6f}"
            f"{metrics['ece_15_bins']:>10.6f}"
            f"{metrics['negative_log_likelihood']:>10.6f}"
            f"{metrics['roc_auc']:>10.6f}"
            f"{metrics['accuracy_at_0_5']:>12.6f}"
        )

    print("-" * 76)

    print("Descriptive best methods:")

    for metric, method in (
        report["best_by_metric"].items()
    ):

        print(
            f"{metric}: {method}"
        )

    print("-" * 76)

    print("Original partition reused: True")
    print("Model weights modified: False")
    print("Original threshold modified: False")
    print("Formal calibration method selected: False")
    print("Test evaluated: False")

    print(
        "Reliability diagram:",
        report["reliability_diagram"],
    )

    print(
        "Comparative calibration completed"
    )

    print("=" * 76)


# =====================================================
# 9. Command line interface
# =====================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Med-AGCNet V2 "
            "Comparative Calibration"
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

    args = parser.parse_args()

    report = run_comparative_calibration(
        args.run_dir
    )

    print_report(report)


if __name__ == "__main__":

    main()
