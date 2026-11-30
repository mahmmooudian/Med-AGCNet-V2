
from __future__ import annotations

import argparse
import json
import math

from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.metrics import (
    compute_metrics,
    optimize_threshold,
)

from models.registry import (
    REFERENCE_PARAMETER_COUNTS,
    MODEL_DISPLAY_NAMES,
)


# =====================================================
# 1. Experiment configuration
# =====================================================

ROOT = Path("outputs/pilot")

REPORT_DIR = Path(
    "outputs/analysis/baseline_audit"
)

RUNS = {
    "simple_cnn": "b01_simple_cnn_full",
    "resnet18": "b02_resnet18_full",
    "efficientnet_b0": "b03_efficientnet_b0_full",
    "cbam_cnn": "b04_cbam_cnn_full",
    "gcnet_cnn": "b05_gcnet_cnn_full",
    "sknet_cnn": "b06_sknet_cnn_full",
    "aff_cnn": "b07_aff_cnn_full",
    "med_agcnet_v2": "v2_full_pilot",
}

PROTOCOL_FIELDS = (
    "dataset_name",
    "data_root",
    "image_size",
    "num_classes",
    "in_channels",
    "dropout",
    "batch_size",
    "num_workers",
    "epochs",
    "learning_rate",
    "min_learning_rate",
    "weight_decay",
    "optimizer",
    "scheduler",
    "loss_function",
    "weighted_loss",
    "monitor_metric",
    "monitor_mode",
    "early_stopping",
    "patience",
    "min_delta",
    "threshold_objective",
    "seed",
    "deterministic",
    "device",
    "cpu_threads",
    "run_type",
)

METRIC_FIELDS = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "sensitivity",
    "specificity",
    "f1",
    "weighted_f1",
    "roc_auc",
    "pr_auc",
    "average_precision",
    "mcc",
)

CONFUSION_FIELDS = (
    "tn",
    "fp",
    "fn",
    "tp",
)


# =====================================================
# 2. Validation utilities
# =====================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


def load_json(path):

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_json(path, data):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            data,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def check_close(actual, expected, name):

    require(
        math.isclose(
            float(actual),
            float(expected),
            rel_tol=1e-9,
            abs_tol=1e-12,
        ),
        (
            f"{name} mismatch: "
            f"actual={actual}, expected={expected}"
        ),
    )


# =====================================================
# 3. Protocol consistency
# =====================================================

def validate_protocol(config, reference):

    for field in PROTOCOL_FIELDS:

        require(
            field in config,
            f"Missing protocol field: {field}",
        )

        require(
            field in reference,
            f"Missing reference field: {field}",
        )

        require(
            config[field] == reference[field],
            (
                f"Protocol mismatch: {field}: "
                f"{config[field]!r} != "
                f"{reference[field]!r}"
            ),
        )


# =====================================================
# 4. Validation prediction audit
# =====================================================

def audit_predictions(
    predictions,
    saved_metrics,
    threshold,
):

    required_columns = {
        "sample_index",
        "true_label",
        "positive_probability",
        "predicted_label",
    }

    require(
        required_columns.issubset(
            predictions.columns
        ),
        "Missing prediction columns",
    )

    require(
        len(predictions) == 524,
        "Expected 524 validation samples",
    )

    indices = predictions[
        "sample_index"
    ].to_numpy()

    require(
        np.array_equal(
            indices,
            np.arange(len(predictions)),
        ),
        "Invalid sample indices",
    )

    labels = predictions[
        "true_label"
    ].to_numpy()

    probabilities = predictions[
        "positive_probability"
    ].to_numpy(dtype=np.float64)

    predicted_labels = predictions[
        "predicted_label"
    ].to_numpy()

    require(
        np.isin(labels, [0, 1]).all(),
        "Invalid true labels",
    )

    require(
        int(np.sum(labels == 0)) == 135,
        "Unexpected normal sample count",
    )

    require(
        int(np.sum(labels == 1)) == 389,
        "Unexpected pneumonia sample count",
    )

    require(
        np.isfinite(probabilities).all(),
        "Non-finite probabilities",
    )

    require(
        (
            (probabilities >= 0)
            & (probabilities <= 1)
        ).all(),
        "Probabilities outside [0, 1]",
    )

    require(
        0 <= threshold <= 1,
        "Invalid threshold",
    )

    require(
        np.array_equal(
            predicted_labels,
            (probabilities >= threshold).astype(int),
        ),
        "Saved prediction labels mismatch",
    )

    # Recalculate all classification metrics.

    recomputed = compute_metrics(
        labels,
        probabilities,
        threshold=threshold,
    )

    for metric in METRIC_FIELDS:

        check_close(
            saved_metrics[metric],
            recomputed[metric],
            metric,
        )

    for metric in CONFUSION_FIELDS:

        require(
            saved_metrics[metric]
            == recomputed[metric],
            f"Confusion count mismatch: {metric}",
        )

    require(
        saved_metrics["confusion_matrix"]
        == recomputed["confusion_matrix"],
        "Confusion matrix mismatch",
    )

    # Verify threshold optimization.

    optimal = optimize_threshold(
        labels,
        probabilities,
    )

    check_close(
        threshold,
        optimal["threshold"],
        "Optimized threshold",
    )

    check_close(
        recomputed["balanced_accuracy"],
        optimal["balanced_accuracy"],
        "Optimized balanced accuracy",
    )

    return labels, recomputed


# =====================================================
# 5. Training history audit
# =====================================================

def audit_history(history, summary, config):

    required_columns = {
        "epoch",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "val_roc_auc",
        "duration_seconds",
    }

    require(
        required_columns.issubset(
            history.columns
        ),
        "Missing history columns",
    )

    completed = int(
        summary["epochs_completed"]
    )

    require(
        len(history) == completed,
        "Completed epoch count mismatch",
    )

    require(
        1 <= completed <= config["epochs"],
        "Invalid completed epoch count",
    )

    require(
        np.array_equal(
            history["epoch"].to_numpy(),
            np.arange(1, completed + 1),
        ),
        "Invalid epoch sequence",
    )

    auc_values = history[
        "val_roc_auc"
    ].to_numpy(dtype=np.float64)

    require(
        np.isfinite(auc_values).all(),
        "Invalid validation ROC-AUC history",
    )

    require(
        (
            (auc_values >= 0)
            & (auc_values <= 1)
        ).all(),
        "ROC-AUC outside [0, 1]",
    )

    # np.argmax selects the first maximum.
    # This matches strict improvement checkpointing.

    best_index = int(
        np.argmax(auc_values)
    )

    best_epoch = int(
        history.iloc[best_index]["epoch"]
    )

    require(
        best_epoch == summary["best_epoch"],
        "Best epoch mismatch",
    )

    check_close(
        auc_values[best_index],
        summary["best_validation_roc_auc"],
        "Best validation ROC-AUC",
    )

    durations = history[
        "duration_seconds"
    ].to_numpy(dtype=np.float64)

    require(
        np.isfinite(durations).all()
        and (durations > 0).all(),
        "Invalid epoch durations",
    )

    if summary["stopped_early"]:

        require(
            config["early_stopping"] is True,
            "Unexpected early stopping",
        )

        # Applicable to the current zero-delta protocol.

        if config["min_delta"] == 0:

            require(
                completed - best_epoch
                == config["patience"],
                "Early stopping patience mismatch",
            )

    else:

        require(
            completed == config["epochs"],
            "Unexpected incomplete training",
        )

    total_duration = float(
        summary["total_duration_seconds"]
    )

    require(
        math.isfinite(total_duration)
        and total_duration > 0,
        "Invalid total duration",
    )

    return {
        "best_epoch": best_epoch,
        "epochs_completed": completed,
        "mean_epoch_seconds": float(
            durations.mean()
        ),
        "median_epoch_seconds": float(
            np.median(durations)
        ),
        "min_epoch_seconds": float(
            durations.min()
        ),
        "max_epoch_seconds": float(
            durations.max()
        ),
    }


# =====================================================
# 6. Audit one experiment
# =====================================================

def audit_run(
    model_name,
    run_dir,
    reference_config=None,
):

    run_dir = Path(run_dir)

    config = load_json(
        run_dir / "config.json"
    )

    summary = load_json(
        run_dir / "training_summary.json"
    )

    saved_metrics = load_json(
        run_dir / "validation_metrics.json"
    )

    threshold_data = load_json(
        run_dir / "threshold.json"
    )

    predictions = pd.read_csv(
        run_dir / "validation_predictions.csv",
        engine="c",
        float_precision="round_trip",
    )

    history = pd.read_csv(
        run_dir / "history.csv",
        engine="c",
        float_precision="round_trip",
    )

    require(
        config["model_name"] == model_name,
        "Configuration model mismatch",
    )

    require(
        summary["model"] == model_name,
        "Summary model mismatch",
    )

    require(
        summary["test_evaluated"] is False,
        "Test evaluation detected",
    )

    if "test_evaluated" in threshold_data:

        require(
            threshold_data["test_evaluated"] is False,
            "Test evaluation in threshold metadata",
        )

    if "source_split" in threshold_data:

        require(
            threshold_data["source_split"]
            == "validation",
            "Invalid threshold source split",
        )

    if "pretrained" in summary:

        require(
            summary["pretrained"] is False,
            "Unexpected pretrained weights",
        )

    require(
        summary["parameters"]
        == REFERENCE_PARAMETER_COUNTS[model_name],
        "Trainable parameter count mismatch",
    )

    for summary_key, config_key in (
        ("dataset", "dataset_name"),
        ("image_size", "image_size"),
        ("seed", "seed"),
        ("device", "device"),
        ("run_type", "run_type"),
    ):

        require(
            summary[summary_key]
            == config[config_key],
            f"Summary mismatch: {summary_key}",
        )

    require(
        config["seed"] == 42,
        "Expected pilot seed 42",
    )

    require(
        config["image_size"] == 64,
        "Expected image size 64",
    )

    require(
        config["run_type"] == "pilot",
        "Expected pilot experiment",
    )

    if reference_config is not None:

        validate_protocol(
            config,
            reference_config,
        )

    threshold = float(
        summary["decision_threshold"]
    )

    check_close(
        threshold,
        threshold_data["threshold"],
        "Threshold metadata",
    )

    check_close(
        threshold,
        saved_metrics["threshold"],
        "Metrics threshold",
    )

    labels, recomputed = audit_predictions(
        predictions,
        saved_metrics,
        threshold,
    )

    check_close(
        recomputed["roc_auc"],
        summary["best_validation_roc_auc"],
        "Final validation ROC-AUC",
    )

    history_info = audit_history(
        history,
        summary,
        config,
    )

    checkpoints = [
        path
        for path in run_dir.rglob("*")
        if path.is_file()
        and path.suffix in (
            ".pt",
            ".pth",
            ".ckpt",
        )
    ]

    require(
        len(checkpoints) >= 2,
        "Missing checkpoint files",
    )

    row = {
        "model": model_name,
        "display_name": MODEL_DISPLAY_NAMES[model_name],
        "parameters": int(summary["parameters"]),
        "seed": int(summary["seed"]),
        "image_size": int(summary["image_size"]),
        "threshold": threshold,
        "validation_samples": len(labels),
        **{
            metric: float(recomputed[metric])
            for metric in METRIC_FIELDS
        },
        **{
            metric: int(recomputed[metric])
            for metric in CONFUSION_FIELDS
        },
        **history_info,
        "total_duration_seconds": float(
            summary["total_duration_seconds"]
        ),
        "stopped_early": bool(
            summary["stopped_early"]
        ),
        "pretrained_recorded": summary.get(
            "pretrained"
        ),
        "test_evaluated": False,
        "checkpoint_files": len(checkpoints),
        "audit_status": "PASSED",
        "run_directory": str(run_dir),
    }

    return row, labels, config


# =====================================================
# 7. Pareto frontier
# =====================================================

def pareto_frontier(data, metric):

    frontier = []

    for row in data:

        dominated = any(
            other["parameters"] <= row["parameters"]
            and other[metric] >= row[metric]
            and (
                other["parameters"] < row["parameters"]
                or other[metric] > row[metric]
            )
            for other in data
        )

        if not dominated:
            frontier.append(row["model"])

    return frontier


# =====================================================
# 8. Audit all baseline experiments
# =====================================================

def run_audit(
    root=ROOT,
    report_dir=REPORT_DIR,
):

    root = Path(root)
    report_dir = Path(report_dir)

    rows = []

    reference_labels = None

    reference_config = load_json(
        root
        / RUNS["med_agcnet_v2"]
        / "seed_42"
        / "config.json"
    )

    print("=" * 76)
    print("Med-AGCNet V2 - Baseline Results Audit")
    print("=" * 76)

    for model_name, experiment_name in RUNS.items():

        run_dir = (
            root
            / experiment_name
            / "seed_42"
        )

        row, labels, _ = audit_run(
            model_name=model_name,
            run_dir=run_dir,
            reference_config=reference_config,
        )

        if reference_labels is None:

            reference_labels = labels.copy()

        else:

            require(
                np.array_equal(
                    labels,
                    reference_labels,
                ),
                (
                    "Validation label order mismatch: "
                    f"{model_name}"
                ),
            )

        rows.append(row)

        print(
            f"{model_name:<24} PASSED"
        )

    # ---------------------------------------------
    # Generate aggregate results
    # ---------------------------------------------

    table = pd.DataFrame(rows)

    table["accuracy_rank"] = (
        table["accuracy"]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    table["roc_auc_rank"] = (
        table["roc_auc"]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    table["parameter_rank"] = (
        table["parameters"]
        .rank(
            method="min",
            ascending=True,
        )
        .astype(int)
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    table.to_csv(
        report_dir / "baseline_results.csv",
        index=False,
        encoding="utf-8",
    )

    ranked = table.sort_values(
        "roc_auc",
        ascending=False,
    )

    ranked.to_csv(
        report_dir / "baseline_rankings.csv",
        index=False,
        encoding="utf-8",
    )

    report = {
        "audit_status": "PASSED",
        "total_models": len(rows),
        "validated_models": len(rows),
        "dataset": "pneumoniamnist",
        "image_size": 64,
        "seed": 42,
        "validation_samples": len(reference_labels),
        "protocol_matches": True,
        "validation_label_order_matches": True,
        "checkpoint_files_present": True,
        "checkpoint_contents_verified": False,
        "test_evaluated": False,
        "formal_experiment": False,
        "reference_protocol": {
            field: reference_config[field]
            for field in PROTOCOL_FIELDS
        },
        "pareto_frontier": {
            "accuracy": pareto_frontier(
                rows,
                "accuracy",
            ),
            "balanced_accuracy": pareto_frontier(
                rows,
                "balanced_accuracy",
            ),
            "roc_auc": pareto_frontier(
                rows,
                "roc_auc",
            ),
        },
        "models": rows,
    }

    save_json(
        report_dir / "baseline_audit.json",
        report,
    )

    print("-" * 76)

    print(
        ranked[
            [
                "model",
                "parameters",
                "accuracy",
                "balanced_accuracy",
                "roc_auc",
                "f1",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.8f}",
        )
    )

    print("-" * 76)

    print(
        "Validated models:",
        len(rows),
        "/",
        len(RUNS),
    )

    print("Protocol consistency: PASSED")
    print("Saved metrics verification: PASSED")
    print("Threshold verification: PASSED")
    print("Validation label order: PASSED")
    print("Reported test evaluation: False")
    print("BASELINE AUDIT: PASSED")
    print("Reports saved in:", report_dir)

    print("=" * 76)

    return report


# =====================================================
# 9. Command line interface
# =====================================================

def main():

    parser = argparse.ArgumentParser(
        description="Audit saved baseline experiments"
    )

    parser.add_argument(
        "--root",
        default=str(ROOT),
    )

    parser.add_argument(
        "--output-dir",
        default=str(REPORT_DIR),
    )

    args = parser.parse_args()

    run_audit(
        root=args.root,
        report_dir=args.output_dir,
    )


if __name__ == "__main__":

    main()
