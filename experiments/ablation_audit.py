
from __future__ import annotations

import hashlib
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from evaluation.metrics import compute_metrics, optimize_threshold


OUTPUT_ROOT = Path("outputs/pilot")
REPORT_ROOT = Path("outputs/analysis/ablation_audit")


RUNS = {
    "A00": ("simple_cnn", "b01_simple_cnn_full", 1174434),
    "A01": ("ablation_a01", "a01_local_only_full", 395394),
    "A02": ("ablation_a02", "a02_without_local_full", 565526),
    "A03": ("ablation_a03", "a03_without_large_rf_full", 534038),
    "A04": ("ablation_a04", "a04_without_global_full", 525962),
    "A05": ("ablation_a05", "a05_mean_fusion_full", 477006),
    "A06": ("ablation_a06", "a06_sigmoid_fusion_full", 609126),
    "A07": ("ablation_a07", "a07_softmax_fusion_full", 609126),
    "A08": ("ablation_a08", "a08_without_pairwise_full", 522086),
    "A09": ("ablation_a09", "a09_parameter_matched_full", 571286),
    "A10": ("ablation_a10", "a10_without_cosine_full", 571286),
    "A11": (
        "ablation_a11",
        "a11_without_absolute_difference_full",
        571286,
    ),
    "A12": (
        "ablation_a12",
        "a12_without_hadamard_full",
        571286,
    ),
    "A13": ("med_agcnet_v2", "v2_full_pilot", 571286),
}


PROTOCOL = {
    "dataset_name": "pneumoniamnist",
    "seed": 42,
    "image_size": 64,
    "batch_size": 32,
    "epochs": 50,
    "num_classes": 2,
    "in_channels": 1,
    "num_workers": 0,
    "learning_rate": 1e-4,
    "weight_decay": 1e-4,
    "min_learning_rate": 1e-6,
    "dropout": 0.2,
    "optimizer": "adamw",
    "scheduler": "cosine_annealing",
    "loss_function": "cross_entropy",
    "weighted_loss": False,
    "monitor_metric": "roc_auc",
    "monitor_mode": "max",
    "early_stopping": True,
    "patience": 10,
    "min_delta": 0.0,
    "threshold_objective": "balanced_accuracy",
    "deterministic": True,
    "device": "cpu",
    "cpu_threads": 4,
    "run_type": "pilot",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path, data):
    with Path(path).open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )


def close(a, b):
    return math.isclose(
        float(a),
        float(b),
        rel_tol=1e-9,
        abs_tol=1e-12,
    )


def sha256_file(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def resolve_run_directory(root, model_name, experiment_name):
    root = Path(root)

    expected = root / experiment_name / "seed_42"

    if expected.is_dir():
        return expected

    candidates = []

    for path in root.glob("*/seed_42/training_summary.json"):
        summary = load_json(path)

        if (
            summary.get("model") == model_name
            and summary.get("seed") == 42
        ):
            candidates.append(path.parent)

    require(
        len(candidates) == 1,
        f"Cannot uniquely resolve {model_name}: {candidates}",
    )

    return candidates[0]


def audit_protocol(config, summary, model_name, parameters):
    require(
        config.get("model_name") == model_name,
        "Config model mismatch",
    )

    require(
        summary.get("model") == model_name,
        "Summary model mismatch",
    )

    for key, expected in PROTOCOL.items():
        require(
            key in config,
            f"Missing protocol field: {key}",
        )

        actual = config[key]

        if isinstance(expected, bool):
            valid = actual is expected
        elif isinstance(expected, float):
            valid = close(actual, expected)
        else:
            valid = actual == expected

        require(
            valid,
            f"Protocol mismatch: {key}: "
            f"{actual} != {expected}",
        )

    require(
        summary["parameters"] == parameters,
        "Parameter count mismatch",
    )

    for key, expected in {
        "dataset": "pneumoniamnist",
        "run_type": "pilot",
        "seed": 42,
        "image_size": 64,
        "device": "cpu",
    }.items():
        require(
            summary.get(key) == expected,
            f"Summary mismatch: {key}",
        )

    require(
        summary.get("test_evaluated") is False,
        "Test set evaluated or status missing",
    )

    warnings = []

    if "pretrained" in summary:
        require(
            summary["pretrained"] is False,
            "Unexpected pretrained weights",
        )
    else:
        warnings.append("Missing pretrained metadata")

    return warnings


def audit_history(history, summary, config):
    required_columns = [
        "epoch",
        "train_loss",
        "train_accuracy",
        "train_roc_auc",
        "val_loss",
        "val_accuracy",
        "val_roc_auc",
        "learning_rate",
        "duration_seconds",
    ]

    require(
        set(required_columns).issubset(history.columns),
        "Missing history columns",
    )

    require(
        np.isfinite(
            history[required_columns].to_numpy(dtype=float)
        ).all(),
        "Non-finite history values",
    )

    completed = int(summary["epochs_completed"])

    require(
        len(history) == completed,
        "History length mismatch",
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

    for key in [
        "train_accuracy",
        "train_roc_auc",
        "val_accuracy",
        "val_roc_auc",
    ]:
        values = history[key].to_numpy()

        require(
            ((values >= 0) & (values <= 1)).all(),
            f"Invalid history metric: {key}",
        )

    for key in [
        "train_loss",
        "val_loss",
        "duration_seconds",
    ]:
        require(
            (history[key] >= 0).all(),
            f"Negative history value: {key}",
        )

    scores = history["val_roc_auc"].to_numpy()

    best_index = int(np.argmax(scores))
    best_epoch = best_index + 1

    require(
        best_epoch == summary["best_epoch"],
        "Best epoch mismatch",
    )

    require(
        close(
            scores[best_index],
            summary["best_validation_roc_auc"],
        ),
        "Best ROC-AUC mismatch",
    )

    patience = int(config["patience"])

    best_score = -math.inf
    counter = 0
    stop_epoch = None

    for epoch, score in enumerate(scores, start=1):
        if score > best_score:
            best_score = score
            counter = 0
        else:
            counter += 1

        if counter >= patience:
            stop_epoch = epoch
            break

    if summary["stopped_early"]:
        require(
            stop_epoch == completed,
            "Early stopping mismatch",
        )
    else:
        require(
            stop_epoch is None
            and completed == config["epochs"],
            "Unexpected training termination",
        )

    expected_lr = (
        config["min_learning_rate"]
        + 0.5
        * (
            config["learning_rate"]
            - config["min_learning_rate"]
        )
        * (
            1
            + np.cos(
                np.pi
                * np.arange(completed)
                / config["epochs"]
            )
        )
    )

    require(
        np.allclose(
            history["learning_rate"].to_numpy(),
            expected_lr,
            rtol=1e-8,
            atol=1e-12,
        ),
        "Learning-rate schedule mismatch",
    )

    duration = float(summary["total_duration_seconds"])

    require(
        math.isfinite(duration) and duration > 0,
        "Invalid training duration",
    )

    require(
        duration + 1e-6
        >= float(history["duration_seconds"].sum()),
        "Total duration smaller than epoch duration sum",
    )

    return {
        "best_epoch": best_epoch,
        "completed_epochs": completed,
        "best_validation_roc_auc": float(scores[best_index]),
        "minimum_validation_loss": float(
            history["val_loss"].min()
        ),
        "minimum_validation_loss_epoch": int(
            history.loc[
                history["val_loss"].idxmin(), "epoch"
            ]
        ),
        "final_training_loss": float(
            history["train_loss"].iloc[-1]
        ),
        "final_training_accuracy": float(
            history["train_accuracy"].iloc[-1]
        ),
        "default_accuracy_at_best_epoch": float(
            history["val_accuracy"].iloc[best_index]
        ),
    }


def audit_predictions(predictions, saved_metrics, summary):
    required_columns = {
        "sample_index",
        "true_label",
        "positive_probability",
        "predicted_label",
    }

    require(
        required_columns.issubset(predictions.columns),
        "Missing prediction columns",
    )

    require(
        len(predictions) == 524,
        "Invalid validation sample count",
    )

    require(
        np.array_equal(
            predictions["sample_index"].to_numpy(),
            np.arange(524),
        ),
        "Invalid validation sample indices",
    )

    labels = predictions["true_label"].to_numpy()

    probabilities = predictions[
        "positive_probability"
    ].to_numpy(dtype=np.float64)

    predicted = predictions["predicted_label"].to_numpy()

    require(
        np.isin(labels, [0, 1]).all(),
        "Invalid true labels",
    )

    require(
        np.isin(predicted, [0, 1]).all(),
        "Invalid predicted labels",
    )

    labels = labels.astype(int)
    predicted = predicted.astype(int)

    require(
        int((labels == 0).sum()) == 135,
        "Normal class count mismatch",
    )

    require(
        int((labels == 1).sum()) == 389,
        "Pneumonia class count mismatch",
    )

    require(
        np.isfinite(probabilities).all(),
        "Non-finite probabilities",
    )

    require(
        ((probabilities >= 0) & (probabilities <= 1)).all(),
        "Probability outside [0, 1]",
    )

    threshold = float(summary["decision_threshold"])

    require(
        0 <= threshold <= 1,
        "Invalid decision threshold",
    )

    require(
        close(threshold, saved_metrics["threshold"]),
        "Saved threshold mismatch",
    )

    calculated_predictions = (
        probabilities >= threshold
    ).astype(int)

    require(
        np.array_equal(
            predicted,
            calculated_predictions,
        ),
        "Predicted labels do not match threshold",
    )

    calculated_metrics = compute_metrics(
        labels,
        probabilities,
        threshold=threshold,
    )

    require(
        set(calculated_metrics).issubset(saved_metrics),
        "Missing saved validation metrics",
    )

    for key, value in calculated_metrics.items():
        saved_value = saved_metrics[key]

        if key == "confusion_matrix":
            valid = np.array_equal(value, saved_value)
        elif isinstance(value, (int, np.integer)):
            valid = value == saved_value
        else:
            valid = close(value, saved_value)

        require(valid, f"Metric mismatch: {key}")

    optimized = optimize_threshold(
        labels,
        probabilities,
    )

    require(
        close(optimized["threshold"], threshold),
        "Optimal threshold mismatch",
    )

    require(
        close(
            calculated_metrics["roc_auc"],
            summary["best_validation_roc_auc"],
        ),
        "Prediction ROC-AUC mismatch",
    )

    require(
        close(
            optimized["balanced_accuracy"],
            calculated_metrics["balanced_accuracy"],
        ),
        "Optimal balanced accuracy mismatch",
    )

    return labels, probabilities, predicted


def audit_checkpoints(run_directory):
    paths = sorted(
        path
        for path in Path(run_directory).rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".pt", ".pth", ".ckpt"}
    )

    require(
        len(paths) >= 2,
        "Insufficient checkpoint files",
    )

    best_paths = [
        path for path in paths
        if "best" in path.stem.lower()
    ]

    last_paths = [
        path for path in paths
        if "last" in path.stem.lower()
    ]

    require(
        len(best_paths) == 1,
        f"Expected one best checkpoint: {best_paths}",
    )

    require(
        len(last_paths) == 1,
        f"Expected one last checkpoint: {last_paths}",
    )

    records = []

    for path in paths:
        require(
            path.stat().st_size > 0,
            f"Empty checkpoint: {path}",
        )

        records.append({
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })

    return records


def audit_run(ablation_id, root):
    model_name, experiment_name, parameters = RUNS[
        ablation_id
    ]

    directory = resolve_run_directory(
        root,
        model_name,
        experiment_name,
    )

    config = load_json(directory / "config.json")
    summary = load_json(
        directory / "training_summary.json"
    )

    metrics = load_json(
        directory / "validation_metrics.json"
    )

    threshold_data = load_json(
        directory / "threshold.json"
    )

    history = pd.read_csv(
        directory / "history.csv",
        float_precision="round_trip",
    )

    predictions = pd.read_csv(
        directory / "validation_predictions.csv",
        float_precision="round_trip",
    )

    warnings = audit_protocol(
        config,
        summary,
        model_name,
        parameters,
    )

    if "source_split" in threshold_data:
        require(
            threshold_data["source_split"] == "validation",
            "Threshold was not selected on validation",
        )
    else:
        warnings.append(
            "Missing threshold source_split metadata"
        )

    if "test_evaluated" in threshold_data:
        require(
            threshold_data["test_evaluated"] is False,
            "Threshold metadata indicates test evaluation",
        )

    for key in ["threshold", "decision_threshold"]:
        if key in threshold_data:
            require(
                close(
                    threshold_data[key],
                    summary["decision_threshold"],
                ),
                f"Threshold file mismatch: {key}",
            )

    require(
        "threshold" in threshold_data
        or "decision_threshold" in threshold_data,
        "Missing threshold value",
    )

    history_result = audit_history(
        history,
        summary,
        config,
    )

    labels, probabilities, predicted = audit_predictions(
        predictions,
        metrics,
        summary,
    )

    checkpoints = audit_checkpoints(directory)

    record = {
        "ablation_id": ablation_id,
        "model": model_name,
        "status": "PASSED",
        "directory": str(directory),
        "parameters": parameters,
        "accuracy": float(metrics["accuracy"]),
        "balanced_accuracy": float(
            metrics["balanced_accuracy"]
        ),
        "precision": float(metrics["precision"]),
        "sensitivity": float(metrics["sensitivity"]),
        "specificity": float(metrics["specificity"]),
        "f1": float(metrics["f1"]),
        "weighted_f1": float(metrics["weighted_f1"]),
        "roc_auc": float(metrics["roc_auc"]),
        "pr_auc": float(metrics["pr_auc"]),
        "average_precision": float(
            metrics["average_precision"]
        ),
        "mcc": float(metrics["mcc"]),
        "threshold": float(metrics["threshold"]),
        "tn": int(metrics["tn"]),
        "fp": int(metrics["fp"]),
        "fn": int(metrics["fn"]),
        "tp": int(metrics["tp"]),
        "duration_seconds": float(
            summary["total_duration_seconds"]
        ),
        "test_evaluated": False,
        "warnings": warnings,
        "history": history_result,
        "checkpoints": checkpoints,
    }

    return record, labels, probabilities, predicted


def compare_predictions(
    first_id,
    second_id,
    first_probabilities,
    second_probabilities,
    first_predictions,
    second_predictions,
):
    differences = np.abs(
        first_probabilities - second_probabilities
    )

    if (
        np.std(first_probabilities) == 0
        or np.std(second_probabilities) == 0
    ):
        rank_correlation = None
    else:
        value = float(
            spearmanr(
                first_probabilities,
                second_probabilities,
            ).statistic
        )

        rank_correlation = (
            value if math.isfinite(value) else None
        )

    return {
        "first_model": first_id,
        "second_model": second_id,
        "identical_probabilities": bool(
            np.array_equal(
                first_probabilities,
                second_probabilities,
            )
        ),
        "identical_predictions": bool(
            np.array_equal(
                first_predictions,
                second_predictions,
            )
        ),
        "prediction_disagreements": int(
            np.sum(
                first_predictions != second_predictions
            )
        ),
        "mean_absolute_probability_difference": float(
            differences.mean()
        ),
        "maximum_probability_difference": float(
            differences.max()
        ),
        "spearman_rank_correlation": rank_correlation,
    }


def run_audit(
    root=OUTPUT_ROOT,
    report_root=REPORT_ROOT,
):
    root = Path(root)
    report_root = Path(report_root)

    report_root.mkdir(parents=True, exist_ok=True)

    results = []
    prediction_data = {}
    reference_labels = None
    checkpoint_owners = {}

    for ablation_id in RUNS:
        try:
            record, labels, probabilities, predicted = (
                audit_run(ablation_id, root)
            )

            if reference_labels is None:
                reference_labels = labels.copy()

            require(
                np.array_equal(
                    labels,
                    reference_labels,
                ),
                "Validation label order mismatch",
            )

            results.append(record)

            prediction_data[ablation_id] = (
                probabilities,
                predicted,
            )

            for checkpoint in record["checkpoints"]:
                checkpoint_owners.setdefault(
                    checkpoint["sha256"], []
                ).append({
                    "ablation_id": ablation_id,
                    "path": checkpoint["path"],
                })

            print(
                f"{ablation_id} | PASSED | "
                f"ACC={record['accuracy']:.8f} | "
                f"AUC={record['roc_auc']:.8f}"
            )

        except Exception as error:
            results.append({
                "ablation_id": ablation_id,
                "status": "FAILED",
                "error": str(error),
            })

            print(
                f"{ablation_id} | FAILED | {error}"
            )

    comparisons = []

    for first_id, second_id in combinations(
        prediction_data, 2
    ):
        first_prob, first_pred = prediction_data[first_id]
        second_prob, second_pred = prediction_data[second_id]

        comparisons.append(
            compare_predictions(
                first_id,
                second_id,
                first_prob,
                second_prob,
                first_pred,
                second_pred,
            )
        )

    duplicate_checkpoints = []

    for digest, owners in checkpoint_owners.items():
        distinct_models = {
            owner["ablation_id"]
            for owner in owners
        }

        if len(distinct_models) > 1:
            duplicate_checkpoints.append({
                "sha256": digest,
                "owners": owners,
            })

    identical_probability_pairs = [
        {
            "first_model": row["first_model"],
            "second_model": row["second_model"],
        }
        for row in comparisons
        if row["identical_probabilities"]
    ]

    passed = sum(
        row["status"] == "PASSED"
        for row in results
    )

    failed = len(results) - passed

    overall_status = (
        "FAILED"
        if failed
        else "REVIEW_REQUIRED"
        if duplicate_checkpoints
        or identical_probability_pairs
        else "PASSED"
    )

    report = {
        "status": overall_status,
        "total_experiments": len(RUNS),
        "passed": passed,
        "failed": failed,
        "pairwise_comparisons": len(comparisons),
        "duplicate_checkpoints_across_models": (
            duplicate_checkpoints
        ),
        "identical_probability_pairs": (
            identical_probability_pairs
        ),
        "test_predictions_generated_by_audit": False,
        "limitations": [
            "Single-seed pilot results only",
            "Validation sample identities not verified",
            "Checkpoint hashes do not verify model contents",
            "Checkpoint inference not performed",
            "Data leakage not independently verified",
            "Matching aggregate metrics do not imply "
            "identical predictions",
        ],
        "experiments": results,
    }

    save_json(
        report_root / "ablation_audit.json",
        report,
    )

    flat_results = [
        {
            key: value
            for key, value in row.items()
            if key not in {
                "history",
                "checkpoints",
                "warnings",
            }
        }
        for row in results
    ]

    pd.DataFrame(flat_results).to_csv(
        report_root / "ablation_results.csv",
        index=False,
    )

    pd.DataFrame(comparisons).to_csv(
        report_root / "prediction_comparisons.csv",
        index=False,
    )

    print("\n" + "=" * 72)
    print("ABLATION AUDIT COMPLETED")
    print("=" * 72)
    print(f"Status: {overall_status}")
    print(f"Experiments: {len(RUNS)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Pairwise comparisons: {len(comparisons)}")
    print(
        "Duplicate checkpoints across models: "
        f"{len(duplicate_checkpoints)}"
    )
    print(
        "Identical probability pairs: "
        f"{len(identical_probability_pairs)}"
    )
    print("Test inference performed: False")
    print(f"Reports saved in: {report_root}")
    print("=" * 72)

    return report


if __name__ == "__main__":
    result = run_audit()

    raise SystemExit(
        0 if result["status"] == "PASSED" else 1
    )
