
from __future__ import annotations

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    matthews_corrcoef,
    confusion_matrix,
    auc,
)


def validate_inputs(y_true, y_prob):

    y_true = np.asarray(y_true)
    y_prob = np.asarray(
        y_prob, dtype=np.float64
    )

    if y_true.ndim != 1 or y_prob.ndim != 1:
        raise ValueError("Expected 1D arrays")

    if len(y_true) != len(y_prob):
        raise ValueError("Input lengths must match")

    if len(y_true) == 0:
        raise ValueError("Empty inputs")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Invalid binary labels")

    if not np.isfinite(y_prob).all():
        raise ValueError("Non-finite probabilities")

    if np.any(y_prob < 0) or np.any(y_prob > 1):
        raise ValueError("Invalid probability range")

    if len(np.unique(y_true)) != 2:
        raise ValueError("Both classes are required")

    return y_true.astype(np.int64), y_prob


def compute_metrics(
    y_true,
    y_prob,
    threshold: float = 0.5,
) -> dict:

    y_true, y_prob = validate_inputs(
        y_true, y_prob
    )

    if not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")

    # Convert probabilities to class predictions
    y_pred = (
        y_prob >= threshold
    ).astype(np.int64)

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)

    # Precision-Recall curve
    precision_curve, recall_curve, _ = (
        precision_recall_curve(
            y_true, y_prob
        )
    )

    pr_auc = auc(
        recall_curve,
        precision_curve,
    )

    return {
        "threshold": float(threshold),

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true, y_pred
            )
        ),

        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "sensitivity": float(sensitivity),

        "specificity": float(specificity),

        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0,
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_true, y_prob
            )
        ),

        "pr_auc": float(pr_auc),

        "average_precision": float(
            average_precision_score(
                y_true, y_prob
            )
        ),

        "mcc": float(
            matthews_corrcoef(
                y_true, y_pred
            )
        ),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),

        "confusion_matrix": cm.tolist(),
    }


def optimize_threshold(
    y_true,
    y_prob,
) -> dict:

    y_true, y_prob = validate_inputs(
        y_true, y_prob
    )

    # Candidate decision thresholds
    candidates = np.unique(
        np.concatenate([
            y_prob,
            [0.0, 0.5, 1.0],
        ])
    )

    best_threshold = 0.5
    best_score = -1.0

    for threshold in candidates:

        y_pred = (
            y_prob >= threshold
        ).astype(np.int64)

        score = balanced_accuracy_score(
            y_true, y_pred
        )

        if score > best_score + 1e-12:

            best_score = score
            best_threshold = threshold

        elif abs(score - best_score) <= 1e-12:

            # Prefer thresholds closer to 0.5
            if abs(threshold - 0.5) < abs(
                best_threshold - 0.5
            ):

                best_threshold = threshold

    return {
        "threshold": float(best_threshold),
        "balanced_accuracy": float(best_score),
        "objective": "balanced_accuracy",
    }
