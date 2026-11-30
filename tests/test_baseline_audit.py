
import numpy as np
import pandas as pd
import pytest

from configs.training_config import TrainingConfig

from evaluation.metrics import (
    compute_metrics,
    optimize_threshold,
)

from experiments.baseline_audit import (
    audit_predictions,
    audit_history,
    validate_protocol,
    pareto_frontier,
)


# =====================================================
# 1. Synthetic validation fixture
# =====================================================

@pytest.fixture
def prediction_fixture():

    generator = np.random.default_rng(42)

    labels = np.concatenate([
        np.zeros(135, dtype=int),
        np.ones(389, dtype=int),
    ])

    probabilities = np.concatenate([
        generator.uniform(0.0, 0.6, 135),
        generator.uniform(0.4, 1.0, 389),
    ])

    threshold = optimize_threshold(
        labels,
        probabilities,
    )["threshold"]

    metrics = compute_metrics(
        labels,
        probabilities,
        threshold=threshold,
    )

    predictions = pd.DataFrame({
        "sample_index": np.arange(524),
        "true_label": labels,
        "positive_probability": probabilities,
        "predicted_label": (
            probabilities >= threshold
        ).astype(int),
    })

    return predictions, metrics, threshold


# =====================================================
# 2. Valid predictions
# =====================================================

def test_valid_predictions(prediction_fixture):

    predictions, metrics, threshold = (
        prediction_fixture
    )

    labels, recomputed = audit_predictions(
        predictions,
        metrics,
        threshold,
    )

    assert len(labels) == 524

    assert recomputed["accuracy"] == pytest.approx(
        metrics["accuracy"]
    )

    assert recomputed["roc_auc"] == pytest.approx(
        metrics["roc_auc"]
    )


# =====================================================
# 3. Detect incorrect saved metrics
# =====================================================

def test_incorrect_metrics(prediction_fixture):

    predictions, metrics, threshold = (
        prediction_fixture
    )

    metrics["accuracy"] = 0.123

    with pytest.raises(
        ValueError,
        match="accuracy mismatch",
    ):

        audit_predictions(
            predictions,
            metrics,
            threshold,
        )


# =====================================================
# 4. Detect incorrect prediction labels
# =====================================================

def test_incorrect_prediction_labels(
    prediction_fixture,
):

    predictions, metrics, threshold = (
        prediction_fixture
    )

    predictions.loc[
        0,
        "predicted_label",
    ] = (
        1
        - predictions.loc[0, "predicted_label"]
    )

    with pytest.raises(
        ValueError,
        match="Saved prediction labels mismatch",
    ):

        audit_predictions(
            predictions,
            metrics,
            threshold,
        )


# =====================================================
# 5. Detect protocol mismatch
# =====================================================

def test_protocol_mismatch():

    reference = TrainingConfig().to_dict()

    config = reference.copy()

    validate_protocol(
        config,
        reference,
    )

    config["learning_rate"] = 0.01

    with pytest.raises(
        ValueError,
        match="Protocol mismatch",
    ):

        validate_protocol(
            config,
            reference,
        )


# =====================================================
# 6. Verify checkpoint selection
# =====================================================

def test_checkpoint_selection():

    config = TrainingConfig(
        epochs=3,
    ).to_dict()

    history = pd.DataFrame({
        "epoch": [1, 2, 3],
        "train_loss": [0.3, 0.2, 0.1],
        "train_accuracy": [0.8, 0.9, 0.95],
        "val_loss": [0.3, 0.1, 0.2],
        "val_accuracy": [0.8, 0.96, 0.94],
        "val_roc_auc": [0.90, 0.99, 0.98],
        "duration_seconds": [10.0, 11.0, 12.0],
    })

    summary = {
        "epochs_completed": 3,
        "best_epoch": 2,
        "best_validation_roc_auc": 0.99,
        "stopped_early": False,
        "total_duration_seconds": 34.0,
    }

    result = audit_history(
        history,
        summary,
        config,
    )

    assert result["best_epoch"] == 2

    assert result[
        "mean_epoch_seconds"
    ] == pytest.approx(11.0)

    summary["best_epoch"] = 3

    with pytest.raises(
        ValueError,
        match="Best epoch mismatch",
    ):

        audit_history(
            history,
            summary,
            config,
        )


# =====================================================
# 7. Pareto frontier verification
# =====================================================

def test_pareto_frontier():

    rows = [
        {
            "model": "small",
            "parameters": 100,
            "accuracy": 0.95,
        },
        {
            "model": "dominated",
            "parameters": 200,
            "accuracy": 0.94,
        },
        {
            "model": "large",
            "parameters": 300,
            "accuracy": 0.99,
        },
    ]

    result = pareto_frontier(
        rows,
        "accuracy",
    )

    assert set(result) == {
        "small",
        "large",
    }
