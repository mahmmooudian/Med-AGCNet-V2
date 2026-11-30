
import pytest

from evaluation.metrics import (
    compute_metrics,
    optimize_threshold,
)


def test_perfect_predictions():

    result = compute_metrics(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
    )

    assert result["accuracy"] == 1.0
    assert result["balanced_accuracy"] == 1.0
    assert result["roc_auc"] == 1.0
    assert result["f1"] == 1.0
    assert result["pr_auc"] == 1.0
    assert result["mcc"] == 1.0


def test_confusion_matrix():

    result = compute_metrics(
        [0, 0, 1, 1],
        [0.1, 0.8, 0.2, 0.9],
    )

    assert result["tn"] == 1
    assert result["tp"] == 1
    assert result["fp"] == 1
    assert result["fn"] == 1

    assert result["sensitivity"] == 0.5
    assert result["specificity"] == 0.5
    assert result["accuracy"] == 0.5


def test_threshold_boundary():

    result = compute_metrics(
        [0, 1],
        [0.1, 0.5],
        threshold=0.5,
    )

    assert result["accuracy"] == 1.0


def test_threshold_optimization():

    result = optimize_threshold(
        [0, 0, 1, 1],
        [0.1, 0.4, 0.45, 0.9],
    )

    assert result["threshold"] == pytest.approx(
        0.45
    )

    assert result["balanced_accuracy"] == 1.0


def test_threshold_tie():

    result = optimize_threshold(
        [0, 0, 1, 1],
        [0.5, 0.5, 0.5, 0.5],
    )

    assert result["threshold"] == 0.5


def test_invalid_lengths():

    with pytest.raises(ValueError):

        compute_metrics(
            [0, 1],
            [0.5],
        )


def test_invalid_probabilities():

    with pytest.raises(ValueError):

        compute_metrics(
            [0, 1],
            [-0.1, 1.2],
        )


def test_invalid_labels():

    with pytest.raises(ValueError):

        compute_metrics(
            [0, 2],
            [0.1, 0.9],
        )


def test_single_class():

    with pytest.raises(ValueError):

        compute_metrics(
            [0, 0, 0],
            [0.1, 0.2, 0.3],
        )
