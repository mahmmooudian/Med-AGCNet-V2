
import numpy as np
import pytest

from experiments.deduplication_plan import (
    unique_indices,
    build_plan,
    class_counts,
    fingerprint_subset,
    retrospective_metrics,
)


def test_unique_indices():
    retained, removed = unique_indices(
        ["a", "b", "a", "c", "b"]
    )

    assert retained == [0, 1, 3]
    assert removed == [2, 4]


def test_build_deduplication_plan():
    plan = build_plan({
        "train": ["a", "a", "b", "c", "d", "d"],
        "val": ["b", "c", "e"],
        "test": ["f", "f", "g"],
    })

    assert plan["train_keep_indices"] == [0, 4]

    assert plan["train_removed_indices"] == [
        1, 2, 3, 5
    ]

    assert plan[
        "train_removed_validation_overlap"
    ] == [2, 3]

    assert plan[
        "train_removed_internal_duplicates"
    ] == [1, 5]

    assert plan["validation_keep_indices"] == [
        0, 1, 2
    ]

    assert plan["validation_overlap_indices"] == [
        0, 1
    ]

    assert plan[
        "retrospective_validation_keep_indices"
    ] == [2]

    assert plan["official_test_keep_indices"] == [
        0, 1, 2
    ]

    assert plan[
        "deduplicated_test_keep_indices"
    ] == [0, 2]


def test_all_overlapping_train_copies_removed():
    plan = build_plan({
        "train": ["a", "a", "b", "c"],
        "val": ["a", "d"],
        "test": ["e"],
    })

    assert plan["train_keep_indices"] == [2, 3]

    assert plan[
        "train_removed_validation_overlap"
    ] == [0, 1]


def test_reject_train_test_overlap():
    with pytest.raises(
        ValueError,
        match="Train and Test overlap",
    ):
        build_plan({
            "train": ["a", "b"],
            "val": ["c"],
            "test": ["a"],
        })


def test_reject_validation_test_overlap():
    with pytest.raises(
        ValueError,
        match="Validation and Test overlap",
    ):
        build_plan({
            "train": ["a", "b"],
            "val": ["c"],
            "test": ["c"],
        })


def test_reject_duplicate_validation():
    with pytest.raises(
        ValueError,
        match="Validation contains internal duplicates",
    ):
        build_plan({
            "train": ["a", "b"],
            "val": ["c", "c"],
            "test": ["d"],
        })


def test_class_counts():
    result = class_counts(
        np.array([0, 1, 1, 0, 1]),
        [0, 1, 3],
    )

    assert result == {
        "normal": 2,
        "pneumonia": 1,
    }


def test_fingerprint_subset():
    hashes = [
        "a" * 64,
        "b" * 64,
        "c" * 64,
    ]

    assert (
        fingerprint_subset(hashes, [0, 2])
        == fingerprint_subset(
            [hashes[0], hashes[2]],
            [0, 1],
        )
    )

    assert (
        fingerprint_subset(hashes, [0, 2])
        != fingerprint_subset(hashes, [2, 0])
    )


def test_retrospective_metrics():
    labels = np.array([0, 0, 1, 1])

    probabilities = np.array([
        0.1, 0.7, 0.8, 0.9
    ])

    result = retrospective_metrics(
        labels,
        probabilities,
        threshold=0.5,
        keep_indices=[0, 2, 3],
    )

    assert result["original_samples"] == 4
    assert result["filtered_samples"] == 3
    assert result["removed_samples"] == 1

    assert result["original_accuracy"] == (
        pytest.approx(0.75)
    )

    assert result["filtered_accuracy"] == (
        pytest.approx(1.0)
    )

    assert result["delta_accuracy"] == (
        pytest.approx(0.25)
    )

    assert result["threshold"] == 0.5
    assert result["original_fp"] == 1
    assert result["filtered_fp"] == 0


def test_reject_duplicate_retained_indices():
    with pytest.raises(
        ValueError,
        match="Duplicate retained indices",
    ):
        retrospective_metrics(
            labels=np.array([0, 1]),
            probabilities=np.array([0.1, 0.9]),
            threshold=0.5,
            keep_indices=[0, 0, 1],
        )
