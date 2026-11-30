
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.metrics import compute_metrics

from experiments.ablation_audit import (
    load_json,
    save_json,
    require,
    audit_predictions,
)

from experiments.dataset_integrity_audit import (
    SPLITS,
    load_raw_splits,
    image_sha256,
    ordered_fingerprint,
    find_exact_duplicates,
    check_experiment_data_sources,
    verify_validation_labels,
)


INTEGRITY_PATH = Path(
    "outputs/analysis/dataset_integrity_audit/"
    "dataset_integrity_audit.json"
)

REPORT_ROOT = Path(
    "outputs/analysis/deduplication_plan"
)


def unique_indices(hashes):
    seen = set()
    retained = []
    removed = []

    for index, digest in enumerate(hashes):
        if digest in seen:
            removed.append(index)
        else:
            retained.append(index)
            seen.add(digest)

    return retained, removed


def build_plan(split_hashes):
    require(
        set(split_hashes) == set(SPLITS),
        "Missing or unexpected dataset splits",
    )

    train = list(split_hashes["train"])
    val = list(split_hashes["val"])
    test = list(split_hashes["test"])

    require(
        all(len(x) > 0 for x in (train, val, test)),
        "Empty dataset split",
    )

    train_set = set(train)
    val_set = set(val)
    test_set = set(test)

    require(
        len(val_set) == len(val),
        "Validation contains internal duplicates",
    )

    require(
        not (train_set & test_set),
        "Train and Test overlap requires review",
    )

    require(
        not (val_set & test_set),
        "Validation and Test overlap requires review",
    )

    retained_train = []
    removed_overlap = []
    removed_internal = []

    seen = set()

    for index, digest in enumerate(train):
        if digest in val_set:
            removed_overlap.append(index)
            continue

        if digest in seen:
            removed_internal.append(index)
            continue

        retained_train.append(index)
        seen.add(digest)

    require(
        len(retained_train) > 0,
        "No training samples remain",
    )

    require(
        not (seen & val_set),
        "Train and Validation overlap remains",
    )

    require(
        not (seen & test_set),
        "Train and Test overlap remains",
    )

    excluded_validation = [
        index
        for index, digest in enumerate(val)
        if digest in train_set
    ]

    retained_retrospective_validation = [
        index
        for index, digest in enumerate(val)
        if digest not in train_set
    ]

    unique_test, removed_test = unique_indices(test)

    removed_train = sorted(
        removed_overlap + removed_internal
    )

    require(
        len(retained_train) + len(removed_train)
        == len(train),
        "Invalid training partition",
    )

    require(
        len(set(retained_train) & set(removed_train))
        == 0,
        "Retained and removed indices overlap",
    )

    return {
        "train_keep_indices": retained_train,
        "train_removed_indices": removed_train,
        "train_removed_validation_overlap": (
            removed_overlap
        ),
        "train_removed_internal_duplicates": (
            removed_internal
        ),
        "validation_keep_indices": list(
            range(len(val))
        ),
        "validation_overlap_indices": (
            excluded_validation
        ),
        "retrospective_validation_keep_indices": (
            retained_retrospective_validation
        ),
        "official_test_keep_indices": list(
            range(len(test))
        ),
        "deduplicated_test_keep_indices": (
            unique_test
        ),
        "deduplicated_test_removed_indices": (
            removed_test
        ),
    }


def class_counts(labels, indices):
    labels = np.asarray(labels)

    selected = labels[
        np.asarray(indices, dtype=np.int64)
    ]

    require(
        np.isin(selected, [0, 1]).all(),
        "Invalid class labels",
    )

    return {
        "normal": int((selected == 0).sum()),
        "pneumonia": int((selected == 1).sum()),
    }


def fingerprint_subset(hashes, indices):
    return ordered_fingerprint([
        hashes[index]
        for index in indices
    ])


def retrospective_metrics(
    labels,
    probabilities,
    threshold,
    keep_indices,
):
    labels = np.asarray(labels)
    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    require(
        labels.ndim == 1
        and probabilities.ndim == 1
        and labels.shape == probabilities.shape,
        "Invalid retrospective input shape",
    )

    indices = np.asarray(keep_indices)

    require(
        indices.ndim == 1
        and indices.size > 0
        and np.issubdtype(
            indices.dtype, np.integer
        ),
        "Invalid retained indices",
    )

    require(
        ((indices >= 0)
         & (indices < len(labels))).all(),
        "Index outside validation dataset",
    )

    require(
        len(np.unique(indices)) == len(indices),
        "Duplicate retained indices",
    )

    original = compute_metrics(
        labels,
        probabilities,
        threshold=threshold,
    )

    filtered = compute_metrics(
        labels[indices],
        probabilities[indices],
        threshold=threshold,
    )

    metric_names = (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "sensitivity",
        "specificity",
        "f1",
        "weighted_f1",
        "roc_auc",
        "pr_auc",
        "average_precision",
        "mcc",
    )

    result = {
        "threshold": float(threshold),
        "original_samples": int(len(labels)),
        "filtered_samples": int(len(indices)),
        "removed_samples": int(
            len(labels) - len(indices)
        ),
    }

    for name in metric_names:
        result[f"original_{name}"] = float(
            original[name]
        )

        result[f"filtered_{name}"] = float(
            filtered[name]
        )

        result[f"delta_{name}"] = float(
            filtered[name] - original[name]
        )

    for name in ("tn", "fp", "fn", "tp"):
        result[f"original_{name}"] = int(
            original[name]
        )

        result[f"filtered_{name}"] = int(
            filtered[name]
        )

    return result


def analyze_previous_experiments(
    records,
    validation_labels,
    keep_indices,
):
    results = []

    for record in records:
        directory = Path(record["directory"])

        summary = load_json(
            directory / "training_summary.json"
        )

        metrics = load_json(
            directory / "validation_metrics.json"
        )

        predictions = pd.read_csv(
            directory / "validation_predictions.csv",
            float_precision="round_trip",
        )

        require(
            summary["test_evaluated"] is False,
            "Unexpected test evaluation status",
        )

        labels, probabilities, _ = audit_predictions(
            predictions,
            metrics,
            summary,
        )

        require(
            np.array_equal(labels, validation_labels),
            "Validation label order mismatch",
        )

        result = retrospective_metrics(
            labels=labels,
            probabilities=probabilities,
            threshold=float(
                summary["decision_threshold"]
            ),
            keep_indices=keep_indices,
        )

        result["ablation_id"] = record["ablation_id"]
        result["model"] = record["model"]

        results.append(result)

        print(
            f"{record['ablation_id']} | "
            f"Original ACC="
            f"{result['original_accuracy']:.8f} | "
            f"Filtered ACC="
            f"{result['filtered_accuracy']:.8f} | "
            f"Filtered AUC="
            f"{result['filtered_roc_auc']:.8f} | "
            f"Delta AUC="
            f"{result['delta_roc_auc']:+.8f}"
        )

    return results


def run_analysis(
    integrity_path=INTEGRITY_PATH,
    report_root=REPORT_ROOT,
):
    report_root = Path(report_root)

    integrity = load_json(integrity_path)

    require(
        integrity["status"] in {
            "PASSED", "REVIEW_REQUIRED"
        },
        "Invalid integrity audit status",
    )

    require(
        integrity["near_duplicate_candidates"] == 0,
        "Near duplicates require manual review",
    )

    require(
        integrity["known_label_conflict_groups"] == 0,
        "Known duplicate label conflicts detected",
    )

    require(
        all(
            row["constant_images"] == 0
            for row in integrity["splits"].values()
        ),
        "Constant images require review",
    )

    data_root, records = (
        check_experiment_data_sources()
    )

    require(
        Path(data_root).resolve()
        == Path(integrity["data_root"]).resolve(),
        "Dataset root has changed",
    )

    images, labels = load_raw_splits(data_root)

    require(
        set(labels) == {"train", "val"},
        "Unexpected label access",
    )

    checked = verify_validation_labels(
        labels["val"],
        records,
    )

    require(
        checked == 14,
        "Expected 14 verified experiments",
    )

    hashes = {
        split: [
            image_sha256(image)
            for image in images[split]
        ]
        for split in SPLITS
    }

    source_fingerprints = {}

    for split in SPLITS:
        fingerprint = ordered_fingerprint(
            hashes[split]
        )

        require(
            fingerprint
            == integrity["splits"][split][
                "ordered_image_sha256"
            ],
            f"Dataset fingerprint changed: {split}",
        )

        source_fingerprints[split] = fingerprint

    exact = find_exact_duplicates(
        hashes,
        labels,
    )

    require(
        exact["known_label_conflict_groups"] == 0,
        "Conflicting duplicate labels",
    )

    require(
        exact["cross_split_pair_counts"]
        == integrity["cross_split_exact_pairs"],
        "Cross-split duplicate counts changed",
    )

    require(
        exact["within_split_pair_counts"]
        == integrity["within_split_exact_pairs"],
        "Within-split duplicate counts changed",
    )

    plan = build_plan(hashes)

    train_keep = plan["train_keep_indices"]

    val_keep = plan["validation_keep_indices"]

    filtered_val = plan[
        "retrospective_validation_keep_indices"
    ]

    official_test = plan[
        "official_test_keep_indices"
    ]

    unique_test = plan[
        "deduplicated_test_keep_indices"
    ]

    train_counts = class_counts(
        labels["train"],
        train_keep,
    )

    manifest = {
        "status": "PLAN_VALIDATED",
        "schema_version": 1,
        "dataset": "pneumoniamnist",
        "image_size": 64,
        "source_data_root": data_root,
        "source_fingerprints": (
            source_fingerprints
        ),
        "selection_policy": {
            "preserve_validation": True,
            "remove_train_validation_overlap": True,
            "deduplicate_training": True,
            "retain_first_occurrence": True,
            "preserve_official_test": True,
            "deduplicated_test_sensitivity_analysis": (
                True
            ),
        },
        "counts": {
            "train_original": len(hashes["train"]),
            "train_retained": len(train_keep),
            "train_removed": len(
                plan["train_removed_indices"]
            ),
            "validation": len(val_keep),
            "retrospective_validation": len(
                filtered_val
            ),
            "official_test": len(official_test),
            "deduplicated_test": len(unique_test),
        },
        "clean_training_class_counts": train_counts,
        "validation_class_counts": class_counts(
            labels["val"], val_keep
        ),
        "retrospective_validation_class_counts": (
            class_counts(
                labels["val"],
                filtered_val,
            )
        ),
        "retained_fingerprints": {
            "train": fingerprint_subset(
                hashes["train"], train_keep
            ),
            "validation": fingerprint_subset(
                hashes["val"], val_keep
            ),
            "retrospective_validation": (
                fingerprint_subset(
                    hashes["val"], filtered_val
                )
            ),
            "official_test": fingerprint_subset(
                hashes["test"], official_test
            ),
            "deduplicated_test": fingerprint_subset(
                hashes["test"], unique_test
            ),
        },
        "indices": plan,
        "training_pipeline_integrated": False,
        "dataset_modified": False,
        "training_performed": False,
        "test_labels_inspected": False,
        "test_inference_performed": False,
        "patient_level_audit": "UNVERIFIED",
    }

    print("\n" + "=" * 72)
    print("RETROSPECTIVE VALIDATION ANALYSIS")
    print("=" * 72)

    results = analyze_previous_experiments(
        records,
        labels["val"],
        filtered_val,
    )

    require(
        len(results) == 14,
        "Incomplete retrospective analysis",
    )

    report = {
        "status": "PASSED",
        "experiments": len(results),
        "original_validation_samples": len(val_keep),
        "filtered_validation_samples": len(
            filtered_val
        ),
        "excluded_validation_indices": plan[
            "validation_overlap_indices"
        ],
        "decision_thresholds_unchanged": True,
        "checkpoints_unchanged": True,
        "training_performed": False,
        "test_inference_performed": False,
        "limitations": [
            "Retrospective analysis of saved predictions",
            "Original checkpoint selection used "
            "the overlapping validation split",
            "Filtering validation does not reverse "
            "previous training exposure",
            "Formal experiments require retraining",
            "Manifest is not yet integrated "
            "into the training pipeline",
            "Patient-level separation is unverified",
            "Test labels were not inspected",
        ],
        "results": results,
    }

    report_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_json(
        report_root / "deduplication_manifest.json",
        manifest,
    )

    save_json(
        report_root / "leakage_impact_report.json",
        report,
    )

    pd.DataFrame(results).to_csv(
        report_root / "leakage_impact_results.csv",
        index=False,
    )

    removed_rows = []

    for reason, indices in (
        (
            "validation_overlap",
            plan["train_removed_validation_overlap"],
        ),
        (
            "internal_duplicate",
            plan["train_removed_internal_duplicates"],
        ),
    ):
        for index in indices:
            removed_rows.append({
                "sample_index": index,
                "label": int(labels["train"][index]),
                "reason": reason,
                "sha256": hashes["train"][index],
            })

    pd.DataFrame(
        removed_rows,
        columns=[
            "sample_index",
            "label",
            "reason",
            "sha256",
        ],
    ).to_csv(
        report_root / "removed_training_samples.csv",
        index=False,
    )

    print("\n" + "=" * 72)
    print("DEDUPLICATION PLAN COMPLETED")
    print("=" * 72)
    print("Status: PASSED")
    print(f"Original Train: {len(hashes['train'])}")
    print(f"Retained Train: {len(train_keep)}")
    print(
        f"Removed Train: "
        f"{len(plan['train_removed_indices'])}"
    )
    print(
        "Removed overlap samples: "
        f"{len(plan['train_removed_validation_overlap'])}"
    )
    print(
        "Removed internal duplicates: "
        f"{len(plan['train_removed_internal_duplicates'])}"
    )
    print(f"Validation: {len(val_keep)}")
    print(
        f"Retrospective Validation: "
        f"{len(filtered_val)}"
    )
    print(f"Official Test: {len(official_test)}")
    print(f"Deduplicated Test: {len(unique_test)}")
    print(
        f"Retrospective experiments: "
        f"{len(results)}"
    )
    print("Remaining exact Train/Val overlap: 0")
    print("Dataset modified: False")
    print("Training performed: False")
    print("Test inference performed: False")
    print("Training pipeline integrated: False")
    print(f"Reports saved in: {report_root}")
    print("=" * 72)

    return manifest, report


if __name__ == "__main__":
    run_analysis()
