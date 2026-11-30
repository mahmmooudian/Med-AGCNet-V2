
from __future__ import annotations

import argparse
import hashlib
import json
import gc

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader

from models.registry import build_model
from datasets.pneumonia import build_pneumonia_dataset
from evaluation.metrics import compute_metrics

from experiments.ablation_audit import (
    require,
    sha256_file,
)

from experiments.formal_runner import (
    verify_or_create_plan,
    validate_completed_run,
    job_directory,
)

from experiments.clean_training import (
    read_manifest,
)

from experiments.checkpoint_verification import (
    extract_model_state,
    state_dict_sha256,
)

from experiments.dataset_integrity_audit import (
    validate_raw_images,
    validate_labels,
    image_sha256,
    ordered_fingerprint,
)

from experiments.deduplication_plan import (
    unique_indices,
    fingerprint_subset,
)


CLOSEOUT = Path(
    "outputs/analysis/formal_closeout"
)

REPORT_ROOT = Path(
    "outputs/analysis/final_test_evaluation"
)

PLAN_PATH = REPORT_ROOT / "test_protocol.json"

CPU_THREADS = 1
BATCH_SIZE = 16
SEED = 42

EXPECTED_MODELS = {
    "med_agcnet_v2",
    "simple_cnn",
    *[
        f"ablation_a{i:02d}"
        for i in range(1, 11)
    ],
}


def read_json(path):
    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def write_json(path, data):
    path = Path(path)

    with path.open(
        "x",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )


def prepare_protocol():

    formal_plan = verify_or_create_plan()

    frozen_plan = read_json(
        CLOSEOUT / "formal_plan.json"
    )

    require(
        formal_plan == frozen_plan,
        "Formal plan differs from frozen copy",
    )

    termination = read_json(
        CLOSEOUT / "termination_report.json"
    )

    require(
        termination["training_closed"] is True,
        "Training has not been closed",
    )

    require(
        termination["completed_experiments"] == 12,
        "Unexpected completed experiment count",
    )

    require(
        termination["test_evaluated"] is False,
        "Test was previously evaluated",
    )

    frozen_status = read_json(
        CLOSEOUT / "formal_status.json"
    )

    require(
        frozen_status["completed"] == 12
        and frozen_status["pending"] == 87
        and frozen_status["invalid_or_incomplete"] == 1,
        "Unexpected frozen status",
    )

    require(
        frozen_status["test_evaluated"] is False,
        "Unexpected test evaluation status",
    )

    completed = [
        row
        for row in frozen_status["jobs"]
        if row["status"] == "COMPLETED"
    ]

    require(
        len(completed) == 12,
        "Expected 12 completed experiments",
    )

    require(
        {row["model"] for row in completed}
        == EXPECTED_MODELS,
        "Unexpected model selection",
    )

    require(
        all(row["seed"] == SEED for row in completed),
        "Unexpected seed",
    )

    manifest, manifest_digest = read_manifest()

    require(
        manifest_digest == formal_plan["manifest_sha256"],
        "Dataset manifest changed",
    )

    jobs_by_id = {
        job["job_id"]: job
        for job in formal_plan["jobs"]
    }

    models = []

    for row in completed:

        job = jobs_by_id[row["job_id"]]

        require(
            row["model"] == job["model"]
            and row["seed"] == job["seed"],
            "Frozen job identity mismatch",
        )

        verified = validate_completed_run(
            job,
            formal_plan,
        )

        for field in (
            "best_checkpoint_sha256",
            "last_checkpoint_sha256",
            "best_epoch",
            "decision_threshold",
            "parameters",
            "accuracy",
            "balanced_accuracy",
            "roc_auc",
        ):
            require(
                verified[field] == row[field],
                f"Frozen result changed: "
                f"{job['model']} / {field}",
            )

        models.append({
            "job_id": job["job_id"],
            "model": job["model"],
            "seed": job["seed"],
            "directory": str(job_directory(job)),
            "parameters": verified["parameters"],
            "best_epoch": verified["best_epoch"],
            "decision_threshold": verified[
                "decision_threshold"
            ],
            "checkpoint_sha256": verified[
                "best_checkpoint_sha256"
            ],
        })

    protocol = {
        "schema_version": 1,
        "dataset": "pneumoniamnist",
        "data_root": manifest["source_data_root"],
        "image_size": 64,
        "device": "cpu",
        "cpu_threads": CPU_THREADS,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "primary_test_split": "official_test",
        "secondary_test_split": "deduplicated_test",
        "official_test_samples": 624,
        "deduplicated_test_samples": 621,
        "deduplicated_test_indices": manifest[
            "indices"
        ]["deduplicated_test_keep_indices"],
        "manifest_sha256": manifest_digest,
        "test_image_fingerprint": manifest[
            "retained_fingerprints"
        ]["official_test"],
        "deduplicated_test_fingerprint": manifest[
            "retained_fingerprints"
        ]["deduplicated_test"],
        "threshold_source": "validation",
        "thresholds_locked": True,
        "checkpoint_selection": "validation_roc_auc",
        "training_performed": False,
        "model_selection_based_on_test": False,
        "multi_seed_analysis": False,
        "evaluator_sha256": sha256_file(
            Path(__file__)
        ),
        "closeout_fingerprints": {
            path.name: sha256_file(path)
            for path in sorted(CLOSEOUT.iterdir())
            if path.is_file()
        },
        "models": models,
    }

    return protocol


def verify_or_create_protocol(create=False):

    current = prepare_protocol()

    if PLAN_PATH.exists():

        stored = read_json(PLAN_PATH)

        require(
            stored == current,
            "Frozen test protocol has changed",
        )

        return stored

    require(
        create,
        "Run --prepare before evaluation",
    )

    REPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_json(
        PLAN_PATH,
        current,
    )

    return current


def verify_test_dataset(dataset, protocol):

    images = validate_raw_images(
        dataset.imgs,
        expected_count=protocol[
            "official_test_samples"
        ],
        expected_size=64,
    )

    hashes = [
        image_sha256(image)
        for image in images
    ]

    require(
        ordered_fingerprint(hashes)
        == protocol["test_image_fingerprint"],
        "Official test fingerprint mismatch",
    )

    keep, removed = unique_indices(hashes)

    require(
        keep == protocol[
            "deduplicated_test_indices"
        ],
        "Deduplicated test indices mismatch",
    )

    require(
        len(keep)
        == protocol["deduplicated_test_samples"],
        "Unexpected deduplicated test size",
    )

    require(
        fingerprint_subset(hashes, keep)
        == protocol[
            "deduplicated_test_fingerprint"
        ],
        "Deduplicated test fingerprint mismatch",
    )

    labels = validate_labels(
        dataset.labels,
        len(images),
    )

    known_labels = {}

    for digest, label in zip(hashes, labels):

        label = int(label)

        if digest in known_labels:

            require(
                known_labels[digest] == label,
                "Identical test images have "
                "conflicting labels",
            )

        else:
            known_labels[digest] = label

    require(
        set(labels.tolist()) == {0, 1},
        "Both test classes are required",
    )

    require(
        set(labels[keep].tolist()) == {0, 1},
        "Both deduplicated classes are required",
    )

    return labels, keep, removed


def load_verified_model(record):

    directory = Path(record["directory"])

    config = read_json(
        directory / "config.json"
    )

    checkpoint_path = (
        directory / "best_model.pt"
    )

    require(
        sha256_file(checkpoint_path)
        == record["checkpoint_sha256"],
        "Checkpoint fingerprint mismatch",
    )

    model = build_model(
        record["model"],
        num_classes=config["num_classes"],
        in_channels=config["in_channels"],
        dropout=config["dropout"],
    ).cpu()

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    require(
        parameters == record["parameters"],
        "Model parameter count mismatch",
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    require(
        int(checkpoint["epoch"])
        == record["best_epoch"],
        "Best checkpoint epoch mismatch",
    )

    state = extract_model_state(
        checkpoint
    )

    saved_hash = state_dict_sha256(state)

    model.load_state_dict(
        state,
        strict=True,
    )

    require(
        state_dict_sha256(
            model.state_dict()
        ) == saved_hash,
        "Loaded tensor fingerprint mismatch",
    )

    del checkpoint, state

    model.eval()
    model.requires_grad_(False)

    return model, saved_hash


def predict_probabilities(model, loader):

    probabilities = []
    labels = []

    model.eval()

    with torch.inference_mode():

        for images, targets in loader:

            images = images.to(
                device="cpu",
                dtype=torch.float32,
            )

            logits = model(images)

            require(
                isinstance(logits, torch.Tensor)
                and logits.ndim == 2
                and logits.shape[1] == 2,
                "Unexpected model output",
            )

            require(
                torch.isfinite(logits).all().item(),
                "Non-finite test logits",
            )

            positive = torch.softmax(
                logits,
                dim=1,
            )[:, 1]

            probabilities.extend(
                positive.cpu().numpy().tolist()
            )

            labels.extend(
                targets.reshape(-1)
                .cpu()
                .numpy()
                .tolist()
            )

    return (
        np.asarray(labels, dtype=np.int64),
        np.asarray(
            probabilities,
            dtype=np.float64,
        ),
    )


def evaluate_predictions(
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
        and labels.shape == probabilities.shape,
        "Invalid prediction arrays",
    )

    require(
        np.isfinite(probabilities).all()
        and ((probabilities >= 0)
             & (probabilities <= 1)).all(),
        "Invalid probabilities",
    )

    require(
        0 <= threshold <= 1,
        "Invalid frozen threshold",
    )

    keep = np.asarray(keep_indices)

    require(
        keep.ndim == 1
        and keep.size > 0
        and np.issubdtype(
            keep.dtype,
            np.integer,
        ),
        "Invalid subset indices",
    )

    require(
        ((keep >= 0) & (keep < len(labels))).all(),
        "Subset index out of range",
    )

    require(
        len(np.unique(keep)) == len(keep),
        "Duplicate subset indices",
    )

    official = compute_metrics(
        labels,
        probabilities,
        threshold=threshold,
    )

    deduplicated = compute_metrics(
        labels[keep],
        probabilities[keep],
        threshold=threshold,
    )

    return official, deduplicated


def run_evaluation(protocol):

    torch.set_num_threads(CPU_THREADS)

    torch.set_num_interop_threads(1)

    torch.manual_seed(SEED)

    # Prevent silent replacement or repeated
    # evaluation after inspecting test results.
    marker = REPORT_ROOT / "evaluation_started.json"

    write_json(
        marker,
        {
            "status": "STARTED",
            "protocol_sha256": sha256_file(
                PLAN_PATH
            ),
        },
    )

    dataset = build_pneumonia_dataset(
        split="test",
        image_size=64,
        root=protocol["data_root"],
        download=False,
    )

    labels, keep, removed = verify_test_dataset(
        dataset,
        protocol,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )

    predictions_root = (
        REPORT_ROOT / "predictions"
    )

    predictions_root.mkdir(
        exist_ok=False
    )

    results = []

    print("\n" + "=" * 72)
    print("FINAL HELD-OUT TEST EVALUATION")
    print("=" * 72)

    for index, record in enumerate(
        protocol["models"],
        start=1,
    ):

        model_name = record["model"]

        print(
            f"[{index}/12] {model_name}",
            flush=True,
        )

        model, tensor_hash = load_verified_model(
            record
        )

        actual_labels, probabilities = (
            predict_probabilities(
                model,
                loader,
            )
        )

        require(
            np.array_equal(
                actual_labels,
                labels,
            ),
            "Test label order mismatch",
        )

        threshold = float(
            record["decision_threshold"]
        )

        official, deduplicated = (
            evaluate_predictions(
                labels,
                probabilities,
                threshold,
                keep,
            )
        )

        predicted = (
            probabilities >= threshold
        ).astype(np.int64)

        membership = np.zeros(
            len(labels),
            dtype=bool,
        )

        membership[keep] = True

        predictions = pd.DataFrame({
            "sample_index": np.arange(
                len(labels)
            ),
            "true_label": labels,
            "positive_probability": probabilities,
            "predicted_label": predicted,
            "deduplicated_keep": membership,
        })

        predictions.to_csv(
            predictions_root
            / f"{model_name}_predictions.csv",
            index=False,
            mode="x",
        )

        result = {
            "model": model_name,
            "seed": record["seed"],
            "parameters": record["parameters"],
            "best_epoch": record["best_epoch"],
            "decision_threshold": threshold,
            "checkpoint_sha256": record[
                "checkpoint_sha256"
            ],
            "tensor_sha256": tensor_hash,
            "official_samples": len(labels),
            "deduplicated_samples": len(keep),
            "official_metrics": official,
            "deduplicated_metrics": deduplicated,
        }

        write_json(
            predictions_root
            / f"{model_name}_metrics.json",
            result,
        )

        results.append(result)

        print(
            f"ACC={official['accuracy']:.8f} | "
            f"AUC={official['roc_auc']:.8f} | "
            f"BAL_ACC="
            f"{official['balanced_accuracy']:.8f}",
            flush=True,
        )

        # Release each model before loading the next.
        del model
        gc.collect()

    rows = []

    for result in results:

        row = {
            "model": result["model"],
            "seed": result["seed"],
            "parameters": result["parameters"],
            "decision_threshold": result[
                "decision_threshold"
            ],
            "official_samples": len(labels),
            "deduplicated_samples": len(keep),
        }

        for split, key in (
            ("official", "official_metrics"),
            ("deduplicated", "deduplicated_metrics"),
        ):

            for metric, value in result[key].items():

                if metric == "confusion_matrix":
                    continue

                row[f"{split}_{metric}"] = value

        rows.append(row)

    pd.DataFrame(rows).to_csv(
        REPORT_ROOT / "final_test_results.csv",
        index=False,
        mode="x",
    )

    report = {
        "status": "PASSED",
        "evaluated_models": len(results),
        "seed": SEED,
        "official_test_samples": len(labels),
        "deduplicated_test_samples": len(keep),
        "removed_test_duplicates": len(removed),
        "official_class_counts": {
            "normal": int((labels == 0).sum()),
            "pneumonia": int((labels == 1).sum()),
        },
        "deduplicated_class_counts": {
            "normal": int((labels[keep] == 0).sum()),
            "pneumonia": int((labels[keep] == 1).sum()),
        },
        "test_evaluated": True,
        "training_performed": False,
        "thresholds_optimized_on_test": False,
        "dataset_modified": False,
        "cpu_threads": CPU_THREADS,
        "batch_size": BATCH_SIZE,
        "limitations": [
            "Single training seed only",
            "Formal study stopped due to "
            "hardware constraints",
            "Model scope changed after validation",
            "Patient-level separation unverified",
            "No independent external validation",
            "Official test contains exact duplicates",
            "Deduplicated test is a secondary analysis",
        ],
        "results": results,
    }

    write_json(
        REPORT_ROOT / "final_test_report.json",
        report,
    )

    print("\n" + "=" * 72)
    print("FINAL TEST EVALUATION COMPLETED")
    print("=" * 72)
    print("Status: PASSED")
    print(f"Evaluated models: {len(results)}")
    print(f"Official test samples: {len(labels)}")
    print(f"Deduplicated test samples: {len(keep)}")
    print("Training performed: False")
    print("Threshold optimization on test: False")
    print("Test evaluated: True")
    print(f"Reports: {REPORT_ROOT}")
    print("=" * 72)


def main():

    parser = argparse.ArgumentParser()

    actions = parser.add_mutually_exclusive_group(
        required=True
    )

    actions.add_argument(
        "--prepare",
        action="store_true",
    )

    actions.add_argument(
        "--evaluate",
        action="store_true",
    )

    args = parser.parse_args()

    protocol = verify_or_create_protocol(
        create=args.prepare
    )

    if args.prepare:

        print("=" * 72)
        print("FINAL TEST PROTOCOL VERIFIED")
        print("=" * 72)
        print("Status: PASSED")
        print(f"Models: {len(protocol['models'])}")
        print("Checkpoints: VERIFIED")
        print("Thresholds: LOCKED")
        print("Test inference performed: False")
        print(f"Protocol: {PLAN_PATH}")
        print("=" * 72)

    else:
        run_evaluation(protocol)


if __name__ == "__main__":
    main()
