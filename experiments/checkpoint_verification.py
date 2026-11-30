
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from datasets.pneumonia import build_pneumonia_dataset
from evaluation.metrics import compute_metrics
from experiments.ablation_audit import (
    RUNS,
    audit_predictions,
    load_json,
    require,
    save_json,
    sha256_file,
)
from models.registry import build_model
from utils.reproducibility import set_seed


AUDIT_PATH = Path(
    "outputs/analysis/ablation_audit/ablation_audit.json"
)

REPORT_ROOT = Path(
    "outputs/analysis/checkpoint_verification"
)

ATOL = 1e-7
RTOL = 1e-6


def extract_model_state(checkpoint):
    require(
        isinstance(checkpoint, dict),
        "Checkpoint must be a dictionary",
    )

    supported_keys = (
        "model_state_dict",
        "model_state",
        "state_dict",
        "model",
    )

    for key in supported_keys:
        state = checkpoint.get(key)

        if (
            isinstance(state, dict)
            and len(state) > 0
            and all(
                isinstance(value, torch.Tensor)
                for value in state.values()
            )
        ):
            return state

    raise ValueError(
        "Model state dictionary not found. "
        f"Available keys: {list(checkpoint.keys())}"
    )


def state_dict_sha256(state):
    digest = hashlib.sha256()

    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()

        header = json.dumps(
            {
                "name": name,
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
            },
            sort_keys=True,
        ).encode("utf-8")

        digest.update(
            len(header).to_bytes(8, "little")
        )

        digest.update(header)

        raw = (
            tensor.reshape(-1)
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )

        digest.update(
            len(raw).to_bytes(8, "little")
        )

        digest.update(raw)

    return digest.hexdigest()


def verify_checkpoint(
    model,
    checkpoint_record,
    expected_epoch,
    expected_best_epoch=None,
):
    path = Path(checkpoint_record["path"])

    require(
        path.is_file(),
        f"Checkpoint not found: {path}",
    )

    require(
        sha256_file(path)
        == checkpoint_record["sha256"],
        f"Checkpoint file hash changed: {path}",
    )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    state = extract_model_state(checkpoint)

    require(
        "epoch" in checkpoint,
        f"Missing checkpoint epoch: {path}",
    )

    require(
        int(checkpoint["epoch"]) == expected_epoch,
        f"Checkpoint epoch mismatch: {path}",
    )

    if (
        expected_best_epoch is not None
        and "best_epoch" in checkpoint
    ):
        require(
            int(checkpoint["best_epoch"])
            == expected_best_epoch,
            f"Checkpoint best epoch mismatch: {path}",
        )

    model.load_state_dict(
        state,
        strict=True,
    )

    loaded_state = model.state_dict()

    saved_hash = state_dict_sha256(state)

    loaded_hash = state_dict_sha256(
        loaded_state
    )

    require(
        saved_hash == loaded_hash,
        "Loaded tensors differ from saved tensors",
    )

    return {
        "path": str(path),
        "epoch": int(checkpoint["epoch"]),
        "file_sha256": checkpoint_record["sha256"],
        "tensor_sha256": loaded_hash,
        "state_entries": len(loaded_state),
        "strict_load": True,
    }


def find_checkpoint(record, checkpoint_type):
    matches = [
        item
        for item in record["checkpoints"]
        if checkpoint_type
        in Path(item["path"]).stem.lower()
    ]

    require(
        len(matches) == 1,
        f"Cannot uniquely identify "
        f"{checkpoint_type} checkpoint",
    )

    return matches[0]


def build_validation_loader(config):
    dataset = build_pneumonia_dataset(
        split="val",
        image_size=int(config["image_size"]),
        root=config["data_root"],
        download=False,
    )

    require(
        len(dataset) == 524,
        "Unexpected validation dataset size",
    )

    return DataLoader(
        dataset,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )


def replay_predictions(model, loader):
    model.eval()

    labels = []
    probabilities = []

    with torch.inference_mode():
        for images, targets in loader:
            images = images.to("cpu")

            logits = model(images)

            require(
                isinstance(logits, torch.Tensor),
                "Model output is not a tensor",
            )

            require(
                logits.ndim == 2
                and logits.shape[1] == 2,
                "Unexpected model output shape",
            )

            require(
                torch.isfinite(logits).all().item(),
                "Non-finite model logits",
            )

            positive = torch.softmax(
                logits,
                dim=1,
            )[:, 1]

            labels.append(
                targets.reshape(-1)
                .cpu()
                .numpy()
            )

            probabilities.append(
                positive.cpu().numpy()
            )

    require(
        len(labels) > 0,
        "Empty validation loader",
    )

    return (
        np.concatenate(labels).astype(int),
        np.concatenate(probabilities).astype(
            np.float64
        ),
    )


def compare_replay(
    saved_probabilities,
    replayed_probabilities,
    threshold,
):
    saved = np.asarray(
        saved_probabilities,
        dtype=np.float64,
    )

    replayed = np.asarray(
        replayed_probabilities,
        dtype=np.float64,
    )

    require(
        saved.ndim == 1
        and replayed.ndim == 1,
        "Expected one-dimensional probabilities",
    )

    require(
        saved.shape == replayed.shape
        and saved.size > 0,
        "Probability shape mismatch",
    )

    require(
        np.isfinite(saved).all()
        and np.isfinite(replayed).all(),
        "Non-finite probabilities",
    )

    require(
        ((saved >= 0) & (saved <= 1)).all()
        and (
            (replayed >= 0)
            & (replayed <= 1)
        ).all(),
        "Probability outside [0, 1]",
    )

    require(
        0 <= threshold <= 1,
        "Invalid threshold",
    )

    differences = np.abs(
        saved - replayed
    )

    close_mask = np.isclose(
        replayed,
        saved,
        atol=ATOL,
        rtol=RTOL,
    )

    saved_labels = (
        saved >= threshold
    ).astype(int)

    replayed_labels = (
        replayed >= threshold
    ).astype(int)

    disagreements = (
        saved_labels != replayed_labels
    )

    near_boundary = np.isclose(
        saved,
        threshold,
        atol=ATOL,
        rtol=RTOL,
    )

    boundary_disagreements = (
        disagreements & near_boundary
    )

    other_disagreements = (
        disagreements & ~near_boundary
    )

    if (
        not close_mask.all()
        or other_disagreements.any()
    ):
        status = "FAILED"
    elif disagreements.any():
        status = "REVIEW_REQUIRED"
    else:
        status = "PASSED"

    return {
        "status": status,
        "sample_count": int(saved.size),
        "exact_probability_match": bool(
            np.array_equal(saved, replayed)
        ),
        "within_tolerance": bool(
            close_mask.all()
        ),
        "probabilities_outside_tolerance": int(
            (~close_mask).sum()
        ),
        "mean_absolute_difference": float(
            differences.mean()
        ),
        "maximum_absolute_difference": float(
            differences.max()
        ),
        "prediction_disagreements": int(
            disagreements.sum()
        ),
        "threshold_boundary_disagreements": int(
            boundary_disagreements.sum()
        ),
        "nonboundary_disagreements": int(
            other_disagreements.sum()
        ),
        "disagreement_indices": (
            np.flatnonzero(disagreements)
            .tolist()
        ),
    }


def verify_experiment(record):
    ablation_id = record["ablation_id"]

    model_name, _, expected_parameters = (
        RUNS[ablation_id]
    )

    directory = Path(record["directory"])

    config = load_json(
        directory / "config.json"
    )

    summary = load_json(
        directory / "training_summary.json"
    )

    saved_metrics = load_json(
        directory / "validation_metrics.json"
    )

    predictions = pd.read_csv(
        directory / "validation_predictions.csv",
        float_precision="round_trip",
    )

    require(
        config["model_name"] == model_name,
        "Config model mismatch",
    )

    require(
        summary["model"] == model_name,
        "Summary model mismatch",
    )

    require(
        summary["test_evaluated"] is False,
        "Unexpected test evaluation status",
    )

    saved_labels, saved_probabilities, _ = (
        audit_predictions(
            predictions,
            saved_metrics,
            summary,
        )
    )

    set_seed(
        int(config["seed"]),
        deterministic=bool(
            config["deterministic"]
        ),
    )

    torch.set_num_threads(
        int(config["cpu_threads"])
    )

    model = build_model(
        model_name,
        num_classes=int(config["num_classes"]),
        in_channels=int(config["in_channels"]),
        dropout=float(config["dropout"]),
    ).to("cpu")

    actual_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    require(
        actual_parameters
        == expected_parameters
        == summary["parameters"],
        "Actual model parameter count mismatch",
    )

    last_record = verify_checkpoint(
        model=model,
        checkpoint_record=find_checkpoint(
            record, "last"
        ),
        expected_epoch=int(
            summary["epochs_completed"]
        ),
        expected_best_epoch=int(
            summary["best_epoch"]
        ),
    )

    best_record = verify_checkpoint(
        model=model,
        checkpoint_record=find_checkpoint(
            record, "best"
        ),
        expected_epoch=int(
            summary["best_epoch"]
        ),
        expected_best_epoch=int(
            summary["best_epoch"]
        ),
    )

    loader = build_validation_loader(
        config
    )

    replayed_labels, replayed_probabilities = (
        replay_predictions(
            model,
            loader,
        )
    )

    require(
        np.array_equal(
            saved_labels,
            replayed_labels,
        ),
        "Replayed validation labels differ "
        "from saved labels",
    )

    threshold = float(
        summary["decision_threshold"]
    )

    comparison = compare_replay(
        saved_probabilities,
        replayed_probabilities,
        threshold,
    )

    replayed_metrics = compute_metrics(
        replayed_labels,
        replayed_probabilities,
        threshold=threshold,
    )

    auc_difference = abs(
        replayed_metrics["roc_auc"]
        - saved_metrics["roc_auc"]
    )

    status = comparison["status"]

    if (
        status == "PASSED"
        and auc_difference > 1e-9
    ):
        status = "REVIEW_REQUIRED"

    return {
        "ablation_id": ablation_id,
        "model": model_name,
        "status": status,
        "parameters": actual_parameters,
        "validation_samples": len(
            replayed_labels
        ),
        "best_epoch": summary["best_epoch"],
        "last_epoch": summary[
            "epochs_completed"
        ],
        "saved_threshold": threshold,
        "saved_accuracy": saved_metrics[
            "accuracy"
        ],
        "replayed_accuracy": replayed_metrics[
            "accuracy"
        ],
        "saved_roc_auc": saved_metrics[
            "roc_auc"
        ],
        "replayed_roc_auc": replayed_metrics[
            "roc_auc"
        ],
        "absolute_auc_difference": float(
            auc_difference
        ),
        "replayed_balanced_accuracy": (
            replayed_metrics[
                "balanced_accuracy"
            ]
        ),
        "best_checkpoint": best_record,
        "last_checkpoint": last_record,
        "comparison": comparison,
        "test_evaluated": False,
    }


def run_verification(
    audit_path=AUDIT_PATH,
    report_root=REPORT_ROOT,
):
    report_root = Path(report_root)

    report_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    audit = load_json(audit_path)

    require(
        audit["status"] == "PASSED",
        "Ablation audit has not passed",
    )

    records = audit["experiments"]

    require(
        len(records) == len(RUNS),
        "Unexpected experiment count",
    )

    require(
        {
            record["ablation_id"]
            for record in records
        }
        == set(RUNS),
        "Missing or unexpected ablation IDs",
    )

    require(
        all(
            record["status"] == "PASSED"
            for record in records
        ),
        "Not all experiment records passed",
    )

    results = []

    tensor_hash_owners = {}

    for record in records:
        ablation_id = record["ablation_id"]

        try:
            result = verify_experiment(
                record
            )

            results.append(result)

            digest = result[
                "best_checkpoint"
            ]["tensor_sha256"]

            tensor_hash_owners.setdefault(
                digest, []
            ).append(ablation_id)

            comparison = result["comparison"]

            print(
                f"{ablation_id} | "
                f"{result['status']} | "
                f"MAE="
                f"{comparison['mean_absolute_difference']:.10e} | "
                f"MAX="
                f"{comparison['maximum_absolute_difference']:.10e} | "
                f"Disagreements="
                f"{comparison['prediction_disagreements']}"
            )

        except Exception as error:
            results.append({
                "ablation_id": ablation_id,
                "status": "FAILED",
                "error": str(error),
            })

            print(
                f"{ablation_id} | "
                f"FAILED | {error}"
            )

    duplicate_tensor_states = [
        {
            "tensor_sha256": digest,
            "models": owners,
        }
        for digest, owners
        in tensor_hash_owners.items()
        if len(owners) > 1
    ]

    passed = sum(
        result["status"] == "PASSED"
        for result in results
    )

    failed = sum(
        result["status"] == "FAILED"
        for result in results
    )

    review = sum(
        result["status"] == "REVIEW_REQUIRED"
        for result in results
    )

    if failed:
        overall_status = "FAILED"
    elif review or duplicate_tensor_states:
        overall_status = "REVIEW_REQUIRED"
    else:
        overall_status = "PASSED"

    report = {
        "status": overall_status,
        "total_experiments": len(results),
        "passed": passed,
        "failed": failed,
        "review_required": review,
        "probability_atol": ATOL,
        "probability_rtol": RTOL,
        "duplicate_best_tensor_states": (
            duplicate_tensor_states
        ),
        "test_evaluated": False,
        "training_performed": False,
        "limitations": [
            "Validation replay only",
            "No independent training reproduction",
            "Patient-level sample identity "
            "not independently verified",
            "No data leakage audit",
            "Distinct tensor hashes do not imply "
            "statistically independent models",
        ],
        "experiments": results,
    }

    save_json(
        report_root
        / "checkpoint_verification.json",
        report,
    )

    flat_results = []

    for result in results:
        flat = {
            key: value
            for key, value in result.items()
            if key not in {
                "best_checkpoint",
                "last_checkpoint",
                "comparison",
            }
        }

        if "comparison" in result:
            flat.update({
                key: value
                for key, value
                in result["comparison"].items()
                if key not in {
                    "status",
                    "disagreement_indices",
                }
            })

            flat["best_tensor_sha256"] = result[
                "best_checkpoint"
            ]["tensor_sha256"]

            flat["last_tensor_sha256"] = result[
                "last_checkpoint"
            ]["tensor_sha256"]

        flat_results.append(flat)

    pd.DataFrame(flat_results).to_csv(
        report_root
        / "checkpoint_verification_results.csv",
        index=False,
    )

    print("\n" + "=" * 72)
    print("CHECKPOINT VERIFICATION COMPLETED")
    print("=" * 72)
    print(f"Status: {overall_status}")
    print(f"Experiments: {len(results)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Review required: {review}")
    print(
        "Duplicate best tensor states: "
        f"{len(duplicate_tensor_states)}"
    )
    print("Training performed: False")
    print("Test evaluated: False")
    print(f"Reports saved in: {report_root}")
    print("=" * 72)

    return report


if __name__ == "__main__":
    result = run_verification()

    raise SystemExit(
        0 if result["status"] == "PASSED" else 1
    )
