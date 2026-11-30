
from __future__ import annotations

import argparse
import json
import subprocess
import sys

from pathlib import Path

import numpy as np
import pandas as pd

import main as project_main

from models.registry import available_model_names

from experiments.ablation_audit import (
    RUNS,
    PROTOCOL,
    require,
    load_json,
    save_json,
    sha256_file,
    audit_history,
    audit_predictions,
)

from experiments.clean_training import (
    MANIFEST_PATH,
    read_manifest,
    validate_formal_config,
    label_fingerprint,
)


SEEDS = (42, 123, 3407, 1337, 2026)

REPORT_ROOT = Path(
    "outputs/analysis/formal_experiments"
)

PLAN_PATH = REPORT_ROOT / "formal_plan.json"

CONFIG_PATH = Path("configs/default.json")

OUTPUT_ROOT = Path("outputs/formal")

SMOKE_PROVENANCE_PATH = (
    OUTPUT_ROOT
    / "clean_integration_smoke"
    / "seed_42"
    / "dataset_provenance.json"
)

EXPECTED_MANIFEST_SHA256 = (
    "a935cbb7c536b81f356187a1260448b64"
    "740858b5e121399c19a3acb4dc59bb0"
)

MODEL_ORDER = (
    "med_agcnet_v2",
    "ablation_a09",
    "ablation_a05",
    "simple_cnn",
    "ablation_a01",
    "ablation_a02",
    "ablation_a03",
    "ablation_a04",
    "ablation_a06",
    "ablation_a07",
    "ablation_a08",
    "ablation_a10",
    "ablation_a11",
    "ablation_a12",
    "sknet_cnn",
    "aff_cnn",
    "cbam_cnn",
    "gcnet_cnn",
    "efficientnet_b0",
    "resnet18",
)

EXPECTED_PARAMETERS = {
    model: parameters
    for model, _, parameters in RUNS.values()
}

EXPECTED_PARAMETERS.update({
    "resnet18": 11171266,
    "efficientnet_b0": 4009534,
    "cbam_cnn": 1185706,
    "gcnet_cnn": 1186368,
    "sknet_cnn": 488290,
    "aff_cnn": 530434,
})

FORMAL_PROTOCOL = {
    **PROTOCOL,
    "run_type": "formal",
}

FORMAL_PROTOCOL.pop("seed")


def experiment_name(model):
    return f"{model}_clean64_v1"


def build_jobs(
    models=MODEL_ORDER,
    seeds=SEEDS,
):
    require(
        len(models) == len(set(models)),
        "Duplicate model names",
    )

    require(
        len(seeds) == len(set(seeds)),
        "Duplicate seeds",
    )

    jobs = []

    for seed in seeds:
        for model in models:
            jobs.append({
                "job_id": len(jobs) + 1,
                "model": model,
                "seed": int(seed),
                "experiment_name": (
                    experiment_name(model)
                ),
            })

    return jobs


def job_directory(job):
    return (
        OUTPUT_ROOT
        / job["experiment_name"]
        / f"seed_{job['seed']}"
    )


def build_arguments(job):
    return [
        "--config",
        str(CONFIG_PATH),
        "--mode",
        "train",
        "--model",
        job["model"],
        "--epochs",
        "50",
        "--batch-size",
        "32",
        "--image-size",
        "64",
        "--lr",
        "0.0001",
        "--seed",
        str(job["seed"]),
        "--device",
        "cpu",
        "--cpu-threads",
        "4",
        "--output-dir",
        "outputs",
        "--experiment-name",
        job["experiment_name"],
        "--run-type",
        "formal",
    ]


def expected_config(job):
    parser = project_main.build_parser()

    args = parser.parse_args(
        build_arguments(job)
    )

    config = project_main.build_config(args)

    validate_formal_config(config)

    values = config.to_dict()

    for field, expected in (
        FORMAL_PROTOCOL.items()
    ):
        require(
            field in values
            and values[field] == expected,
            f"Formal protocol mismatch: "
            f"{field}: "
            f"{values.get(field)} != {expected}",
        )

    require(
        values["seed"] == job["seed"],
        "Seed mismatch",
    )

    require(
        values["model_name"] == job["model"],
        "Model mismatch",
    )

    require(
        values["experiment_name"]
        == job["experiment_name"],
        "Experiment name mismatch",
    )

    return values


def source_fingerprints():
    files = {
        Path("main.py"),
        CONFIG_PATH,
        Path("experiments/clean_training.py"),
        Path(
            "experiments/dataset_integrity_audit.py"
        ),
        Path(
            "experiments/deduplication_plan.py"
        ),
        Path(
            "experiments/ablation_audit.py"
        ),
        Path(
            "experiments/formal_runner.py"
        ),
    }

    for folder in (
        "models",
        "datasets",
        "training",
        "evaluation",
        "utils",
        "configs",
    ):
        files.update(
            Path(folder).rglob("*.py")
        )

    fingerprints = {}

    for path in sorted(files):
        require(
            path.is_file(),
            f"Missing source file: {path}",
        )

        fingerprints[
            path.as_posix()
        ] = sha256_file(path)

    return fingerprints


def build_plan():
    registry = set(
        available_model_names()
    )

    require(
        len(MODEL_ORDER) == 20
        and set(MODEL_ORDER) == registry,
        "Registry differs from formal model plan",
    )

    manifest, manifest_digest = read_manifest()

    require(
        manifest_digest
        == EXPECTED_MANIFEST_SHA256,
        "Manifest hash differs from "
        "verified clean dataset",
    )

    require(
        manifest["status"] == "PLAN_VALIDATED",
        "Manifest status is invalid",
    )

    require(
        manifest["counts"]["train_retained"]
        == 4682,
        "Unexpected clean training size",
    )

    require(
        manifest["counts"]["validation"]
        == 524,
        "Unexpected validation size",
    )

    smoke = load_json(
        SMOKE_PROVENANCE_PATH
    )

    require(
        smoke["status"] == "PASSED",
        "Clean integration smoke test failed",
    )

    require(
        smoke["manifest_sha256"]
        == manifest_digest,
        "Smoke manifest mismatch",
    )

    require(
        smoke["test_loader_locked"] is True,
        "Smoke test loader was not locked",
    )

    require(
        smoke["retained_fingerprints"]
        == manifest["retained_fingerprints"],
        "Smoke dataset fingerprint mismatch",
    )

    jobs = build_jobs()

    require(
        len(jobs) == 100,
        "Expected exactly 100 formal jobs",
    )

    for job in jobs:
        config = expected_config(job)

        require(
            Path(config["data_root"]).resolve()
            == Path(
                manifest["source_data_root"]
            ).resolve(),
            "Unexpected formal dataset root",
        )

    return {
        "schema_version": 1,
        "experiment_protocol": (
            "pneumoniamnist_clean64_v1"
        ),
        "total_jobs": len(jobs),
        "models": list(MODEL_ORDER),
        "seeds": list(SEEDS),
        "protocol": FORMAL_PROTOCOL,
        "manifest_path": str(
            MANIFEST_PATH.resolve()
        ),
        "manifest_sha256": manifest_digest,
        "dataset_counts": manifest["counts"],
        "source_fingerprints": (
            source_fingerprints()
        ),
        "retained_dataset_fingerprints": (
            manifest["retained_fingerprints"]
        ),
        "train_label_sha256": (
            smoke["train_label_sha256"]
        ),
        "validation_label_sha256": (
            smoke["validation_label_sha256"]
        ),
        "jobs": jobs,
    }


def verify_or_create_plan(
    path=PLAN_PATH,
    create=False,
):
    path = Path(path)

    current = build_plan()

    if path.exists():
        stored = load_json(path)

        require(
            stored == current,
            "Formal plan has changed. "
            "Do not continue training until reviewed.",
        )

        return stored

    require(
        create,
        "Formal plan does not exist. "
        "Run --plan first.",
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "x",
        encoding="utf-8",
    ) as file:
        json.dump(
            current,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    return current


def validate_completed_run(job, plan):
    directory = job_directory(job)

    config = load_json(
        directory / "config.json"
    )

    summary = load_json(
        directory / "training_summary.json"
    )

    provenance = load_json(
        directory / "dataset_provenance.json"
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

    require(
        config == expected_config(job),
        "Saved formal config mismatch",
    )

    require(
        summary["model"] == job["model"],
        "Summary model mismatch",
    )

    require(
        summary["seed"] == job["seed"],
        "Summary seed mismatch",
    )

    require(
        summary["run_type"] == "formal",
        "Unexpected run type",
    )

    require(
        summary["parameters"]
        == EXPECTED_PARAMETERS[job["model"]],
        "Parameter count mismatch",
    )

    require(
        summary["pretrained"] is False,
        "Unexpected pretrained weights",
    )

    require(
        summary["test_evaluated"] is False,
        "Test evaluation is forbidden",
    )

    require(
        summary["dataset"] == "pneumoniamnist"
        and summary["image_size"] == 64
        and summary["device"] == "cpu",
        "Invalid summary protocol",
    )

    require(
        Path(
            summary["output_directory"]
        ).resolve() == directory.resolve(),
        "Summary output directory mismatch",
    )

    require(
        provenance["status"] == "PASSED",
        "Dataset provenance did not pass",
    )

    require(
        provenance["manifest_sha256"]
        == plan["manifest_sha256"],
        "Manifest hash mismatch",
    )

    require(
        provenance["counts"]
        == plan["dataset_counts"],
        "Dataset count mismatch",
    )

    require(
        provenance["retained_fingerprints"]
        == plan["retained_dataset_fingerprints"],
        "Dataset fingerprint mismatch",
    )

    for field in (
        "train_label_sha256",
        "validation_label_sha256",
    ):
        require(
            provenance[field] == plan[field],
            f"Label fingerprint mismatch: {field}",
        )

    require(
        provenance["model"] == job["model"]
        and provenance["seed"] == job["seed"]
        and provenance["run_type"] == "formal",
        "Provenance experiment mismatch",
    )

    require(
        provenance["test_loader_locked"] is True,
        "Test loader not locked",
    )

    for field in (
        "train_validation_exact_overlap",
        "train_test_exact_overlap",
        "validation_test_exact_overlap",
        "internal_training_duplicates",
    ):
        require(
            provenance[field] == 0,
            f"Dataset integrity violation: {field}",
        )

    require(
        threshold_data["source_split"]
        == "validation",
        "Invalid threshold source",
    )

    require(
        threshold_data["test_evaluated"] is False,
        "Unexpected test threshold evaluation",
    )

    require(
        np.isclose(
            threshold_data["threshold"],
            summary["decision_threshold"],
            rtol=1e-9,
            atol=1e-12,
        ),
        "Threshold file mismatch",
    )

    audit_history(
        history,
        summary,
        config,
    )

    labels, _, _ = audit_predictions(
        predictions,
        metrics,
        summary,
    )

    require(
        label_fingerprint(labels)
        == plan["validation_label_sha256"],
        "Saved validation label order changed",
    )

    checkpoint_hashes = {}

    for filename in (
        "best_model.pt",
        "last_model.pt",
    ):
        path = directory / filename

        require(
            path.is_file()
            and path.stat().st_size > 0,
            f"Missing checkpoint: {filename}",
        )

        checkpoint_hashes[filename] = (
            sha256_file(path)
        )

    return {
        "status": "COMPLETED",
        "parameters": summary["parameters"],
        "epochs_completed": (
            summary["epochs_completed"]
        ),
        "best_epoch": summary["best_epoch"],
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": (
            metrics["balanced_accuracy"]
        ),
        "roc_auc": metrics["roc_auc"],
        "pr_auc": metrics["pr_auc"],
        "f1": metrics["f1"],
        "sensitivity": metrics["sensitivity"],
        "specificity": metrics["specificity"],
        "mcc": metrics["mcc"],
        "decision_threshold": (
            summary["decision_threshold"]
        ),
        "duration_seconds": (
            summary["total_duration_seconds"]
        ),
        "best_checkpoint_sha256": (
            checkpoint_hashes["best_model.pt"]
        ),
        "last_checkpoint_sha256": (
            checkpoint_hashes["last_model.pt"]
        ),
        "test_evaluated": False,
    }


def inspect_job(job, plan):
    directory = job_directory(job)

    row = {
        **job,
        "directory": str(directory),
    }

    if not directory.exists():
        return {
            **row,
            "status": "PENDING",
        }

    try:
        result = validate_completed_run(
            job,
            plan,
        )

        return {
            **row,
            **result,
        }

    except Exception as error:
        return {
            **row,
            "status": "INVALID_OR_INCOMPLETE",
            "error": str(error),
        }


def summarize_status(rows):
    completed = sum(
        row["status"] == "COMPLETED"
        for row in rows
    )

    pending = sum(
        row["status"] == "PENDING"
        for row in rows
    )

    invalid = sum(
        row["status"]
        == "INVALID_OR_INCOMPLETE"
        for row in rows
    )

    require(
        completed + pending + invalid
        == len(rows),
        "Unknown job status",
    )

    return {
        "total_jobs": len(rows),
        "completed": completed,
        "pending": pending,
        "invalid_or_incomplete": invalid,
        "progress_percent": (
            100.0 * completed / len(rows)
            if rows else 0.0
        ),
    }


def report_status(plan):
    rows = [
        inspect_job(job, plan)
        for job in plan["jobs"]
    ]

    summary = summarize_status(rows)

    REPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(rows).to_csv(
        REPORT_ROOT / "formal_status.csv",
        index=False,
    )

    save_json(
        REPORT_ROOT / "formal_status.json",
        {
            **summary,
            "manifest_sha256": (
                plan["manifest_sha256"]
            ),
            "test_evaluated": False,
            "jobs": rows,
        },
    )

    print("\n" + "=" * 72)
    print("FORMAL EXPERIMENT STATUS")
    print("=" * 72)

    print(
        f"Total jobs: "
        f"{summary['total_jobs']}"
    )

    print(
        f"Completed: "
        f"{summary['completed']}"
    )

    print(
        f"Pending: "
        f"{summary['pending']}"
    )

    print(
        f"Invalid or incomplete: "
        f"{summary['invalid_or_incomplete']}"
    )

    print(
        f"Progress: "
        f"{summary['progress_percent']:.2f}%"
    )

    for row in rows:
        if (
            row["status"]
            == "INVALID_OR_INCOMPLETE"
        ):
            print(
                f"REVIEW | "
                f"{row['model']} | "
                f"Seed={row['seed']} | "
                f"{row.get('error')}"
            )

    print("Test evaluated: False")
    print("=" * 72)

    return rows, summary


def execute_pending(plan, limit=1):
    require(
        type(limit) is int and limit > 0,
        "Limit must be a positive integer",
    )

    rows, summary = report_status(plan)

    require(
        summary["invalid_or_incomplete"] == 0,
        "Incomplete or invalid runs require review",
    )

    pending = [
        job
        for job in rows
        if job["status"] == "PENDING"
    ]

    for job in pending[:limit]:
        # Verify frozen source files before each job.
        require(
            source_fingerprints()
            == plan["source_fingerprints"],
            "Training source files have changed",
        )

        _, digest = read_manifest()

        require(
            digest == plan["manifest_sha256"],
            "Dataset manifest has changed",
        )

        require(
            not job_directory(job).exists(),
            "Run directory already exists",
        )

        command = [
            sys.executable,
            "-m",
            "experiments.clean_training",
            *build_arguments(job),
        ]

        print("\n" + "=" * 72)
        print(
            f"STARTING FORMAL JOB "
            f"{job['job_id']}/"
            f"{plan['total_jobs']}"
        )

        print(
            f"Model: {job['model']}"
        )

        print(
            f"Seed: {job['seed']}"
        )

        print("=" * 72, flush=True)

        completed = subprocess.run(
            command,
            check=False,
        )

        if completed.returncode != 0:
            report_status(plan)

            raise RuntimeError(
                "Formal training failed. "
                "Existing artifacts were preserved."
            )

        result = inspect_job(job, plan)

        if result["status"] != "COMPLETED":
            report_status(plan)

            raise RuntimeError(
                "Post-training validation failed: "
                f"{result.get('error')}"
            )

        print(
            f"VERIFIED | "
            f"{job['model']} | "
            f"Seed={job['seed']} | "
            f"AUC={result['roc_auc']:.8f}"
        )

        report_status(plan)


def main(argv=None):
    parser = argparse.ArgumentParser()

    actions = (
        parser.add_mutually_exclusive_group(
            required=True
        )
    )

    actions.add_argument(
        "--plan",
        action="store_true",
    )

    actions.add_argument(
        "--status",
        action="store_true",
    )

    actions.add_argument(
        "--execute",
        action="store_true",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=1,
    )

    args = parser.parse_args(argv)

    plan = verify_or_create_plan(
        create=args.plan,
    )

    if args.plan:
        print(
            f"Formal plan verified: "
            f"{PLAN_PATH}"
        )

        report_status(plan)

    elif args.status:
        report_status(plan)

    elif args.execute:
        execute_pending(
            plan,
            limit=args.limit,
        )


if __name__ == "__main__":
    main()
