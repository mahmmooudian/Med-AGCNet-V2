
import pytest

from experiments.formal_runner import (
    MODEL_ORDER,
    SEEDS,
    EXPECTED_PARAMETERS,
    build_jobs,
    build_arguments,
    expected_config,
    experiment_name,
    job_directory,
    summarize_status,
)


def test_formal_experiment_count():
    jobs = build_jobs()

    assert len(MODEL_ORDER) == 20
    assert len(SEEDS) == 5

    assert len(jobs) == 100

    combinations = {
        (job["model"], job["seed"])
        for job in jobs
    }

    assert len(combinations) == 100

    assert [
        job["job_id"]
        for job in jobs
    ] == list(range(1, 101))


def test_expected_parameters():
    assert (
        set(EXPECTED_PARAMETERS)
        == set(MODEL_ORDER)
    )

    assert EXPECTED_PARAMETERS[
        "med_agcnet_v2"
    ] == 571286

    assert EXPECTED_PARAMETERS[
        "ablation_a09"
    ] == 571286


def test_first_formal_job():
    first = build_jobs()[0]

    assert first["model"] == (
        "med_agcnet_v2"
    )

    assert first["seed"] == 42

    assert first["job_id"] == 1

    assert first["experiment_name"] == (
        "med_agcnet_v2_clean64_v1"
    )


def test_duplicate_models_rejected():
    with pytest.raises(
        ValueError,
        match="Duplicate model names",
    ):
        build_jobs(
            models=("simple_cnn", "simple_cnn"),
            seeds=(42,),
        )


def test_duplicate_seeds_rejected():
    with pytest.raises(
        ValueError,
        match="Duplicate seeds",
    ):
        build_jobs(
            models=("simple_cnn",),
            seeds=(42, 42),
        )


def test_formal_arguments():
    job = build_jobs()[0]

    arguments = build_arguments(job)

    assert "--run-type" in arguments

    index = arguments.index("--run-type")

    assert arguments[index + 1] == "formal"

    assert "--weighted-loss" not in arguments

    assert "--no-early-stopping" not in arguments

    assert "--download" not in arguments


def test_expected_formal_config():
    config = expected_config(
        build_jobs()[0]
    )

    assert config["run_type"] == "formal"
    assert config["epochs"] == 50
    assert config["batch_size"] == 32
    assert config["image_size"] == 64
    assert config["seed"] == 42
    assert config["cpu_threads"] == 4

    assert config["early_stopping"] is True
    assert config["weighted_loss"] is False

    assert config["learning_rate"] == 1e-4

    assert config["monitor_metric"] == (
        "roc_auc"
    )

    assert config["threshold_objective"] == (
        "balanced_accuracy"
    )


def test_unique_run_directories():
    jobs = build_jobs()

    paths = {
        job_directory(job)
        for job in jobs
    }

    assert len(paths) == 100

    assert all(
        "clean_integration_smoke"
        not in str(path)
        for path in paths
    )


def test_experiment_name():
    assert experiment_name(
        "simple_cnn"
    ) == "simple_cnn_clean64_v1"


def test_status_summary():
    rows = [
        {"status": "COMPLETED"},
        {"status": "COMPLETED"},
        {"status": "PENDING"},
        {
            "status": (
                "INVALID_OR_INCOMPLETE"
            )
        },
    ]

    result = summarize_status(rows)

    assert result["total_jobs"] == 4
    assert result["completed"] == 2
    assert result["pending"] == 1

    assert (
        result["invalid_or_incomplete"]
        == 1
    )

    assert result["progress_percent"] == 50.0
