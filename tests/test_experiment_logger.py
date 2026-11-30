
import csv
import json

import pytest

from utils.experiment_logger import (
    ExperimentLogger,
    collect_environment,
)


def add_epoch(
    logger,
    epoch=1,
    val_auc=0.85,
):

    logger.log_epoch(
        epoch=epoch,
        train_loss=0.45,
        train_accuracy=0.80,
        train_roc_auc=0.88,
        val_loss=0.50,
        val_accuracy=0.79,
        val_roc_auc=val_auc,
        learning_rate=1e-4,
        duration_seconds=12.5,
    )


def test_environment():

    environment = collect_environment()

    assert "python_version" in environment
    assert "torch_version" in environment
    assert "cpu_threads" in environment
    assert "cuda_available" in environment


def test_environment_file(tmp_path):

    logger = ExperimentLogger(tmp_path)

    logger.save_environment()

    path = tmp_path / "environment.json"

    assert path.exists()

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert "torch_version" in data


def test_history_files(tmp_path):

    logger = ExperimentLogger(tmp_path)

    add_epoch(logger)

    json_path = tmp_path / "history.json"
    csv_path = tmp_path / "history.csv"

    assert json_path.exists()
    assert csv_path.exists()

    history = json.loads(
        json_path.read_text(encoding="utf-8")
    )

    assert len(history) == 1
    assert history[0]["epoch"] == 1

    with csv_path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        rows = list(csv.DictReader(file))

    assert len(rows) == 1
    assert rows[0]["epoch"] == "1"


def test_best_epoch(tmp_path):

    logger = ExperimentLogger(tmp_path)

    add_epoch(logger, 1, 0.80)
    add_epoch(logger, 2, 0.90)
    add_epoch(logger, 3, 0.85)

    best = logger.get_best_epoch()

    assert best["epoch"] == 2
    assert best["val_roc_auc"] == 0.90


def test_total_duration(tmp_path):

    logger = ExperimentLogger(tmp_path)

    add_epoch(logger, 1)
    add_epoch(logger, 2)

    assert logger.get_total_duration() == 25.0


def test_invalid_epoch_order(tmp_path):

    logger = ExperimentLogger(tmp_path)

    with pytest.raises(ValueError):

        add_epoch(logger, epoch=3)


def test_invalid_metric(tmp_path):

    logger = ExperimentLogger(tmp_path)

    with pytest.raises(ValueError):

        add_epoch(
            logger,
            val_auc=float("nan"),
        )

    assert len(logger.history) == 0


def test_prevent_overwrite(tmp_path):

    logger = ExperimentLogger(tmp_path)

    add_epoch(logger)

    with pytest.raises(FileExistsError):

        ExperimentLogger(tmp_path)
