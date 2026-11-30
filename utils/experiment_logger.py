
from __future__ import annotations

import csv
import json
import math
import os
import platform
import sys

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
import torch
import torchvision


def collect_environment() -> dict:

    return {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "python_version": platform.python_version(),
        "python_executable": sys.executable,

        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),

        "torch_version": str(torch.__version__),
        "torchvision_version": str(
            torchvision.__version__
        ),

        "numpy_version": np.__version__,
        "sklearn_version": sklearn.__version__,

        "cpu_threads": torch.get_num_threads(),

        "cuda_available": torch.cuda.is_available(),

        "deterministic_algorithms":
            torch.are_deterministic_algorithms_enabled(),
    }


class ExperimentLogger:

    def __init__(
        self,
        output_dir: str | Path,
    ) -> None:

        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.history = []

        if (
            (self.output_dir / "history.json").exists()
            or (self.output_dir / "history.csv").exists()
        ):
            raise FileExistsError(
                "Experiment history already exists"
            )

    def save_json(
        self,
        filename: str,
        data: dict | list,
    ) -> None:

        path = self.output_dir / filename
        temporary = path.with_suffix(".tmp")

        try:

            with temporary.open(
                "w", encoding="utf-8"
            ) as file:

                json.dump(
                    data,
                    file,
                    indent=4,
                    ensure_ascii=False,
                    allow_nan=False,
                )

            os.replace(temporary, path)

        finally:

            temporary.unlink(missing_ok=True)

    def save_environment(self) -> None:

        self.save_json(
            "environment.json",
            collect_environment(),
        )

    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        train_accuracy: float,
        train_roc_auc: float | None,
        val_loss: float,
        val_accuracy: float,
        val_roc_auc: float,
        learning_rate: float,
        duration_seconds: float,
    ) -> None:

        if epoch != len(self.history) + 1:
            raise ValueError("Invalid epoch order")

        record = {
            "epoch": int(epoch),

            "train_loss": float(train_loss),
            "train_accuracy": float(train_accuracy),

            "train_roc_auc": (
                float(train_roc_auc)
                if train_roc_auc is not None
                else None
            ),

            "val_loss": float(val_loss),
            "val_accuracy": float(val_accuracy),
            "val_roc_auc": float(val_roc_auc),

            "learning_rate": float(learning_rate),

            "duration_seconds": float(
                duration_seconds
            ),
        }

        for key, value in record.items():

            if value is not None:

                if not math.isfinite(value):
                    raise ValueError(
                        f"Non-finite value: {key}"
                    )

        for key in (
            "train_accuracy",
            "train_roc_auc",
            "val_accuracy",
            "val_roc_auc",
        ):

            value = record[key]

            if value is not None and not 0 <= value <= 1:
                raise ValueError(
                    f"Invalid metric: {key}"
                )

        for key in (
            "train_loss",
            "val_loss",
            "learning_rate",
            "duration_seconds",
        ):

            if record[key] < 0:
                raise ValueError(
                    f"Negative value: {key}"
                )

        self.history.append(record)

        self.save_history()

    def save_history(self) -> None:

        self.save_json(
            "history.json",
            self.history,
        )

        if not self.history:
            return

        path = self.output_dir / "history.csv"
        temporary = path.with_suffix(".tmp")

        try:

            with temporary.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=list(
                        self.history[0].keys()
                    ),
                )

                writer.writeheader()
                writer.writerows(self.history)

            os.replace(temporary, path)

        finally:

            temporary.unlink(missing_ok=True)

    def get_best_epoch(self) -> dict | None:

        if not self.history:
            return None

        return max(
            self.history,
            key=lambda row: row["val_roc_auc"],
        )

    def get_total_duration(self) -> float:

        return float(
            sum(
                row["duration_seconds"]
                for row in self.history
            )
        )
