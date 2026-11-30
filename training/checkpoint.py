
from __future__ import annotations

import math
import os

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class CheckpointManager:
    """
    Save and restore the best model based on
    validation ROC-AUC.
    """

    def __init__(
        self,
        output_dir: str | Path,
        monitor: str = "roc_auc",
    ) -> None:

        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.monitor = monitor

        self.best_score = float("-inf")
        self.best_epoch = None

        self.best_path = (
            self.output_dir / "best_model.pt"
        )

        self.last_path = (
            self.output_dir / "last_model.pt"
        )

    @staticmethod
    def atomic_save(
        state: dict,
        path: Path,
    ) -> None:

        temporary_path = path.with_suffix(
            ".tmp"
        )

        try:
            torch.save(state, temporary_path)

            os.replace(
                temporary_path,
                path,
            )

        finally:
            temporary_path.unlink(
                missing_ok=True
            )

    def update(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        epoch: int,
        score: float,
        config: dict,
        metrics: dict,
    ) -> bool:

        if epoch < 1:
            raise ValueError("Invalid epoch")

        if not math.isfinite(score):
            raise ValueError("Non-finite score")

        improved = score > self.best_score

        if improved:
            self.best_score = float(score)
            self.best_epoch = int(epoch)

        state = {
            "epoch": int(epoch),

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "scheduler_state_dict":
                scheduler.state_dict()
                if scheduler is not None
                else None,

            "monitor": self.monitor,

            "score": float(score),

            "best_score": self.best_score,

            "best_epoch": self.best_epoch,

            "config": config,

            "metrics": metrics,
        }

        if improved:

            self.atomic_save(
                state,
                self.best_path,
            )

        self.atomic_save(
            state,
            self.last_path,
        )

        return improved

    def load(
        self,
        model: nn.Module,
        checkpoint_type: str = "best",
        optimizer=None,
        scheduler=None,
        device: str = "cpu",
    ) -> dict:

        if checkpoint_type == "best":

            path = self.best_path

        elif checkpoint_type == "last":

            path = self.last_path

        else:

            raise ValueError(
                "Invalid checkpoint type"
            )

        if not path.exists():

            raise FileNotFoundError(path)

        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=True,
        )

        if checkpoint["monitor"] != self.monitor:
            raise ValueError("Monitor mismatch")

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        if optimizer is not None:

            optimizer.load_state_dict(
                checkpoint["optimizer_state_dict"]
            )

        if (
            scheduler is not None
            and checkpoint["scheduler_state_dict"]
            is not None
        ):

            scheduler.load_state_dict(
                checkpoint["scheduler_state_dict"]
            )

        self.best_score = checkpoint["best_score"]
        self.best_epoch = checkpoint["best_epoch"]

        return checkpoint
