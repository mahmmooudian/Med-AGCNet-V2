
from __future__ import annotations

import json
import math

from dataclasses import dataclass, asdict
from pathlib import Path

from models.registry import validate_model_name


@dataclass
class TrainingConfig:

    # Model configuration

    model_name: str = "med_agcnet_v2"
    num_classes: int = 2
    in_channels: int = 1
    dropout: float = 0.2

    # Dataset configuration

    dataset_name: str = "pneumoniamnist"
    data_root: str = "data/medmnist"

    image_size: int = 64
    batch_size: int = 32
    num_workers: int = 0

    # Optimization configuration

    epochs: int = 50
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    min_learning_rate: float = 1e-6

    optimizer: str = "adamw"
    scheduler: str = "cosine_annealing"

    loss_function: str = "cross_entropy"
    weighted_loss: bool = False

    # Checkpoint configuration

    monitor_metric: str = "roc_auc"
    monitor_mode: str = "max"

    # Early stopping

    early_stopping: bool = True
    patience: int = 10
    min_delta: float = 0.0

    # Decision threshold

    threshold_objective: str = (
        "balanced_accuracy"
    )

    # Reproducibility

    seed: int = 42
    deterministic: bool = True

    # Hardware

    device: str = "cpu"
    cpu_threads: int = 4

    # Experiment management

    output_dir: str = "outputs"
    experiment_name: str = "v2_pneumonia64"
    run_type: str = "pilot"

    def __post_init__(self):

        self.validate()

    def validate(self) -> None:

        # Model validation

        validate_model_name(
            self.model_name
        )

        if self.num_classes != 2:

            raise ValueError(
                "Current pipeline is binary"
            )

        if self.in_channels != 1:

            raise ValueError(
                "Expected grayscale input"
            )

        if not 0 <= self.dropout < 1:

            raise ValueError(
                "Invalid dropout"
            )

        # Dataset validation

        if self.dataset_name != "pneumoniamnist":

            raise ValueError(
                "Unsupported dataset"
            )

        if self.image_size not in (
            28, 64, 128, 224
        ):

            raise ValueError(
                "Invalid image size"
            )

        if self.batch_size < 1:

            raise ValueError(
                "Invalid batch size"
            )

        if self.num_workers < 0:

            raise ValueError(
                "Invalid num_workers"
            )

        # Optimization validation

        if self.epochs < 1:

            raise ValueError(
                "Invalid number of epochs"
            )

        if (
            not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):

            raise ValueError(
                "Learning rate must be positive"
            )

        if (
            not math.isfinite(
                self.min_learning_rate
            )
            or self.min_learning_rate < 0
            or self.min_learning_rate
            > self.learning_rate
        ):

            raise ValueError(
                "Invalid minimum learning rate"
            )

        if (
            not math.isfinite(self.weight_decay)
            or self.weight_decay < 0
        ):

            raise ValueError(
                "Invalid weight decay"
            )

        if self.optimizer != "adamw":

            raise ValueError(
                "Unsupported optimizer"
            )

        if self.scheduler != "cosine_annealing":

            raise ValueError(
                "Unsupported scheduler"
            )

        if self.loss_function != "cross_entropy":

            raise ValueError(
                "Unsupported loss function"
            )

        # Checkpoint validation

        if self.monitor_metric != "roc_auc":

            raise ValueError(
                "Expected ROC-AUC monitoring"
            )

        if self.monitor_mode != "max":

            raise ValueError(
                "Expected maximization mode"
            )

        # Early stopping validation

        if self.patience < 1:

            raise ValueError(
                "Invalid patience"
            )

        if (
            not math.isfinite(self.min_delta)
            or self.min_delta < 0
        ):

            raise ValueError(
                "Invalid min_delta"
            )

        if (
            self.threshold_objective
            != "balanced_accuracy"
        ):

            raise ValueError(
                "Invalid threshold objective"
            )

        # Reproducibility validation

        if not 0 <= self.seed <= 2**32 - 1:

            raise ValueError(
                "Invalid seed"
            )

        # Hardware validation

        if self.device not in (
            "cpu", "cuda"
        ):

            raise ValueError(
                "Invalid device"
            )

        if self.cpu_threads < 1:

            raise ValueError(
                "Invalid cpu_threads"
            )

        # Experiment validation

        if self.run_type not in (
            "pilot", "formal"
        ):

            raise ValueError(
                "Invalid run type"
            )

        for field_name in (
            "data_root",
            "output_dir",
            "experiment_name",
        ):

            value = getattr(
                self, field_name
            )

            if (
                not isinstance(value, str)
                or not value.strip()
            ):

                raise ValueError(
                    f"Invalid {field_name}"
                )

        if (
            self.experiment_name in (".", "..")
            or "/" in self.experiment_name
            or "\\" in self.experiment_name
            or any(
                char in self.experiment_name
                for char in '<>:"|?*'
            )
            or self.experiment_name.endswith(
                (".", " ")
            )
        ):

            raise ValueError(
                "Invalid experiment name"
            )

    def to_dict(self) -> dict:

        return asdict(self)

    def save(self, path):

        self.validate()

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_text(

            json.dumps(
                self.to_dict(),
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            ),

            encoding="utf-8",
        )

        return path

    @classmethod
    def load(cls, path):

        path = Path(path)

        data = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

        if not isinstance(data, dict):

            raise ValueError(
                "Configuration must be a JSON object"
            )

        return cls(**data)
