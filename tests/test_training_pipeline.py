
import json

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import torch
import torch.nn as nn

from torch.utils.data import (
    DataLoader,
    TensorDataset,
)

from configs.training_config import TrainingConfig

from models.registry import (
    available_model_names,
)

from evaluation.metrics import compute_metrics

import training.pipeline as pipeline

from main import (
    build_parser,
    build_config,
)


# =====================================================
# 1. Lightweight test model
# =====================================================

class TinyModel(nn.Module):

    def __init__(
        self,
        num_classes=2,
        in_channels=1,
        dropout=0.2,
    ):

        super().__init__()

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(dropout),

            nn.Linear(
                in_channels,
                num_classes,
            ),
        )

    def forward(self, x):

        x = self.pool(x)

        return self.classifier(x)

    def count_parameters(self):

        return sum(

            parameter.numel()

            for parameter in self.parameters()

            if parameter.requires_grad
        )


# =====================================================
# 2. Forbidden test loader
# =====================================================

class ForbiddenTestLoader:

    def __init__(self):

        self.accessed = False

    def __iter__(self):

        self.accessed = True

        raise AssertionError(
            "Test loader must never be iterated"
        )


# =====================================================
# 3. Synthetic experiment fixture
# =====================================================

@pytest.fixture
def training_fixture(
    tmp_path,
    monkeypatch,
):

    generator = torch.Generator()

    generator.manual_seed(42)

    train_images = torch.randn(

        12, 1, 16, 16,

        generator=generator,
    )

    train_labels = torch.tensor(

        [0, 1] * 6,

        dtype=torch.long,
    )

    val_images = torch.randn(

        8, 1, 16, 16,

        generator=generator,
    )

    val_labels = torch.tensor(

        [0, 1] * 4,

        dtype=torch.long,
    )

    train_dataset = TensorDataset(

        train_images,

        train_labels,
    )

    val_dataset = TensorDataset(

        val_images,

        val_labels,
    )

    train_loader = DataLoader(

        train_dataset,

        batch_size=4,

        shuffle=False,
    )

    val_loader = DataLoader(

        val_dataset,

        batch_size=4,

        shuffle=False,
    )

    forbidden_loader = ForbiddenTestLoader()

    selected_models = []

    def fake_build_model(

        model_name="med_agcnet_v2",

        num_classes=2,

        in_channels=1,

        dropout=0.2,
    ):

        selected_models.append(
            model_name
        )

        return TinyModel(

            num_classes=num_classes,

            in_channels=in_channels,

            dropout=dropout,
        )

    def fake_build_dataloaders(
        **kwargs,
    ):

        return {

            "train": train_loader,

            "val": val_loader,

            "test": forbidden_loader,
        }

    monkeypatch.setattr(

        pipeline,

        "build_model",

        fake_build_model,
    )

    monkeypatch.setattr(

        pipeline,

        "build_dataloaders",

        fake_build_dataloaders,
    )

    config = TrainingConfig(

        epochs=2,

        batch_size=4,

        num_workers=0,

        cpu_threads=1,

        patience=3,

        device="cpu",

        output_dir=str(tmp_path),

        experiment_name="pipeline_test",

        run_type="pilot",

        seed=42,
    )

    return {

        "config": config,

        "test_loader": forbidden_loader,

        "selected_models": selected_models,
    }


# =====================================================
# 4. Experiment artifacts
# =====================================================

def test_pipeline_artifacts(
    training_fixture,
):

    config = training_fixture["config"]

    result = pipeline.run_training(

        config,

        show_progress=False,
    )

    run_dir = Path(
        result["output_directory"]
    )

    expected_files = [

        "config.json",

        "environment.json",

        "history.csv",

        "history.json",

        "threshold.json",

        "validation_metrics.json",

        "validation_predictions.csv",

        "training_summary.json",
    ]

    for filename in expected_files:

        assert (
            run_dir / filename
        ).is_file()

    checkpoint_files = [

        path

        for path in run_dir.rglob("*")

        if path.is_file()

        and path.suffix in (
            ".pt", ".pth", ".ckpt"
        )
    ]

    assert len(checkpoint_files) >= 2

    assert result["epochs_completed"] == 2

    assert result["model"] == "med_agcnet_v2"

    assert result["parameters"] > 0

    assert result["test_evaluated"] is False


# =====================================================
# 5. Best checkpoint selection
# =====================================================

def test_pipeline_best_epoch(
    training_fixture,
):

    result = pipeline.run_training(

        training_fixture["config"],

        show_progress=False,
    )

    run_dir = Path(
        result["output_directory"]
    )

    history = pd.read_csv(
        run_dir / "history.csv"
    )

    best_index = history[
        "val_roc_auc"
    ].idxmax()

    expected_epoch = int(

        history.loc[
            best_index,
            "epoch",
        ]
    )

    expected_auc = float(

        history.loc[
            best_index,
            "val_roc_auc",
        ]
    )

    assert result["best_epoch"] == expected_epoch

    assert result[
        "best_validation_roc_auc"
    ] == pytest.approx(
        expected_auc
    )


# =====================================================
# 6. Threshold and prediction reproducibility
# =====================================================

def test_pipeline_threshold(
    training_fixture,
):

    result = pipeline.run_training(

        training_fixture["config"],

        show_progress=False,
    )

    run_dir = Path(
        result["output_directory"]
    )

    threshold_data = json.loads(

        (
            run_dir / "threshold.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    saved_metrics = json.loads(

        (
            run_dir / "validation_metrics.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    predictions = pd.read_csv(

        run_dir / "validation_predictions.csv",

        engine="c",

        float_precision="round_trip",
    )

    threshold = float(
        threshold_data["threshold"]
    )

    assert 0 <= threshold <= 1

    assert threshold == result[
        "decision_threshold"
    ]

    probabilities = predictions[
        "positive_probability"
    ].to_numpy()

    labels = predictions[
        "true_label"
    ].to_numpy()

    expected = (
        probabilities >= threshold
    ).astype(int)

    assert np.array_equal(

        predictions[
            "predicted_label"
        ].to_numpy(),

        expected,
    )

    recomputed = compute_metrics(

        labels,

        probabilities,

        threshold=threshold,
    )

    assert saved_metrics[
        "accuracy"
    ] == pytest.approx(
        recomputed["accuracy"]
    )

    assert saved_metrics[
        "balanced_accuracy"
    ] == pytest.approx(
        recomputed["balanced_accuracy"]
    )

    assert saved_metrics[
        "confusion_matrix"
    ] == recomputed[
        "confusion_matrix"
    ]


# =====================================================
# 7. Prevent experiment overwriting
# =====================================================

def test_pipeline_refuses_overwrite(
    training_fixture,
):

    config = training_fixture["config"]

    pipeline.run_training(

        config,

        show_progress=False,
    )

    with pytest.raises(
        FileExistsError
    ):

        pipeline.run_training(

            config,

            show_progress=False,
        )


# =====================================================
# 8. Prevent test set evaluation
# =====================================================

def test_no_test_evaluation(
    training_fixture,
):

    result = pipeline.run_training(

        training_fixture["config"],

        show_progress=False,
    )

    assert result["test_evaluated"] is False

    assert training_fixture[
        "test_loader"
    ].accessed is False


# =====================================================
# 9. Selected baseline reaches the model factory
# =====================================================

@pytest.mark.parametrize(

    "model_name",

    [
        "simple_cnn",
        "aff_cnn",
    ],
)
def test_pipeline_selects_baseline(

    training_fixture,

    model_name,
):

    config = training_fixture["config"]

    config.model_name = model_name

    config.validate()

    result = pipeline.run_training(

        config,

        show_progress=False,
    )

    assert result["model"] == model_name

    assert training_fixture[
        "selected_models"
    ] == [model_name]

    run_dir = Path(
        result["output_directory"]
    )

    saved_config = json.loads(

        (
            run_dir / "config.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    assert saved_config[
        "model_name"
    ] == model_name

    assert result["test_evaluated"] is False


# =====================================================
# 10. TrainingConfig accepts every registered model
# =====================================================

@pytest.mark.parametrize(

    "model_name",

    available_model_names(),
)
def test_config_accepts_registry_models(
    model_name,
):

    config = TrainingConfig(

        model_name=model_name,
    )

    assert config.model_name == model_name


# =====================================================
# 11. CLI architecture selection
# =====================================================

def test_cli_model_override():

    parser = build_parser()

    args = parser.parse_args([

        "--mode", "train",

        "--model", "resnet18",

        "--epochs", "3",

        "--image-size", "64",

        "--seed", "123",

        "--device", "cpu",
    ])

    config = build_config(args)

    assert config.model_name == "resnet18"

    assert config.epochs == 3

    assert config.image_size == 64

    assert config.seed == 123

    assert config.device == "cpu"

    assert config.experiment_name == (
        "resnet18_pneumonia64"
    )


# =====================================================
# 12. Preserve JSON configuration settings
# =====================================================

def test_cli_preserves_config(
    tmp_path,
):

    config_path = (
        tmp_path / "config.json"
    )

    original = TrainingConfig(

        model_name="aff_cnn",

        experiment_name="custom_aff",

        epochs=20,

        seed=123,

        weighted_loss=True,

        early_stopping=False,

        dropout=0.1,
    )

    original.save(config_path)

    parser = build_parser()

    args = parser.parse_args([

        "--mode", "train",

        "--config", str(config_path),

        "--epochs", "5",
    ])

    config = build_config(args)

    assert config.model_name == "aff_cnn"

    assert config.experiment_name == "custom_aff"

    assert config.epochs == 5

    assert config.seed == 123

    assert config.weighted_loss is True

    assert config.early_stopping is False

    assert config.dropout == pytest.approx(
        0.1
    )


# =====================================================
# 13. Reject invalid CLI models
# =====================================================

def test_cli_invalid_model():

    parser = build_parser()

    with pytest.raises(SystemExit):

        parser.parse_args([

            "--mode", "train",

            "--model", "unknown_model",
        ])
