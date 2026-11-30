
from __future__ import annotations

import csv
import time

from pathlib import Path

import numpy as np
import torch

from configs.training_config import TrainingConfig

from models.registry import (
    build_model,
    count_trainable_parameters,
)

from datasets.dataloader import build_dataloaders

from training.engine import (
    train_one_epoch,
    validate_one_epoch,
)

from training.optimization import (
    build_optimizer,
    build_scheduler,
    build_criterion,
)

from training.checkpoint import CheckpointManager
from training.early_stopping import EarlyStopping

from evaluation.metrics import (
    compute_metrics,
    optimize_threshold,
)

from utils.reproducibility import set_seed

from utils.experiment_logger import ExperimentLogger


# =====================================================
# 1. Resolve computation device
# =====================================================

def resolve_device(
    config: TrainingConfig,
) -> torch.device:

    if config.device == "cuda":

        if not torch.cuda.is_available():

            raise RuntimeError(
                "CUDA was requested but is unavailable"
            )

    if config.device == "cpu":

        torch.set_num_threads(
            config.cpu_threads
        )

    return torch.device(
        config.device
    )


# =====================================================
# 2. Prepare experiment directory
# =====================================================

def prepare_run_directory(
    config: TrainingConfig,
) -> Path:

    run_dir = (

        Path(config.output_dir)

        / config.run_type

        / config.experiment_name

        / f"seed_{config.seed}"
    )

    # Protect all previous experiment artifacts.

    if run_dir.exists():

        raise FileExistsError(
            f"Experiment directory already exists: "
            f"{run_dir}"
        )

    run_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    return run_dir


# =====================================================
# 3. Extract training labels for weighted loss
# =====================================================

def get_training_labels(train_loader):

    dataset = train_loader.dataset

    if hasattr(dataset, "labels"):

        labels = dataset.labels

    elif hasattr(dataset, "targets"):

        labels = dataset.targets

    elif hasattr(dataset, "tensors"):

        labels = dataset.tensors[1]

    else:

        raise ValueError(
            "Training dataset does not expose labels "
            "required for weighted loss"
        )

    if isinstance(labels, torch.Tensor):

        labels = (
            labels.detach()
            .cpu()
            .numpy()
        )

    labels = np.asarray(
        labels
    ).reshape(-1)

    if len(labels) != len(dataset):

        raise ValueError(
            "Training label count mismatch"
        )

    return labels


# =====================================================
# 4. Save validation predictions
# =====================================================

def save_validation_predictions(
    output_path,
    labels,
    probabilities,
    threshold: float,
):

    output_path = Path(output_path)

    labels = np.asarray(
        labels
    ).reshape(-1)

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    ).reshape(-1)

    if len(labels) != len(probabilities):

        raise ValueError(
            "Prediction and label count mismatch"
        )

    with output_path.open(

        mode="w",

        newline="",

        encoding="utf-8",

    ) as file:

        writer = csv.writer(file)

        writer.writerow([

            "sample_index",

            "true_label",

            "positive_probability",

            "predicted_label",
        ])

        for index, (label, probability) in enumerate(
            zip(labels, probabilities)
        ):

            probability = float(
                probability
            )

            writer.writerow([

                index,

                int(label),

                probability,

                int(probability >= threshold),
            ])


# =====================================================
# 5. Universal training pipeline
# =====================================================

def run_training(
    config: TrainingConfig,
    show_progress: bool = True,
    download: bool = False,
) -> dict:

    config.validate()

    start_time = time.perf_counter()

    # ---------------------------------------------
    # Reproducibility and hardware
    # ---------------------------------------------

    set_seed(

        seed=config.seed,

        deterministic=config.deterministic,
    )

    device = resolve_device(config)

    # ---------------------------------------------
    # Experiment management
    # ---------------------------------------------

    run_dir = prepare_run_directory(
        config
    )

    config.save(
        run_dir / "config.json"
    )

    logger = ExperimentLogger(
        run_dir
    )

    logger.save_environment()

    # ---------------------------------------------
    # Dataset and loaders
    # ---------------------------------------------

    loaders = build_dataloaders(

        image_size=config.image_size,

        batch_size=config.batch_size,

        num_workers=config.num_workers,

        seed=config.seed,

        root=config.data_root,

        download=download,
    )

    train_loader = loaders["train"]

    val_loader = loaders["val"]

    # The test loader is intentionally not accessed.

    # ---------------------------------------------
    # Universal model construction
    # ---------------------------------------------

    model = build_model(

        model_name=config.model_name,

        num_classes=config.num_classes,

        in_channels=config.in_channels,

        dropout=config.dropout,

    ).to(device)

    parameter_count = (
        count_trainable_parameters(model)
    )

    # ---------------------------------------------
    # Optimization components
    # ---------------------------------------------

    train_labels = None

    if config.weighted_loss:

        train_labels = get_training_labels(
            train_loader
        )

    criterion = build_criterion(

        config=config,

        train_labels=train_labels,

        device=device,
    )

    optimizer = build_optimizer(

        model=model,

        config=config,
    )

    scheduler = build_scheduler(

        optimizer=optimizer,

        config=config,
    )

    checkpoint = CheckpointManager(

        output_dir=run_dir,

        monitor=config.monitor_metric,
    )

    early_stopper = EarlyStopping(

        patience=config.patience,

        min_delta=config.min_delta,

        mode=config.monitor_mode,
    )

    # ---------------------------------------------
    # Experiment information
    # ---------------------------------------------

    print("=" * 72)

    print(
        "Med-AGCNet V2 - Universal Training Pipeline"
    )

    print("=" * 72)

    print("Model:", config.model_name)
    print("Dataset:", config.dataset_name)
    print("Run type:", config.run_type)
    print("Device:", str(device))
    print("Seed:", config.seed)
    print("Image size:", config.image_size)
    print("Batch size:", config.batch_size)
    print("Maximum epochs:", config.epochs)

    print(
        "Trainable parameters:",
        f"{parameter_count:,}",
    )

    print("Pretrained weights: False")
    print("Test evaluation: Disabled")
    print("Output directory:", run_dir)

    print("=" * 72)

    # ---------------------------------------------
    # Training loop
    # ---------------------------------------------

    epochs_completed = 0

    stopped_early = False

    for epoch in range(
        1, config.epochs + 1
    ):

        epoch_start = time.perf_counter()

        current_lr = float(
            optimizer.param_groups[0]["lr"]
        )

        train_result = train_one_epoch(

            model=model,

            loader=train_loader,

            criterion=criterion,

            optimizer=optimizer,

            device=device,

            show_progress=show_progress,
        )

        val_result = validate_one_epoch(

            model=model,

            loader=val_loader,

            criterion=criterion,

            device=device,

            show_progress=show_progress,
        )

        if val_result.roc_auc is None:

            raise RuntimeError(
                "Validation ROC-AUC is undefined"
            )

        if not np.isfinite(
            val_result.roc_auc
        ):

            raise RuntimeError(
                "Non-finite validation ROC-AUC"
            )

        val_metrics = compute_metrics(

            val_result.labels,

            val_result.probabilities,

            threshold=0.5,
        )

        # Step scheduler after the training epoch.

        scheduler.step()

        # Save model, optimizer, scheduler and metrics.

        checkpoint.update(

            model=model,

            optimizer=optimizer,

            scheduler=scheduler,

            epoch=epoch,

            score=float(
                val_result.roc_auc
            ),

            config=config.to_dict(),

            metrics=val_metrics,
        )

        epoch_duration = (

            time.perf_counter()

            - epoch_start
        )

        logger.log_epoch(

            epoch=epoch,

            train_loss=train_result.loss,

            train_accuracy=train_result.accuracy,

            train_roc_auc=train_result.roc_auc,

            val_loss=val_result.loss,

            val_accuracy=val_result.accuracy,

            val_roc_auc=val_result.roc_auc,

            learning_rate=current_lr,

            duration_seconds=epoch_duration,
        )

        epochs_completed = epoch

        print(

            f"Epoch {epoch:03d}/{config.epochs:03d} | "

            f"Train loss: {train_result.loss:.6f} | "

            f"Val loss: {val_result.loss:.6f} | "

            f"Train acc: {train_result.accuracy:.6f} | "

            f"Val acc: {val_result.accuracy:.6f} | "

            f"Val AUC: {val_result.roc_auc:.6f} | "

            f"LR: {current_lr:.8f} | "

            f"{epoch_duration:.2f}s"
        )

        # -----------------------------------------
        # Early stopping
        # -----------------------------------------

        if config.early_stopping:

            early_stopper.step(

                score=float(
                    val_result.roc_auc
                ),

                epoch=epoch,
            )

            if early_stopper.should_stop:

                stopped_early = True

                print(

                    "Early stopping triggered "

                    f"at epoch {epoch}"
                )

                break

    # ---------------------------------------------
    # Restore the best validation checkpoint
    # ---------------------------------------------

    checkpoint.load(

        model=model,

        checkpoint_type="best",

        device=str(device),
    )

    # ---------------------------------------------
    # Evaluate best checkpoint on validation
    # ---------------------------------------------

    best_val_result = validate_one_epoch(

        model=model,

        loader=val_loader,

        criterion=criterion,

        device=device,

        show_progress=show_progress,
    )

    if best_val_result.roc_auc is None:

        raise RuntimeError(
            "Best checkpoint has undefined ROC-AUC"
        )

    # ---------------------------------------------
    # Validation-only threshold optimization
    # ---------------------------------------------

    threshold_information = optimize_threshold(

        best_val_result.labels,

        best_val_result.probabilities,
    )

    threshold = float(
        threshold_information["threshold"]
    )

    validation_metrics = compute_metrics(

        best_val_result.labels,

        best_val_result.probabilities,

        threshold=threshold,
    )

    # ---------------------------------------------
    # Save threshold information
    # ---------------------------------------------

    logger.save_json(

        "threshold.json",

        {

            **threshold_information,

            "threshold": threshold,

            "decision_threshold": threshold,

            "source_split": "validation",

            "test_evaluated": False,
        },
    )

    # ---------------------------------------------
    # Save optimized validation metrics
    # ---------------------------------------------

    logger.save_json(

        "validation_metrics.json",

        validation_metrics,
    )

    # ---------------------------------------------
    # Save validation predictions
    # ---------------------------------------------

    save_validation_predictions(

        output_path=(
            run_dir / "validation_predictions.csv"
        ),

        labels=best_val_result.labels,

        probabilities=(
            best_val_result.probabilities
        ),

        threshold=threshold,
    )

    # ---------------------------------------------
    # Final experiment summary
    # ---------------------------------------------

    total_duration = (

        time.perf_counter()

        - start_time
    )

    summary = {

        "model": config.model_name,

        "dataset": config.dataset_name,

        "run_type": config.run_type,

        "seed": config.seed,

        "device": str(device),

        "image_size": config.image_size,

        "parameters": parameter_count,

        "epochs_completed": epochs_completed,

        "best_epoch": int(
            checkpoint.best_epoch
        ),

        "best_validation_roc_auc": float(
            best_val_result.roc_auc
        ),

        "decision_threshold": threshold,

        "stopped_early": stopped_early,

        "total_duration_seconds": float(
            total_duration
        ),

        "test_evaluated": False,

        "output_directory": str(run_dir),

        "pretrained": False,
    }

    logger.save_json(

        "training_summary.json",

        summary,
    )

    # ---------------------------------------------
    # Print final summary
    # ---------------------------------------------

    print("=" * 72)

    print("TRAINING COMPLETED")

    print("=" * 72)

    print("Model:", config.model_name)

    print(
        "Epochs completed:",
        epochs_completed,
    )

    print(
        "Best epoch:",
        summary["best_epoch"],
    )

    print(

        "Best validation ROC-AUC:",

        f"{summary['best_validation_roc_auc']:.8f}",
    )

    print(

        "Decision threshold:",

        repr(threshold),
    )

    print(

        "Validation accuracy:",

        f"{validation_metrics['accuracy']:.8f}",
    )

    print(

        "Validation balanced accuracy:",

        f"{validation_metrics['balanced_accuracy']:.8f}",
    )

    print(

        "Total duration:",

        f"{total_duration:.2f} seconds",
    )

    print("Test evaluated: False")

    print(
        "Results saved in:",
        run_dir,
    )

    print("=" * 72)

    return summary
