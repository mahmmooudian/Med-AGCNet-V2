
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from tqdm import tqdm


@dataclass
class EpochResult:

    loss: float
    accuracy: float
    roc_auc: float | None

    labels: np.ndarray
    probabilities: np.ndarray


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    show_progress: bool = True,
) -> EpochResult:

    training = optimizer is not None

    model.train(training)

    if criterion.reduction != "mean":
        raise ValueError(
            "Expected mean loss reduction"
        )

    total_loss = 0.0
    total_loss_weight = 0.0

    total_correct = 0
    total_samples = 0

    all_labels = []
    all_probabilities = []

    progress = tqdm(
        loader,
        desc="Training" if training else "Validation",
        disable=not show_progress,
        leave=False,
    )

    with torch.set_grad_enabled(training):

        for images, labels in progress:

            images = images.to(device)

            labels = labels.to(
                device,
                dtype=torch.long,
            ).reshape(-1)

            if training:
                optimizer.zero_grad(
                    set_to_none=True
                )

            # Forward pass
            logits = model(images)

            # Loss calculation
            loss = criterion(logits, labels)

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "Non-finite loss detected"
                )

            # Backpropagation
            if training:

                loss.backward()

                optimizer.step()

            # Classification probabilities
            probabilities = torch.softmax(
                logits.detach(),
                dim=1,
            )

            predictions = probabilities.argmax(
                dim=1
            )

            # Batch statistics
            batch_size = labels.size(0)

            if criterion.weight is None:

                loss_weight = float(batch_size)

            else:

                loss_weight = float(
                    criterion.weight[labels]
                    .sum().item()
                )

            total_loss += (
                loss.item() * loss_weight
            )

            total_loss_weight += loss_weight

            total_correct += (
                predictions == labels
            ).sum().item()

            total_samples += batch_size

            # Store predictions
            all_labels.append(
                labels.detach().cpu().numpy()
            )

            all_probabilities.append(
                probabilities[:, 1].cpu().numpy()
            )

            progress.set_postfix(
                loss=f"{total_loss / total_loss_weight:.4f}",
                acc=f"{total_correct / total_samples:.4f}",
            )

    if total_samples == 0:
        raise ValueError("Empty DataLoader")

    y_true = np.concatenate(all_labels)

    y_prob = np.concatenate(
        all_probabilities
    )

    average_loss = (
        total_loss / total_loss_weight
    )

    accuracy = (
        total_correct / total_samples
    )

    if len(np.unique(y_true)) == 2:

        roc_auc = float(
            roc_auc_score(y_true, y_prob)
        )

    else:

        roc_auc = None

    return EpochResult(
        loss=float(average_loss),
        accuracy=float(accuracy),
        roc_auc=roc_auc,
        labels=y_true,
        probabilities=y_prob,
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    show_progress: bool = True,
) -> EpochResult:

    return run_epoch(
        model=model,
        loader=loader,
        criterion=criterion,
        device=device,
        optimizer=optimizer,
        show_progress=show_progress,
    )


def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    show_progress: bool = True,
) -> EpochResult:

    return run_epoch(
        model=model,
        loader=loader,
        criterion=criterion,
        device=device,
        optimizer=None,
        show_progress=show_progress,
    )
