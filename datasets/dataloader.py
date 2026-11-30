
from __future__ import annotations

import random

import numpy as np
import torch

from torch.utils.data import DataLoader

from datasets.pneumonia import build_pneumonia_dataset


def seed_worker(worker_id: int) -> None:

    worker_seed = torch.initial_seed() % (2 ** 32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloaders(
    image_size: int = 64,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
    root: str = "data/medmnist",
    download: bool = False,
):

    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    loaders = {}

    for index, split in enumerate(
        ["train", "val", "test"]
    ):

        dataset = build_pneumonia_dataset(
            split=split,
            image_size=image_size,
            root=root,
            download=download,
        )

        generator = torch.Generator()
        generator.manual_seed(seed + index)

        loaders[split] = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=False,
            drop_last=False,
            worker_init_fn=seed_worker,
            generator=generator,
        )

    return loaders


def compute_class_weights(
    labels,
    num_classes: int = 2,
) -> torch.Tensor:

    labels = np.asarray(labels).reshape(-1)

    if not np.isin(
        labels, np.arange(num_classes)
    ).all():
        raise ValueError("Invalid class labels")

    labels = labels.astype(np.int64)

    counts = np.bincount(
        labels,
        minlength=num_classes,
    )

    if np.any(counts == 0):
        raise ValueError("Missing class in dataset")

    weights = len(labels) / (
        num_classes * counts
    )

    return torch.tensor(
        weights,
        dtype=torch.float32,
    )


def get_class_distribution(dataset) -> dict:

    labels = np.asarray(
        dataset.labels
    ).reshape(-1)

    classes, counts = np.unique(
        labels,
        return_counts=True,
    )

    return {
        int(cls): int(count)
        for cls, count in zip(classes, counts)
    }
