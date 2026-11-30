
from __future__ import annotations

from pathlib import Path

import numpy as np
import medmnist

from datasets.transforms import build_transforms


SUPPORTED_SIZES = (28, 64, 128, 224)

EXPECTED_SPLITS = {
    "train": 4708,
    "val": 524,
    "test": 624,
}


def transform_target(target) -> int:

    return int(np.asarray(target).item())


def build_pneumonia_dataset(
    split: str,
    image_size: int = 64,
    root: str = "data/medmnist",
    download: bool = False,
):

    if split not in EXPECTED_SPLITS:
        raise ValueError(
            "split must be train, val or test"
        )

    if image_size not in SUPPORTED_SIZES:
        raise ValueError(
            f"Supported sizes: {SUPPORTED_SIZES}"
        )

    root_path = Path(root)

    root_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset = medmnist.PneumoniaMNIST(
        split=split,
        root=str(root_path),
        size=image_size,
        download=download,
        as_rgb=False,
        transform=build_transforms(
            train=(split == "train")
        ),
        target_transform=transform_target,
    )

    if len(dataset) != EXPECTED_SPLITS[split]:

        raise RuntimeError(
            f"Unexpected dataset size: {len(dataset)}"
        )

    if dataset.imgs.shape[1:3] != (
        image_size, image_size
    ):

        raise RuntimeError(
            "Unexpected image resolution"
        )

    return dataset
