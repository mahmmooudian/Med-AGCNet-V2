
from __future__ import annotations

from torchvision import transforms
from torchvision.transforms import InterpolationMode


def build_transforms(train: bool = False):

    operations = [
        transforms.Grayscale(
            num_output_channels=1
        )
    ]

    if train:

        operations.append(
            transforms.RandomAffine(
                degrees=5,
                translate=(0.05, 0.05),
                scale=(0.95, 1.05),
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            )
        )

    operations.append(
        transforms.ToTensor()
    )

    return transforms.Compose(operations)
