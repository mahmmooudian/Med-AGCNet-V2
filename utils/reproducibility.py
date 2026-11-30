
from __future__ import annotations

import random

import numpy as np
import torch


EXPERIMENT_SEEDS = (
    42,
    123,
    3407,
    1337,
    2026,
)


def set_seed(
    seed: int = 42,
    deterministic: bool = True,
) -> None:

    if not 0 <= seed < 2 ** 32:
        raise ValueError("Invalid seed value")

    # Python random generator
    random.seed(seed)

    # NumPy random generator
    np.random.seed(seed)

    # PyTorch random generator
    torch.manual_seed(seed)

    # CUDA random generators
    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Deterministic execution
    torch.use_deterministic_algorithms(
        deterministic
    )

    torch.backends.cudnn.deterministic = (
        deterministic
    )

    torch.backends.cudnn.benchmark = (
        not deterministic
        and torch.cuda.is_available()
    )


def get_device() -> torch.device:

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")
