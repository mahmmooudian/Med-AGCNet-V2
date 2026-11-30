
from __future__ import annotations

import argparse

from functools import partial
from types import MappingProxyType

import torch.nn as nn

# Original architectures

from models.simple_cnn import SimpleCNN
from models.resnet18 import ResNet18Baseline
from models.efficientnet_b0 import EfficientNetB0Baseline
from models.cbam_cnn import CBAMCNNBaseline
from models.gcnet_cnn import GCNetCNNBaseline
from models.sknet_cnn import SKNetCNNBaseline
from models.aff_cnn import AFFCNNBaseline
from models.med_agcnet_v2 import MedAGCNetV2

# Ablation architectures

from models.ablation_branches import BranchAblationCNN
from models.ablation_fusion import FusionAblationCNN
from models.ablation_pairwise import PairwiseAblationCNN

from models.ablation_parameter_matched import (
    ParameterMatchedAblationCNN,
)

from models.ablation_descriptors import (
    DescriptorAblationCNN,
)


# =====================================================
# 1. Default model and experiment mappings
# =====================================================

DEFAULT_MODEL_NAME = "med_agcnet_v2"

BASELINE_MODEL_NAMES = (
    "simple_cnn",
    "resnet18",
    "efficientnet_b0",
    "cbam_cnn",
    "gcnet_cnn",
    "sknet_cnn",
    "aff_cnn",
    "med_agcnet_v2",
)

ABLATION_MODEL_NAMES = MappingProxyType({
    "A00": "simple_cnn",
    "A01": "ablation_a01",
    "A02": "ablation_a02",
    "A03": "ablation_a03",
    "A04": "ablation_a04",
    "A05": "ablation_a05",
    "A06": "ablation_a06",
    "A07": "ablation_a07",
    "A08": "ablation_a08",
    "A09": "ablation_a09",
    "A10": "ablation_a10",
    "A11": "ablation_a11",
    "A12": "ablation_a12",
    "A13": "med_agcnet_v2",
})


# =====================================================
# 2. Universal model registry
# =====================================================

MODEL_REGISTRY = MappingProxyType({

    # Original architectures

    "simple_cnn": SimpleCNN,

    "resnet18": ResNet18Baseline,

    "efficientnet_b0": EfficientNetB0Baseline,

    "cbam_cnn": CBAMCNNBaseline,

    "gcnet_cnn": GCNetCNNBaseline,

    "sknet_cnn": SKNetCNNBaseline,

    "aff_cnn": AFFCNNBaseline,

    "med_agcnet_v2": MedAGCNetV2,

    # Branch ablations

    "ablation_a01": partial(
        BranchAblationCNN,
        ablation_id="A01",
    ),

    "ablation_a02": partial(
        BranchAblationCNN,
        ablation_id="A02",
    ),

    "ablation_a03": partial(
        BranchAblationCNN,
        ablation_id="A03",
    ),

    "ablation_a04": partial(
        BranchAblationCNN,
        ablation_id="A04",
    ),

    # Fusion ablations

    "ablation_a05": partial(
        FusionAblationCNN,
        ablation_id="A05",
    ),

    "ablation_a06": partial(
        FusionAblationCNN,
        ablation_id="A06",
    ),

    "ablation_a07": partial(
        FusionAblationCNN,
        ablation_id="A07",
    ),

    # Pairwise interaction ablation

    "ablation_a08": partial(
        PairwiseAblationCNN,
        ablation_id="A08",
    ),

    # Parameter-matched control

    "ablation_a09": partial(
        ParameterMatchedAblationCNN,
        ablation_id="A09",
    ),

    # Descriptor ablations

    "ablation_a10": partial(
        DescriptorAblationCNN,
        ablation_id="A10",
    ),

    "ablation_a11": partial(
        DescriptorAblationCNN,
        ablation_id="A11",
    ),

    "ablation_a12": partial(
        DescriptorAblationCNN,
        ablation_id="A12",
    ),
})


# =====================================================
# 3. Human-readable model names
# =====================================================

MODEL_DISPLAY_NAMES = MappingProxyType({

    "simple_cnn": "Simple CNN",

    "resnet18": "ResNet-18",

    "efficientnet_b0": "EfficientNet-B0",

    "cbam_cnn": "CBAM-CNN",

    "gcnet_cnn": "GCNet-CNN",

    "sknet_cnn": "SKNet-CNN",

    "aff_cnn": "AFF-CNN",

    "med_agcnet_v2": "Med-AGCNet V2",

    "ablation_a01": "A01 - Local Only",

    "ablation_a02": "A02 - Without Local",

    "ablation_a03": "A03 - Without Large RF",

    "ablation_a04": "A04 - Without Global Context",

    "ablation_a05": "A05 - Fixed Mean Fusion",

    "ablation_a06": "A06 - Normalized Sigmoid",

    "ablation_a07": "A07 - Standard Softmax",

    "ablation_a08": "A08 - Without Pairwise Interaction",

    "ablation_a09": "A09 - Parameter-Matched Fusion",

    "ablation_a10": "A10 - Without Cosine",

    "ablation_a11": "A11 - Without Absolute Difference",

    "ablation_a12": "A12 - Without Hadamard",
})


# =====================================================
# 4. Reference parameter counts
# =====================================================

REFERENCE_PARAMETER_COUNTS = MappingProxyType({

    # Original architectures

    "simple_cnn": 1174434,

    "resnet18": 11171266,

    "efficientnet_b0": 4009534,

    "cbam_cnn": 1185706,

    "gcnet_cnn": 1186368,

    "sknet_cnn": 488290,

    "aff_cnn": 530434,

    "med_agcnet_v2": 571286,

    # Ablation architectures

    "ablation_a01": 395394,

    "ablation_a02": 565526,

    "ablation_a03": 534038,

    "ablation_a04": 525962,

    "ablation_a05": 477006,

    "ablation_a06": 609126,

    "ablation_a07": 609126,

    "ablation_a08": 522086,

    "ablation_a09": 571286,

    "ablation_a10": 571286,

    "ablation_a11": 571286,

    "ablation_a12": 571286,
})


# =====================================================
# 5. Model name utilities
# =====================================================

def available_model_names() -> tuple[str, ...]:

    return tuple(MODEL_REGISTRY.keys())


def available_ablation_ids() -> tuple[str, ...]:

    return tuple(ABLATION_MODEL_NAMES.keys())


def validate_model_name(model_name: str) -> str:

    if (
        not isinstance(model_name, str)
        or model_name not in MODEL_REGISTRY
    ):

        raise ValueError(
            f"Unsupported model name: {model_name!r}. "
            f"Available models: "
            f"{', '.join(available_model_names())}"
        )

    return model_name


def resolve_ablation_model_name(
    ablation_id: str,
) -> str:

    if (
        not isinstance(ablation_id, str)
        or ablation_id not in ABLATION_MODEL_NAMES
    ):

        raise ValueError(
            f"Unsupported ablation ID: "
            f"{ablation_id!r}"
        )

    return ABLATION_MODEL_NAMES[ablation_id]


# =====================================================
# 6. Universal model factory
# =====================================================

def build_model(
    model_name: str = DEFAULT_MODEL_NAME,
    num_classes: int = 2,
    in_channels: int = 1,
    dropout: float = 0.2,
) -> nn.Module:

    model_name = validate_model_name(
        model_name
    )

    if (
        not isinstance(num_classes, int)
        or isinstance(num_classes, bool)
        or num_classes < 2
    ):

        raise ValueError(
            "num_classes must be at least 2"
        )

    if (
        not isinstance(in_channels, int)
        or isinstance(in_channels, bool)
        or in_channels < 1
    ):

        raise ValueError(
            "in_channels must be at least 1"
        )

    if not 0.0 <= dropout < 1.0:

        raise ValueError(
            "dropout must be in [0, 1)"
        )

    constructor = MODEL_REGISTRY[model_name]

    model = constructor(
        num_classes=num_classes,
        in_channels=in_channels,
        dropout=dropout,
    )

    if not isinstance(model, nn.Module):

        raise TypeError(
            "Model factory must return an nn.Module"
        )

    return model


def build_ablation_model(
    ablation_id: str,
    num_classes: int = 2,
    in_channels: int = 1,
    dropout: float = 0.2,
) -> nn.Module:

    model_name = resolve_ablation_model_name(
        ablation_id
    )

    return build_model(
        model_name=model_name,
        num_classes=num_classes,
        in_channels=in_channels,
        dropout=dropout,
    )


# =====================================================
# 7. Parameter counting
# =====================================================

def count_trainable_parameters(
    model: nn.Module,
) -> int:

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def count_total_parameters(
    model: nn.Module,
) -> int:

    return sum(
        parameter.numel()
        for parameter in model.parameters()
    )


# =====================================================
# 8. Model information
# =====================================================

def get_model_information(
    model_name: str = DEFAULT_MODEL_NAME,
    num_classes: int = 2,
    in_channels: int = 1,
    dropout: float = 0.2,
) -> dict:

    model = build_model(
        model_name=model_name,
        num_classes=num_classes,
        in_channels=in_channels,
        dropout=dropout,
    )

    trainable_parameters = (
        count_trainable_parameters(model)
    )

    total_parameters = (
        count_total_parameters(model)
    )

    is_reference_configuration = (
        num_classes == 2
        and in_channels == 1
        and dropout == 0.2
    )

    reference_parameters = (

        REFERENCE_PARAMETER_COUNTS[model_name]

        if is_reference_configuration

        else None
    )

    matches_reference = (

        trainable_parameters == reference_parameters

        if reference_parameters is not None

        else None
    )

    return {
        "model_name": model_name,

        "display_name": (
            MODEL_DISPLAY_NAMES[model_name]
        ),

        "class_name": (
            model.__class__.__name__
        ),

        "num_classes": num_classes,

        "in_channels": in_channels,

        "dropout": dropout,

        "trainable_parameters": (
            trainable_parameters
        ),

        "total_parameters": total_parameters,

        "reference_parameters": (
            reference_parameters
        ),

        "matches_reference": matches_reference,

        "pretrained": False,
    }


def get_all_model_information() -> list[dict]:

    return [
        get_model_information(model_name)

        for model_name in available_model_names()
    ]


# =====================================================
# 9. Ablation information
# =====================================================

def get_ablation_information(
    ablation_id: str,
) -> dict:

    model_name = resolve_ablation_model_name(
        ablation_id
    )

    information = get_model_information(
        model_name
    )

    return {
        "ablation_id": ablation_id,
        **information,
    }


# =====================================================
# 10. Registry consistency audit
# =====================================================

def validate_registry() -> None:

    registered = set(MODEL_REGISTRY)

    display_names = set(
        MODEL_DISPLAY_NAMES
    )

    parameter_counts = set(
        REFERENCE_PARAMETER_COUNTS
    )

    if not (
        registered
        == display_names
        == parameter_counts
    ):

        raise RuntimeError(
            "Registry metadata keys do not match"
        )

    if len(MODEL_REGISTRY) != 20:

        raise RuntimeError(
            "Expected 20 registered models"
        )

    if len(ABLATION_MODEL_NAMES) != 14:

        raise RuntimeError(
            "Expected 14 ablation IDs"
        )

    for model_name in ABLATION_MODEL_NAMES.values():

        validate_model_name(model_name)

    if any(
        count <= 0
        for count in (
            REFERENCE_PARAMETER_COUNTS.values()
        )
    ):

        raise RuntimeError(
            "Invalid reference parameter count"
        )


validate_registry()


# =====================================================
# 11. Registry command line interface
# =====================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Med-AGCNet V2 Universal Model Registry"
        )
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--model",
        choices=available_model_names(),
    )

    group.add_argument(
        "--ablation",
        choices=available_ablation_ids(),
    )

    args = parser.parse_args()

    if args.model:

        rows = [
            get_model_information(
                args.model
            )
        ]

    elif args.ablation:

        rows = [
            get_ablation_information(
                args.ablation
            )
        ]

    else:

        rows = get_all_model_information()

    print("=" * 85)
    print("Med-AGCNet V2 - Universal Model Registry")
    print("=" * 85)

    print(
        f"{'Model':<25}"
        f"{'Trainable':>15}"
        f"{'Reference':>15}"
        f"{'Status':>12}"
    )

    print("-" * 85)

    for row in rows:

        status = (

            "PASSED"

            if row["matches_reference"]

            else "MISMATCH"
        )

        print(
            f"{row['model_name']:<25}"
            f"{row['trainable_parameters']:>15,}"
            f"{row['reference_parameters']:>15,}"
            f"{status:>12}"
        )

    print("-" * 85)

    print(
        f"Registered models: "
        f"{len(MODEL_REGISTRY)}"
    )

    print(
        f"Ablation IDs: "
        f"{len(ABLATION_MODEL_NAMES)}"
    )

    if not all(
        row["matches_reference"]
        for row in rows
    ):

        raise RuntimeError(
            "Reference parameter verification failed"
        )

    print("REGISTRY CHECK: PASSED")

    print("=" * 85)


if __name__ == "__main__":

    main()
