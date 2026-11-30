
from __future__ import annotations

import argparse
import json

from dataclasses import replace

import torch

from configs.training_config import TrainingConfig

from models.registry import (
    available_model_names,
    build_model,
    count_trainable_parameters,
    count_total_parameters,
    MODEL_DISPLAY_NAMES,
)

from datasets.pneumonia import (
    build_pneumonia_dataset,
    EXPECTED_SPLITS,
)

from training.pipeline import (
    run_training,
    resolve_device,
)

from utils.reproducibility import set_seed


# =====================================================
# 1. Command line parser
# =====================================================

def build_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(

        description=(
            "Med-AGCNet V2 Research Framework"
        )
    )

    parser.add_argument(

        "--mode",

        required=True,

        choices=[
            "train",
            "info",
            "validate",
        ],
    )

    parser.add_argument(

        "--config",

        type=str,

        default=None,

        help="Path to a JSON configuration file",
    )

    parser.add_argument(

        "--model",

        choices=available_model_names(),

        default=None,

        help="Select a registered architecture",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--image-size",
        type=int,
        choices=[28, 64, 128, 224],
        default=None,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=None,
    )

    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--run-type",
        choices=["pilot", "formal"],
        default=None,
    )

    parser.add_argument(
        "--weighted-loss",
        action="store_true",
    )

    parser.add_argument(
        "--no-early-stopping",
        action="store_true",
    )

    parser.add_argument(
        "--no-progress",
        action="store_true",
    )

    parser.add_argument(
        "--download",
        action="store_true",
    )

    return parser


# =====================================================
# 2. Build experiment configuration
# =====================================================

def build_config(
    args,
) -> TrainingConfig:

    if args.config:

        config = TrainingConfig.load(
            args.config
        )

    else:

        config = TrainingConfig()

    overrides = {}

    argument_mapping = {

        "model": "model_name",

        "epochs": "epochs",

        "batch_size": "batch_size",

        "image_size": "image_size",

        "lr": "learning_rate",

        "seed": "seed",

        "cpu_threads": "cpu_threads",

        "device": "device",

        "experiment_name": "experiment_name",

        "output_dir": "output_dir",

        "data_root": "data_root",

        "run_type": "run_type",
    }

    for argument_name, config_name in (
        argument_mapping.items()
    ):

        value = getattr(
            args,
            argument_name,
            None,
        )

        if value is not None:

            overrides[config_name] = value

    if args.weighted_loss:

        overrides["weighted_loss"] = True

    if args.no_early_stopping:

        overrides["early_stopping"] = False

    # Automatically generate an architecture-specific
    # experiment name when selecting a different model.

    if (
        args.model is not None
        and args.model != config.model_name
        and args.experiment_name is None
    ):

        selected_size = overrides.get(

            "image_size",

            config.image_size,
        )

        overrides["experiment_name"] = (

            f"{args.model}_pneumonia"

            f"{selected_size}"
        )

    config = replace(
        config,
        **overrides,
    )

    config.validate()

    return config


# =====================================================
# 3. Model information mode
# =====================================================

def show_model_info(
    config: TrainingConfig,
) -> dict:

    set_seed(

        seed=config.seed,

        deterministic=config.deterministic,
    )

    device = resolve_device(config)

    model = build_model(

        model_name=config.model_name,

        num_classes=config.num_classes,

        in_channels=config.in_channels,

        dropout=config.dropout,

    ).to(device)

    model.eval()

    sample = torch.randn(

        1,

        config.in_channels,

        config.image_size,

        config.image_size,

        device=device,
    )

    with torch.inference_mode():

        output = model(sample)

    if output.shape != (
        1, config.num_classes
    ):

        raise RuntimeError(
            "Unexpected model output shape"
        )

    if not torch.isfinite(output).all():

        raise RuntimeError(
            "Model produced non-finite logits"
        )

    information = {

        "model": config.model_name,

        "display_name": MODEL_DISPLAY_NAMES[
            config.model_name
        ],

        "class_name": type(model).__name__,

        "input_shape": list(sample.shape),

        "output_shape": list(output.shape),

        "image_size": config.image_size,

        "num_classes": config.num_classes,

        "in_channels": config.in_channels,

        "dropout": config.dropout,

        "trainable_parameters":
            count_trainable_parameters(model),

        "total_parameters":
            count_total_parameters(model),

        "device": str(device),

        "seed": config.seed,

        "pretrained": False,

        "forward_pass_successful": True,

        "training_performed": False,

        "test_evaluated": False,
    }

    print("=" * 72)

    print(
        "Med-AGCNet V2 - Model Information"
    )

    print("=" * 72)

    print(
        json.dumps(
            information,
            indent=4,
            allow_nan=False,
        )
    )

    print("=" * 72)

    return information


# =====================================================
# 4. Dataset validation mode
# =====================================================

def validate_dataset(
    config: TrainingConfig,
    download: bool = False,
) -> dict:

    results = {}

    print("=" * 72)

    print(
        "Med-AGCNet V2 - Dataset Validation"
    )

    print("=" * 72)

    for split in (
        "train",
        "val",
        "test",
    ):

        dataset = build_pneumonia_dataset(

            split=split,

            image_size=config.image_size,

            root=config.data_root,

            download=download,
        )

        actual_samples = len(dataset)

        expected_samples = EXPECTED_SPLITS[
            split
        ]

        matches = (
            actual_samples == expected_samples
        )

        results[split] = {

            "samples": actual_samples,

            "expected_samples": expected_samples,

            "matches_expected": matches,
        }

        print(

            f"{split:<8} | "

            f"Samples: {actual_samples:<6} | "

            f"Expected: {expected_samples:<6} | "

            f"{'PASSED' if matches else 'FAILED'}"
        )

        if not matches:

            raise RuntimeError(
                f"Dataset size mismatch: {split}"
            )

    print("-" * 72)

    print("Dataset validation: PASSED")

    print("Model inference on test set: False")

    print("Test evaluated: False")

    print("=" * 72)

    return results


# =====================================================
# 5. Main entry point
# =====================================================

def main(argv=None):

    parser = build_parser()

    args = parser.parse_args(argv)

    config = build_config(args)

    if args.mode == "info":

        show_model_info(config)

    elif args.mode == "validate":

        validate_dataset(

            config=config,

            download=args.download,
        )

    elif args.mode == "train":

        run_training(

            config=config,

            show_progress=not args.no_progress,

            download=args.download,
        )


if __name__ == "__main__":

    main()
