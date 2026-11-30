
from __future__ import annotations

import inspect
import math
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from torch import nn
from torch.utils.data import DataLoader, Subset

from evaluation.metrics import compute_metrics

from experiments.ablation_audit import (
    RUNS,
    load_json,
    save_json,
    require,
    audit_predictions,
)

from experiments.checkpoint_verification import (
    build_validation_loader,
    find_checkpoint,
    verify_checkpoint,
)

from models.registry import build_model
from utils.reproducibility import set_seed


AUDIT_PATH = Path(
    "outputs/analysis/ablation_audit/"
    "ablation_audit.json"
)

VERIFICATION_PATH = Path(
    "outputs/analysis/checkpoint_verification/"
    "checkpoint_verification.json"
)

REPORT_ROOT = Path(
    "outputs/analysis/fusion_analysis"
)

FUSION_IDS = tuple(
    f"A{i:02d}" for i in range(5, 14)
)

BRANCH_NAMES = (
    "local",
    "large_rf",
    "global_context",
)

EXPECTED_BLOCKS = 4
GRADIENT_SAMPLES_PER_CLASS = 16


def discover_gates(model):
    gates = {
        name: module
        for name, module in model.named_modules()
        if name.split(".")[-1] == "fusion_gate"
    }

    require(
        len(gates) > 0,
        "No fusion gates found",
    )

    return gates


def normalize_weight_shape(weights):
    require(
        isinstance(weights, torch.Tensor),
        "Fusion weights must be a tensor",
    )

    if (
        weights.ndim == 5
        and weights.shape[-2:] == (1, 1)
    ):
        weights = weights.squeeze(-1).squeeze(-1)

    require(
        weights.ndim == 3,
        "Expected fusion weights shaped [B, 3, C]",
    )

    require(
        weights.shape[1] == 3,
        "Expected exactly three branches",
    )

    return weights


def validate_weights(weights):
    weights = normalize_weight_shape(weights)

    require(
        torch.isfinite(weights).all().item(),
        "Non-finite fusion weights",
    )

    require(
        (weights >= -1e-7).all().item(),
        "Negative fusion weights",
    )

    require(
        (weights <= 1.0 + 1e-7).all().item(),
        "Fusion weights exceed one",
    )

    sums = weights.sum(dim=1)

    require(
        torch.allclose(
            sums,
            torch.ones_like(sums),
            atol=1e-6,
            rtol=1e-6,
        ),
        "Fusion weights do not sum to one",
    )

    return weights


def compute_weight_statistics(weights):
    weights = np.asarray(
        weights,
        dtype=np.float64,
    )

    require(
        weights.ndim == 3
        and weights.shape[1] == 3
        and weights.size > 0,
        "Invalid weight array shape",
    )

    require(
        np.isfinite(weights).all(),
        "Non-finite weight array",
    )

    require(
        ((weights >= -1e-7)
         & (weights <= 1.0 + 1e-7)).all(),
        "Invalid weight range",
    )

    require(
        np.allclose(
            weights.sum(axis=1),
            1.0,
            atol=1e-6,
            rtol=1e-6,
        ),
        "Invalid branch weight sums",
    )

    weights = np.maximum(weights, 0.0)

    # Normalize only numerical round-off.
    weights = weights / weights.sum(
        axis=1,
        keepdims=True,
    )

    safe_weights = np.clip(
        weights,
        np.finfo(np.float64).tiny,
        1.0,
    )

    entropy = -np.sum(
        weights * np.log(safe_weights),
        axis=1,
    ) / np.log(3.0)

    entropy = np.clip(entropy, 0.0, 1.0)

    uniform_deviation = np.abs(
        weights - 1.0 / 3.0
    )

    input_variation = weights.std(
        axis=0,
        ddof=0,
    )

    result = {
        "samples": int(weights.shape[0]),
        "channels": int(weights.shape[2]),
        "mean_normalized_entropy": float(
            entropy.mean()
        ),
        "std_normalized_entropy": float(
            entropy.std()
        ),
        "minimum_normalized_entropy": float(
            entropy.min()
        ),
        "mean_uniform_deviation": float(
            uniform_deviation.mean()
        ),
        "maximum_uniform_deviation": float(
            uniform_deviation.max()
        ),
        "input_adaptivity_std": float(
            input_variation.mean()
        ),
        "minimum_weight": float(
            weights.min()
        ),
        "maximum_weight": float(
            weights.max()
        ),
    }

    for index, name in enumerate(BRANCH_NAMES):
        branch_weights = weights[:, index, :]

        result[f"{name}_mean"] = float(
            branch_weights.mean()
        )

        result[f"{name}_std"] = float(
            branch_weights.std()
        )

        result[f"{name}_input_adaptivity"] = float(
            input_variation[index].mean()
        )

    return result


@contextmanager
def instrument_gates(model, mode="normal"):
    require(
        mode in {"normal", "uniform"},
        f"Invalid instrumentation mode: {mode}",
    )

    gates = discover_gates(model)
    captured = {}

    def make_wrapper(name, original):
        signature = inspect.signature(original)

        require(
            "return_weights" in signature.parameters,
            f"Gate {name} lacks return_weights",
        )

        def wrapped(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()

            requested_weights = bool(
                bound.arguments["return_weights"]
            )

            features = [
                value
                for key, value in bound.arguments.items()
                if key != "return_weights"
            ][:3]

            require(
                len(features) == 3
                and all(
                    isinstance(x, torch.Tensor)
                    and x.ndim == 4
                    for x in features
                ),
                f"Invalid feature maps: {name}",
            )

            bound.arguments["return_weights"] = True

            output = original(
                *bound.args,
                **bound.kwargs,
            )

            require(
                isinstance(output, tuple)
                and len(output) == 2,
                f"Unexpected gate output: {name}",
            )

            fused, raw_weights = output

            weights = validate_weights(
                raw_weights
            )

            require(
                name not in captured,
                f"Gate invoked more than once: {name}",
            )

            captured[name] = raw_weights

            if mode == "uniform":
                uniform = torch.full_like(
                    weights,
                    1.0 / 3.0,
                )

                stacked = torch.stack(
                    features,
                    dim=1,
                )

                fused = (
                    stacked
                    * uniform.unsqueeze(-1).unsqueeze(-1)
                ).sum(dim=1)

                returned_weights = torch.full_like(
                    raw_weights,
                    1.0 / 3.0,
                )

            else:
                returned_weights = raw_weights

            if requested_weights:
                return fused, returned_weights

            return fused

        return wrapped

    with ExitStack() as stack:
        for name, gate in gates.items():
            wrapper = make_wrapper(
                name,
                gate.forward,
            )

            stack.enter_context(
                patch.object(
                    gate,
                    "forward",
                    new=wrapper,
                )
            )

        yield gates, captured


def run_inference(model, loader, mode="normal"):
    model.eval()

    label_batches = []
    probability_batches = []

    weight_batches = {}

    with instrument_gates(
        model,
        mode=mode,
    ) as (gates, captured):

        with torch.inference_mode():
            for images, targets in loader:
                captured.clear()

                logits = model(
                    images.to("cpu")
                )

                require(
                    isinstance(logits, torch.Tensor)
                    and logits.ndim == 2
                    and logits.shape[1] == 2,
                    "Invalid model logits",
                )

                require(
                    torch.isfinite(logits).all().item(),
                    "Non-finite model logits",
                )

                require(
                    set(captured) == set(gates),
                    "Not all gates were invoked",
                )

                probability = torch.softmax(
                    logits,
                    dim=1,
                )[:, 1]

                label_batches.append(
                    targets.reshape(-1)
                    .cpu()
                    .numpy()
                )

                probability_batches.append(
                    probability.cpu().numpy()
                )

                if mode == "normal":
                    for name, raw in captured.items():
                        weights = normalize_weight_shape(
                            raw
                        )

                        weight_batches.setdefault(
                            name, []
                        ).append(
                            weights.detach()
                            .cpu()
                            .numpy()
                            .copy()
                        )

    require(
        len(label_batches) > 0,
        "Empty validation loader",
    )

    labels = np.concatenate(
        label_batches
    ).astype(int)

    probabilities = np.concatenate(
        probability_batches
    ).astype(np.float64)

    weight_arrays = {
        name: np.concatenate(
            batches,
            axis=0,
        )
        for name, batches in weight_batches.items()
    }

    return labels, probabilities, weight_arrays


def gradient_statistics(gradients):
    gradients = list(gradients)

    available = [
        gradient.detach()
        .cpu()
        .double()
        for gradient in gradients
        if gradient is not None
    ]

    if not available:
        return {
            "tensor_count": len(gradients),
            "gradient_tensor_count": 0,
            "gradient_elements": 0,
            "l2_norm": None,
            "rms": None,
            "maximum_absolute_gradient": None,
            "zero_gradient_fraction": None,
        }

    require(
        all(
            torch.isfinite(g).all().item()
            for g in available
        ),
        "Non-finite gradients",
    )

    count = sum(
        gradient.numel()
        for gradient in available
    )

    squared_sum = sum(
        float(gradient.square().sum())
        for gradient in available
    )

    zeros = sum(
        int((gradient == 0).sum())
        for gradient in available
    )

    maximum = max(
        float(gradient.abs().max())
        for gradient in available
    )

    return {
        "tensor_count": len(gradients),
        "gradient_tensor_count": len(available),
        "gradient_elements": count,
        "l2_norm": math.sqrt(squared_sum),
        "rms": math.sqrt(squared_sum / count),
        "maximum_absolute_gradient": maximum,
        "zero_gradient_fraction": zeros / count,
    }


def parameter_group(name):
    if name.startswith("relation_encoder."):
        return "relation_encoder"

    if name.startswith("scoring_network."):
        return "scoring_network"

    if name == "branch_bias":
        return "branch_bias"

    return name.split(".")[0]


def balanced_probe_indices(labels, per_class):
    labels = np.asarray(labels)

    indices = []

    for label in (0, 1):
        candidates = np.flatnonzero(
            labels == label
        )

        require(
            len(candidates) >= per_class,
            f"Insufficient samples for class {label}",
        )

        # Deterministic, without random sampling.
        indices.extend(
            candidates[:per_class].tolist()
        )

    return sorted(indices)


def descriptor_gradient_records(
    ablation_id,
    gate_name,
    gate,
    gradient_by_id,
):
    if ablation_id not in {
        "A10", "A11", "A12", "A13"
    }:
        return []

    encoder = getattr(
        gate,
        "relation_encoder",
        None,
    )

    if encoder is None:
        return []

    linear = next(
        (
            module
            for module in encoder.modules()
            if isinstance(module, nn.Linear)
        ),
        None,
    )

    require(
        linear is not None,
        "Relation encoder lacks linear layer",
    )

    channels = int(gate.channels)

    require(
        linear.in_features == 2 * channels + 1,
        "Unexpected relation descriptor dimension",
    )

    gradient = gradient_by_id.get(
        id(linear.weight)
    )

    slices = {
        "cosine": (0, 1),
        "absolute_difference": (
            1, channels + 1
        ),
        "hadamard": (
            channels + 1,
            2 * channels + 1,
        ),
    }

    masked_components = {
        "A10": "cosine",
        "A11": "absolute_difference",
        "A12": "hadamard",
    }

    records = []

    for component, (start, end) in slices.items():
        component_gradient = (
            None
            if gradient is None
            else gradient[:, start:end]
        )

        record = {
            "ablation_id": ablation_id,
            "gate": gate_name,
            "component": component,
            "masked": (
                masked_components.get(ablation_id)
                == component
            ),
            "descriptor_dimensions": end - start,
        }

        record.update(
            gradient_statistics(
                [component_gradient]
            )
        )

        records.append(record)

    return records


def gradient_probe(
    model,
    loader,
    labels,
    ablation_id,
    per_class=GRADIENT_SAMPLES_PER_CLASS,
):
    model.eval()

    indices = balanced_probe_indices(
        labels,
        per_class,
    )

    subset = Subset(
        loader.dataset,
        indices,
    )

    probe_loader = DataLoader(
        subset,
        batch_size=len(indices),
        shuffle=False,
        num_workers=0,
    )

    images, targets = next(
        iter(probe_loader)
    )

    targets = targets.reshape(-1).long()

    require(
        int((targets == 0).sum()) == per_class
        and int((targets == 1).sum()) == per_class,
        "Unexpected gradient probe class distribution",
    )

    gradient_rows = []
    descriptor_rows = []

    with torch.enable_grad():
        with instrument_gates(
            model,
            mode="normal",
        ) as (gates, captured):

            logits = model(
                images.to("cpu")
            )

            loss = F.cross_entropy(
                logits,
                targets,
            )

            require(
                torch.isfinite(loss).item(),
                "Non-finite probe loss",
            )

            target_tensors = []
            target_ids = set()

            def register(tensor):
                if (
                    tensor.requires_grad
                    and id(tensor) not in target_ids
                ):
                    target_tensors.append(tensor)
                    target_ids.add(id(tensor))

            for name, gate in gates.items():
                require(
                    name in captured,
                    f"Missing probe weights: {name}",
                )

                register(captured[name])

                for parameter in gate.parameters():
                    register(parameter)

            if target_tensors:
                gradients = torch.autograd.grad(
                    loss,
                    target_tensors,
                    allow_unused=True,
                    retain_graph=False,
                    create_graph=False,
                )

                gradient_by_id = {
                    id(tensor): gradient
                    for tensor, gradient in zip(
                        target_tensors,
                        gradients,
                    )
                }

            else:
                gradient_by_id = {}

            for name, gate in gates.items():
                raw_weights = captured[name]

                weight_gradient = (
                    gradient_by_id.get(
                        id(raw_weights)
                    )
                )

                row = {
                    "ablation_id": ablation_id,
                    "gate": name,
                    "group": "fusion_output_weights",
                    "requires_grad": bool(
                        raw_weights.requires_grad
                    ),
                }

                row.update(
                    gradient_statistics(
                        [weight_gradient]
                    )
                )

                gradient_rows.append(row)

                groups = {}

                for param_name, parameter in (
                    gate.named_parameters()
                ):
                    group = parameter_group(
                        param_name
                    )

                    groups.setdefault(
                        group, []
                    ).append(parameter)

                for group, parameters in groups.items():
                    parameter_gradients = [
                        gradient_by_id.get(
                            id(parameter)
                        )
                        for parameter in parameters
                    ]

                    row = {
                        "ablation_id": ablation_id,
                        "gate": name,
                        "group": group,
                        "requires_grad": any(
                            p.requires_grad
                            for p in parameters
                        ),
                        "parameters": sum(
                            p.numel()
                            for p in parameters
                        ),
                    }

                    row.update(
                        gradient_statistics(
                            parameter_gradients
                        )
                    )

                    gradient_rows.append(row)

                descriptor_rows.extend(
                    descriptor_gradient_records(
                        ablation_id,
                        name,
                        gate,
                        gradient_by_id,
                    )
                )

            loss_value = float(loss.detach())

    return {
        "loss": loss_value,
        "sample_indices": indices,
        "sample_count": len(indices),
        "samples_per_class": per_class,
        "gradient_rows": gradient_rows,
        "descriptor_rows": descriptor_rows,
    }


def compare_intervention(
    labels,
    normal,
    uniform,
    threshold,
):
    labels = np.asarray(labels)

    normal = np.asarray(
        normal,
        dtype=np.float64,
    )

    uniform = np.asarray(
        uniform,
        dtype=np.float64,
    )

    require(
        labels.shape == normal.shape
        == uniform.shape,
        "Intervention shape mismatch",
    )

    normal_metrics = compute_metrics(
        labels,
        normal,
        threshold=threshold,
    )

    uniform_metrics = compute_metrics(
        labels,
        uniform,
        threshold=threshold,
    )

    normal_predictions = (
        normal >= threshold
    ).astype(int)

    uniform_predictions = (
        uniform >= threshold
    ).astype(int)

    differences = np.abs(
        normal - uniform
    )

    result = {
        "threshold": float(threshold),
        "sample_count": int(labels.size),
        "mean_absolute_probability_difference": float(
            differences.mean()
        ),
        "maximum_probability_difference": float(
            differences.max()
        ),
        "prediction_disagreements": int(
            (
                normal_predictions
                != uniform_predictions
            ).sum()
        ),
        "within_numerical_tolerance": bool(
            np.allclose(
                normal,
                uniform,
                atol=1e-7,
                rtol=1e-6,
            )
        ),
        "normal_fn": int(normal_metrics["fn"]),
        "uniform_fn": int(uniform_metrics["fn"]),
        "normal_fp": int(normal_metrics["fp"]),
        "uniform_fp": int(uniform_metrics["fp"]),
    }

    for metric in (
        "accuracy",
        "balanced_accuracy",
        "roc_auc",
        "pr_auc",
        "sensitivity",
        "specificity",
        "f1",
        "mcc",
    ):
        original = float(
            normal_metrics[metric]
        )

        changed = float(
            uniform_metrics[metric]
        )

        result[f"normal_{metric}"] = original
        result[f"uniform_{metric}"] = changed

        result[f"delta_{metric}"] = (
            changed - original
        )

    return result


def analyze_experiment(
    record,
    verification_record,
):
    ablation_id = record["ablation_id"]

    model_name, _, parameters = RUNS[
        ablation_id
    ]

    require(
        verification_record["status"] == "PASSED",
        "Checkpoint verification not passed",
    )

    directory = Path(record["directory"])

    config = load_json(
        directory / "config.json"
    )

    summary = load_json(
        directory / "training_summary.json"
    )

    saved_metrics = load_json(
        directory / "validation_metrics.json"
    )

    predictions = pd.read_csv(
        directory / "validation_predictions.csv",
        float_precision="round_trip",
    )

    require(
        config["model_name"] == model_name,
        "Config model mismatch",
    )

    require(
        summary["test_evaluated"] is False,
        "Unexpected test evaluation",
    )

    saved_labels, saved_probabilities, _ = (
        audit_predictions(
            predictions,
            saved_metrics,
            summary,
        )
    )

    set_seed(
        int(config["seed"]),
        deterministic=bool(
            config["deterministic"]
        ),
    )

    torch.set_num_threads(
        int(config["cpu_threads"])
    )

    model = build_model(
        model_name,
        num_classes=int(config["num_classes"]),
        in_channels=int(config["in_channels"]),
        dropout=float(config["dropout"]),
    ).to("cpu")

    actual_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    require(
        actual_parameters == parameters,
        "Model parameter mismatch",
    )

    checkpoint = verify_checkpoint(
        model=model,
        checkpoint_record=find_checkpoint(
            record,
            "best",
        ),
        expected_epoch=int(
            summary["best_epoch"]
        ),
        expected_best_epoch=int(
            summary["best_epoch"]
        ),
    )

    require(
        checkpoint["tensor_sha256"]
        == verification_record[
            "best_checkpoint"
        ]["tensor_sha256"],
        "Verified tensor hash changed",
    )

    gates = discover_gates(model)

    require(
        len(gates) == EXPECTED_BLOCKS,
        f"Expected {EXPECTED_BLOCKS} gates",
    )

    loader = build_validation_loader(config)

    labels, normal, weights = run_inference(
        model,
        loader,
        mode="normal",
    )

    require(
        np.array_equal(
            labels,
            saved_labels,
        ),
        "Validation labels mismatch",
    )

    require(
        np.array_equal(
            normal,
            saved_probabilities,
        ),
        "Instrumentation changed original predictions",
    )

    weight_rows = []

    for stage, (name, values) in enumerate(
        weights.items(),
        start=1,
    ):
        require(
            values.shape[0] == len(labels),
            "Weight sample count mismatch",
        )

        row = {
            "ablation_id": ablation_id,
            "gate": name,
            "stage": stage,
        }

        row.update(
            compute_weight_statistics(values)
        )

        weight_rows.append(row)

    uniform_labels, uniform, _ = run_inference(
        model,
        loader,
        mode="uniform",
    )

    require(
        np.array_equal(
            labels,
            uniform_labels,
        ),
        "Intervention label mismatch",
    )

    intervention = compare_intervention(
        labels,
        normal,
        uniform,
        threshold=float(
            summary["decision_threshold"]
        ),
    )

    intervention["ablation_id"] = ablation_id

    if ablation_id == "A05":
        require(
            all(
                row["mean_uniform_deviation"]
                < 1e-7
                for row in weight_rows
            ),
            "A05 weights are not uniform",
        )

        require(
            intervention[
                "within_numerical_tolerance"
            ],
            "Uniform control A05 failed",
        )

    probe = gradient_probe(
        model,
        loader,
        labels,
        ablation_id,
    )

    masked_gradient_issues = []

    for row in probe["descriptor_rows"]:
        if not row["masked"]:
            continue

        maximum = row[
            "maximum_absolute_gradient"
        ]

        if maximum is None or maximum != 0.0:
            masked_gradient_issues.append(
                {
                    "gate": row["gate"],
                    "component": row["component"],
                    "maximum_absolute_gradient": maximum,
                }
            )

    status = (
        "REVIEW_REQUIRED"
        if masked_gradient_issues
        else "PASSED"
    )

    return {
        "ablation_id": ablation_id,
        "model": model_name,
        "status": status,
        "parameters": actual_parameters,
        "best_epoch": summary["best_epoch"],
        "checkpoint_tensor_sha256": checkpoint[
            "tensor_sha256"
        ],
        "exact_original_probability_match": True,
        "validation_samples": len(labels),
        "weight_statistics": weight_rows,
        "intervention": intervention,
        "gradient_probe": probe,
        "masked_gradient_issues": (
            masked_gradient_issues
        ),
        "training_performed": False,
        "test_evaluated": False,
    }


def run_analysis(
    audit_path=AUDIT_PATH,
    verification_path=VERIFICATION_PATH,
    report_root=REPORT_ROOT,
):
    audit = load_json(audit_path)

    verification = load_json(
        verification_path
    )

    require(
        audit["status"] == "PASSED",
        "Ablation audit has not passed",
    )

    require(
        verification["status"] == "PASSED",
        "Checkpoint verification has not passed",
    )

    audit_records = {
        row["ablation_id"]: row
        for row in audit["experiments"]
    }

    verification_records = {
        row["ablation_id"]: row
        for row in verification["experiments"]
    }

    report_root = Path(report_root)

    report_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []
    weight_rows = []
    intervention_rows = []
    gradient_rows = []
    descriptor_rows = []

    for ablation_id in FUSION_IDS:
        try:
            result = analyze_experiment(
                audit_records[ablation_id],
                verification_records[
                    ablation_id
                ],
            )

            results.append(result)

            weight_rows.extend(
                result["weight_statistics"]
            )

            intervention_rows.append(
                result["intervention"]
            )

            gradient_rows.extend(
                result["gradient_probe"][
                    "gradient_rows"
                ]
            )

            descriptor_rows.extend(
                result["gradient_probe"][
                    "descriptor_rows"
                ]
            )

            mean_entropy = np.mean([
                row["mean_normalized_entropy"]
                for row in result[
                    "weight_statistics"
                ]
            ])

            mean_adaptivity = np.mean([
                row["input_adaptivity_std"]
                for row in result[
                    "weight_statistics"
                ]
            ])

            intervention = result[
                "intervention"
            ]

            print(
                f"{ablation_id} | "
                f"{result['status']} | "
                f"Entropy={mean_entropy:.8f} | "
                f"Adaptivity={mean_adaptivity:.8f} | "
                f"Uniform MAE="
                f"{intervention['mean_absolute_probability_difference']:.8f} | "
                f"Delta AUC="
                f"{intervention['delta_roc_auc']:+.8f}"
            )

        except Exception as error:
            results.append({
                "ablation_id": ablation_id,
                "status": "FAILED",
                "error": str(error),
            })

            print(
                f"{ablation_id} | FAILED | {error}"
            )

    passed = sum(
        row["status"] == "PASSED"
        for row in results
    )

    failed = sum(
        row["status"] == "FAILED"
        for row in results
    )

    review = sum(
        row["status"] == "REVIEW_REQUIRED"
        for row in results
    )

    overall_status = (
        "FAILED" if failed
        else "REVIEW_REQUIRED" if review
        else "PASSED"
    )

    report = {
        "status": overall_status,
        "total_experiments": len(FUSION_IDS),
        "passed": passed,
        "failed": failed,
        "review_required": review,
        "weight_records": len(weight_rows),
        "intervention_records": len(
            intervention_rows
        ),
        "gradient_records": len(gradient_rows),
        "descriptor_gradient_records": len(
            descriptor_rows
        ),
        "training_performed": False,
        "test_evaluated": False,
        "limitations": [
            "Single-seed validation analysis",
            "Uniform intervention is not retraining",
            "Original decision thresholds remain fixed",
            "Gradient probe uses a balanced subset",
            "Gradient magnitude does not establish "
            "causal feature importance",
            "Missing gradients are reported as null",
            "Stage averages are unweighted averages",
            "Masked input columns may still change "
            "under optimizer weight decay during training",
        ],
        "experiments": results,
    }

    save_json(
        report_root / "fusion_analysis.json",
        report,
    )

    tables = {
        "fusion_weight_statistics.csv": (
            weight_rows
        ),
        "fusion_uniform_intervention.csv": (
            intervention_rows
        ),
        "fusion_gradient_statistics.csv": (
            gradient_rows
        ),
        "fusion_descriptor_gradients.csv": (
            descriptor_rows
        ),
    }

    for filename, rows in tables.items():
        pd.DataFrame(rows).to_csv(
            report_root / filename,
            index=False,
        )

    print("\n" + "=" * 72)
    print("FUSION MECHANISM ANALYSIS COMPLETED")
    print("=" * 72)
    print(f"Status: {overall_status}")
    print(f"Experiments: {len(FUSION_IDS)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Review required: {review}")
    print(f"Weight records: {len(weight_rows)}")
    print(
        f"Intervention records: "
        f"{len(intervention_rows)}"
    )
    print(f"Gradient records: {len(gradient_rows)}")
    print(
        f"Descriptor gradient records: "
        f"{len(descriptor_rows)}"
    )
    print("Training performed: False")
    print("Test evaluated: False")
    print(f"Reports saved in: {report_root}")
    print("=" * 72)

    return report


if __name__ == "__main__":
    result = run_analysis()

    raise SystemExit(
        0 if result["status"] == "PASSED" else 1
    )
