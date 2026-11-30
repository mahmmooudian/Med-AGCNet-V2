
from __future__ import annotations

import argparse
import ctypes
import json
import math
import platform
import subprocess
import sys
import time

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch import nn

from models.registry import (
    available_model_names,
    build_model,
)

from utils.reproducibility import set_seed

from experiments.ablation_audit import (
    RUNS,
    require,
    save_json,
)


REPORT_ROOT = Path(
    "outputs/analysis/complexity_analysis"
)

IMAGE_SIZE = 64
IN_CHANNELS = 1
NUM_CLASSES = 2
CPU_THREADS = 4
SEED = 42

BATCH_SIZES = (1, 32)

WARMUP_RUNS = 5

BENCHMARK_REPEATS = {
    1: 30,
    32: 15,
}

MIB = 1024 ** 2


def parameter_statistics(model):
    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    parameter_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    state_bytes = sum(
        tensor.numel() * tensor.element_size()
        for tensor in model.state_dict().values()
    )

    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "nontrainable_parameters": total - trainable,
        "parameter_bytes": parameter_bytes,
        "parameter_mib": parameter_bytes / MIB,
        "model_state_bytes": state_bytes,
        "model_state_mib": state_bytes / MIB,
    }


def count_conv_linear_macs(model, inputs):
    totals = {
        "conv_macs": 0,
        "linear_macs": 0,
        "conv_calls": 0,
        "linear_calls": 0,
    }

    handles = []

    def conv_hook(module, args, output):
        require(
            isinstance(output, torch.Tensor),
            "Unexpected convolution output",
        )

        kernel_operations = (
            math.prod(module.kernel_size)
            * module.in_channels
            // module.groups
        )

        totals["conv_macs"] += (
            output.numel()
            * kernel_operations
        )

        totals["conv_calls"] += 1

    def linear_hook(module, args, output):
        require(
            isinstance(output, torch.Tensor),
            "Unexpected linear output",
        )

        totals["linear_macs"] += (
            output.numel()
            * module.in_features
        )

        totals["linear_calls"] += 1

    try:
        for module in model.modules():
            if isinstance(module, nn.Conv2d):
                handles.append(
                    module.register_forward_hook(
                        conv_hook
                    )
                )

            elif isinstance(module, nn.Linear):
                handles.append(
                    module.register_forward_hook(
                        linear_hook
                    )
                )

        with torch.inference_mode():
            model(inputs)

    finally:
        for handle in handles:
            handle.remove()

    total_macs = (
        totals["conv_macs"]
        + totals["linear_macs"]
    )

    return {
        **totals,
        "conv_linear_macs": total_macs,
        "conv_linear_mmacs": total_macs / 1e6,
        "conv_linear_flops_2x": 2 * total_macs,
        "conv_linear_mflops_2x": (
            2 * total_macs / 1e6
        ),
    }


def profile_operator_flops(model, inputs):
    try:
        from torch.profiler import (
            profile,
            ProfilerActivity,
        )

        with torch.inference_mode():
            with profile(
                activities=[
                    ProfilerActivity.CPU
                ],
                record_shapes=True,
                with_flops=True,
            ) as profiler:
                model(inputs)

        operators = []

        for event in profiler.key_averages():
            flops = int(
                getattr(event, "flops", 0) or 0
            )

            if flops > 0:
                operators.append({
                    "operator": event.key,
                    "calls": int(event.count),
                    "estimated_flops": flops,
                })

        operators.sort(
            key=lambda row: row[
                "estimated_flops"
            ],
            reverse=True,
        )

        total = sum(
            row["estimated_flops"]
            for row in operators
        )

        require(
            total > 0,
            "Profiler reported no FLOPs",
        )

        return {
            "profiler_status": "AVAILABLE",
            "profiler_estimated_flops": total,
            "profiler_estimated_mflops": (
                total / 1e6
            ),
            "profiler_operators": operators,
            "profiler_error": None,
        }

    except Exception as error:
        return {
            "profiler_status": "UNAVAILABLE",
            "profiler_estimated_flops": None,
            "profiler_estimated_mflops": None,
            "profiler_operators": [],
            "profiler_error": str(error),
        }


def summarize_latency(times_ms, batch_size):
    values = np.asarray(
        times_ms,
        dtype=np.float64,
    )

    require(
        values.ndim == 1 and values.size > 0,
        "Empty or invalid latency measurements",
    )

    require(
        np.isfinite(values).all()
        and (values > 0).all(),
        "Invalid latency values",
    )

    require(
        batch_size > 0,
        "Invalid batch size",
    )

    mean_ms = float(values.mean())

    return {
        "batch_size": int(batch_size),
        "repeats": int(values.size),
        "mean_ms": mean_ms,
        "median_ms": float(
            np.median(values)
        ),
        "std_ms": float(values.std()),
        "minimum_ms": float(values.min()),
        "maximum_ms": float(values.max()),
        "p95_ms": float(
            np.percentile(values, 95)
        ),
        "mean_ms_per_image": (
            mean_ms / batch_size
        ),
        "throughput_images_per_second": (
            batch_size * 1000.0 / mean_ms
        ),
    }


def benchmark_latency(
    model,
    inputs,
    warmup=WARMUP_RUNS,
    repeats=30,
):
    require(
        warmup >= 0 and repeats > 0,
        "Invalid benchmark repetitions",
    )

    timings = []

    with torch.inference_mode():

        for _ in range(warmup):
            model(inputs)

        for _ in range(repeats):
            start = time.perf_counter_ns()

            model(inputs)

            end = time.perf_counter_ns()

            timings.append(
                (end - start) / 1e6
            )

    return summarize_latency(
        timings,
        batch_size=inputs.shape[0],
    )


def peak_process_memory_bytes():
    system = platform.system()

    if system == "Windows":
        from ctypes import wintypes

        class ProcessMemoryCounters(
            ctypes.Structure
        ):
            _fields_ = [
                ("cb", wintypes.DWORD),
                (
                    "PageFaultCount",
                    wintypes.DWORD,
                ),
                (
                    "PeakWorkingSetSize",
                    ctypes.c_size_t,
                ),
                (
                    "WorkingSetSize",
                    ctypes.c_size_t,
                ),
                (
                    "QuotaPeakPagedPoolUsage",
                    ctypes.c_size_t,
                ),
                (
                    "QuotaPagedPoolUsage",
                    ctypes.c_size_t,
                ),
                (
                    "QuotaPeakNonPagedPoolUsage",
                    ctypes.c_size_t,
                ),
                (
                    "QuotaNonPagedPoolUsage",
                    ctypes.c_size_t,
                ),
                (
                    "PagefileUsage",
                    ctypes.c_size_t,
                ),
                (
                    "PeakPagefileUsage",
                    ctypes.c_size_t,
                ),
            ]

        kernel32 = ctypes.WinDLL(
            "kernel32",
            use_last_error=True,
        )

        psapi = ctypes.WinDLL(
            "psapi",
            use_last_error=True,
        )

        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = (
            wintypes.HANDLE
        )

        get_memory_info = (
            psapi.GetProcessMemoryInfo
        )

        get_memory_info.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(
                ProcessMemoryCounters
            ),
            wintypes.DWORD,
        ]

        get_memory_info.restype = wintypes.BOOL

        counters = ProcessMemoryCounters()

        counters.cb = ctypes.sizeof(counters)

        success = get_memory_info(
            kernel32.GetCurrentProcess(),
            ctypes.byref(counters),
            counters.cb,
        )

        if not success:
            raise ctypes.WinError(
                ctypes.get_last_error()
            )

        return int(
            counters.PeakWorkingSetSize
        )

    import resource

    maximum = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss

    if system == "Darwin":
        return int(maximum)

    return int(maximum * 1024)


def get_ablation_ids(model_name):
    return [
        ablation_id
        for ablation_id, record in RUNS.items()
        if record[0] == model_name
    ]


def verify_expected_parameters(
    model_name,
    actual_parameters,
):
    for ablation_id, record in RUNS.items():
        expected_model, _, expected = record

        if expected_model == model_name:
            require(
                actual_parameters == expected,
                f"{ablation_id}: parameter count "
                f"mismatch: {actual_parameters} "
                f"!= {expected}",
            )


def analyze_model(model_name):
    torch.set_num_threads(CPU_THREADS)
    torch.set_num_interop_threads(1)

    set_seed(
        SEED,
        deterministic=True,
    )

    model = build_model(
        model_name,
        num_classes=NUM_CLASSES,
        in_channels=IN_CHANNELS,
        dropout=0.2,
    ).to(
        device="cpu",
        dtype=torch.float32,
    )

    model.eval()

    parameters = parameter_statistics(
        model
    )

    verify_expected_parameters(
        model_name,
        parameters["trainable_parameters"],
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    single_input = torch.randn(
        1,
        IN_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        generator=generator,
        dtype=torch.float32,
    )

    with torch.inference_mode():
        output = model(single_input)

    require(
        isinstance(output, torch.Tensor)
        and output.shape == (1, NUM_CLASSES),
        "Unexpected model output shape",
    )

    require(
        torch.isfinite(output).all().item(),
        "Non-finite model output",
    )

    macs = count_conv_linear_macs(
        model,
        single_input,
    )

    latency_results = []

    for batch_size in BATCH_SIZES:
        inputs = single_input.repeat(
            batch_size,
            1,
            1,
            1,
        )

        result = benchmark_latency(
            model,
            inputs,
            warmup=WARMUP_RUNS,
            repeats=BENCHMARK_REPEATS[
                batch_size
            ],
        )

        latency_results.append(result)

        del inputs

    # Capture process memory before profiler
    # instrumentation adds its own overhead.
    peak_bytes = peak_process_memory_bytes()

    profiler = profile_operator_flops(
        model,
        single_input,
    )

    return {
        "model": model_name,
        "ablation_ids": get_ablation_ids(
            model_name
        ),
        "status": (
            "PASSED"
            if profiler["profiler_status"]
            == "AVAILABLE"
            else "REVIEW_REQUIRED"
        ),
        "parameters": parameters,
        "operations": {
            **macs,
            **profiler,
        },
        "latency": latency_results,
        "peak_process_memory_bytes": peak_bytes,
        "peak_process_memory_mib": (
            peak_bytes / MIB
        ),
        "image_size": IMAGE_SIZE,
        "cpu_threads": CPU_THREADS,
        "interop_threads": 1,
        "dtype": "float32",
        "synthetic_input": True,
        "trained_checkpoint_loaded": False,
        "training_performed": False,
        "test_evaluated": False,
    }


def run_isolated(model_name):
    command = [
        sys.executable,
        "-m",
        "experiments.complexity_analysis",
        "--worker",
        model_name,
    ]

    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=600,
    )

    require(
        completed.returncode == 0,
        f"Worker failed for {model_name}: "
        f"{completed.stderr[-4000:]}",
    )

    lines = [
        line
        for line in completed.stdout.splitlines()
        if line.strip()
    ]

    require(
        bool(lines),
        "Worker produced no result",
    )

    result = json.loads(lines[-1])

    require(
        result["model"] == model_name,
        "Worker model mismatch",
    )

    return result


def flatten_result(result):
    row = {
        "model": result["model"],
        "status": result["status"],
    }

    if result["status"] == "FAILED":
        row["error"] = result["error"]
        return row

    row["ablation_ids"] = ",".join(
        result["ablation_ids"]
    )

    row.update(
        result["parameters"]
    )

    row.update({
        key: value
        for key, value
        in result["operations"].items()
        if key != "profiler_operators"
    })

    row["peak_process_memory_mib"] = (
        result["peak_process_memory_mib"]
    )

    for item in result["latency"]:
        prefix = f"batch_{item['batch_size']}"

        for key in (
            "mean_ms",
            "median_ms",
            "std_ms",
            "p95_ms",
            "mean_ms_per_image",
            "throughput_images_per_second",
        ):
            row[f"{prefix}_{key}"] = item[key]

    return row


def run_analysis(report_root=REPORT_ROOT):
    report_root = Path(report_root)

    report_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    models = list(
        available_model_names()
    )

    require(
        len(models) == 20
        and len(set(models)) == 20,
        "Expected 20 distinct registered models",
    )

    results = []

    for model_name in models:
        try:
            result = run_isolated(
                model_name
            )

            results.append(result)

            operations = result["operations"]
            parameters = result["parameters"]

            latency_one = result["latency"][0]

            print(
                f"{model_name} | "
                f"{result['status']} | "
                f"Params="
                f"{parameters['trainable_parameters']:,} | "
                f"MACs="
                f"{operations['conv_linear_mmacs']:.4f}M | "
                f"Latency="
                f"{latency_one['mean_ms']:.4f}ms"
            )

        except Exception as error:
            results.append({
                "model": model_name,
                "status": "FAILED",
                "error": str(error),
            })

            print(
                f"{model_name} | FAILED | {error}"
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

    status = (
        "FAILED" if failed
        else "REVIEW_REQUIRED" if review
        else "PASSED"
    )

    report = {
        "status": status,
        "total_models": len(models),
        "passed": passed,
        "failed": failed,
        "review_required": review,
        "protocol": {
            "device": "cpu",
            "cpu_threads": CPU_THREADS,
            "interop_threads": 1,
            "seed": SEED,
            "image_size": IMAGE_SIZE,
            "input_channels": IN_CHANNELS,
            "dtype": "float32",
            "batch_sizes": list(BATCH_SIZES),
            "warmup_runs": WARMUP_RUNS,
            "benchmark_repeats": (
                BENCHMARK_REPEATS
            ),
            "synthetic_input": True,
            "isolated_process_per_model": True,
        },
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": (
                platform.python_version()
            ),
            "torch_version": str(
                torch.__version__
            ),
        },
        "limitations": [
            "MAC hooks count Conv2d and Linear only",
            "Two FLOPs per MAC is an approximation",
            "Profiler FLOPs cover supported operators only",
            "Profiler and hook counts are not additive",
            "Peak memory is whole-process resident memory",
            "Peak memory includes initialization and both batch sizes",
            "Peak memory excludes profiler instrumentation",
            "Latency is hardware and system-load dependent",
            "Models use initialized weights, not trained checkpoints",
            "No training or test inference performed",
        ],
        "training_performed": False,
        "test_evaluated": False,
        "models": results,
    }

    save_json(
        report_root / "complexity_analysis.json",
        report,
    )

    rows = [
        flatten_result(result)
        for result in results
    ]

    pd.DataFrame(rows).to_csv(
        report_root / "complexity_results.csv",
        index=False,
    )

    operator_rows = []
    latency_rows = []

    for result in results:
        if result["status"] == "FAILED":
            continue

        for row in result["operations"][
            "profiler_operators"
        ]:
            operator_rows.append({
                "model": result["model"],
                **row,
            })

        for row in result["latency"]:
            latency_rows.append({
                "model": result["model"],
                **row,
            })

    pd.DataFrame(
        operator_rows,
        columns=[
            "model",
            "operator",
            "calls",
            "estimated_flops",
        ],
    ).to_csv(
        report_root / "profiler_operations.csv",
        index=False,
    )

    pd.DataFrame(latency_rows).to_csv(
        report_root / "latency_results.csv",
        index=False,
    )

    print("\n" + "=" * 72)
    print("COMPUTATIONAL COMPLEXITY ANALYSIS COMPLETED")
    print("=" * 72)
    print(f"Status: {status}")
    print(f"Models: {len(models)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Review required: {review}")
    print("Training performed: False")
    print("Test evaluated: False")
    print(f"Reports saved in: {report_root}")
    print("=" * 72)

    return report


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--worker",
        default=None,
        choices=list(
            available_model_names()
        ),
    )

    parser.add_argument(
        "--output-dir",
        default=str(REPORT_ROOT),
    )

    args = parser.parse_args()

    if args.worker is not None:
        result = analyze_model(
            args.worker
        )

        print(
            json.dumps(
                result,
                allow_nan=False,
            )
        )

        return 0

    report = run_analysis(
        args.output_dir
    )

    return (
        0 if report["status"] == "PASSED"
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
