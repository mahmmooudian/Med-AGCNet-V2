
import pytest
import torch

from torch import nn

from experiments.complexity_analysis import (
    parameter_statistics,
    count_conv_linear_macs,
    summarize_latency,
    benchmark_latency,
    verify_expected_parameters,
)


def test_parameter_statistics():
    model = nn.Linear(3, 2)

    model.bias.requires_grad_(False)

    result = parameter_statistics(model)

    assert result["total_parameters"] == 8
    assert result["trainable_parameters"] == 6
    assert result["nontrainable_parameters"] == 2
    assert result["parameter_bytes"] == 32
    assert result["model_state_bytes"] == 32


def test_conv_linear_macs():
    model = nn.Sequential(
        nn.Conv2d(
            1,
            2,
            kernel_size=3,
            padding=1,
            bias=False,
        ),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(2, 2),
    ).eval()

    inputs = torch.randn(
        1, 1, 4, 4
    )

    result = count_conv_linear_macs(
        model,
        inputs,
    )

    assert result["conv_macs"] == 288
    assert result["linear_macs"] == 4

    assert result[
        "conv_linear_macs"
    ] == 292

    assert result[
        "conv_linear_flops_2x"
    ] == 584

    assert result["conv_calls"] == 1
    assert result["linear_calls"] == 1


def test_grouped_convolution_macs():
    model = nn.Conv2d(
        in_channels=4,
        out_channels=4,
        kernel_size=3,
        padding=1,
        groups=2,
        bias=False,
    ).eval()

    inputs = torch.randn(
        2, 4, 5, 5
    )

    result = count_conv_linear_macs(
        model,
        inputs,
    )

    assert result["conv_macs"] == 3600
    assert result["linear_macs"] == 0


def test_shared_layer_counted_per_call():

    class SharedModel(nn.Module):

        def __init__(self):
            super().__init__()

            self.linear = nn.Linear(
                3,
                2,
                bias=False,
            )

        def forward(self, x):
            return (
                self.linear(x)
                + self.linear(x)
            )

    model = SharedModel().eval()

    inputs = torch.randn(2, 3)

    result = count_conv_linear_macs(
        model,
        inputs,
    )

    assert result["linear_calls"] == 2
    assert result["linear_macs"] == 24

    assert parameter_statistics(
        model
    )["total_parameters"] == 6


def test_hooks_removed_after_failure():

    class FailingModel(nn.Module):

        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(3, 2)

        def forward(self, x):
            self.linear(x)

            raise RuntimeError(
                "Intentional forward failure"
            )

    model = FailingModel()

    before = len(
        model.linear._forward_hooks
    )

    with pytest.raises(
        RuntimeError,
        match="Intentional forward failure",
    ):
        count_conv_linear_macs(
            model,
            torch.randn(1, 3),
        )

    after = len(
        model.linear._forward_hooks
    )

    assert before == after


def test_latency_summary():
    result = summarize_latency(
        [2.0, 4.0, 6.0],
        batch_size=2,
    )

    assert result["mean_ms"] == 4.0
    assert result["median_ms"] == 4.0
    assert result["minimum_ms"] == 2.0
    assert result["maximum_ms"] == 6.0

    assert result["p95_ms"] == (
        pytest.approx(5.8)
    )

    assert result[
        "mean_ms_per_image"
    ] == 2.0

    assert result[
        "throughput_images_per_second"
    ] == 500.0


def test_invalid_latency():
    with pytest.raises(
        ValueError,
        match="Invalid latency values",
    ):
        summarize_latency(
            [1.0, 0.0, 2.0],
            batch_size=1,
        )


def test_benchmark_latency():
    model = nn.Linear(
        3, 2
    ).eval()

    inputs = torch.randn(
        2, 3
    )

    result = benchmark_latency(
        model,
        inputs,
        warmup=1,
        repeats=3,
    )

    assert result["batch_size"] == 2
    assert result["repeats"] == 3
    assert result["mean_ms"] > 0
    assert result["p95_ms"] > 0

    assert result[
        "throughput_images_per_second"
    ] > 0


def test_expected_parameter_count():
    verify_expected_parameters(
        "med_agcnet_v2",
        571286,
    )

    with pytest.raises(
        ValueError,
        match="parameter count mismatch",
    ):
        verify_expected_parameters(
            "med_agcnet_v2",
            571285,
        )
