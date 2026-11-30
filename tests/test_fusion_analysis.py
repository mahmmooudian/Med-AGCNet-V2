
import numpy as np
import pytest
import torch

from torch import nn
from torch.utils.data import (
    DataLoader,
    TensorDataset,
)

from experiments.fusion_analysis import (
    compute_weight_statistics,
    normalize_weight_shape,
    discover_gates,
    instrument_gates,
    gradient_statistics,
    gradient_probe,
    compare_intervention,
)


class TinyFusionGate(nn.Module):

    def __init__(self):
        super().__init__()

        self.logits = nn.Parameter(
            torch.tensor([
                2.0,
                0.0,
                -2.0,
            ])
        )

    def forward(
        self,
        local,
        large,
        global_context,
        return_weights=False,
    ):
        batch_size = local.shape[0]
        channels = local.shape[1]

        weights = torch.softmax(
            self.logits,
            dim=0,
        )

        weights = (
            weights.view(1, 3, 1)
            .expand(
                batch_size,
                3,
                channels,
            )
        )

        features = torch.stack(
            (
                local,
                large,
                global_context,
            ),
            dim=1,
        )

        fused = (
            features
            * weights.unsqueeze(-1).unsqueeze(-1)
        ).sum(dim=1)

        if return_weights:
            return fused, weights

        return fused


class TinyModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.fusion_gate = TinyFusionGate()

    def forward(self, images):
        fused = self.fusion_gate(
            images,
            images * 2.0,
            images * 3.0,
        )

        pooled = fused.mean(
            dim=(2, 3)
        )

        return torch.cat(
            (-pooled, pooled),
            dim=1,
        )


def test_uniform_weight_statistics():
    weights = np.full(
        (8, 3, 4),
        1.0 / 3.0,
    )

    result = compute_weight_statistics(
        weights
    )

    assert result[
        "mean_normalized_entropy"
    ] == pytest.approx(1.0)

    assert result[
        "mean_uniform_deviation"
    ] == pytest.approx(0.0)

    assert result[
        "input_adaptivity_std"
    ] == pytest.approx(0.0)

    assert result[
        "local_mean"
    ] == pytest.approx(1.0 / 3.0)


def test_concentrated_weight_statistics():
    weights = np.zeros(
        (5, 3, 4)
    )

    weights[:, 0, :] = 1.0

    result = compute_weight_statistics(
        weights
    )

    assert result[
        "mean_normalized_entropy"
    ] == pytest.approx(0.0)

    assert result[
        "local_mean"
    ] == pytest.approx(1.0)

    assert result[
        "mean_uniform_deviation"
    ] == pytest.approx(4.0 / 9.0)


def test_input_adaptivity():
    weights = np.array([
        [[1.0], [0.0], [0.0]],
        [[0.0], [1.0], [0.0]],
    ])

    result = compute_weight_statistics(
        weights
    )

    assert result[
        "input_adaptivity_std"
    ] == pytest.approx(1.0 / 3.0)

    assert result[
        "local_input_adaptivity"
    ] == pytest.approx(0.5)


def test_invalid_weight_sums():
    weights = np.ones(
        (4, 3, 8)
    )

    with pytest.raises(
        ValueError,
        match="Invalid branch weight sums",
    ):
        compute_weight_statistics(
            weights
        )


def test_normalize_weight_shape():
    weights = torch.ones(
        2, 3, 4, 1, 1
    )

    result = normalize_weight_shape(
        weights
    )

    assert result.shape == (
        2, 3, 4
    )


def test_discover_gates():
    model = TinyModel()

    gates = discover_gates(
        model
    )

    assert list(gates) == [
        "fusion_gate"
    ]

    assert isinstance(
        gates["fusion_gate"],
        TinyFusionGate,
    )


def test_normal_instrumentation_preserves_output():
    model = TinyModel().eval()

    images = torch.ones(
        2, 1, 4, 4
    )

    original = model(images)

    with instrument_gates(
        model,
        mode="normal",
    ) as (_, captured):

        instrumented = model(
            images
        )

        assert torch.equal(
            original,
            instrumented,
        )

        assert "fusion_gate" in captured

        assert captured[
            "fusion_gate"
        ].shape == (
            2, 3, 1
        )

    assert torch.equal(
        model(images),
        original,
    )


def test_instrumentation_restores_after_error():
    model = TinyModel()

    original_forward = (
        model.fusion_gate.forward
    )

    with pytest.raises(
        RuntimeError,
        match="test exception",
    ):
        with instrument_gates(
            model,
            mode="normal",
        ):
            raise RuntimeError(
                "test exception"
            )

    assert (
        model.fusion_gate.forward
        == original_forward
    )


def test_uniform_intervention():
    model = TinyModel().eval()

    images = torch.ones(
        2, 1, 4, 4
    )

    normal = model(images)

    with instrument_gates(
        model,
        mode="uniform",
    ):
        changed = model(
            images
        )

    expected = torch.tensor([
        [-2.0, 2.0],
        [-2.0, 2.0],
    ])

    assert torch.allclose(
        changed,
        expected,
    )

    assert not torch.allclose(
        normal,
        changed,
    )

    assert torch.equal(
        model(images),
        normal,
    )


def test_gradient_statistics():
    gradients = [
        torch.tensor([
            3.0,
            4.0,
            0.0,
        ]),
        None,
    ]

    result = gradient_statistics(
        gradients
    )

    assert result[
        "gradient_tensor_count"
    ] == 1

    assert result[
        "l2_norm"
    ] == pytest.approx(5.0)

    assert result[
        "zero_gradient_fraction"
    ] == pytest.approx(1.0 / 3.0)

    assert result[
        "maximum_absolute_gradient"
    ] == pytest.approx(4.0)


def test_gradient_probe_without_parameter_update():
    model = TinyModel().eval()

    images = torch.tensor([
        -1.0,
        -0.5,
        0.5,
        1.0,
    ]).reshape(
        4, 1, 1, 1
    )

    labels = torch.tensor([
        0, 0, 1, 1
    ])

    loader = DataLoader(
        TensorDataset(
            images,
            labels,
        ),
        batch_size=2,
        shuffle=False,
    )

    initial_parameters = {
        name: parameter.detach().clone()
        for name, parameter
        in model.named_parameters()
    }

    result = gradient_probe(
        model=model,
        loader=loader,
        labels=labels.numpy(),
        ablation_id="A08",
        per_class=2,
    )

    assert result[
        "sample_count"
    ] == 4

    assert result[
        "sample_indices"
    ] == [0, 1, 2, 3]

    rows = {
        row["group"]: row
        for row in result[
            "gradient_rows"
        ]
    }

    assert rows[
        "fusion_output_weights"
    ]["l2_norm"] > 0

    assert rows[
        "logits"
    ]["l2_norm"] > 0

    for name, parameter in (
        model.named_parameters()
    ):
        assert torch.equal(
            parameter,
            initial_parameters[name],
        )

        assert parameter.grad is None


def test_compare_intervention():
    labels = np.array([0, 1])

    normal = np.array([
        0.1,
        0.9,
    ])

    uniform = np.array([
        0.6,
        0.8,
    ])

    result = compare_intervention(
        labels,
        normal,
        uniform,
        threshold=0.5,
    )

    assert result[
        "normal_accuracy"
    ] == pytest.approx(1.0)

    assert result[
        "uniform_accuracy"
    ] == pytest.approx(0.5)

    assert result[
        "delta_accuracy"
    ] == pytest.approx(-0.5)

    assert result[
        "prediction_disagreements"
    ] == 1

    assert result[
        "delta_roc_auc"
    ] == pytest.approx(0.0)
