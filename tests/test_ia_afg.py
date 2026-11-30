
import pytest
import torch

from models.ia_afg import InteractionAwareFusionGate


def test_output_shape():
    model = InteractionAwareFusionGate(32)

    x = torch.randn(2, 32, 16, 16)

    output, weights = model(
        x, x, x,
        return_weights=True,
    )

    assert output.shape == x.shape
    assert weights.shape == (2, 3, 32)


def test_weights_normalization():
    model = InteractionAwareFusionGate(32)

    branches = [
        torch.randn(2, 32, 16, 16)
        for _ in range(3)
    ]

    _, weights = model(
        *branches,
        return_weights=True,
    )

    sums = weights.sum(dim=1)

    assert torch.all(weights >= 0)

    assert torch.allclose(
        sums,
        torch.ones_like(sums),
        atol=1e-6,
    )


def test_uniform_fusion():
    model = InteractionAwareFusionGate(32)

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

    branches = [
        torch.randn(2, 32, 8, 8)
        for _ in range(3)
    ]

    output = model(*branches)

    expected = sum(branches) / 3.0

    assert torch.allclose(
        output,
        expected,
        atol=1e-6,
    )


def test_gradient_flow():
    model = InteractionAwareFusionGate(32)

    branches = [
        torch.randn(
            2, 32, 16, 16,
            requires_grad=True,
        )
        for _ in range(3)
    ]

    output = model(*branches)

    loss = output.square().mean()
    loss.backward()

    for branch in branches:
        assert branch.grad is not None
        assert torch.isfinite(branch.grad).all()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_zero_input():
    model = InteractionAwareFusionGate(32)

    x = torch.zeros(2, 32, 16, 16)

    output, weights = model(
        x, x, x,
        return_weights=True,
    )

    assert torch.isfinite(output).all()
    assert torch.isfinite(weights).all()
    assert torch.allclose(output, x)


def test_parameter_count():
    model = InteractionAwareFusionGate(32)

    total = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert total == 1208


def test_invalid_branch_shape():
    model = InteractionAwareFusionGate(32)

    x = torch.randn(2, 32, 16, 16)
    y = torch.randn(2, 64, 16, 16)

    with pytest.raises(ValueError):
        model(x, x, y)
