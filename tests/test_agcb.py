
import pytest
import torch

from models.agcb import AdaptiveGlobalContextBlock


@pytest.mark.parametrize("kernel", [7, 9])
def test_output_shape(kernel):

    model = AdaptiveGlobalContextBlock(
        channels=32,
        large_kernel=kernel,
    )

    x = torch.randn(2, 32, 16, 16)

    output, weights = model(
        x,
        return_weights=True,
    )

    assert output.shape == x.shape
    assert weights.shape == (2, 3, 32)

    assert torch.allclose(
        weights.sum(dim=1),
        torch.ones_like(weights[:, 0]),
        atol=1e-6,
    )


def test_residual_connection():

    model = AdaptiveGlobalContextBlock(32)
    model.eval()

    x = torch.randn(2, 32, 16, 16)

    with torch.no_grad():

        local = model.local_branch(x)
        large = model.large_rf_branch(x)
        global_features = model.global_branch(x)

        fused = model.fusion_gate(
            local,
            large,
            global_features,
        )

        expected = x + fused

        output = model(x)

    assert torch.allclose(
        output,
        expected,
        atol=1e-6,
    )


def test_gradient_flow():

    model = AdaptiveGlobalContextBlock(32)

    x = torch.randn(
        2, 32, 16, 16,
        requires_grad=True,
    )

    output = model(x)

    loss = output.square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    for parameter in model.parameters():

        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_zero_input():

    model = AdaptiveGlobalContextBlock(32)
    model.eval()

    x = torch.zeros(2, 32, 16, 16)

    with torch.no_grad():
        output = model(x)

    assert torch.isfinite(output).all()
    assert torch.allclose(output, x)


def test_parameter_count():

    model = AdaptiveGlobalContextBlock(
        channels=32,
        large_kernel=7,
    )

    total = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert total == 3793
