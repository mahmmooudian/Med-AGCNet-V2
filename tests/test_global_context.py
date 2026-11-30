
import torch

from models.global_context import GlobalContextAttention


def test_output_shape():
    model = GlobalContextAttention(channels=32)

    x = torch.randn(2, 32, 64, 64)
    y = model(x)

    assert y.shape == x.shape


def test_gradient_flow():
    model = GlobalContextAttention(channels=32)

    x = torch.randn(
        2, 32, 16, 16,
        requires_grad=True,
    )

    y = model(x)

    loss = y.square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_zero_input():
    model = GlobalContextAttention(channels=32)

    x = torch.zeros(2, 32, 16, 16)
    y = model(x)

    assert torch.isfinite(y).all()
    assert torch.allclose(y, x)


def test_attention_normalization():
    model = GlobalContextAttention(channels=32)

    x = torch.randn(2, 32, 16, 16)

    attention = model.spatial_attention(x)
    attention = attention.flatten(2)
    attention = torch.softmax(attention, dim=-1)

    sums = attention.sum(dim=-1)

    assert torch.allclose(
        sums,
        torch.ones_like(sums),
        atol=1e-6,
    )
