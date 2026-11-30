
import torch

from models.layers import ConvBNAct


def test_standard_convolution():
    layer = ConvBNAct(
        in_channels=1,
        out_channels=32,
        kernel_size=7,
        stride=2,
        padding=3,
    )

    x = torch.randn(2, 1, 224, 224)
    y = layer(x)

    assert y.shape == (2, 32, 112, 112)


def test_depthwise_convolution():
    layer = ConvBNAct(
        in_channels=32,
        out_channels=32,
        kernel_size=3,
        groups=32,
    )

    x = torch.randn(2, 32, 64, 64)
    y = layer(x)

    assert y.shape == (2, 32, 64, 64)


def test_gradient_flow():
    layer = ConvBNAct(1, 32)

    x = torch.randn(
        2, 1, 32, 32,
        requires_grad=True,
    )

    y = layer(x)

    loss = y.square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert layer.conv.weight.grad is not None
    assert torch.isfinite(layer.conv.weight.grad).all()
