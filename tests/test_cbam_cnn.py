
import pytest

import torch
import torch.nn as nn

from models.cbam_cnn import (
    ChannelAttention,
    SpatialAttention,
    CBAM,
    CBAMCNNBaseline,
)


# =====================================================
# 1. Channel Attention
# =====================================================

def test_channel_attention():

    module = ChannelAttention(
        channels=32,
        reduction=16,
    )

    images = torch.randn(
        2, 32, 16, 16
    )

    weights = module(images)

    assert weights.shape == (
        2, 32, 1, 1
    )

    assert torch.isfinite(weights).all()

    assert (weights >= 0).all()
    assert (weights <= 1).all()


# =====================================================
# 2. Spatial Attention
# =====================================================

def test_spatial_attention():

    module = SpatialAttention(
        kernel_size=7,
    )

    images = torch.randn(
        2, 32, 16, 16
    )

    weights = module(images)

    assert weights.shape == (
        2, 1, 16, 16
    )

    assert torch.isfinite(weights).all()

    assert (weights >= 0).all()
    assert (weights <= 1).all()


# =====================================================
# 3. CBAM output and attention weights
# =====================================================

def test_cbam_output():

    module = CBAM(
        channels=32,
    )

    images = torch.randn(
        2, 32, 16, 16
    )

    output, channel, spatial = module(
        images,
        return_weights=True,
    )

    assert output.shape == images.shape

    assert channel.shape == (
        2, 32, 1, 1
    )

    assert spatial.shape == (
        2, 1, 16, 16
    )

    expected = (
        images * channel * spatial
    )

    assert torch.allclose(
        output,
        expected,
    )


# =====================================================
# 4. Supported input resolutions
# =====================================================

@pytest.mark.parametrize(
    "image_size",
    [28, 64, 128, 224],
)
def test_output_shape(image_size):

    model = CBAMCNNBaseline()

    model.eval()

    images = torch.randn(
        1,
        1,
        image_size,
        image_size,
    )

    with torch.inference_mode():

        output = model(images)

    assert output.shape == (1, 2)

    assert torch.isfinite(
        output
    ).all()


# =====================================================
# 5. Parameter count
# =====================================================

def test_parameter_count():

    model = CBAMCNNBaseline()

    assert (
        model.count_parameters()
        == 1185706
    )


# =====================================================
# 6. Gradient flow
# =====================================================

def test_gradient_flow():

    model = CBAMCNNBaseline()

    model.train()

    images = torch.randn(
        2, 1, 64, 64
    )

    labels = torch.tensor(
        [0, 1],
        dtype=torch.long,
    )

    criterion = nn.CrossEntropyLoss()

    output = model(images)

    loss = criterion(
        output,
        labels,
    )

    loss.backward()

    assert torch.isfinite(loss)

    for parameter in model.parameters():

        if parameter.requires_grad:

            assert parameter.grad is not None

            assert torch.isfinite(
                parameter.grad
            ).all()


# =====================================================
# 7. Architecture configuration
# =====================================================

def test_architecture_configuration():

    model = CBAMCNNBaseline()

    assert len(model.stages) == 4

    assert len(model.transitions) == 3

    assert model.widths == (
        32, 64, 128, 256
    )

    cbam_modules = [

        module

        for module in model.modules()

        if isinstance(module, CBAM)
    ]

    assert len(cbam_modules) == 4

    assert model.reduction == 16

    assert model.spatial_kernel == 7

    assert model.classifier[-1].out_features == 2


# =====================================================
# 8. Evaluation consistency
# =====================================================

def test_evaluation_consistency():

    model = CBAMCNNBaseline()

    model.eval()

    images = torch.randn(
        2, 1, 64, 64
    )

    with torch.inference_mode():

        first = model(images)

        second = model(images)

    assert torch.allclose(
        first,
        second,
    )
