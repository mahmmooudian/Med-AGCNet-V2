
import pytest

import torch
import torch.nn as nn

from models.gcnet_cnn import (
    GlobalContextBlock,
    GCNetCNNBaseline,
)


# =====================================================
# 1. Context pooling
# =====================================================

def test_context_pooling():

    module = GlobalContextBlock(
        channels=32,
    )

    images = torch.randn(
        2, 32, 16, 16
    )

    context, weights = module.context_pool(
        images
    )

    assert context.shape == (
        2, 32, 1, 1
    )

    assert weights.shape == (
        2, 1, 16, 16
    )

    assert torch.isfinite(context).all()
    assert torch.isfinite(weights).all()


# =====================================================
# 2. Spatial attention normalization
# =====================================================

def test_attention_normalization():

    module = GlobalContextBlock(
        channels=32,
    )

    images = torch.randn(
        2, 32, 16, 16
    )

    _, weights = module.context_pool(
        images
    )

    sums = weights.sum(
        dim=(2, 3)
    )

    assert torch.allclose(
        sums,
        torch.ones_like(sums),
        atol=1e-6,
    )

    assert (weights >= 0).all()
    assert (weights <= 1).all()


# =====================================================
# 3. Uniform attention aggregation
# =====================================================

def test_uniform_attention():

    module = GlobalContextBlock(
        channels=32,
    )

    with torch.no_grad():

        module.spatial_attention.weight.zero_()
        module.spatial_attention.bias.zero_()

    images = torch.randn(
        2, 32, 8, 8
    )

    context, weights = module.context_pool(
        images
    )

    expected_context = images.mean(
        dim=(2, 3),
        keepdim=True,
    )

    expected_weights = torch.full_like(
        weights,
        1.0 / 64,
    )

    assert torch.allclose(
        context,
        expected_context,
        atol=1e-6,
    )

    assert torch.allclose(
        weights,
        expected_weights,
        atol=1e-6,
    )


# =====================================================
# 4. Identity initialization and additive fusion
# =====================================================

def test_additive_fusion():

    module = GlobalContextBlock(
        channels=32,
    )

    images = torch.randn(
        2, 32, 8, 8
    )

    output, weights = module(
        images,
        return_weights=True,
    )

    assert output.shape == images.shape

    assert weights.shape == (
        2, 1, 8, 8
    )

    # Initially the transformation is zero.

    assert torch.allclose(
        output,
        images,
        atol=1e-6,
    )

    # Verify nonzero additive transformation.

    with torch.no_grad():

        module.channel_transform[-1].bias.fill_(
            0.25
        )

    output = module(images)

    assert torch.allclose(
        output,
        images + 0.25,
        atol=1e-6,
    )


# =====================================================
# 5. Supported image resolutions
# =====================================================

@pytest.mark.parametrize(
    "image_size",
    [28, 64, 128, 224],
)
def test_output_shape(image_size):

    model = GCNetCNNBaseline()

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

    assert torch.isfinite(output).all()


# =====================================================
# 6. Parameter count
# =====================================================

def test_parameter_count():

    model = GCNetCNNBaseline()

    assert (
        model.count_parameters()
        == 1186368
    )


# =====================================================
# 7. Gradient flow
# =====================================================

def test_gradient_flow():

    model = GCNetCNNBaseline()

    model.train()

    images = torch.randn(
        2, 1, 64, 64
    )

    labels = torch.tensor(
        [0, 1],
        dtype=torch.long,
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
    )

    # Two steps allow gradients to propagate
    # through the initially zero transformation.

    for _ in range(2):

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(images)

        loss = criterion(
            logits,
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

        optimizer.step()


# =====================================================
# 8. Architecture configuration
# =====================================================

def test_architecture_configuration():

    model = GCNetCNNBaseline()

    assert len(model.stages) == 4
    assert len(model.transitions) == 3

    assert model.widths == (
        32, 64, 128, 256
    )

    context_blocks = [

        module

        for module in model.modules()

        if isinstance(
            module,
            GlobalContextBlock,
        )
    ]

    assert len(context_blocks) == 4

    assert model.reduction == 16

    assert [
        block.channels
        for block in context_blocks
    ] == [
        32, 64, 128, 256
    ]

    assert model.classifier[-1].out_features == 2


# =====================================================
# 9. Evaluation consistency
# =====================================================

def test_evaluation_consistency():

    model = GCNetCNNBaseline()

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
