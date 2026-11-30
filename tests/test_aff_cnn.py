
import pytest

import torch
import torch.nn as nn

from models.aff_cnn import (
    MultiScaleChannelAttention,
    AttentionalFeatureFusion,
    AFFBlock,
    AFFCNNBaseline,
)


# =====================================================
# 1. Multi-scale attention weights
# =====================================================

def test_multiscale_attention():

    module = MultiScaleChannelAttention(
        channels=32,
        reduction=4,
    )

    images = torch.randn(
        2, 32, 16, 16
    )

    weights = module(images)

    assert weights.shape == images.shape

    assert torch.isfinite(weights).all()

    assert (weights >= 0).all()

    assert (weights <= 1).all()


# =====================================================
# 2. Complementary feature fusion
# =====================================================

def test_complementary_fusion():

    module = AttentionalFeatureFusion(
        channels=32,
    )

    first = torch.randn(
        2, 32, 8, 8
    )

    second = torch.randn(
        2, 32, 8, 8
    )

    output, first_weights, second_weights = module(
        first,
        second,
        return_weights=True,
    )

    assert output.shape == first.shape

    assert first_weights.shape == first.shape

    assert second_weights.shape == second.shape

    assert torch.allclose(
        first_weights + second_weights,
        torch.ones_like(first_weights),
        atol=1e-6,
    )

    expected = (
        first * first_weights
        + second * second_weights
    )

    assert torch.allclose(
        output,
        expected,
        atol=1e-6,
    )


# =====================================================
# 3. Equal-input fusion
# =====================================================

def test_equal_input_fusion():

    module = AttentionalFeatureFusion(
        channels=32,
    )

    images = torch.randn(
        2, 32, 8, 8
    )

    output = module(
        images,
        images,
    )

    assert torch.allclose(
        output,
        images,
        atol=1e-6,
    )


# =====================================================
# 4. Uniform attention fusion
# =====================================================

def test_uniform_attention():

    module = AttentionalFeatureFusion(
        channels=32,
    )

    module.eval()

    with torch.no_grad():

        for parameter in module.attention.parameters():

            parameter.zero_()

    first = torch.randn(
        2, 32, 8, 8
    )

    second = torch.randn(
        2, 32, 8, 8
    )

    with torch.inference_mode():

        output, weights, complement = module(
            first,
            second,
            return_weights=True,
        )

    assert torch.allclose(
        weights,
        torch.full_like(weights, 0.5),
    )

    assert torch.allclose(
        complement,
        torch.full_like(complement, 0.5),
    )

    assert torch.allclose(
        output,
        (first + second) / 2,
        atol=1e-6,
    )


# =====================================================
# 5. Supported input resolutions
# =====================================================

@pytest.mark.parametrize(
    "image_size",
    [28, 64, 128, 224],
)
def test_output_shape(image_size):

    model = AFFCNNBaseline()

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

    model = AFFCNNBaseline()

    assert (
        model.count_parameters()
        == 530434
    )


# =====================================================
# 7. Gradient flow
# =====================================================

def test_gradient_flow():

    model = AFFCNNBaseline()

    model.train()

    images = torch.randn(
        2, 1, 64, 64
    )

    labels = torch.tensor(
        [0, 1],
        dtype=torch.long,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
    )

    criterion = nn.CrossEntropyLoss()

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
# 8. Single-sample training
# =====================================================

def test_single_sample_training():

    model = AFFCNNBaseline()

    model.train()

    images = torch.randn(
        1, 1, 64, 64
    )

    labels = torch.tensor(
        [1],
        dtype=torch.long,
    )

    logits = model(images)

    loss = nn.CrossEntropyLoss()(
        logits,
        labels,
    )

    loss.backward()

    assert logits.shape == (1, 2)

    assert torch.isfinite(loss)


# =====================================================
# 9. Invalid feature shapes
# =====================================================

def test_invalid_feature_shapes():

    module = AttentionalFeatureFusion(
        channels=32,
    )

    first = torch.randn(
        2, 32, 8, 8
    )

    second = torch.randn(
        2, 32, 4, 4
    )

    with pytest.raises(
        ValueError,
        match="identical shapes",
    ):

        module(
            first,
            second,
        )


# =====================================================
# 10. Architecture configuration
# =====================================================

def test_architecture_configuration():

    model = AFFCNNBaseline()

    assert len(model.stages) == 4

    assert len(model.transitions) == 3

    assert model.widths == (
        32, 64, 128, 256
    )

    assert model.reduction == 4

    assert model.groups == 32

    aff_blocks = [

        module

        for module in model.modules()

        if isinstance(
            module,
            AFFBlock,
        )
    ]

    assert len(aff_blocks) == 4

    assert [
        block.channels
        for block in aff_blocks
    ] == [
        32, 64, 128, 256
    ]

    for block in aff_blocks:

        assert block.num_branches == 2

        assert (
            block.branch_1[0].dilation
            == (1, 1)
        )

        assert (
            block.branch_2[0].dilation
            == (2, 2)
        )

        assert block.branch_1[0].groups == 32

        assert block.branch_2[0].groups == 32

        assert isinstance(
            block.fusion,
            AttentionalFeatureFusion,
        )

    assert model.classifier[-1].out_features == 2


# =====================================================
# 11. Evaluation consistency
# =====================================================

def test_evaluation_consistency():

    model = AFFCNNBaseline()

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
