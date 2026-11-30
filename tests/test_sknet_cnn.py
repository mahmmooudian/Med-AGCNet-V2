
import pytest

import torch
import torch.nn as nn

from models.sknet_cnn import (
    SelectiveKernelBlock,
    SKNetCNNBaseline,
)


# =====================================================
# 1. Selective Kernel output
# =====================================================

def test_selection_weights():

    module = SelectiveKernelBlock(
        channels=32,
    )

    images = torch.randn(
        2, 32, 16, 16
    )

    output, weights = module(
        images,
        return_weights=True,
    )

    assert output.shape == images.shape

    assert weights.shape == (
        2, 2, 32, 1, 1
    )

    assert torch.isfinite(output).all()

    assert torch.isfinite(weights).all()

    assert (weights >= 0).all()

    assert (weights <= 1).all()

    sums = weights.sum(dim=1)

    assert torch.allclose(
        sums,
        torch.ones_like(sums),
        atol=1e-6,
    )


# =====================================================
# 2. Uniform branch fusion
# =====================================================

def test_uniform_branch_fusion():

    module = SelectiveKernelBlock(
        channels=32,
    )

    module.eval()

    with torch.no_grad():

        module.branch_selection.weight.zero_()

        module.branch_selection.bias.zero_()

    images = torch.randn(
        2, 32, 8, 8
    )

    with torch.inference_mode():

        first, second = module.extract_branches(
            images
        )

        output, weights = module(
            images,
            return_weights=True,
        )

    expected_weights = torch.full_like(
        weights,
        0.5,
    )

    expected_output = (
        first + second
    ) / 2

    assert torch.allclose(
        weights,
        expected_weights,
        atol=1e-6,
    )

    assert torch.allclose(
        output,
        expected_output,
        atol=1e-6,
    )


# =====================================================
# 3. Supported image resolutions
# =====================================================

@pytest.mark.parametrize(
    "image_size",
    [28, 64, 128, 224],
)
def test_output_shape(image_size):

    model = SKNetCNNBaseline()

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
# 4. Parameter count
# =====================================================

def test_parameter_count():

    model = SKNetCNNBaseline()

    assert (
        model.count_parameters()
        == 488290
    )


# =====================================================
# 5. Gradient flow
# =====================================================

def test_gradient_flow():

    model = SKNetCNNBaseline()

    model.train()

    images = torch.randn(
        2, 1, 64, 64
    )

    labels = torch.tensor(
        [0, 1],
        dtype=torch.long,
    )

    criterion = nn.CrossEntropyLoss()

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


# =====================================================
# 6. Architecture configuration
# =====================================================

def test_architecture_configuration():

    model = SKNetCNNBaseline()

    assert len(model.stages) == 4

    assert len(model.transitions) == 3

    assert model.widths == (
        32, 64, 128, 256
    )

    assert model.groups == 32

    assert model.reduction == 16

    assert model.min_hidden == 32

    sk_blocks = [

        module

        for module in model.modules()

        if isinstance(
            module,
            SelectiveKernelBlock,
        )
    ]

    assert len(sk_blocks) == 4

    assert [
        block.channels
        for block in sk_blocks
    ] == [
        32, 64, 128, 256
    ]

    for block in sk_blocks:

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

    assert model.classifier[-1].out_features == 2


# =====================================================
# 7. Evaluation consistency
# =====================================================

def test_evaluation_consistency():

    model = SKNetCNNBaseline()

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


# =====================================================
# 8. Single-sample training
# =====================================================

def test_single_sample_training():

    model = SKNetCNNBaseline()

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
# 9. Invalid grouped convolution configuration
# =====================================================

def test_invalid_groups():

    with pytest.raises(
        ValueError,
        match="divisible",
    ):

        SelectiveKernelBlock(
            channels=32,
            groups=3,
        )
