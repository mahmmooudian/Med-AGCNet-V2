
import pytest

import torch
import torch.nn as nn

from models.ablation_fusion import (
    AblationFusionGate,
    FusionAblationCNN,
    FUSION_ABLATIONS,
)

from models.med_agcnet_v2 import MedAGCNetV2

from models.agcb import AdaptiveGlobalContextBlock


VARIANTS = ("A05", "A06", "A07")
MODES = ("mean", "sigmoid", "softmax")


# =====================================================
# 1. Fusion output shape and normalization
# =====================================================

@pytest.mark.parametrize("mode", MODES)
def test_fusion_output(mode):

    gate = AblationFusionGate(
        channels=32,
        mode=mode,
    )

    local = torch.randn(2, 32, 8, 8)
    large = torch.randn(2, 32, 8, 8)
    global_context = torch.randn(2, 32, 8, 8)

    output, weights = gate(
        local,
        large,
        global_context,
        return_weights=True,
    )

    assert output.shape == local.shape

    assert weights.shape == (2, 3, 32)

    assert torch.isfinite(output).all()
    assert torch.isfinite(weights).all()

    assert (weights >= 0).all()
    assert (weights <= 1).all()

    sums = weights.sum(dim=1)

    torch.testing.assert_close(
        sums,
        torch.ones_like(sums),
        atol=1e-6,
        rtol=1e-6,
    )


# =====================================================
# 2. Verify learned weighting formulas
# =====================================================

@pytest.mark.parametrize(
    "mode",
    ["sigmoid", "softmax"],
)
def test_weight_formula(mode):

    gate = AblationFusionGate(
        channels=32,
        mode=mode,
    )

    local = torch.randn(2, 32, 8, 8)
    large = torch.randn(2, 32, 8, 8)
    global_context = torch.randn(2, 32, 8, 8)

    descriptors = gate.compute_descriptors(
        local,
        large,
        global_context,
    )

    logits = gate.scoring_network(
        descriptors
    ).reshape(2, 3, 32)

    if mode == "sigmoid":

        expected = torch.sigmoid(logits)

        expected = expected / expected.sum(
            dim=1,
            keepdim=True,
        )

    else:

        expected = torch.softmax(
            logits,
            dim=1,
        )

    actual = gate.compute_weights(
        local,
        large,
        global_context,
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-6,
        rtol=1e-6,
    )


# =====================================================
# 3. Identical inputs remain unchanged
# =====================================================

@pytest.mark.parametrize("mode", MODES)
def test_equal_inputs(mode):

    gate = AblationFusionGate(
        channels=32,
        mode=mode,
    )

    features = torch.randn(2, 32, 8, 8)

    output = gate(
        features,
        features,
        features,
    )

    torch.testing.assert_close(
        output,
        features,
        atol=1e-6,
        rtol=1e-6,
    )


# =====================================================
# 4. Fixed mean fusion
# =====================================================

def test_fixed_mean():

    gate = AblationFusionGate(
        channels=32,
        mode="mean",
    )

    local = torch.randn(2, 32, 8, 8)
    large = torch.randn(2, 32, 8, 8)
    global_context = torch.randn(2, 32, 8, 8)

    output, weights = gate(
        local,
        large,
        global_context,
        return_weights=True,
    )

    expected = (
        local + large + global_context
    ) / 3

    torch.testing.assert_close(
        output,
        expected,
        atol=1e-6,
        rtol=1e-6,
    )

    torch.testing.assert_close(
        weights,
        torch.full_like(
            weights,
            1.0 / 3.0,
        ),
    )

    assert sum(
        parameter.numel()
        for parameter in gate.parameters()
    ) == 0


# =====================================================
# 5. Preserve all non-fusion parameters
# =====================================================

@pytest.mark.parametrize(
    "ablation_id",
    VARIANTS,
)
def test_backbone_preservation(ablation_id):

    with torch.random.fork_rng(devices=[]):

        torch.manual_seed(42)

        reference = MedAGCNetV2()

        torch.manual_seed(42)

        model = FusionAblationCNN(
            ablation_id=ablation_id,
        )

    reference_state = {
        name: tensor
        for name, tensor in (
            reference.state_dict().items()
        )
        if "fusion_gate." not in name
    }

    ablation_state = {
        name: tensor
        for name, tensor in (
            model.state_dict().items()
        )
        if "fusion_gate." not in name
    }

    assert (
        reference_state.keys()
        == ablation_state.keys()
    )

    for name in reference_state:

        torch.testing.assert_close(
            reference_state[name],
            ablation_state[name],
            atol=0,
            rtol=0,
        )

    blocks = [
        module
        for module in model.modules()
        if isinstance(
            module,
            AdaptiveGlobalContextBlock,
        )
    ]

    assert len(blocks) == 4

    assert model.replaced_fusion_gates == 4

    for block in blocks:

        assert isinstance(
            block.fusion_gate,
            AblationFusionGate,
        )

        assert block.fusion_gate.mode == (
            FUSION_ABLATIONS[ablation_id]
        )

    model.eval()

    images = torch.randn(1, 1, 64, 64)

    with torch.inference_mode():

        output = model(images)

    assert output.shape == (1, 2)

    assert torch.isfinite(output).all()


# =====================================================
# 6. Verify end-to-end gradient flow
# =====================================================

@pytest.mark.parametrize(
    "ablation_id",
    VARIANTS,
)
def test_gradient_flow(ablation_id):

    model = FusionAblationCNN(
        ablation_id=ablation_id,
    )

    model.train()

    images = torch.randn(2, 1, 64, 64)

    labels = torch.tensor(
        [0, 1],
        dtype=torch.long,
    )

    logits = model(images)

    criterion = nn.CrossEntropyLoss()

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

    if ablation_id != "A05":

        gate_parameters = [
            parameter
            for name, parameter in (
                model.named_parameters()
            )
            if "fusion_gate." in name
        ]

        assert gate_parameters

        assert any(
            torch.count_nonzero(
                parameter.grad
            ).item() > 0
            for parameter in gate_parameters
        )


# =====================================================
# 7. Sigmoid and softmax parameter matching
# =====================================================

def test_matching_parameter_counts():

    mean_model = FusionAblationCNN(
        ablation_id="A05"
    )

    sigmoid_model = FusionAblationCNN(
        ablation_id="A06"
    )

    softmax_model = FusionAblationCNN(
        ablation_id="A07"
    )

    mean_parameters = sum(
        parameter.numel()
        for parameter in mean_model.parameters()
        if parameter.requires_grad
    )

    sigmoid_parameters = sum(
        parameter.numel()
        for parameter in sigmoid_model.parameters()
        if parameter.requires_grad
    )

    softmax_parameters = sum(
        parameter.numel()
        for parameter in softmax_model.parameters()
        if parameter.requires_grad
    )

    assert (
        sigmoid_parameters
        == softmax_parameters
    )

    assert mean_parameters < sigmoid_parameters

    assert (
        sigmoid_model.state_dict().keys()
        == softmax_model.state_dict().keys()
    )


# =====================================================
# 8. Reject invalid feature shapes
# =====================================================

def test_invalid_feature_shapes():

    gate = AblationFusionGate(
        channels=32,
        mode="softmax",
    )

    local = torch.randn(2, 32, 8, 8)
    large = torch.randn(2, 32, 4, 4)
    global_context = torch.randn(2, 32, 8, 8)

    with pytest.raises(
        ValueError,
        match="identical shapes",
    ):

        gate(
            local,
            large,
            global_context,
        )


# =====================================================
# 9. Reject invalid ablation configuration
# =====================================================

def test_invalid_configuration():

    with pytest.raises(
        ValueError,
        match="Invalid fusion mode",
    ):

        AblationFusionGate(
            channels=32,
            mode="unknown",
        )

    with pytest.raises(
        ValueError,
        match="Unsupported ablation ID",
    ):

        FusionAblationCNN(
            ablation_id="A99",
        )
