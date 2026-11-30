
import pytest

import torch
import torch.nn as nn

from models.ablation_pairwise import (
    IndependentBranchFusionGate,
    PairwiseAblationCNN,
)

from models.ia_afg import InteractionAwareFusionGate
from models.med_agcnet_v2 import MedAGCNetV2
from models.agcb import AdaptiveGlobalContextBlock


# =====================================================
# 1. Fusion shapes and normalized weights
# =====================================================

@pytest.mark.parametrize(
    "channels",
    [32, 64, 128, 256],
)
def test_fusion_output(channels):

    original_gate = (
        InteractionAwareFusionGate(
            channels=channels,
        )
    )

    gate = IndependentBranchFusionGate(
        original_gate=original_gate,
    )

    local = torch.randn(
        2, channels, 8, 8
    )

    large = torch.randn(
        2, channels, 8, 8
    )

    global_context = torch.randn(
        2, channels, 8, 8
    )

    output, weights = gate(
        local,
        large,
        global_context,
        return_weights=True,
    )

    assert output.shape == local.shape

    assert weights.shape == (
        2, 3, channels
    )

    assert torch.isfinite(output).all()
    assert torch.isfinite(weights).all()

    assert (weights >= 0).all()
    assert (weights <= 1).all()

    torch.testing.assert_close(
        weights.sum(dim=1),
        torch.ones_like(
            weights[:, 0, :]
        ),
        atol=1e-6,
        rtol=1e-6,
    )


# =====================================================
# 2. Verify independent branch scoring
# =====================================================

@pytest.mark.parametrize(
    "changed_branch",
    [0, 1, 2],
)
def test_independent_branch_logits(
    changed_branch,
):

    original_gate = (
        InteractionAwareFusionGate(
            channels=32,
        )
    )

    gate = IndependentBranchFusionGate(
        original_gate=original_gate,
    )

    gate.eval()

    features = [
        torch.randn(2, 32, 8, 8)
        for _ in range(3)
    ]

    changed_features = [
        feature.clone()
        for feature in features
    ]

    changed_features[changed_branch] += 5.0

    with torch.inference_mode():

        original_logits = (
            gate.compute_logits(*features)
        )

        changed_logits = (
            gate.compute_logits(
                *changed_features
            )
        )

    # Modifying one branch must not change
    # the pre-softmax scores of other branches.

    for index in range(3):

        if index != changed_branch:

            torch.testing.assert_close(
                original_logits[:, index, :],
                changed_logits[:, index, :],
                atol=1e-7,
                rtol=1e-6,
            )

    assert not torch.allclose(
        original_logits[
            :, changed_branch, :
        ],
        changed_logits[
            :, changed_branch, :
        ],
    )


# =====================================================
# 3. Verify mathematical fusion formula
# =====================================================

def test_fusion_formula():

    original_gate = (
        InteractionAwareFusionGate(
            channels=32,
        )
    )

    gate = IndependentBranchFusionGate(
        original_gate=original_gate,
    )

    features = [
        torch.randn(2, 32, 8, 8)
        for _ in range(3)
    ]

    scores = []

    for index, feature in enumerate(
        features
    ):

        descriptor = feature.mean(
            dim=(2, 3)
        )

        score = gate.scoring_network(
            descriptor
        )

        score = (
            score
            + gate.branch_bias[index]
        )

        scores.append(score)

    expected_logits = torch.stack(
        scores,
        dim=1,
    )

    expected_weights = torch.softmax(
        expected_logits,
        dim=1,
    )

    expected_output = sum(
        feature
        * expected_weights[
            :, index, :, None, None
        ]
        for index, feature in enumerate(
            features
        )
    )

    output, weights = gate(
        *features,
        return_weights=True,
    )

    torch.testing.assert_close(
        output,
        expected_output,
        atol=1e-6,
        rtol=1e-6,
    )

    torch.testing.assert_close(
        weights,
        expected_weights,
        atol=1e-6,
        rtol=1e-6,
    )


# =====================================================
# 4. Preserve non-fusion initialization
# =====================================================

def test_preserved_initialization():

    with torch.random.fork_rng(devices=[]):

        torch.manual_seed(42)

        reference = MedAGCNetV2()

        torch.manual_seed(42)

        model = PairwiseAblationCNN()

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

    reference_blocks = [
        module
        for module in reference.modules()
        if isinstance(
            module,
            AdaptiveGlobalContextBlock,
        )
    ]

    ablation_blocks = [
        module
        for module in model.modules()
        if isinstance(
            module,
            AdaptiveGlobalContextBlock,
        )
    ]

    assert len(reference_blocks) == 4
    assert len(ablation_blocks) == 4

    for original, ablation in zip(
        reference_blocks,
        ablation_blocks,
    ):

        original_gate = (
            original.fusion_gate
        )

        new_gate = (
            ablation.fusion_gate
        )

        channels = original.channels

        assert isinstance(
            new_gate,
            IndependentBranchFusionGate,
        )

        assert (
            new_gate.scoring_network[0]
            .in_features
            == channels
        )

        torch.testing.assert_close(
            new_gate.scoring_network[0].weight,
            original_gate.scoring_network[0]
            .weight[:, :channels],
            atol=0,
            rtol=0,
        )

        torch.testing.assert_close(
            new_gate.scoring_network[0].bias,
            original_gate.scoring_network[0].bias,
            atol=0,
            rtol=0,
        )

        torch.testing.assert_close(
            new_gate.scoring_network[-1].weight,
            original_gate.scoring_network[-1].weight,
            atol=0,
            rtol=0,
        )

        torch.testing.assert_close(
            new_gate.branch_bias,
            original_gate.branch_bias,
            atol=0,
            rtol=0,
        )


# =====================================================
# 5. End-to-end training and gradient flow
# =====================================================

def test_gradient_flow():

    model = PairwiseAblationCNN()

    model.train()

    images = torch.randn(
        2, 1, 64, 64
    )

    labels = torch.tensor(
        [0, 1],
        dtype=torch.long,
    )

    logits, all_weights = model(
        images,
        return_weights=True,
    )

    assert logits.shape == (2, 2)

    assert len(all_weights) == 4

    for weights, channels in zip(
        all_weights,
        (32, 64, 128, 256),
    ):

        assert weights.shape == (
            2, 3, channels
        )

        torch.testing.assert_close(
            weights.sum(dim=1),
            torch.ones_like(
                weights[:, 0, :]
            ),
            atol=1e-6,
            rtol=1e-6,
        )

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

    for block in model.stages:

        gate_parameters = list(
            block.fusion_gate.parameters()
        )

        assert gate_parameters

        assert any(
            torch.count_nonzero(
                parameter.grad
            ).item() > 0
            for parameter in gate_parameters
        )


# =====================================================
# 6. Verify parameter count and component removal
# =====================================================

def test_parameter_count():

    model = PairwiseAblationCNN()

    reference = MedAGCNetV2()

    model_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    reference_parameters = sum(
        parameter.numel()
        for parameter in reference.parameters()
        if parameter.requires_grad
    )

    assert reference_parameters == 571286

    assert model_parameters == 522086

    assert (
        reference_parameters
        - model_parameters
        == 49200
    )

    assert model.replaced_fusion_gates == 4

    for name, _ in model.named_parameters():

        assert "relation_encoder" not in name

        assert "pairwise_interaction" not in name

    for block in model.stages:

        gate = block.fusion_gate

        assert not hasattr(
            gate,
            "relation_encoder",
        )

        assert not hasattr(
            gate,
            "interaction",
        )


# =====================================================
# 7. Invalid configurations
# =====================================================

def test_invalid_configuration():

    original_gate = (
        InteractionAwareFusionGate(
            channels=32,
        )
    )

    gate = IndependentBranchFusionGate(
        original_gate=original_gate,
    )

    local = torch.randn(2, 32, 8, 8)

    large = torch.randn(2, 32, 4, 4)

    global_context = torch.randn(
        2, 32, 8, 8
    )

    with pytest.raises(
        ValueError,
        match="identical shapes",
    ):

        gate(
            local,
            large,
            global_context,
        )

    with pytest.raises(
        ValueError,
        match="Unsupported ablation ID",
    ):

        PairwiseAblationCNN(
            ablation_id="A99"
        )


# =====================================================
# 8. Preserve random generator state
# =====================================================

def test_initialization_rng_state():

    with torch.random.fork_rng(devices=[]):

        torch.manual_seed(42)

        reference = MedAGCNetV2()

        expected_rng = (
            torch.get_rng_state().clone()
        )

        torch.manual_seed(42)

        ablation = PairwiseAblationCNN()

        actual_rng = (
            torch.get_rng_state().clone()
        )

        assert torch.equal(
            expected_rng,
            actual_rng,
        )
