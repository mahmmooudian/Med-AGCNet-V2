
import pytest

import torch
import torch.nn as nn

from models.ablation_parameter_matched import (
    ParameterMatchedFusionGate,
    ParameterMatchedAblationCNN,
)

from models.ia_afg import InteractionAwareFusionGate
from models.med_agcnet_v2 import MedAGCNetV2
from models.ablation_pairwise import PairwiseAblationCNN


def count_parameters(model):

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


# =====================================================
# 1. Verify gate shapes and exact parameter matching
# =====================================================

@pytest.mark.parametrize(
    "channels",
    [32, 64, 128, 256],
)
def test_gate_output_and_parameter_matching(
    channels,
):

    original = InteractionAwareFusionGate(
        channels=channels,
    )

    gate = ParameterMatchedFusionGate(
        original_gate=original,
    )

    features = [
        torch.randn(2, channels, 8, 8)
        for _ in range(3)
    ]

    output, weights = gate(
        *features,
        return_weights=True,
    )

    assert output.shape == features[0].shape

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

    assert (
        count_parameters(gate)
        == count_parameters(original)
    )

    assert gate.descriptor_dim == (
        2 * channels + 1
    )


# =====================================================
# 2. Verify self-descriptor formula
# =====================================================

def test_self_descriptor():

    original = InteractionAwareFusionGate(
        channels=32,
    )

    gate = ParameterMatchedFusionGate(
        original_gate=original,
    )

    descriptor = torch.randn(
        2, 3, 32
    )

    actual = gate.build_self_descriptor(
        descriptor
    )

    expected = torch.cat(
        [
            descriptor,
            descriptor.square(),
            torch.sqrt(
                descriptor.square().mean(
                    dim=-1,
                    keepdim=True,
                )
                + gate.eps
            ),
        ],
        dim=-1,
    )

    assert actual.shape == (
        2, 3, 65
    )

    torch.testing.assert_close(
        actual,
        expected,
    )


# =====================================================
# 3. Verify independent branch logits
# =====================================================

@pytest.mark.parametrize(
    "changed_branch",
    [0, 1, 2],
)
def test_independent_branch_logits(
    changed_branch,
):

    original = InteractionAwareFusionGate(
        channels=32,
    )

    gate = ParameterMatchedFusionGate(
        original_gate=original,
    )

    gate.eval()

    features = [
        torch.randn(2, 32, 8, 8)
        for _ in range(3)
    ]

    modified = [
        feature.clone()
        for feature in features
    ]

    modified[changed_branch] += 5.0

    with torch.inference_mode():

        original_logits = (
            gate.compute_logits(*features)
        )

        modified_logits = (
            gate.compute_logits(*modified)
        )

    # Changing one branch cannot affect other
    # branches before softmax.

    for index in range(3):

        if index != changed_branch:

            torch.testing.assert_close(
                original_logits[:, index, :],
                modified_logits[:, index, :],
                atol=0,
                rtol=0,
            )

    assert not torch.allclose(
        original_logits[
            :, changed_branch, :
        ],
        modified_logits[
            :, changed_branch, :
        ],
    )


# =====================================================
# 4. Verify mathematical fusion formula
# =====================================================

def test_fusion_formula():

    original = InteractionAwareFusionGate(
        channels=32,
    )

    gate = ParameterMatchedFusionGate(
        original_gate=original,
    )

    features = [
        torch.randn(2, 32, 8, 8)
        for _ in range(3)
    ]

    scores = []

    for index, feature in enumerate(features):

        z = feature.mean(dim=(2, 3))

        q = torch.cat(
            [
                z,
                z.square(),
                torch.sqrt(
                    z.square().mean(
                        dim=-1,
                        keepdim=True,
                    )
                    + gate.eps
                ),
            ],
            dim=-1,
        )

        h = gate.relation_encoder(q)

        score = gate.scoring_network(
            torch.cat([z, h], dim=-1)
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

    actual_output, actual_weights = gate(
        *features,
        return_weights=True,
    )

    torch.testing.assert_close(
        actual_weights,
        expected_weights,
        atol=1e-6,
        rtol=1e-6,
    )

    torch.testing.assert_close(
        actual_output,
        expected_output,
        atol=1e-6,
        rtol=1e-6,
    )


# =====================================================
# 5. Verify full model parameter matching
# =====================================================

def test_full_model_parameter_matching():

    reference = MedAGCNetV2()

    independent = PairwiseAblationCNN()

    matched = ParameterMatchedAblationCNN()

    assert count_parameters(reference) == 571286

    assert count_parameters(independent) == 522086

    assert count_parameters(matched) == 571286

    assert matched.original_parameters == 571286
    assert matched.matched_parameters == 571286

    assert matched.parameters_match is True

    assert matched.replaced_fusion_gates == 4

    # Verify parameter matching at each AGCB stage.

    for reference_block, matched_block in zip(
        reference.stages,
        matched.stages,
    ):

        reference_gate = (
            reference_block.fusion_gate
        )

        matched_gate = (
            matched_block.fusion_gate
        )

        assert isinstance(
            matched_gate,
            ParameterMatchedFusionGate,
        )

        assert (
            count_parameters(reference_gate)
            == count_parameters(matched_gate)
        )

        assert not hasattr(
            matched_gate,
            "interaction",
        )


# =====================================================
# 6. Preserve original initialization
# =====================================================

def test_preserved_initialization_and_rng():

    with torch.random.fork_rng(devices=[]):

        torch.manual_seed(42)

        reference = MedAGCNetV2()

        reference_rng = (
            torch.get_rng_state().clone()
        )

        torch.manual_seed(42)

        matched = ParameterMatchedAblationCNN()

        matched_rng = (
            torch.get_rng_state().clone()
        )

    assert torch.equal(
        reference_rng,
        matched_rng,
    )

    reference_parameters = dict(
        reference.named_parameters()
    )

    matched_parameters = dict(
        matched.named_parameters()
    )

    assert (
        reference_parameters.keys()
        == matched_parameters.keys()
    )

    for name, parameter in (
        matched_parameters.items()
    ):

        torch.testing.assert_close(
            parameter,
            reference_parameters[name],
            atol=0,
            rtol=0,
        )

        # Check that copied parameters do not
        # share underlying memory.

        assert (
            parameter.data_ptr()
            != reference_parameters[name].data_ptr()
        )

    reference_buffers = {
        name: tensor
        for name, tensor in (
            reference.named_buffers()
        )
        if "fusion_gate." not in name
    }

    matched_buffers = {
        name: tensor
        for name, tensor in (
            matched.named_buffers()
        )
        if "fusion_gate." not in name
    }

    assert (
        reference_buffers.keys()
        == matched_buffers.keys()
    )

    for name in reference_buffers:

        torch.testing.assert_close(
            reference_buffers[name],
            matched_buffers[name],
            atol=0,
            rtol=0,
        )


# =====================================================
# 7. End-to-end gradient flow
# =====================================================

def test_gradient_flow():

    model = ParameterMatchedAblationCNN()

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

    loss = nn.CrossEntropyLoss()(
        logits,
        labels,
    )

    loss.backward()

    assert torch.isfinite(loss)

    # No disconnected trainable parameters.

    for parameter in model.parameters():

        if parameter.requires_grad:

            assert parameter.grad is not None

            assert torch.isfinite(
                parameter.grad
            ).all()

    # Encoder and scorer must receive gradients.

    for block in model.stages:

        gate = block.fusion_gate

        for network in (
            gate.relation_encoder,
            gate.scoring_network,
        ):

            assert any(
                parameter.grad is not None
                and torch.count_nonzero(
                    parameter.grad
                ).item() > 0
                for parameter in network.parameters()
                if parameter.requires_grad
            )


# =====================================================
# 8. Verify zero-input numerical stability
# =====================================================

def test_zero_input_stability():

    original = InteractionAwareFusionGate(
        channels=32,
    )

    gate = ParameterMatchedFusionGate(
        original_gate=original,
    )

    features = [
        torch.zeros(
            2, 32, 8, 8,
            requires_grad=True,
        )
        for _ in range(3)
    ]

    output, weights = gate(
        *features,
        return_weights=True,
    )

    assert torch.isfinite(output).all()
    assert torch.isfinite(weights).all()

    assert torch.count_nonzero(
        output
    ).item() == 0

    output.sum().backward()

    for feature in features:

        assert feature.grad is not None

        assert torch.isfinite(
            feature.grad
        ).all()


# =====================================================
# 9. Invalid configurations
# =====================================================

def test_invalid_configuration():

    original = InteractionAwareFusionGate(
        channels=32,
    )

    with pytest.raises(
        ValueError,
        match="eps must be positive",
    ):

        ParameterMatchedFusionGate(
            original_gate=original,
            eps=0,
        )

    with pytest.raises(
        ValueError,
        match="Unsupported ablation ID",
    ):

        ParameterMatchedAblationCNN(
            ablation_id="A99",
        )

    gate = ParameterMatchedFusionGate(
        original_gate=original,
    )

    local = torch.randn(
        2, 32, 8, 8
    )

    large = torch.randn(
        2, 32, 4, 4
    )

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
