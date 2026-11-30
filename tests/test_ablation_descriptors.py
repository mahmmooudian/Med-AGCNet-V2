
import pytest

import torch
import torch.nn as nn

from models.ablation_descriptors import (
    DESCRIPTOR_ABLATIONS,
    MaskedPairwiseInteraction,
    DescriptorAblationCNN,
)

from models.pairwise_interaction import (
    PairwiseInteraction,
)

from models.med_agcnet_v2 import MedAGCNetV2


VARIANTS = (
    "A10",
    "A11",
    "A12",
)


def count_parameters(model):

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


# =====================================================
# 1. Verify the original descriptor layout
# =====================================================

def test_original_descriptor_layout():

    interaction = PairwiseInteraction()

    z_i = torch.tensor([
        [1.0, 2.0, 3.0, 4.0],
        [-1.0, 2.0, -3.0, 4.0],
    ])

    z_j = torch.tensor([
        [2.0, 3.0, 1.0, 5.0],
        [2.0, -1.0, 4.0, 3.0],
    ])

    cosine = (

        (z_i * z_j).sum(
            dim=1,
            keepdim=True,
        )

        /

        (
            torch.linalg.vector_norm(
                z_i,
                dim=1,
                keepdim=True,
            )

            *

            torch.linalg.vector_norm(
                z_j,
                dim=1,
                keepdim=True,
            )

            + interaction.eps
        )
    )

    absolute_difference = torch.abs(
        z_i - z_j
    )

    hadamard = z_i * z_j

    expected = torch.cat(
        [
            cosine,
            absolute_difference,
            hadamard,
        ],
        dim=1,
    )

    actual = interaction(
        z_i,
        z_j,
    )

    assert actual.shape == (2, 9)

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-6,
        rtol=1e-6,
    )


# =====================================================
# 2. Verify exact component removal
# =====================================================

@pytest.mark.parametrize(
    "ablation_id",
    VARIANTS,
)
def test_descriptor_masking(ablation_id):

    channels = 32

    original = PairwiseInteraction()

    interaction = MaskedPairwiseInteraction(
        original_interaction=original,
        channels=channels,
        ablation_id=ablation_id,
    )

    z_i = torch.randn(4, channels)

    z_j = torch.randn(4, channels)

    original_descriptor = original(
        z_i,
        z_j,
    )

    expected = original_descriptor.clone()

    if ablation_id == "A10":

        expected[:, :1] = 0

    elif ablation_id == "A11":

        expected[:, 1:channels + 1] = 0

    else:

        expected[:, channels + 1:] = 0

    actual = interaction(
        z_i,
        z_j,
    )

    assert actual.shape == (
        4,
        2 * channels + 1,
    )

    assert torch.isfinite(actual).all()

    assert interaction.removed_component == (
        DESCRIPTOR_ABLATIONS[ablation_id]
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=0,
        rtol=0,
    )

    start = interaction.mask_start
    end = interaction.mask_end

    assert torch.count_nonzero(
        actual[:, start:end]
    ).item() == 0


# =====================================================
# 3. Full model shape and parameter count
# =====================================================

@pytest.mark.parametrize(
    "ablation_id",
    VARIANTS,
)
def test_model_contract(ablation_id):

    model = DescriptorAblationCNN(
        ablation_id=ablation_id,
    )

    assert count_parameters(model) == 571286

    assert model.original_parameters == 571286
    assert model.ablation_parameters == 571286

    assert model.parameters_match is True

    assert model.replaced_interactions == 4

    for block in model.stages:

        interaction = (
            block.fusion_gate.interaction
        )

        assert isinstance(
            interaction,
            MaskedPairwiseInteraction,
        )

        assert interaction.ablation_id == (
            ablation_id
        )

        assert count_parameters(
            interaction
        ) == 0

    model.eval()

    images = torch.randn(
        2, 1, 64, 64
    )

    with torch.inference_mode():

        logits, all_weights = model(
            images,
            return_weights=True,
        )

    assert logits.shape == (2, 2)

    assert torch.isfinite(logits).all()

    assert len(all_weights) == 4

    for weights, channels in zip(
        all_weights,
        (32, 64, 128, 256),
    ):

        assert weights.shape == (
            2, 3, channels
        )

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
# 4. Preserve initialization and RNG state
# =====================================================

@pytest.mark.parametrize(
    "ablation_id",
    VARIANTS,
)
def test_preserved_initialization(
    ablation_id,
):

    with torch.random.fork_rng(devices=[]):

        torch.manual_seed(42)

        reference = MedAGCNetV2()

        reference_rng = (
            torch.get_rng_state().clone()
        )

        torch.manual_seed(42)

        model = DescriptorAblationCNN(
            ablation_id=ablation_id,
        )

        ablation_rng = (
            torch.get_rng_state().clone()
        )

    assert torch.equal(
        reference_rng,
        ablation_rng,
    )

    original_state = (
        reference.state_dict()
    )

    ablation_state = (
        model.state_dict()
    )

    assert (
        original_state.keys()
        == ablation_state.keys()
    )

    # All weights and buffers must remain identical.

    for name, tensor in ablation_state.items():

        torch.testing.assert_close(
            tensor,
            original_state[name],
            atol=0,
            rtol=0,
        )

    assert (
        count_parameters(reference)
        == count_parameters(model)
    )


# =====================================================
# 5. Gradient flow and masked input verification
# =====================================================

@pytest.mark.parametrize(
    "ablation_id",
    VARIANTS,
)
def test_gradient_flow_and_masked_columns(
    ablation_id,
):

    with torch.random.fork_rng(devices=[]):

        torch.manual_seed(42)

        model = DescriptorAblationCNN(
            ablation_id=ablation_id,
        )

        model.train()

        images = torch.randn(
            2, 1, 64, 64
        )

        labels = torch.tensor(
            [0, 1],
            dtype=torch.long,
        )

        logits = model(images)

        loss = nn.CrossEntropyLoss()(
            logits,
            labels,
        )

        loss.backward()

    assert torch.isfinite(loss)

    # Every trainable parameter must remain
    # connected to the computational graph.

    for parameter in model.parameters():

        if parameter.requires_grad:

            assert parameter.grad is not None

            assert torch.isfinite(
                parameter.grad
            ).all()

    active_nonzero_gradients = 0

    for block in model.stages:

        gate = block.fusion_gate

        interaction = gate.interaction

        first_linear = next(
            module
            for module in (
                gate.relation_encoder.modules()
            )
            if isinstance(module, nn.Linear)
        )

        gradient = first_linear.weight.grad

        assert gradient is not None

        assert gradient.shape[1] == (
            2 * block.channels + 1
        )

        start = interaction.mask_start
        end = interaction.mask_end

        # Masked descriptor inputs are always zero.
        #
        # Therefore the corresponding encoder
        # weight columns must receive zero
        # gradients from the classification loss.

        masked_gradient = (
            gradient[:, start:end]
        )

        assert torch.count_nonzero(
            masked_gradient
        ).item() == 0

        retained_gradient = torch.cat(
            [
                gradient[:, :start],

                gradient[:, end:],
            ],
            dim=1,
        )

        active_nonzero_gradients += (
            torch.count_nonzero(
                retained_gradient
            ).item()
        )

    # Retained descriptor components must
    # still contribute to learning.

    assert active_nonzero_gradients > 0


# =====================================================
# 6. Reject invalid configurations
# =====================================================

def test_invalid_configuration():

    original = PairwiseInteraction()

    with pytest.raises(
        ValueError,
        match="Unsupported descriptor ablation ID",
    ):

        DescriptorAblationCNN(
            ablation_id="A99",
        )

    with pytest.raises(
        ValueError,
        match="Invalid channel count",
    ):

        MaskedPairwiseInteraction(
            original_interaction=original,
            channels=0,
            ablation_id="A10",
        )

    interaction = MaskedPairwiseInteraction(
        original_interaction=original,
        channels=32,
        ablation_id="A10",
    )

    with pytest.raises(
        ValueError,
        match="identical shapes",
    ):

        interaction(
            torch.randn(2, 32),
            torch.randn(2, 64),
        )

    with pytest.raises(
        ValueError,
        match="Unexpected channel count",
    ):

        interaction(
            torch.randn(2, 64),
            torch.randn(2, 64),
        )

    with pytest.raises(
        ValueError,
        match="Unexpected interaction descriptor size",
    ):

        interaction.mask_descriptor(
            torch.randn(2, 64)
        )
