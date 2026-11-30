
import pytest

import torch
import torch.nn as nn

from models.ablation_branches import (
    BRANCH_ABLATIONS,
    ActiveBranchFusionGate,
    BranchAblationBlock,
    BranchAblationCNN,
)

from models.ia_afg import InteractionAwareFusionGate
from models.med_agcnet_v2 import MedAGCNetV2


VARIANTS = (
    "A01",
    "A02",
    "A03",
    "A04",
)


# =====================================================
# 1. Verify active and removed branches
# =====================================================

@pytest.mark.parametrize(
    "ablation_id",
    VARIANTS,
)
def test_active_branches(ablation_id):

    model = BranchAblationCNN(
        ablation_id=ablation_id,
    )

    active = BRANCH_ABLATIONS[
        ablation_id
    ]

    assert model.replaced_blocks == 4

    assert model.active_indices == active

    for block in model.stages:

        assert isinstance(
            block,
            BranchAblationBlock,
        )

        assert isinstance(
            block.fusion_gate,
            ActiveBranchFusionGate,
        )

        branches = (
            block.local_branch,
            block.large_rf_branch,
            block.global_branch,
        )

        for index, branch in enumerate(
            branches
        ):

            if index in active:

                assert isinstance(
                    branch,
                    nn.Module,
                )

            else:

                assert branch is None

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

        torch.testing.assert_close(
            weights.sum(dim=1),
            torch.ones_like(
                weights[:, 0, :]
            ),
            atol=1e-6,
            rtol=1e-6,
        )

        for index in range(3):

            if index not in active:

                assert torch.count_nonzero(
                    weights[:, index, :]
                ).item() == 0

            else:

                assert (
                    weights[:, index, :] > 0
                ).all()


# =====================================================
# 2. End-to-end gradient flow
# =====================================================

@pytest.mark.parametrize(
    "ablation_id",
    VARIANTS,
)
def test_gradient_flow(ablation_id):

    model = BranchAblationCNN(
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

        if ablation_id == "A01":

            assert len(gate_parameters) == 0

        else:

            assert gate_parameters

            assert any(
                torch.count_nonzero(
                    parameter.grad
                ).item() > 0
                for parameter in gate_parameters
            )


# =====================================================
# 3. Preserve retained initialization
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

        torch.manual_seed(42)

        model = BranchAblationCNN(
            ablation_id=ablation_id,
        )

    original_state = reference.state_dict()

    ablation_state = model.state_dict()

    active = BRANCH_ABLATIONS[
        ablation_id
    ]

    # All remaining tensors must originate from
    # the original architecture.

    for name, tensor in ablation_state.items():

        assert name in original_state

        original = original_state[name]

        if name.endswith(
            "fusion_gate.branch_bias"
        ):

            original = original[
                list(active)
            ]

        torch.testing.assert_close(
            tensor,
            original,
            atol=0,
            rtol=0,
        )

    # Verify removed branches have no saved tensors.

    branch_names = (
        "local_branch",
        "large_rf_branch",
        "global_branch",
    )

    for name in ablation_state:

        for index, branch_name in enumerate(
            branch_names
        ):

            if index not in active:

                assert (
                    f".{branch_name}."
                    not in name
                )

    original_parameters = sum(
        parameter.numel()
        for parameter in reference.parameters()
        if parameter.requires_grad
    )

    ablation_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    assert original_parameters == 571286

    assert ablation_parameters < original_parameters


# =====================================================
# 4. Verify two-branch IA-AFG formula
# =====================================================

@pytest.mark.parametrize(
    "active_indices",
    [
        (1, 2),
        (0, 2),
        (0, 1),
    ],
)
def test_two_branch_formula(
    active_indices,
):

    original_gate = (
        InteractionAwareFusionGate(
            channels=32,
        )
    )

    gate = ActiveBranchFusionGate(
        original_gate=original_gate,
        active_indices=active_indices,
    )

    first = torch.randn(
        2, 32, 8, 8
    )

    second = torch.randn(
        2, 32, 8, 8
    )

    z_first = first.mean(
        dim=(2, 3)
    )

    z_second = second.mean(
        dim=(2, 3)
    )

    relation = original_gate.relation_encoder(
        original_gate.interaction(
            z_first,
            z_second,
        )
    )

    score_first = (
        original_gate.scoring_network(
            torch.cat(
                [
                    z_first,
                    relation,
                ],
                dim=1,
            )
        )
    )

    score_second = (
        original_gate.scoring_network(
            torch.cat(
                [
                    z_second,
                    relation,
                ],
                dim=1,
            )
        )
    )

    logits = torch.stack(
        [
            score_first,
            score_second,
        ],
        dim=1,
    )

    logits = logits + (
        original_gate.branch_bias[
            list(active_indices)
        ].unsqueeze(0)
    )

    expected_weights = torch.softmax(
        logits,
        dim=1,
    )

    expected_output = (

        first
        * expected_weights[
            :, 0, :, None, None
        ]

        + second
        * expected_weights[
            :, 1, :, None, None
        ]
    )

    actual_output, full_weights = gate(
        (first, second),
        return_weights=True,
    )

    torch.testing.assert_close(
        actual_output,
        expected_output,
        atol=1e-6,
        rtol=1e-6,
    )

    torch.testing.assert_close(
        full_weights[
            :, list(active_indices), :
        ],
        expected_weights,
        atol=1e-6,
        rtol=1e-6,
    )


# =====================================================
# 5. Full three-branch compatibility
# =====================================================

def test_original_gate_equivalence():

    original_gate = (
        InteractionAwareFusionGate(
            channels=32,
        )
    )

    original_gate.eval()

    gate = ActiveBranchFusionGate(
        original_gate=original_gate,
        active_indices=(0, 1, 2),
    )

    gate.eval()

    local = torch.randn(
        2, 32, 8, 8
    )

    large = torch.randn(
        2, 32, 8, 8
    )

    global_context = torch.randn(
        2, 32, 8, 8
    )

    with torch.inference_mode():

        original_output, original_weights = (
            original_gate(
                local,
                large,
                global_context,
                return_weights=True,
            )
        )

        output, weights = gate(
            (
                local,
                large,
                global_context,
            ),
            return_weights=True,
        )

    torch.testing.assert_close(
        output,
        original_output,
        atol=1e-6,
        rtol=1e-6,
    )

    torch.testing.assert_close(
        weights,
        original_weights,
        atol=1e-6,
        rtol=1e-6,
    )


# =====================================================
# 6. Verify identity fusion
# =====================================================

def test_single_branch_identity():

    original_gate = (
        InteractionAwareFusionGate(
            channels=32,
        )
    )

    gate = ActiveBranchFusionGate(
        original_gate=original_gate,
        active_indices=(0,),
    )

    features = torch.randn(
        2, 32, 8, 8
    )

    output, weights = gate(
        (features,),
        return_weights=True,
    )

    torch.testing.assert_close(
        output,
        features,
        atol=0,
        rtol=0,
    )

    assert weights.shape == (
        2, 3, 32
    )

    assert (
        weights[:, 0, :] == 1
    ).all()

    assert (
        weights[:, 1:, :] == 0
    ).all()

    assert sum(
        parameter.numel()
        for parameter in gate.parameters()
    ) == 0


# =====================================================
# 7. Invalid configurations
# =====================================================

def test_invalid_configuration():

    with pytest.raises(
        ValueError,
        match="Unsupported branch ablation ID",
    ):

        BranchAblationCNN(
            ablation_id="A99",
        )

    original_gate = (
        InteractionAwareFusionGate(
            channels=32,
        )
    )

    for invalid_indices in (
        (),
        (0, 0),
        (3,),
        (2, 0),
    ):

        with pytest.raises(
            ValueError,
            match="Invalid active branch indices",
        ):

            ActiveBranchFusionGate(
                original_gate=original_gate,
                active_indices=invalid_indices,
            )
