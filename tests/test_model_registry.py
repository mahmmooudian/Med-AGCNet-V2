
import pytest

import torch
import torch.nn as nn

from configs.training_config import TrainingConfig

from models.registry import (
    DEFAULT_MODEL_NAME,
    BASELINE_MODEL_NAMES,
    ABLATION_MODEL_NAMES,
    MODEL_REGISTRY,
    MODEL_DISPLAY_NAMES,
    REFERENCE_PARAMETER_COUNTS,
    available_model_names,
    available_ablation_ids,
    validate_model_name,
    resolve_ablation_model_name,
    build_model,
    build_ablation_model,
    count_trainable_parameters,
    count_total_parameters,
    get_model_information,
    get_all_model_information,
    get_ablation_information,
    validate_registry,
)


# =====================================================
# 1. Expected registry contents
# =====================================================

EXPECTED_BASELINES = (
    "simple_cnn",
    "resnet18",
    "efficientnet_b0",
    "cbam_cnn",
    "gcnet_cnn",
    "sknet_cnn",
    "aff_cnn",
    "med_agcnet_v2",
)

EXPECTED_ABLATIONS = tuple(
    f"ablation_a{i:02d}"
    for i in range(1, 13)
)

EXPECTED_MODELS = (
    EXPECTED_BASELINES
    + EXPECTED_ABLATIONS
)

EXPECTED_COUNTS = {
    "simple_cnn": 1174434,
    "resnet18": 11171266,
    "efficientnet_b0": 4009534,
    "cbam_cnn": 1185706,
    "gcnet_cnn": 1186368,
    "sknet_cnn": 488290,
    "aff_cnn": 530434,
    "med_agcnet_v2": 571286,
    "ablation_a01": 395394,
    "ablation_a02": 565526,
    "ablation_a03": 534038,
    "ablation_a04": 525962,
    "ablation_a05": 477006,
    "ablation_a06": 609126,
    "ablation_a07": 609126,
    "ablation_a08": 522086,
    "ablation_a09": 571286,
    "ablation_a10": 571286,
    "ablation_a11": 571286,
    "ablation_a12": 571286,
}


# =====================================================
# 2. Registry contract
# =====================================================

def test_registry_contract():

    validate_registry()

    assert DEFAULT_MODEL_NAME == (
        "med_agcnet_v2"
    )

    assert BASELINE_MODEL_NAMES == (
        EXPECTED_BASELINES
    )

    assert available_model_names() == (
        EXPECTED_MODELS
    )

    assert len(MODEL_REGISTRY) == 20

    assert set(MODEL_REGISTRY) == set(
        MODEL_DISPLAY_NAMES
    )

    assert dict(
        REFERENCE_PARAMETER_COUNTS
    ) == EXPECTED_COUNTS

    assert available_ablation_ids() == tuple(
        f"A{i:02d}"
        for i in range(14)
    )

    assert len(ABLATION_MODEL_NAMES) == 14

    assert resolve_ablation_model_name(
        "A00"
    ) == "simple_cnn"

    assert resolve_ablation_model_name(
        "A13"
    ) == "med_agcnet_v2"

    with pytest.raises(TypeError):

        MODEL_REGISTRY["invalid"] = nn.Identity


# =====================================================
# 3. Forward pass for all 20 architectures
# =====================================================

@pytest.mark.parametrize(
    "model_name",
    EXPECTED_MODELS,
)
def test_model_forward(model_name):

    model = build_model(
        model_name=model_name,
    )

    assert isinstance(
        model,
        nn.Module,
    )

    assert validate_model_name(
        model_name
    ) == model_name

    model.eval()

    images = torch.randn(
        1, 1, 64, 64
    )

    with torch.inference_mode():

        logits = model(images)

    assert logits.shape == (1, 2)

    assert torch.isfinite(logits).all()

    if model_name.startswith("ablation_"):

        expected_id = (
            model_name.split("_")[-1].upper()
        )

        assert model.ablation_id == expected_id


# =====================================================
# 4. Verify all reference parameter counts
# =====================================================

@pytest.mark.parametrize(
    "model_name",
    EXPECTED_MODELS,
)
def test_reference_parameters(model_name):

    information = get_model_information(
        model_name
    )

    assert information["model_name"] == (
        model_name
    )

    assert information["display_name"] == (
        MODEL_DISPLAY_NAMES[model_name]
    )

    assert information["trainable_parameters"] == (
        EXPECTED_COUNTS[model_name]
    )

    assert information["reference_parameters"] == (
        EXPECTED_COUNTS[model_name]
    )

    assert information["total_parameters"] >= (
        information["trainable_parameters"]
    )

    assert information["matches_reference"] is True

    assert information["pretrained"] is False

    assert information["num_classes"] == 2

    assert information["in_channels"] == 1

    assert information["dropout"] == 0.2


# =====================================================
# 5. Custom model configuration
# =====================================================

def test_custom_configuration():

    for model_name in (
        "simple_cnn",
        "resnet18",
        "efficientnet_b0",
        "med_agcnet_v2",
        "ablation_a01",
        "ablation_a07",
        "ablation_a08",
        "ablation_a09",
        "ablation_a10",
    ):

        model = build_model(
            model_name=model_name,
            num_classes=3,
            in_channels=3,
            dropout=0.3,
        )

        model.eval()

        images = torch.randn(
            1, 3, 64, 64
        )

        with torch.inference_mode():

            logits = model(images)

        assert logits.shape == (1, 3)

        assert torch.isfinite(logits).all()

    information = get_model_information(
        model_name="ablation_a09",
        num_classes=3,
        in_channels=3,
        dropout=0.3,
    )

    assert information["num_classes"] == 3

    assert information["in_channels"] == 3

    assert information["reference_parameters"] is None

    assert information["matches_reference"] is None


# =====================================================
# 6. Reject invalid model names
# =====================================================

@pytest.mark.parametrize(
    "model_name",
    [
        "unknown_model",
        "ablation_a99",
        "",
        None,
    ],
)
def test_invalid_model_name(model_name):

    with pytest.raises(ValueError):

        validate_model_name(model_name)

    with pytest.raises(ValueError):

        build_model(model_name)


# =====================================================
# 7. Reject invalid model configurations
# =====================================================

@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_classes": 1},
        {"in_channels": 0},
        {"dropout": 1.0},
    ],
)
def test_invalid_configuration(kwargs):

    with pytest.raises(ValueError):

        build_model(**kwargs)


# =====================================================
# 8. Independent model instances
# =====================================================

def test_independent_instances():

    for model_name in (
        "simple_cnn",
        "ablation_a09",
        "med_agcnet_v2",
    ):

        first = build_model(
            model_name
        )

        second = build_model(
            model_name
        )

        assert first is not second

        first_parameters = dict(
            first.named_parameters()
        )

        second_parameters = dict(
            second.named_parameters()
        )

        assert (
            first_parameters.keys()
            == second_parameters.keys()
        )

        for name in first_parameters:

            assert (
                first_parameters[name].data_ptr()
                != second_parameters[name].data_ptr()
            )


# =====================================================
# 9. Aggregate registry information
# =====================================================

def test_all_model_information():

    information = (
        get_all_model_information()
    )

    assert len(information) == 20

    assert [
        item["model_name"]
        for item in information
    ] == list(EXPECTED_MODELS)

    assert all(
        item["matches_reference"]
        for item in information
    )

    assert all(
        item["pretrained"] is False
        for item in information
    )


# =====================================================
# 10. Ablation factory and CLI integration
# =====================================================

@pytest.mark.parametrize(
    "ablation_id",
    [
        f"A{i:02d}"
        for i in range(1, 13)
    ],
)
def test_ablation_cli_integration(
    ablation_id,
):

    from main import (
        build_parser,
        build_config,
    )

    model_name = (
        resolve_ablation_model_name(
            ablation_id
        )
    )

    assert model_name == (
        f"ablation_{ablation_id.lower()}"
    )

    model = build_ablation_model(
        ablation_id
    )

    assert model.ablation_id == ablation_id

    assert count_trainable_parameters(
        model
    ) == EXPECTED_COUNTS[model_name]

    assert count_total_parameters(
        model
    ) >= count_trainable_parameters(
        model
    )

    # TrainingConfig must accept every new model.

    config = TrainingConfig(
        model_name=model_name
    )

    assert config.model_name == model_name

    # The existing CLI must accept the model name.

    parser = build_parser()

    args = parser.parse_args([
        "--config",
        "configs/default.json",

        "--mode",
        "train",

        "--model",
        model_name,

        "--epochs",
        "1",

        "--seed",
        "42",

        "--device",
        "cpu",

        "--run-type",
        "pilot",

        "--experiment-name",
        "ablation_registry_test",
    ])

    cli_config = build_config(args)

    assert cli_config.model_name == (
        model_name
    )

    assert cli_config.epochs == 1

    assert cli_config.seed == 42

    assert cli_config.device == "cpu"

    assert cli_config.experiment_name == (
        "ablation_registry_test"
    )


# =====================================================
# 11. Default model and ablation aliases
# =====================================================

def test_default_model_and_ablation_aliases():

    default = build_model()

    full = build_ablation_model(
        "A13"
    )

    baseline = build_ablation_model(
        "A00"
    )

    assert count_trainable_parameters(
        default
    ) == 571286

    assert count_trainable_parameters(
        full
    ) == 571286

    assert count_trainable_parameters(
        baseline
    ) == 1174434

    information = (
        get_ablation_information("A13")
    )

    assert information["ablation_id"] == "A13"

    assert information["model_name"] == (
        "med_agcnet_v2"
    )

    assert information[
        "matches_reference"
    ] is True

    with pytest.raises(ValueError):

        resolve_ablation_model_name(
            "A99"
        )

    with pytest.raises(ValueError):

        build_ablation_model(
            "A99"
        )
