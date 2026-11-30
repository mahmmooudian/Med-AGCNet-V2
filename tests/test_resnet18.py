
import pytest
import torch
import torch.nn as nn

from models.resnet18 import ResNet18Baseline


@pytest.mark.parametrize(
    "image_size",
    [28, 64, 128, 224],
)
def test_output_shape(image_size):

    model = ResNet18Baseline()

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


def test_parameter_count():

    model = ResNet18Baseline()

    assert model.count_parameters() == 11171266


def test_architecture_configuration():

    model = ResNet18Baseline(
        num_classes=2,
        in_channels=1,
        dropout=0.2,
    )

    assert (
        model.backbone.conv1.in_channels == 1
    )

    assert model.feature_dim == 512

    assert isinstance(
        model.backbone.fc,
        nn.Identity,
    )

    assert isinstance(
        model.classifier[0],
        nn.Dropout,
    )

    assert model.classifier[0].p == 0.2

    assert (
        model.classifier[1].out_features == 2
    )

    assert len(model.backbone.layer1) == 2
    assert len(model.backbone.layer2) == 2
    assert len(model.backbone.layer3) == 2
    assert len(model.backbone.layer4) == 2


def test_gradient_flow():

    model = ResNet18Baseline()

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


def test_evaluation_consistency():

    model = ResNet18Baseline()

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
