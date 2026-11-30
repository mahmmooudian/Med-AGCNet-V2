
import pytest
import torch
import torch.nn as nn

from models.simple_cnn import SimpleCNN


@pytest.mark.parametrize(
    "image_size",
    [28, 64, 128, 224],
)
def test_output_shape(image_size):

    model = SimpleCNN(
        num_classes=2,
        in_channels=1,
    )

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

    model = SimpleCNN()

    assert model.count_parameters() == 1174434


def test_gradient_flow():

    model = SimpleCNN()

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

    model = SimpleCNN(
        dropout=0.2,
    )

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
