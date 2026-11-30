
import pytest
import torch

from models.med_agcnet_v2 import MedAGCNetV2


@pytest.mark.parametrize("image_size", [28, 64, 128, 224])
@torch.inference_mode()
def test_output_shape(image_size):

    model = MedAGCNetV2().eval()

    x = torch.randn(
        1, 1, image_size, image_size
    )

    logits = model(x)

    assert logits.shape == (1, 2)
    assert torch.isfinite(logits).all()


@torch.inference_mode()
def test_stage_dimensions():

    model = MedAGCNetV2().eval()

    x = torch.randn(1, 1, 224, 224)

    shapes = []

    handles = [
        stage.register_forward_hook(
            lambda module, inputs, output:
            shapes.append(tuple(output.shape))
        )
        for stage in model.stages
    ]

    try:
        model(x)
    finally:
        for handle in handles:
            handle.remove()

    expected = [
        (1, 32, 112, 112),
        (1, 64, 56, 56),
        (1, 128, 28, 28),
        (1, 256, 14, 14),
    ]

    assert shapes == expected


@torch.inference_mode()
def test_fusion_weights():

    model = MedAGCNetV2().eval()

    x = torch.randn(2, 1, 64, 64)

    logits, weights = model(
        x,
        return_weights=True,
    )

    assert logits.shape == (2, 2)
    assert len(weights) == 4

    channels = [32, 64, 128, 256]

    for weight, channel in zip(weights, channels):

        assert weight.shape == (2, 3, channel)

        assert torch.isfinite(weight).all()
        assert torch.all(weight >= 0)

        sums = weight.sum(dim=1)

        assert torch.allclose(
            sums,
            torch.ones_like(sums),
            atol=1e-6,
        )


def test_gradient_flow():

    model = MedAGCNetV2()
    model.train()

    x = torch.randn(
        2, 1, 64, 64,
        requires_grad=True,
    )

    labels = torch.tensor([0, 1])

    criterion = torch.nn.CrossEntropyLoss()

    logits = model(x)

    loss = criterion(logits, labels)

    assert torch.isfinite(loss)

    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    for name, parameter in model.named_parameters():

        if parameter.requires_grad:

            assert parameter.grad is not None, name

            assert torch.isfinite(
                parameter.grad
            ).all(), name


def test_parameter_count():

    model = MedAGCNetV2()

    total = model.count_parameters()

    assert total == 571286


@torch.inference_mode()
def test_eval_consistency():

    model = MedAGCNetV2().eval()

    x = torch.randn(1, 1, 64, 64)

    output_1 = model(x)
    output_2 = model(x)

    assert torch.allclose(
        output_1,
        output_2,
        atol=1e-6,
    )
