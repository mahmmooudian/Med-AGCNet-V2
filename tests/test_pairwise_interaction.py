
import pytest
import torch

from models.pairwise_interaction import PairwiseInteraction


def test_output_shape():
    model = PairwiseInteraction()

    z_i = torch.randn(2, 32)
    z_j = torch.randn(2, 32)

    output = model(z_i, z_j)

    assert output.shape == (2, 65)


def test_identical_descriptors():
    model = PairwiseInteraction()

    z = torch.ones(2, 32)

    output = model(z, z)

    cosine = output[:, :1]
    difference = output[:, 1:33]
    product = output[:, 33:]

    assert torch.allclose(
        cosine,
        torch.ones_like(cosine),
    )

    assert torch.allclose(
        difference,
        torch.zeros_like(difference),
    )

    assert torch.allclose(
        product,
        torch.ones_like(product),
    )


def test_symmetry():
    model = PairwiseInteraction()

    z_i = torch.randn(2, 32)
    z_j = torch.randn(2, 32)

    assert torch.allclose(
        model(z_i, z_j),
        model(z_j, z_i),
    )


def test_zero_descriptors():
    model = PairwiseInteraction()

    z_i = torch.zeros(2, 32)
    z_j = torch.zeros(2, 32)

    output = model(z_i, z_j)

    assert torch.isfinite(output).all()
    assert torch.allclose(
        output,
        torch.zeros_like(output),
    )


def test_gradient_flow():
    model = PairwiseInteraction()

    z_i = torch.randn(
        2, 32,
        requires_grad=True,
    )

    z_j = torch.randn(
        2, 32,
        requires_grad=True,
    )

    output = model(z_i, z_j)

    loss = output.square().mean()
    loss.backward()

    assert z_i.grad is not None
    assert z_j.grad is not None

    assert torch.isfinite(z_i.grad).all()
    assert torch.isfinite(z_j.grad).all()


def test_invalid_input_shape():
    model = PairwiseInteraction()

    z_i = torch.randn(2, 32)
    z_j = torch.randn(2, 64)

    with pytest.raises(ValueError):
        model(z_i, z_j)
