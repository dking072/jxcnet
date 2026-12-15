import torch

from model.pbe_operator.chunked_linear import (
    ChunkedDerivativeLinear,
    ComposableLayerNorm,
)


def test_chunked_linear_matches_geometry_jvp_and_parameter_gradient(monkeypatch):
    monkeypatch.setenv("NAO_EQUIFORMER_LINEAR_VJP_CHUNK_ROWS", "7")
    generator = torch.Generator().manual_seed(19)
    input = torch.randn(2, 11, 5, generator=generator, dtype=torch.float64)
    direction = torch.randn(input.shape, generator=generator, dtype=input.dtype)
    reference = torch.nn.Linear(5, 4, dtype=torch.float64)
    bounded = ChunkedDerivativeLinear(5, 4, dtype=torch.float64)
    bounded.load_state_dict(reference.state_dict())

    def evaluate(layer, value):
        return layer(value).sin()

    reference_input = input.clone().requires_grad_(True)
    bounded_input = input.clone().requires_grad_(True)
    reference_output, reference_tangent = torch.func.jvp(
        lambda value: evaluate(reference, value),
        (reference_input,),
        (direction,),
    )
    bounded_output, bounded_tangent = torch.func.jvp(
        lambda value: evaluate(bounded, value),
        (bounded_input,),
        (direction,),
    )
    reference_scalar = reference_output.square().sum() + reference_tangent.square().sum()
    bounded_scalar = bounded_output.square().sum() + bounded_tangent.square().sum()
    reference_gradients = torch.autograd.grad(
        reference_scalar,
        (reference_input, reference.weight, reference.bias),
    )
    bounded_gradients = torch.autograd.grad(
        bounded_scalar,
        (bounded_input, bounded.weight, bounded.bias),
    )

    torch.testing.assert_close(bounded_output, reference_output)
    torch.testing.assert_close(bounded_tangent, reference_tangent)
    for actual, expected in zip(
        bounded_gradients, reference_gradients, strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=1.0e-12, atol=1.0e-12)


def test_composable_layer_norm_mixed_jvp_matches_double_reverse():
    generator = torch.Generator().manual_seed(23)
    layer = ComposableLayerNorm(7, dtype=torch.float64)
    values = torch.randn(3, 5, 7, generator=generator, dtype=torch.float64)
    direction = torch.randn(values.shape, generator=generator, dtype=values.dtype)
    bar = torch.randn(values.shape, generator=generator, dtype=values.dtype)

    forward_values = values.clone().requires_grad_(True)
    _, tangent = torch.func.jvp(layer, (forward_values,), (direction,))
    forward = torch.autograd.grad(
        (tangent * bar).sum(), (layer.weight, layer.bias), allow_unused=True
    )

    reverse_values = values.clone().requires_grad_(True)
    output = layer(reverse_values)
    probe = torch.zeros_like(output, requires_grad=True)
    (input_bar,) = torch.autograd.grad(
        (output * probe).sum(), reverse_values, create_graph=True
    )
    (reverse_tangent,) = torch.autograd.grad(
        (input_bar * direction).sum(), probe, create_graph=True
    )
    reverse = torch.autograd.grad(
        (reverse_tangent * bar).sum(),
        (layer.weight, layer.bias),
        allow_unused=True,
    )
    forward = tuple(
        torch.zeros_like(parameter) if value is None else value
        for parameter, value in zip((layer.weight, layer.bias), forward, strict=True)
    )
    reverse = tuple(
        torch.zeros_like(parameter) if value is None else value
        for parameter, value in zip((layer.weight, layer.bias), reverse, strict=True)
    )
    for actual, expected in zip(forward, reverse, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1.0e-12, atol=1.0e-12)


def test_chunked_linear_frozen_parameters_preserve_input_vjp(monkeypatch):
    """Deployment may skip parameter VJPs without changing geometry VJPs."""

    monkeypatch.setenv("NAO_EQUIFORMER_LINEAR_VJP_CHUNK_ROWS", "7")
    generator = torch.Generator().manual_seed(29)
    values = torch.randn(3, 13, 5, generator=generator, dtype=torch.float64)
    probe = torch.randn(3, 13, 4, generator=generator, dtype=torch.float64)
    reference = torch.nn.Linear(5, 4, dtype=torch.float64)
    bounded = ChunkedDerivativeLinear(5, 4, dtype=torch.float64)
    bounded.load_state_dict(reference.state_dict())
    reference.requires_grad_(False)
    bounded.requires_grad_(False)

    reference_values = values.clone().requires_grad_(True)
    bounded_values = values.clone().requires_grad_(True)
    reference_output = reference(reference_values)
    bounded_output = bounded(bounded_values)
    (reference_vjp,) = torch.autograd.grad(
        (reference_output * probe).sum(), reference_values
    )
    (bounded_vjp,) = torch.autograd.grad(
        (bounded_output * probe).sum(), bounded_values
    )

    torch.testing.assert_close(bounded_output, reference_output)
    torch.testing.assert_close(
        bounded_vjp, reference_vjp, rtol=1.0e-12, atol=1.0e-12
    )


def test_composable_layer_norm_frozen_parameters_preserve_input_vjp():
    generator = torch.Generator().manual_seed(31)
    values = torch.randn(3, 5, 7, generator=generator, dtype=torch.float64)
    probe = torch.randn(values.shape, generator=generator, dtype=torch.float64)
    reference = torch.nn.LayerNorm(7, dtype=torch.float64)
    bounded = ComposableLayerNorm(7, dtype=torch.float64)
    bounded.load_state_dict(reference.state_dict())
    reference.requires_grad_(False)
    bounded.requires_grad_(False)

    reference_values = values.clone().requires_grad_(True)
    bounded_values = values.clone().requires_grad_(True)
    reference_output = reference(reference_values)
    bounded_output = bounded(bounded_values)
    (reference_vjp,) = torch.autograd.grad(
        (reference_output * probe).sum(), reference_values
    )
    (bounded_vjp,) = torch.autograd.grad(
        (bounded_output * probe).sum(), bounded_values
    )

    torch.testing.assert_close(bounded_output, reference_output)
    torch.testing.assert_close(
        bounded_vjp, reference_vjp, rtol=1.0e-12, atol=1.0e-12
    )
