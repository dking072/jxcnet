import numpy as np
import torch

from model.pbe_operator.differentiable_diis import (
    DifferentiableDIISConfig,
    differentiable_cdiis,
    small_history_error_gram,
)


def _numpy_cdiis(values, errors, regularization):
    count = len(values)
    flattened = np.stack([error.reshape(-1) for error in errors])
    gram = flattened @ flattened.T
    matrix = np.zeros((count + 1, count + 1))
    matrix[0, 1:] = 1.0
    matrix[1:, 0] = 1.0
    matrix[1:, 1:] = gram + regularization * np.eye(count)
    right = np.zeros(count + 1)
    right[0] = 1.0
    coefficients = np.linalg.solve(matrix, right)[1:]
    return coefficients, np.einsum(
        "i,imn->mn", coefficients, np.stack(values)
    )


def test_cdiis_forward_matches_augmented_reference():
    generator = np.random.default_rng(31)
    values = [
        generator.normal(size=(4, 4)) for _ in range(4)
    ]
    values = [0.5 * (value + value.T) for value in values]
    errors = [
        generator.normal(size=(4, 4)) for _ in range(4)
    ]
    regularization = 3.0e-9
    expected_c, expected_value = _numpy_cdiis(
        values, errors, regularization
    )
    result = differentiable_cdiis(
        [torch.tensor(value, dtype=torch.float64) for value in values],
        [torch.tensor(error, dtype=torch.float64) for error in errors],
        DifferentiableDIISConfig(regularization=regularization),
    )
    np.testing.assert_allclose(
        result.coefficients.numpy(), expected_c, rtol=2.0e-11, atol=2.0e-11
    )
    np.testing.assert_allclose(
        result.value.numpy(), expected_value, rtol=2.0e-11, atol=2.0e-11
    )
    assert not bool(result.fallback)


def test_cdiis_gradient_through_coefficients_matches_finite_difference():
    generator = torch.Generator().manual_seed(13)
    matrices = [
        torch.randn(3, 3, dtype=torch.float64, generator=generator)
        for _ in range(3)
    ]
    errors = [
        torch.randn(3, 3, dtype=torch.float64, generator=generator)
        for _ in range(3)
    ]
    probe = torch.randn(
        3, 3, dtype=torch.float64, generator=generator
    )
    config = DifferentiableDIISConfig(regularization=2.0e-5)

    def objective(value):
        result = differentiable_cdiis(
            [
                matrices[index] * (1.0 + (index + 1) * value)
                for index in range(3)
            ],
            [
                errors[index] + (index + 1) * value * matrices[index]
                for index in range(3)
            ],
            config,
        )
        return (result.value * probe).sum()

    theta = torch.tensor(0.17, dtype=torch.float64, requires_grad=True)
    analytic = torch.autograd.grad(objective(theta), theta)[0]
    epsilon = 2.0e-6
    with torch.no_grad():
        finite = (
            objective(theta + epsilon) - objective(theta - epsilon)
        ) / (2.0 * epsilon)
    torch.testing.assert_close(
        analytic, finite, rtol=2.0e-5, atol=2.0e-7
    )


def test_cdiis_singular_history_falls_back_to_newest():
    newest = torch.eye(3, dtype=torch.float64) * 7.0
    result = differentiable_cdiis(
        [torch.zeros_like(newest), newest],
        [torch.zeros_like(newest), torch.zeros_like(newest)],
        DifferentiableDIISConfig(regularization=0.0),
    )
    assert bool(result.fallback)
    torch.testing.assert_close(result.value, newest)
    torch.testing.assert_close(
        result.coefficients,
        torch.tensor([0.0, 1.0], dtype=torch.float64),
    )


def test_cdiis_history_truncation_matches_explicit_tail():
    generator = torch.Generator().manual_seed(55)
    values = [
        torch.randn(3, 3, dtype=torch.float64, generator=generator)
        for _ in range(6)
    ]
    errors = [
        torch.randn(3, 3, dtype=torch.float64, generator=generator)
        for _ in range(6)
    ]
    config = DifferentiableDIISConfig(history=3, regularization=1.0e-8)
    full = differentiable_cdiis(values, errors, config)
    tail = differentiable_cdiis(values[-3:], errors[-3:], config)
    torch.testing.assert_close(full.value, tail.value)
    torch.testing.assert_close(full.coefficients, tail.coefficients)


def test_cdiis_batch_members_are_independent():
    generator = torch.Generator().manual_seed(89)
    values = [
        torch.randn(2, 3, 3, dtype=torch.float64, generator=generator)
        for _ in range(4)
    ]
    errors = [
        torch.randn(2, 3, 3, dtype=torch.float64, generator=generator)
        for _ in range(4)
    ]
    config = DifferentiableDIISConfig(regularization=1.0e-7)
    batched = differentiable_cdiis(values, errors, config)
    for batch in range(2):
        serial = differentiable_cdiis(
            [value[batch] for value in values],
            [error[batch] for error in errors],
            config,
        )
        torch.testing.assert_close(
            batched.value[batch], serial.value
        )
        torch.testing.assert_close(
            batched.coefficients[batch], serial.coefficients
        )


def test_small_history_error_gram_matches_dense_batched_complex_reference():
    generator = torch.Generator().manual_seed(20260829)
    real = torch.randn(2, 5, 7, dtype=torch.float64, generator=generator)
    imaginary = torch.randn(2, 5, 7, dtype=torch.float64, generator=generator)
    errors = torch.complex(real, imaginary).requires_grad_()

    actual = small_history_error_gram(errors)
    expected = torch.einsum("bip,bjp->bij", errors.conj(), errors).real
    torch.testing.assert_close(actual, expected)

    probe = torch.randn(2, 5, 5, dtype=torch.float64, generator=generator)
    probe = 0.5 * (probe + probe.mT)
    actual_gradient = torch.autograd.grad((actual * probe).sum(), errors)[0]
    expected_gradient = torch.autograd.grad((expected * probe).sum(), errors)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient)
