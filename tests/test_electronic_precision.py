import torch

from model.pbe_operator.adaptive_quadrature_v3 import (
    _MixedPrecisionSpinDensityFeatures,
    _neural_spin_density_features,
    _spin_density_features_batch,
)
from model.pbe_operator.electronic_precision import (
    configure_electronic_precision,
    physical_mean,
    physical_mean_fp64,
    physical_sum,
    physical_sum_fp64,
    precision_policy,
    weighted_point_sum,
    weighted_point_sum_fp64,
    weighted_segment_sum,
    weighted_segment_sum_fp64,
)


def test_true_fp32_policy_disables_tf32():
    for mode in ("full-float64", "mixed", "float32"):
        policy = configure_electronic_precision(mode)
        assert policy == precision_policy(mode)
        assert not torch.backends.cuda.matmul.allow_tf32
        assert not torch.backends.cudnn.allow_tf32
        assert torch.get_float32_matmul_precision() == "highest"


def test_explicit_precision_policies_have_declared_boundaries():
    full = precision_policy("full-float64")
    mixed = precision_policy("mixed")
    fp32 = precision_policy("float32")
    assert full.neural_dtype == full.physical_dtype == torch.float64
    assert full.authoritative
    assert mixed.neural_dtype == torch.float32
    assert mixed.physical_dtype == torch.float64
    assert not mixed.authoritative
    assert fp32.neural_dtype == fp32.physical_dtype == torch.float32
    assert fp32.authoritative


def test_point_reductions_cross_to_float64_before_accumulation():
    values = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    weights = torch.tensor([0.5, 0.25, 0.125], dtype=torch.float64)
    total = weighted_point_sum_fp64(values, weights)
    segments = weighted_segment_sum_fp64(values, weights, (2, 1))
    assert total.dtype == torch.float64
    assert segments.dtype == torch.float64
    torch.testing.assert_close(total, torch.tensor(1.375, dtype=torch.float64))
    torch.testing.assert_close(
        segments,
        torch.tensor([1.0, 0.375], dtype=torch.float64),
    )
    assert physical_sum_fp64(values).dtype == torch.float64
    assert physical_mean_fp64(values).dtype == torch.float64


def test_generic_reductions_honor_float32_physical_policy():
    values = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    weights = torch.tensor([0.5, 0.25, 0.125], dtype=torch.float64)
    total = weighted_point_sum(values, weights, dtype=torch.float32)
    segments = weighted_segment_sum(values, weights, (2, 1), dtype=torch.float32)
    assert total.dtype == torch.float32
    assert segments.dtype == torch.float32
    assert physical_sum(values, dtype=torch.float32).dtype == torch.float32
    assert physical_mean(values, dtype=torch.float32).dtype == torch.float32


def _feature_loss(features):
    density, gradient, kinetic = features
    return (
        density.double().square().sum()
        + 0.2 * gradient.double().square().sum()
        + 0.3 * kinetic.double().square().sum()
    )


def test_mixed_point_features_use_fp64_ao_vjp_and_double_backward():
    generator = torch.Generator().manual_seed(901)
    batch, points, nao = 2, 7, 4
    raw = torch.randn(batch, 2, nao, nao, dtype=torch.float64, generator=generator)
    raw = 0.5 * (raw + raw.transpose(-1, -2))
    ao_raw = torch.randn(batch, points, nao, dtype=torch.float64, generator=generator)
    gradient_raw = torch.randn(
        batch,
        3,
        points,
        nao,
        dtype=torch.float64,
        generator=generator,
    )

    def evaluate(mixed: bool):
        alpha = raw[:, 0].detach().clone().requires_grad_(True)
        beta = raw[:, 1].detach().clone().requires_grad_(True)
        ao = ao_raw.detach().clone().requires_grad_(True)
        ao_gradient = gradient_raw.detach().clone().requires_grad_(True)
        if mixed:
            features = _neural_spin_density_features(
                alpha,
                beta,
                ao,
                ao_gradient,
                neural_dtype=torch.float32,
            )
            assert all(value.dtype == torch.float32 for value in features)
        else:
            features = _spin_density_features_batch(alpha, beta, ao, ao_gradient)
        loss = _feature_loss(features)
        first = torch.autograd.grad(
            loss,
            (alpha, beta, ao, ao_gradient),
            create_graph=True,
        )
        second = torch.autograd.grad(
            sum(value.square().sum() for value in first),
            (alpha, ao),
        )
        return (
            loss.detach(),
            tuple(value.detach() for value in first),
            tuple(value.detach() for value in second),
        )

    mixed = evaluate(True)
    reference = evaluate(False)
    torch.testing.assert_close(mixed[0], reference[0], rtol=2e-6, atol=2e-6)
    for actual, expected in zip(mixed[1], reference[1], strict=True):
        assert actual.dtype == torch.float64
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    for actual, expected in zip(mixed[2], reference[2], strict=True):
        assert actual.dtype == torch.float64
        torch.testing.assert_close(actual, expected, rtol=5e-5, atol=5e-5)


def test_mixed_point_features_support_vectorized_density_hvps():
    generator = torch.Generator().manual_seed(904)
    points, nao, vectors = 9, 4, 3
    raw = torch.randn(2, nao, nao, dtype=torch.float64, generator=generator)
    raw = 0.5 * (raw + raw.transpose(-1, -2))
    ao = torch.randn(points, nao, dtype=torch.float64, generator=generator)
    ao_gradient = torch.randn(
        3,
        points,
        nao,
        dtype=torch.float64,
        generator=generator,
    )
    directions = torch.randn(
        vectors,
        nao,
        nao,
        dtype=torch.float64,
        generator=generator,
    )
    directions = 0.5 * (directions + directions.transpose(-1, -2))

    def energy(alpha, beta):
        return _feature_loss(
            _neural_spin_density_features(
                alpha,
                beta,
                ao,
                ao_gradient,
                neural_dtype=torch.float32,
            )
        )

    alpha = raw[0].detach().requires_grad_(True)
    beta = raw[1].detach().requires_grad_(True)
    first = torch.autograd.grad(energy(alpha, beta), (alpha, beta), create_graph=True)
    actual = torch.autograd.grad(
        first,
        (alpha, beta),
        grad_outputs=(directions, -directions),
        is_grads_batched=True,
    )
    expected = [
        torch.stack(
            [
                torch.autograd.functional.hvp(
                    energy,
                    (raw[0], raw[1]),
                    (direction, -direction),
                )[1][spin]
                for direction in directions
            ]
        )
        for spin in range(2)
    ]
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, reference, rtol=5e-5, atol=5e-5)


def test_mixed_point_feature_primal_is_invariant_to_point_blocking():
    generator = torch.Generator().manual_seed(903)
    batch, points, nao = 3, 17, 5
    raw = torch.randn(batch, 2, nao, nao, dtype=torch.float64, generator=generator)
    raw = 0.5 * (raw + raw.transpose(-1, -2))
    ao = torch.randn(batch, points, nao, dtype=torch.float64, generator=generator)
    ao_gradient = torch.randn(
        batch,
        3,
        points,
        nao,
        dtype=torch.float64,
        generator=generator,
    )

    original_block = _MixedPrecisionSpinDensityFeatures.point_block
    try:
        _MixedPrecisionSpinDensityFeatures.point_block = points
        unblocked = _neural_spin_density_features(
            raw[:, 0], raw[:, 1], ao, ao_gradient, neural_dtype=torch.float32
        )
        _MixedPrecisionSpinDensityFeatures.point_block = 4
        blocked = _neural_spin_density_features(
            raw[:, 0], raw[:, 1], ao, ao_gradient, neural_dtype=torch.float32
        )
    finally:
        _MixedPrecisionSpinDensityFeatures.point_block = original_block

    for actual, expected in zip(blocked, unblocked, strict=True):
        # GEMM/einsum kernels may accumulate the AO dimension in a different
        # FP32 order for different point extents.  There is no cross-point
        # reduction, so the expected discrepancy is only local roundoff.
        torch.testing.assert_close(actual, expected, rtol=5e-6, atol=2e-6)


def test_all_float32_point_features_do_not_cross_to_float64():
    generator = torch.Generator().manual_seed(902)
    raw = torch.randn(2, 2, 4, 4, dtype=torch.float32, generator=generator)
    raw = 0.5 * (raw + raw.transpose(-1, -2))
    alpha = raw[:, 0].detach().requires_grad_(True)
    beta = raw[:, 1].detach().requires_grad_(True)
    ao = torch.randn(2, 7, 4, dtype=torch.float32, generator=generator)
    ao_gradient = torch.randn(2, 3, 7, 4, dtype=torch.float32, generator=generator)
    features = _neural_spin_density_features(
        alpha,
        beta,
        ao,
        ao_gradient,
        neural_dtype=torch.float32,
    )
    assert all(value.dtype == torch.float32 for value in features)
    loss = sum(value.square().sum() for value in features)
    gradients = torch.autograd.grad(loss, (alpha, beta))
    assert all(value.dtype == torch.float32 for value in gradients)
