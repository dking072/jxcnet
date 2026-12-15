from __future__ import annotations

from dataclasses import replace

import torch

from model.nao.compact_coulomb_tables import (
    CompactCoulombPairTable,
    CompactCoulombTablePackage,
    assemble_dense_compact_coulomb_metric,
    adaptive_fourier_bessel_body_frame_block,
    bind_compact_coulomb_package,
    canonical_compact_shell_types,
    compact_coulomb_blocks,
    contracted_compact_coulomb_metric_force,
    contracted_local_correction_metric_force,
    certify_gram_body_frame_pair_table,
    evaluate_compact_coulomb_pair_table,
    generate_gram_body_frame_pair_table,
    generate_adaptive_body_frame_pair_table,
    assemble_dense_local_correction_metric,
)
from model.nao.compact_fourier_metric import (
    compile_periodic_compact_fourier_gram,
    gram_body_frame_pair_block,
    periodic_compact_fourier_quadratic,
)
from model.nao.compensation import compile_gaussian_compensation
from model.nao.multipole_auxiliary import compact_multipole_basis, compile_compact_multipole_shell
from model.nao.compact_coulomb_tables import (
    _batched_adaptive_fourier_bessel_body_frame_blocks,
    _uniform_five_point_derivative,
)


def _basis():
    spacing = 0.02
    radius = torch.arange(301, dtype=torch.float64) * spacing
    shells = []
    offset = 0
    for atom in range(2):
        for angular in range(2):
            density = (
                radius.pow(angular)
                * torch.exp(-(0.7 + 0.1 * atom) * radius.square())
                * (1.0 - radius / radius[-1]).clamp_min(0.0).pow(4)
            )
            shell = compile_compact_multipole_shell(
                atom=atom,
                angular=angular,
                radial_density=density,
                spacing=spacing,
                auxiliary_start=offset,
            )
            shells.append(shell)
            offset = shell.auxiliary_stop
    return compact_multipole_basis(shells)


def test_direct_compact_coulomb_block_retains_separation_gradient():
    basis = _basis()
    left, right = basis.shells[:2]
    separation = torch.tensor(
        # Avoid placing a finite-difference endpoint exactly on many radial
        # interpolation knots; this test targets graph connectivity.
        [1.317], dtype=torch.float64, requires_grad=True
    )
    value = compact_coulomb_blocks(
        left, right, separation, angular_points=50
    ).square().sum()
    (gradient,) = torch.autograd.grad(value, separation)
    step = 2.0e-5
    plus = compact_coulomb_blocks(
        left,
        right,
        separation.detach() + step,
        angular_points=50,
    ).square().sum()
    minus = compact_coulomb_blocks(
        left,
        right,
        separation.detach() - step,
        angular_points=50,
    ).square().sum()
    torch.testing.assert_close(
        gradient,
        ((plus - minus) / (2.0 * step)).reshape_as(gradient),
        atol=2.0e-8,
        rtol=2.0e-5,
    )


def test_streamed_local_metric_force_matches_dense_autograd():
    basis = _basis()
    model = compile_gaussian_compensation(
        sigma=0.9,
        maximum_angular=1,
        spacing=0.02,
        dtype=torch.float64,
        device="cpu",
    )
    centers = torch.tensor(
        [[0.0, 0.0, 0.0], [1.317, 0.23, -0.11]],
        dtype=torch.float64,
        requires_grad=True,
    )
    coefficients = torch.linspace(
        -0.3, 0.4, basis.naux, dtype=torch.float64
    )
    dense = assemble_dense_local_correction_metric(
        basis, centers, model, angular_points=50
    )
    dense_energy = -0.5 * torch.dot(coefficients, dense @ coefficients)
    (dense_gradient,) = torch.autograd.grad(dense_energy, centers)
    streamed = contracted_local_correction_metric_force(
        basis,
        centers,
        coefficients,
        model,
        angular_points=50,
    )
    torch.testing.assert_close(streamed.energy, dense_energy.detach())
    torch.testing.assert_close(streamed.force, -dense_gradient)


def test_streamed_complete_metric_force_matches_dense_autograd():
    basis = _basis()
    centers = torch.tensor(
        [[0.0, 0.0, 0.0], [1.317, 0.23, -0.11]],
        dtype=torch.float64,
        requires_grad=True,
    )
    coefficients = torch.linspace(
        -0.3, 0.4, basis.naux, dtype=torch.float64
    )
    dense = assemble_dense_compact_coulomb_metric(
        basis, centers, angular_points=50
    )
    dense_energy = -0.5 * torch.dot(coefficients, dense @ coefficients)
    (dense_gradient,) = torch.autograd.grad(dense_energy, centers)
    streamed = contracted_compact_coulomb_metric_force(
        basis, centers, coefficients, angular_points=50
    )
    torch.testing.assert_close(streamed.energy, dense_energy.detach())
    torch.testing.assert_close(streamed.force, -dense_gradient)


def test_periodic_compact_fourier_metric_is_a_positive_gram_form():
    basis = _basis()
    centers = torch.tensor(
        [[2.0, 3.0, 4.0], [7.0, 6.0, 5.0]], dtype=torch.float64
    )
    cell = torch.eye(3, dtype=torch.float64) * 10.0
    operator = compile_periodic_compact_fourier_gram(
        basis, centers, cell, (10, 10, 10)
    )
    dense = operator.dense()
    torch.testing.assert_close(dense, dense.mT, atol=2e-12, rtol=2e-12)
    assert torch.linalg.eigvalsh(dense).min() > -2e-12
    generator = torch.Generator().manual_seed(91)
    vector = torch.randn(
        basis.naux, dtype=torch.float64, generator=generator
    )
    assert float(operator.quadratic(vector)) >= -2e-12
    streamed = periodic_compact_fourier_quadratic(
        basis,
        centers,
        cell,
        (10, 10, 10),
        vector,
        wave_chunk_size=137,
    )
    torch.testing.assert_close(streamed, operator.quadratic(vector))


def test_canonical_package_rebinds_permuted_runtime_shell_order():
    basis = _basis()
    atomic_numbers = torch.tensor([8, 1])
    representatives, shell_type, fingerprints = (
        canonical_compact_shell_types(basis, atomic_numbers)
    )
    package = CompactCoulombTablePackage(
        tables={
            (index, index): CompactCoulombPairTable(
                angular_i=shell.angular,
                angular_j=shell.angular,
                radial_i=shell.radial_channels,
                radial_j=shell.radial_channels,
                spacing=1.0,
                maximum_radius=1.0,
                coefficients=torch.zeros(
                    1,
                        shell.auxiliary_stop - shell.auxiliary_start,
                        shell.auxiliary_stop - shell.auxiliary_start,
                    4,
                ),
            )
            for index, shell in enumerate(representatives)
        },
        shell_type=shell_type,
        type_fingerprint=fingerprints,
    )
    permuted_shells = []
    offset = 0
    for shell in reversed(basis.shells):
        current = replace(shell, auxiliary_start=offset)
        permuted_shells.append(current)
        offset = current.auxiliary_stop
    permuted = compact_multipole_basis(permuted_shells)
    _runtime_representatives, runtime_type, runtime_fingerprints = (
        canonical_compact_shell_types(permuted, atomic_numbers)
    )
    rebound = bind_compact_coulomb_package(
        package, permuted, atomic_numbers
    )
    expected_representative_type = tuple(
        fingerprints.index(value) for value in runtime_fingerprints
    )
    assert rebound.shell_type == tuple(
        expected_representative_type[index] for index in runtime_type
    )


def test_periodic_compact_fourier_metric_is_translation_invariant():
    basis = _basis()
    centers = torch.tensor(
        [[2.0, 3.0, 4.0], [7.0, 6.0, 5.0]], dtype=torch.float64
    )
    cell = torch.eye(3, dtype=torch.float64) * 10.0
    shift = torch.tensor([0.317, -0.211, 0.493], dtype=torch.float64)
    reference = compile_periodic_compact_fourier_gram(
        basis, centers, cell, (10, 10, 10)
    ).dense()
    translated = compile_periodic_compact_fourier_gram(
        basis, centers + shift, cell, (10, 10, 10)
    ).dense()
    torch.testing.assert_close(translated, reference, atol=2e-12, rtol=2e-12)


def test_gram_body_frame_pair_derivative_matches_same_reference():
    basis = _basis()
    left, right = basis.shells[0], basis.shells[-1]
    separation = torch.tensor(1.3, dtype=torch.float64)
    block, derivative = gram_body_frame_pair_block(
        left,
        right,
        separation,
        cell_length=12.0,
        reciprocal_shape=(10, 10, 10),
    )
    step = 1e-4
    plus = gram_body_frame_pair_block(
        left,
        right,
        separation + step,
        cell_length=12.0,
        reciprocal_shape=(10, 10, 10),
    )[0]
    minus = gram_body_frame_pair_block(
        left,
        right,
        separation - step,
        cell_length=12.0,
        reciprocal_shape=(10, 10, 10),
    )[0]
    torch.testing.assert_close(
        derivative,
        (plus - minus) / (2.0 * step),
        atol=2e-9,
        rtol=2e-8,
    )
    assert torch.isfinite(block).all()


def test_gram_body_frame_mixed_angular_phase_matches_real_space():
    basis = _basis()
    left, right = basis.shells[0], basis.shells[-1]
    separation = torch.tensor(1.2, dtype=torch.float64)
    gram = gram_body_frame_pair_block(
        left,
        right,
        separation,
        cell_length=24.0,
        reciprocal_shape=(40, 40, 40),
    )[0]
    direct = compact_coulomb_blocks(
        left,
        right,
        separation[None],
        angular_points=590,
    )[0]
    torch.testing.assert_close(gram, direct, atol=3e-4, rtol=3e-4)


def test_gram_body_frame_table_preserves_oracle_values_and_derivatives():
    basis = _basis()
    left, right = basis.shells[0], basis.shells[-1]
    table = generate_gram_body_frame_pair_table(
        left,
        right,
        spacing=0.4,
        maximum_radius=0.8,
        cell_length=12.0,
        reciprocal_shape=(10, 10, 10),
    )
    displacement = torch.tensor([0.0, 0.0, 0.4], dtype=torch.float64)
    block, derivative = evaluate_compact_coulomb_pair_table(
        table, displacement
    )
    reference, reference_derivative = gram_body_frame_pair_block(
        left,
        right,
        torch.tensor(0.4, dtype=torch.float64),
        cell_length=12.0,
        reciprocal_shape=(10, 10, 10),
    )
    torch.testing.assert_close(block, reference, atol=2e-12, rtol=2e-12)
    torch.testing.assert_close(
        derivative, reference_derivative, atol=2e-12, rtol=2e-12
    )
    certification = certify_gram_body_frame_pair_table(
        table,
        left,
        right,
        torch.tensor([0.4], dtype=torch.float64),
        cell_length=12.0,
        reciprocal_shape=(10, 10, 10),
    )
    assert certification["maximum_operator_error"] < 2e-12
    assert certification["maximum_derivative_operator_error"] < 2e-12


def test_adaptive_body_frame_oracle_matches_direct_mixed_angular_block():
    basis = _basis()
    left, right = basis.shells[0], basis.shells[-1]
    separation = torch.tensor(1.2, dtype=torch.float64)
    block, derivative, report = adaptive_fourier_bessel_body_frame_block(
        left,
        right,
        separation,
        maximum_wave_numbers=(30.0, 45.0, 60.0),
        segment_width=1.5,
        segment_order=24,
        relative_tolerance=2e-3,
    )
    direct = compact_coulomb_blocks(
        left, right, separation[None], angular_points=590
    )[0]
    torch.testing.assert_close(block, direct, atol=4e-4, rtol=4e-4)
    step = 2e-4
    plus = adaptive_fourier_bessel_body_frame_block(
        left,
        right,
        separation + step,
        maximum_wave_numbers=(60.0,),
    )[0]
    minus = adaptive_fourier_bessel_body_frame_block(
        left,
        right,
        separation - step,
        maximum_wave_numbers=(60.0,),
    )[0]
    torch.testing.assert_close(
        derivative, (plus - minus) / (2.0 * step), atol=2e-5, rtol=2e-4
    )
    assert report["qualified"]


def test_adaptive_body_frame_generator_refuses_unqualified_knots():
    basis = _basis()
    left, right = basis.shells[0], basis.shells[-1]
    table, reports = generate_adaptive_body_frame_pair_table(
        left,
        right,
        spacing=0.2,
        maximum_radius=0.4,
        maximum_wave_numbers=(30.0, 45.0, 60.0),
        segment_width=1.5,
        segment_order=24,
        relative_tolerance=2e-3,
    )
    assert len(reports) == 3
    assert all(report["qualified"] for report in reports)
    assert table.coefficients.shape[0] == 2


def test_adaptive_local_table_includes_compensation_support():
    basis = _basis()
    left = replace(basis.shells[0], cutoff=0.4)
    right = replace(basis.shells[-1], cutoff=0.5)
    compensation = compile_gaussian_compensation(
        sigma=0.1,
        maximum_angular=1,
        spacing=0.01,
        dtype=torch.float64,
        device="cpu",
    )
    table, _reports = generate_adaptive_body_frame_pair_table(
        left,
        right,
        model=compensation,
        # A spacing that does not accidentally round the old, too-short
        # compact-support sum up to the correct compensation-support sum.
        spacing=0.3,
        maximum_wave_numbers=(30.0, 45.0, 60.0),
        segment_width=1.5,
        segment_order=24,
        relative_tolerance=2e-3,
    )
    expected = max(
        left.cutoff, compensation.channel(left.angular).cutoff
    ) + max(right.cutoff, compensation.channel(right.angular).cutoff)
    assert table.maximum_radius >= expected
    assert table.maximum_radius < expected + 0.3
    endpoint, endpoint_derivative = evaluate_compact_coulomb_pair_table(
        table,
        torch.tensor([0.0, 0.0, table.maximum_radius], dtype=torch.float64),
    )
    torch.testing.assert_close(
        endpoint, torch.zeros_like(endpoint), atol=1e-12, rtol=0.0
    )
    torch.testing.assert_close(
        endpoint_derivative,
        torch.zeros_like(endpoint_derivative),
        atol=1e-12,
        rtol=0.0,
    )


def test_uniform_five_point_derivative_is_exact_for_quartic():
    radius = torch.arange(11, dtype=torch.float64) * 0.1
    values = radius.pow(4)[:, None, None]
    derivative = _uniform_five_point_derivative(values, 0.1)
    torch.testing.assert_close(
        derivative[2:-2, 0, 0],
        4.0 * radius[2:-2].pow(3),
        atol=2e-14,
        rtol=2e-13,
    )


def test_batched_adaptive_body_frame_oracle_matches_scalar_authority():
    basis = _basis()
    left, right = basis.shells[0], basis.shells[-1]
    separations = torch.tensor([0.0, 0.4, 1.2], dtype=torch.float64)
    options = {
        "maximum_wave_numbers": (30.0, 45.0, 60.0),
        "segment_width": 1.5,
        "segment_order": 24,
        "relative_tolerance": 2e-3,
    }
    values, derivatives, reports = (
        _batched_adaptive_fourier_bessel_body_frame_blocks(
            left, right, separations, separation_chunk_size=2, **options
        )
    )
    for index, separation in enumerate(separations):
        scalar_value, scalar_derivative, scalar_report = (
            adaptive_fourier_bessel_body_frame_block(
                left, right, separation, **options
            )
        )
        torch.testing.assert_close(values[index], scalar_value)
        torch.testing.assert_close(derivatives[index], scalar_derivative)
        assert reports[index]["qualified"] == scalar_report["qualified"]
