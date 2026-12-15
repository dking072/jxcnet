from __future__ import annotations

import torch
from pyscf import gto

from model.nao.compact_coulomb_tables import (
    CompactCoulombTablePackage,
    assemble_dense_compact_coulomb_metric,
    assemble_dense_local_correction_metric,
    assemble_dense_local_correction_metric_from_package,
    compile_sparse_local_correction_metric_from_package,
    compact_coulomb_blocks,
    compact_coulomb_package_from_state,
    compact_coulomb_package_state,
    compact_local_correction_blocks,
    evaluate_compact_coulomb_pair_table,
    fourier_bessel_local_correction_blocks,
    generate_local_correction_pair_table,
    generate_local_correction_table_package,
)
from model.nao.compensation import compile_gaussian_compensation
from model.nao.multipole_auxiliary import compile_pyscf_auxiliary_multipoles
from model.nao.compact_coulomb_tables import (
    CompactCoulombPairTable,
    _evaluate_heterogeneous_compact_coulomb_tables,
)


def test_compact_coulomb_package_tensor_state_round_trip():
    # Reuse a minimal literal table to keep serialization independent of
    # PySCF compilation.
    from model.nao.compact_coulomb_tables import CompactCoulombPairTable

    pair = CompactCoulombPairTable(
        angular_i=0,
        angular_j=1,
        radial_i=1,
        radial_j=1,
        spacing=0.1,
        maximum_radius=0.2,
        coefficients=torch.randn(2, 1, 3, 4, dtype=torch.float64),
    )
    package = CompactCoulombTablePackage(
        tables={(0, 1): pair},
        shell_type=(0, 1),
        type_fingerprint=("H:a", "O:b"),
    )
    restored = compact_coulomb_package_from_state(
        compact_coulomb_package_state(package)
    )
    torch.testing.assert_close(
        restored.tables[(0, 1)].coefficients, pair.coefficients
    )
    assert restored.shell_type == package.shell_type


def test_fourier_bessel_residual_blocks_match_direct_s_channel():
    auxiliary = gto.M(
        atom="H 0 0 0",
        basis={"H": [[0, [0.8, 1.0]]]},
        unit="Bohr",
        spin=1,
        cart=False,
        verbose=0,
    )
    compact = compile_pyscf_auxiliary_multipoles(
        auxiliary,
        dtype=torch.float64,
        device="cpu",
        spacing=0.006,
        integration_spacing=0.001,
        relative_amplitude=1e-10,
        maximum_radius=14.0,
    )
    model = compile_gaussian_compensation(
        sigma=0.8, maximum_angular=0, spacing=0.006
    )
    shell = compact.shells[0]
    separations = torch.tensor([0.0, 0.7, 1.8], dtype=torch.float64)
    direct = compact_local_correction_blocks(
        shell, shell, model, separations, angular_points=590
    )
    transformed = fourier_bessel_local_correction_blocks(
        shell,
        shell,
        model,
        separations,
        maximum_wave_number=60.0,
        wave_points=384,
        angular_points=110,
    )
    torch.testing.assert_close(
        transformed, direct, atol=3e-5, rtol=3e-5
    )


def test_fourier_bessel_residual_blocks_match_mixed_angular_channel():
    auxiliary = gto.M(
        atom="H 0 0 0",
        basis={"H": [[0, [0.8, 1.0]], [1, [0.6, 1.0]]]},
        unit="Bohr",
        spin=1,
        cart=False,
        verbose=0,
    )
    compact = compile_pyscf_auxiliary_multipoles(
        auxiliary,
        dtype=torch.float64,
        device="cpu",
        spacing=0.006,
        integration_spacing=0.001,
        relative_amplitude=1e-10,
        maximum_radius=14.0,
    )
    model = compile_gaussian_compensation(
        sigma=0.8, maximum_angular=1, spacing=0.006
    )
    left, right = compact.shells
    separations = torch.tensor([0.4, 1.2], dtype=torch.float64)
    direct = compact_local_correction_blocks(
        left, right, model, separations, angular_points=590
    )
    transformed = fourier_bessel_local_correction_blocks(
        left,
        right,
        model,
        separations,
        maximum_wave_number=60.0,
        wave_points=384,
        angular_points=590,
    )
    torch.testing.assert_close(
        transformed, direct, atol=6e-5, rtol=8e-5
    )
    direct_pp = compact_local_correction_blocks(
        right, right, model, separations, angular_points=590
    )
    transformed_pp = fourier_bessel_local_correction_blocks(
        right,
        right,
        model,
        separations,
        maximum_wave_number=60.0,
        wave_points=384,
        angular_points=590,
    )
    torch.testing.assert_close(
        transformed_pp, direct_pp, atol=8e-5, rtol=1e-4
    )


def test_compact_onsite_coulomb_block_matches_gaussian_reference():
    auxiliary = gto.M(
        atom="H 0 0 0",
        basis={
            "H": [
                [0, [0.8, 1.0], [0.25, 0.4]],
                [1, [0.6, 1.0]],
            ]
        },
        unit="Bohr",
        spin=1,
        cart=False,
        verbose=0,
    )
    compact = compile_pyscf_auxiliary_multipoles(
        auxiliary,
        dtype=torch.float64,
        device="cpu",
        spacing=0.004,
        integration_spacing=0.001,
        relative_amplitude=1e-11,
        maximum_radius=14.0,
    )
    reference = torch.as_tensor(auxiliary.intor("int2c2e_sph"), dtype=torch.float64)
    assembled = torch.zeros_like(reference)
    for shell_i, left in enumerate(compact.shells):
        for shell_j, right in enumerate(compact.shells):
            block = compact_coulomb_blocks(
                left,
                right,
                torch.zeros(1, dtype=torch.float64),
                angular_points=590,
            )[0]
            row = slice(left.auxiliary_start, left.auxiliary_stop)
            column = slice(right.auxiliary_start, right.auxiliary_stop)
            assembled[row, column] = block
    torch.testing.assert_close(assembled, reference, atol=3e-5, rtol=3e-5)
    eigenvalues = torch.linalg.eigvalsh(0.5 * (assembled + assembled.mT))
    assert eigenvalues.min() > 0.0
    certified = assemble_dense_compact_coulomb_metric(
        compact,
        torch.zeros(1, 3, dtype=torch.float64),
        angular_points=590,
    )
    torch.testing.assert_close(certified, assembled, atol=2e-11, rtol=2e-11)


def test_local_correction_is_symmetric_and_vanishes_after_support():
    auxiliary = gto.M(
        atom="H 0 0 0",
        basis={"H": [[0, [0.7, 1.0]], [1, [0.5, 1.0]]]},
        unit="Bohr",
        spin=1,
        cart=False,
        verbose=0,
    )
    compact = compile_pyscf_auxiliary_multipoles(
        auxiliary,
        dtype=torch.float64,
        device="cpu",
        spacing=0.006,
        integration_spacing=0.001,
        relative_amplitude=1e-10,
        maximum_radius=14.0,
    )
    model = compile_gaussian_compensation(sigma=0.8, maximum_angular=1, spacing=0.006)
    left, right = compact.shells
    separation = torch.tensor([1.3], dtype=torch.float64)
    forward = compact_local_correction_blocks(left, right, model, separation, angular_points=590)[0]
    reverse = compact_local_correction_blocks(right, left, model, -separation, angular_points=590)[
        0
    ]
    torch.testing.assert_close(forward, reverse.mT, atol=3e-6, rtol=2e-6)
    outside = max(left.cutoff, model.channel(0).cutoff) + max(right.cutoff, model.channel(1).cutoff)
    vanished = compact_local_correction_blocks(
        left,
        right,
        model,
        torch.tensor([outside + 0.5], dtype=torch.float64),
        angular_points=590,
    )
    assert vanished.abs().max() < 2e-7


def test_periodic_local_metric_includes_all_overlapping_images():
    auxiliary = gto.M(
        atom="H 0 0 0",
        basis={"H": [[0, [0.7, 1.0]]]},
        unit="Bohr",
        spin=1,
        cart=False,
        verbose=0,
    )
    compact = compile_pyscf_auxiliary_multipoles(
        auxiliary,
        dtype=torch.float64,
        device="cpu",
        spacing=0.01,
        integration_spacing=0.002,
        relative_amplitude=1e-5,
        maximum_radius=5.0,
    )
    model = compile_gaussian_compensation(
        sigma=0.7, maximum_angular=0, spacing=0.01
    )
    centers = torch.zeros(1, 3, dtype=torch.float64)
    isolated = assemble_dense_local_correction_metric(
        compact, centers, model, angular_points=110
    )
    large_cell = assemble_dense_local_correction_metric(
        compact,
        centers,
        model,
        angular_points=110,
        cell=torch.eye(3, dtype=torch.float64) * 30.0,
    )
    small_cell = assemble_dense_local_correction_metric(
        compact,
        centers,
        model,
        angular_points=110,
        cell=torch.eye(3, dtype=torch.float64) * 4.0,
    )
    torch.testing.assert_close(large_cell, isolated)
    assert torch.linalg.vector_norm(small_cell - isolated) > 1e-8
    torch.testing.assert_close(small_cell, small_cell.mT)


def test_fourier_bessel_package_uses_exact_reverse_assembly():
    auxiliary = gto.M(
        atom="H 0 0 0; H 0 0 1.2",
        basis={"H": [[0, [0.8, 1.0]]]},
        unit="Bohr",
        spin=0,
        cart=False,
        verbose=0,
    )
    compact = compile_pyscf_auxiliary_multipoles(
        auxiliary,
        dtype=torch.float64,
        device="cpu",
        spacing=0.01,
        integration_spacing=0.002,
        relative_amplitude=1e-7,
        maximum_radius=10.0,
    )
    model = compile_gaussian_compensation(
        sigma=0.8, maximum_angular=0, spacing=0.01
    )
    package = generate_local_correction_table_package(
        compact,
        torch.tensor([1, 1]),
        model,
        spacing=0.2,
        angular_points=110,
        method="fourier-bessel",
        maximum_wave_number=50.0,
        wave_points=256,
    )
    assembled = assemble_dense_local_correction_metric_from_package(
        compact,
        torch.as_tensor(auxiliary.atom_coords(), dtype=torch.float64),
        package,
    )
    torch.testing.assert_close(assembled, assembled.mT)
    direct = assemble_dense_local_correction_metric(
        compact,
        torch.as_tensor(auxiliary.atom_coords(), dtype=torch.float64),
        model,
        angular_points=590,
    )
    torch.testing.assert_close(assembled, direct, atol=3e-4, rtol=3e-4)
    sparse = compile_sparse_local_correction_metric_from_package(
        compact,
        torch.as_tensor(auxiliary.atom_coords(), dtype=torch.float64),
        package,
    )
    torch.manual_seed(91)
    vector = torch.randn(compact.naux, dtype=torch.float64)
    torch.testing.assert_close(sparse.apply(vector), assembled @ vector)
    torch.testing.assert_close(sparse.diagonal, torch.diagonal(assembled))


def test_local_pair_table_reproduces_canonical_quadrature():
    auxiliary = gto.M(
        atom="H 0 0 0",
        basis={"H": [[0, [0.8, 1.0]]]},
        unit="Bohr",
        spin=1,
        cart=False,
        verbose=0,
    )
    compact = compile_pyscf_auxiliary_multipoles(
        auxiliary,
        dtype=torch.float64,
        device="cpu",
        spacing=0.01,
        integration_spacing=0.002,
        relative_amplitude=1e-7,
        maximum_radius=10.0,
    )
    model = compile_gaussian_compensation(sigma=0.8, maximum_angular=0, spacing=0.01)
    shell = compact.shells[0]
    table = generate_local_correction_pair_table(
        shell,
        shell,
        model,
        spacing=0.2,
        angular_points=110,
    )
    displacement = torch.tensor([0.0, 0.0, 1.4], dtype=torch.float64)
    block, derivative = evaluate_compact_coulomb_pair_table(table, displacement)
    reference = compact_local_correction_blocks(
        shell,
        shell,
        model,
        torch.tensor([1.4], dtype=torch.float64),
        angular_points=110,
    )[0]
    torch.testing.assert_close(block, reference, atol=2e-9, rtol=2e-9)
    assert torch.isfinite(derivative).all()
    step = 1e-5
    plus = evaluate_compact_coulomb_pair_table(
        table, displacement + torch.tensor([0.0, 0.0, step])
    )[0]
    minus = evaluate_compact_coulomb_pair_table(
        table, displacement - torch.tensor([0.0, 0.0, step])
    )[0]
    finite_difference = (plus - minus) / (2.0 * step)
    torch.testing.assert_close(derivative, finite_difference, atol=2e-7, rtol=2e-6)


def test_heterogeneous_same_shape_table_batch_matches_individual_evaluation():
    torch.manual_seed(17)
    tables = tuple(
        CompactCoulombPairTable(
            angular_i=1,
            angular_j=0,
            radial_i=1,
            radial_j=1,
            spacing=0.2 + 0.05 * index,
            maximum_radius=(4 + index) * (0.2 + 0.05 * index),
            coefficients=torch.randn(
                4 + index, 3, 1, 4, dtype=torch.float64
            ),
        )
        for index in range(2)
    )
    displacement = torch.tensor(
        [[0.1, 0.2, 0.3], [0.5, -0.1, 0.2], [0.2, 0.4, -0.3]],
        dtype=torch.float64,
    )
    table_index = torch.tensor([0, 1, 0])
    actual = _evaluate_heterogeneous_compact_coulomb_tables(
        tables, table_index, displacement
    )
    expected = torch.stack(
        [
            evaluate_compact_coulomb_pair_table(
                tables[int(index)], vector[None]
            )[0][0]
            for index, vector in zip(table_index, displacement, strict=True)
        ]
    )
    torch.testing.assert_close(actual, expected)
