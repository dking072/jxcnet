from __future__ import annotations

import torch

from model.nao.multipole_auxiliary import (
    build_factorized_grid_rij,
    compact_multipole_basis,
    compile_pyscf_auxiliary_multipoles,
    compile_multipole_execution_plan,
    compile_compact_multipole_shell,
    project_factorized_auxiliary,
    reconstruct_factorized_auxiliary,
)
from model.nao.solid_harmonics import real_spherical_harmonics


def _basis(dtype=torch.float64):
    spacing = 0.002
    radius = torch.arange(1501, dtype=dtype) * spacing
    shells = []
    offset = 0
    for atom, angular, radial_channels in ((0, 0, 2), (0, 1, 1), (1, 2, 1)):
        values = []
        for channel in range(radial_channels):
            envelope = (1.0 - (radius / radius[-1]).square()).clamp_min(0).pow(4)
            values.append(
                radius.pow(angular)
                * torch.exp(-(0.7 + 0.3 * channel) * radius.square())
                * envelope
            )
        shell = compile_compact_multipole_shell(
            atom=atom,
            angular=angular,
            radial_density=torch.stack(values, dim=1),
            spacing=spacing,
            auxiliary_start=offset,
        )
        shells.append(shell)
        offset = shell.auxiliary_stop
    return compact_multipole_basis(shells)


def _points(dtype=torch.float64):
    generator = torch.Generator().manual_seed(91)
    points = torch.randn(127, 3, dtype=dtype, generator=generator)
    points = points + torch.tensor([0.3, -0.4, 0.7], dtype=dtype)
    centers = torch.tensor(
        [[-0.8, 0.1, -0.2], [1.1, -0.2, 0.4]], dtype=dtype
    )
    return points, centers


def test_real_spherical_harmonics_are_orthonormal_monte_carlo():
    generator = torch.Generator().manual_seed(8)
    points = torch.randn(
        200000, 3, dtype=torch.float64, generator=generator
    )
    for angular in range(4):
        values = real_spherical_harmonics(angular, points)
        gram = 4.0 * torch.pi * values.mT @ values / points.shape[0]
        torch.testing.assert_close(
            gram,
            torch.eye(2 * angular + 1, dtype=torch.float64),
            atol=8e-3,
            rtol=8e-3,
        )


def test_factorized_q_and_transpose_are_adjoint():
    basis = _basis()
    points, centers = _points()
    generator = torch.Generator().manual_seed(14)
    grid = torch.randn(
        points.shape[0], dtype=torch.float64, generator=generator
    )
    auxiliary = torch.randn(
        basis.naux, dtype=torch.float64, generator=generator
    )
    projected = project_factorized_auxiliary(
        basis, points, centers, grid
    )
    reconstructed = reconstruct_factorized_auxiliary(
        basis, points, centers, auxiliary
    )
    torch.testing.assert_close(
        torch.dot(projected, auxiliary),
        torch.dot(grid, reconstructed),
        atol=2e-11,
        rtol=2e-11,
    )


def test_grouped_execution_matches_reference_shell_loop():
    basis = _basis()
    plan = compile_multipole_execution_plan(basis)
    points, centers = _points()
    generator = torch.Generator().manual_seed(37)
    grid = torch.randn(
        points.shape[0], dtype=torch.float64, generator=generator
    )
    auxiliary = torch.randn(
        basis.naux, dtype=torch.float64, generator=generator
    )
    torch.testing.assert_close(
        project_factorized_auxiliary(
            basis, points, centers, grid, plan
        ),
        project_factorized_auxiliary(basis, points, centers, grid),
        atol=3e-11,
        rtol=3e-11,
    )
    torch.testing.assert_close(
        reconstruct_factorized_auxiliary(
            basis, points, centers, auxiliary, plan
        ),
        reconstruct_factorized_auxiliary(
            basis, points, centers, auxiliary
        ),
        atol=3e-11,
        rtol=3e-11,
    )


def test_compact_correction_is_zero_outside_support():
    basis = _basis()
    shell = basis.shells[1]
    radius = torch.tensor(
        [shell.cutoff * 1.2, shell.cutoff * 2.0], dtype=torch.float64
    )
    points = torch.stack(
        (radius, torch.zeros_like(radius), torch.zeros_like(radius)), dim=1
    )
    centers = torch.zeros(2, 3, dtype=torch.float64)
    coefficients = torch.zeros(basis.naux, dtype=torch.float64)
    coefficients[shell.auxiliary_start : shell.auxiliary_stop] = 1.0
    potential = reconstruct_factorized_auxiliary(
        basis, points, centers, coefficients
    )
    harmonics = real_spherical_harmonics(shell.angular, points)
    expected = radius.pow(-(shell.angular + 1)) * torch.einsum(
        "a,am,gm->g",
        shell.moments,
        coefficients[
            shell.auxiliary_start : shell.auxiliary_stop
        ].reshape(shell.radial_channels, shell.angular_channels),
        harmonics,
    )
    torch.testing.assert_close(potential, expected, atol=2e-12, rtol=2e-12)


def test_factorized_rij_is_variational_and_geometry_differentiable():
    basis = _basis()
    points, centers = _points()
    points.requires_grad_(True)
    centers.requires_grad_(True)
    generator = torch.Generator().manual_seed(55)
    nao = 6
    ao = torch.randn(
        points.shape[0], nao, dtype=torch.float64, generator=generator
    )
    weights = torch.rand(
        points.shape[0], dtype=torch.float64, generator=generator
    )
    density = torch.randn(
        nao, nao, dtype=torch.float64, generator=generator
    )
    density = (0.5 * (density + density.mT)).requires_grad_(True)
    metric_factor = torch.randn(
        basis.naux,
        basis.naux,
        dtype=torch.float64,
        generator=generator,
    )
    metric = metric_factor @ metric_factor.mT + torch.eye(
        basis.naux, dtype=torch.float64
    )
    result = build_factorized_grid_rij(
        density,
        ao,
        points,
        centers,
        weights,
        basis,
        torch.linalg.cholesky(metric),
    )
    density_gradient, point_gradient, center_gradient = torch.autograd.grad(
        result.energy, (density, points, centers)
    )
    torch.testing.assert_close(
        density_gradient, result.coulomb, atol=2e-10, rtol=2e-10
    )
    assert torch.isfinite(point_gradient).all()
    assert torch.isfinite(center_gradient).all()


def test_pyscf_auxiliary_compiler_preserves_exact_ao_ordering():
    from pyscf import df, gto

    molecule = gto.M(
        atom="O 0 0 0; H 0 0 1.5; H 0 1.2 -0.3",
        basis="def2-svp",
        unit="Bohr",
        cart=False,
        verbose=0,
    )
    auxiliary = df.addons.make_auxmol(molecule, "def2-svp-jkfit")
    basis = compile_pyscf_auxiliary_multipoles(
        auxiliary,
        dtype=torch.float64,
        device="cpu",
        spacing=0.02,
        maximum_radius=12.0,
    )
    assert basis.naux == auxiliary.nao_nr()
    assert len(basis.shells) == auxiliary.nbas
    assert basis.shells[0].auxiliary_start == 0
    assert basis.shells[-1].auxiliary_stop == auxiliary.nao_nr()
