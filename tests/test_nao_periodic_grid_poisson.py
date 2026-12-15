from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from model.nao.periodic_grid_poisson import (
    NoAuxPeriodicGridElectrostatics,
    PeriodicCompactAODensityMap,
    PeriodicFFTPoisson,
    build_periodic_poisson_mesh,
)


def test_periodic_fft_is_positive_adjoint_and_range_split_exact():
    generator = torch.Generator().manual_seed(91)
    cell = torch.tensor(
        [[7.0, 0.2, 0.0], [0.0, 6.5, 0.1], [0.1, 0.0, 7.5]],
        dtype=torch.float64,
    )
    shape = (8, 9, 10)
    full_mesh = build_periodic_poisson_mesh(cell, shape)
    long_mesh = build_periodic_poisson_mesh(
        cell, shape, coulomb_part="long", omega=0.35
    )
    short_mesh = build_periodic_poisson_mesh(
        cell, shape, coulomb_part="short", omega=0.35
    )
    full = PeriodicFFTPoisson(full_mesh)
    long = PeriodicFFTPoisson(long_mesh)
    short = PeriodicFFTPoisson(short_mesh)
    x = torch.randn(math.prod(shape), generator=generator, dtype=torch.float64)
    y = torch.randn(math.prod(shape), generator=generator, dtype=torch.float64)
    x = x - x.mean()
    y = y - y.mean()
    gx = full.potential(x)
    gy = full.potential(y)
    torch.testing.assert_close(
        torch.dot(x, gy), torch.dot(gx, y), atol=2.0e-11, rtol=2.0e-12
    )
    assert float(torch.dot(x, gx)) >= -1.0e-11
    torch.testing.assert_close(
        gx,
        long.potential(x) + short.potential(x),
        atol=2.0e-11,
        rtol=2.0e-12,
    )
    constant = torch.ones_like(x)
    torch.testing.assert_close(
        full.potential(constant), torch.zeros_like(constant), atol=1.0e-13, rtol=0.0
    )


@pytest.mark.parametrize("want_gradient", [False, True])
def test_periodic_compact_gamma_ao_matches_pyscf(want_gradient: bool):
    pytest.importorskip("pyscf")
    from pyscf.pbc import gto

    from model.nao.compact import derive_shell_cutoffs
    from model.grids.ao import extract_basis

    cell = gto.Cell()
    cell.unit = "Bohr"
    cell.a = np.eye(3) * 10.0
    cell.atom = [["H", (2.0, 3.0, 4.0)]]
    cell.spin = 1
    cell.basis = "gth-szv"
    cell.pseudo = "gth-pbe"
    cell.precision = 1.0e-12
    cell.build()
    basis = extract_basis(cell, dtype=torch.float64)
    centers = torch.as_tensor(cell.atom_coords(), dtype=torch.float64)
    cutoffs, widths = derive_shell_cutoffs(
        basis, relative_amplitude=1.0e-10, maximum_radius=18.0
    )
    mesh = build_periodic_poisson_mesh(
        torch.as_tensor(cell.lattice_vectors(), dtype=torch.float64),
        (4, 4, 4),
    )
    density_map = PeriodicCompactAODensityMap(
        basis,
        centers,
        mesh,
        cutoffs,
        widths,
        coordinate_tile_points=mesh.point_count,
    )
    tile = density_map._tile(0, mesh.point_count, want_gradient=want_gradient)
    assert tile.plan.ao_indices.shape[0] == 1
    active = tile.plan.ao_mask[0]
    ordered_values = tile.plan.values[0, :, active]
    ordered_gradients = tile.plan.gradients[0, :, :, active]
    local_values = torch.empty_like(ordered_values)
    local_gradients = torch.empty_like(ordered_gradients)
    local_values[tile.plan.points[0]] = ordered_values
    local_gradients[tile.plan.points[0]] = ordered_gradients
    values = torch.empty_like(local_values)
    gradients = torch.empty_like(local_gradients)
    values[tile.global_points] = local_values
    gradients[tile.global_points] = local_gradients
    reference = cell.pbc_eval_gto(
        "GTOval_sph_deriv1" if want_gradient else "GTOval_sph",
        mesh.coordinates.detach().cpu().numpy(),
    )
    np.testing.assert_allclose(
        values.detach().cpu().numpy(),
        reference[0] if want_gradient else reference,
        atol=3.0e-10,
        rtol=3.0e-9,
    )
    if want_gradient:
        np.testing.assert_allclose(
            gradients.detach().cpu().numpy(),
            reference[1:4].transpose(1, 0, 2),
            atol=3.0e-10,
            rtol=3.0e-9,
        )


def test_periodic_ao_density_adjoint_energy_and_stationary_force():
    pytest.importorskip("pyscf")
    from pyscf.pbc import gto

    from model.nao.compact import derive_shell_cutoffs
    from model.grids.ao import extract_basis

    cell = gto.Cell()
    cell.unit = "Bohr"
    cell.a = np.eye(3) * 9.0
    cell.atom = [["He", (2.1, 3.2, 4.3)]]
    cell.basis = "gth-szv"
    cell.pseudo = "gth-pbe"
    cell.precision = 1.0e-12
    cell.build()
    basis = extract_basis(cell, dtype=torch.float64)
    centers = torch.as_tensor(
        cell.atom_coords(), dtype=torch.float64
    ).requires_grad_(True)
    cutoffs, widths = derive_shell_cutoffs(
        basis, relative_amplitude=1.0e-9, maximum_radius=18.0
    )
    mesh = build_periodic_poisson_mesh(
        torch.as_tensor(cell.lattice_vectors(), dtype=torch.float64),
        (6, 6, 6),
    )
    density_map = PeriodicCompactAODensityMap(
        basis,
        centers,
        mesh,
        cutoffs,
        widths,
        coordinate_tile_points=37,
    )
    functional = NoAuxPeriodicGridElectrostatics(density_map, mesh)
    generator = torch.Generator().manual_seed(31)
    factor = torch.randn(basis.nao, 2, generator=generator, dtype=torch.float64)
    density = (factor @ factor.T).requires_grad_(True)
    energy, fock = functional.energy_fock(density)
    (density_gradient,) = torch.autograd.grad(energy, density, retain_graph=True)
    torch.testing.assert_close(
        density_gradient, fock, atol=2.0e-10, rtol=2.0e-10
    )

    point_test = torch.randn(
        mesh.point_count, generator=generator, dtype=torch.float64
    )
    rho = density_map.density(density.detach())
    rho_with_gradient, rho_gradient = density_map.density_and_gradient(
        density.detach()
    )
    torch.testing.assert_close(
        rho_with_gradient, rho, atol=2.0e-11, rtol=2.0e-10
    )
    ao = torch.as_tensor(
        cell.pbc_eval_gto(
            "GTOval_sph_deriv1", mesh.coordinates.detach().cpu().numpy()
        ),
        dtype=torch.float64,
    )
    reference_gradient = 2.0 * torch.einsum(
        "mn,qm,xqn->qx", density.detach(), ao[0], ao[1:4]
    )
    torch.testing.assert_close(
        rho_gradient, reference_gradient, atol=3.0e-9, rtol=3.0e-8
    )
    second_density = 0.37 * density.detach()
    grouped_density = torch.stack((density.detach(), second_density)).requires_grad_(
        True
    )
    grouped_rho, grouped_gradient = density_map.density_and_gradient_groups(
        grouped_density
    )
    independent = [
        density_map.density_and_gradient(row) for row in grouped_density.unbind()
    ]
    torch.testing.assert_close(
        grouped_rho,
        torch.stack([row[0] for row in independent]),
        atol=2.0e-11,
        rtol=2.0e-10,
    )
    torch.testing.assert_close(
        grouped_gradient,
        torch.stack([row[1] for row in independent]),
        atol=2.0e-11,
        rtol=2.0e-10,
    )
    grouped_bar = torch.autograd.grad(
        grouped_rho.square().sum() + grouped_gradient.square().sum(),
        grouped_density,
    )[0]
    independent_bar = torch.autograd.grad(
        sum(
            row[0].square().sum() + row[1].square().sum()
            for row in independent
        ),
        grouped_density,
    )[0]
    torch.testing.assert_close(
        grouped_bar, independent_bar, atol=3.0e-10, rtol=3.0e-10
    )
    tiled_rho = torch.empty_like(rho)
    tiled_gradient = torch.empty_like(rho_gradient)
    for points, rho_tile, gradient_tile in density_map.density_and_gradient_tiles(
        density.detach()
    ):
        tiled_rho.index_copy_(0, points, rho_tile)
        tiled_gradient.index_copy_(0, points, gradient_tile)
    torch.testing.assert_close(
        tiled_rho, rho_with_gradient, atol=2.0e-11, rtol=2.0e-10
    )
    torch.testing.assert_close(
        tiled_gradient, rho_gradient, atol=2.0e-11, rtol=2.0e-10
    )
    adjoint = density_map.adjoint(point_test)
    torch.testing.assert_close(
        torch.dot(rho, point_test),
        torch.sum(density.detach() * adjoint),
        atol=2.0e-10,
        rtol=2.0e-10,
    )

    # Analytic stationary-force path versus the ordinary exact autograd
    # authority for the same selected discrete functional (not finite diff).
    authority_energy, _ = functional.energy_fock(density.detach())
    (center_gradient,) = torch.autograd.grad(authority_energy, centers)
    authority_force = -center_gradient
    streamed_force = functional.stationary_force(density.detach())
    torch.testing.assert_close(
        streamed_force, authority_force, atol=2.0e-9, rtol=2.0e-8
    )


def test_periodic_ao_adjoint_uses_width_bucket_leaf_payloads():
    """The bounded-memory bucket root contains shapes, not AO values."""

    pytest.importorskip("pyscf")
    from pyscf.pbc import gto

    from model.grids.ao import extract_basis

    cell = gto.Cell()
    cell.unit = "Bohr"
    cell.a = np.eye(3) * 9.0
    cell.atom = [["He", (2.0, 2.0, 2.0)], ["He", (6.0, 6.0, 6.0)]]
    cell.basis = "gth-szv"
    cell.pseudo = "gth-pbe"
    cell.precision = 1.0e-10
    cell.build()
    basis = extract_basis(cell, dtype=torch.float64)
    centers = torch.as_tensor(cell.atom_coords(), dtype=torch.float64)
    cutoffs = torch.full((len(basis.shells),), 3.0, dtype=torch.float64)
    widths = torch.full_like(cutoffs, 0.3)
    mesh = build_periodic_poisson_mesh(
        torch.as_tensor(cell.lattice_vectors(), dtype=torch.float64),
        (6, 6, 6),
    )
    density_map = PeriodicCompactAODensityMap(
        basis,
        centers,
        mesh,
        cutoffs,
        widths,
        coordinate_tile_points=37,
        contraction_tile_points=8,
    )
    assert any(
        density_map._tile(start, stop, want_gradient=False).plan.density_buckets
        for start, stop in density_map._ranges()
    )
    generator = torch.Generator().manual_seed(712)
    density = torch.randn(
        basis.nao, basis.nao, generator=generator, dtype=torch.float64
    )
    density = 0.5 * (density + density.mT)
    coefficients = torch.randn(
        mesh.point_count, generator=generator, dtype=torch.float64
    )
    point_density = density_map.density(density)
    adjoint = density_map.adjoint(coefficients)
    torch.testing.assert_close(
        torch.dot(point_density, coefficients),
        torch.sum(density * adjoint),
        atol=2.0e-10,
        rtol=2.0e-10,
    )
