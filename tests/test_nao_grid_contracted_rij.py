from __future__ import annotations

import torch

from model.nao.grid_contracted_rij import build_grid_contracted_rij, grid_density


def _fixture():
    generator = torch.Generator().manual_seed(31)
    points, nao, auxiliary = 41, 7, 11
    ao = torch.randn(
        points, nao, dtype=torch.float64, generator=generator
    )
    potential = torch.randn(
        points, auxiliary, dtype=torch.float64, generator=generator
    )
    weights = torch.rand(
        points, dtype=torch.float64, generator=generator
    )
    density = torch.randn(
        nao, nao, dtype=torch.float64, generator=generator
    )
    density = 0.5 * (density + density.mT)
    factor = torch.randn(
        auxiliary, auxiliary, dtype=torch.float64, generator=generator
    )
    metric = factor @ factor.mT + torch.eye(
        auxiliary, dtype=torch.float64
    )
    cholesky = torch.linalg.cholesky(metric)
    return density, ao, potential, weights, metric, cholesky


def test_grid_contracted_rij_matches_declared_variational_equations():
    density, ao, potential, weights, metric, cholesky = _fixture()
    result = build_grid_contracted_rij(
        density, ao, potential, weights, cholesky
    )
    expected_density = torch.einsum(
        "gm,mn,gn->g", ao, density, ao
    )
    rhs = potential.mT @ (weights * expected_density)
    coefficients = torch.linalg.solve(metric, rhs)
    hartree = potential @ coefficients
    coulomb = ao.mT @ (ao * (weights * hartree)[:, None])
    torch.testing.assert_close(result.density, expected_density)
    torch.testing.assert_close(result.auxiliary_rhs, rhs)
    torch.testing.assert_close(result.auxiliary_coefficients, coefficients)
    torch.testing.assert_close(result.hartree_potential, hartree)
    torch.testing.assert_close(result.coulomb, coulomb)
    torch.testing.assert_close(
        result.energy, 0.5 * torch.dot(rhs, coefficients)
    )


def test_grid_contracted_rij_energy_derivative_is_coulomb_matrix():
    density, ao, potential, weights, _metric, cholesky = _fixture()
    density.requires_grad_(True)
    result = build_grid_contracted_rij(
        density, ao, potential, weights, cholesky
    )
    derivative = torch.autograd.grad(result.energy, density)[0]
    torch.testing.assert_close(derivative, result.coulomb)


def test_grid_density_uses_symmetric_density_convention():
    density, ao, _potential, _weights, _metric, _cholesky = _fixture()
    antisymmetric = torch.randn_like(density)
    antisymmetric = antisymmetric - antisymmetric.mT
    torch.testing.assert_close(
        grid_density(ao, density + antisymmetric),
        grid_density(ao, density),
    )
