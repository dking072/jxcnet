"""Variational RI-J assembled from sparse-grid density contractions."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class GridContractedRIJResult:
    energy: torch.Tensor
    coulomb: torch.Tensor
    density: torch.Tensor
    auxiliary_rhs: torch.Tensor
    auxiliary_coefficients: torch.Tensor
    hartree_potential: torch.Tensor


def grid_density(
    ao_values: torch.Tensor,
    density_matrix: torch.Tensor,
) -> torch.Tensor:
    """Contract an AO density matrix onto grid points."""

    if ao_values.ndim != 2:
        raise ValueError("ao_values must have shape (points, ao)")
    if density_matrix.shape != (ao_values.shape[1],) * 2:
        raise ValueError("density matrix and AO dimensions disagree")
    symmetric = 0.5 * (density_matrix + density_matrix.mT)
    return torch.einsum("gm,mn,gn->g", ao_values, symmetric, ao_values)


def project_density_to_auxiliary(
    density: torch.Tensor,
    auxiliary_coulomb_potential: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Return ``b_P = integral n(r) v_P(r) dr``."""

    if auxiliary_coulomb_potential.shape[0] != density.shape[0]:
        raise ValueError("density and auxiliary grid dimensions disagree")
    if weights.shape != density.shape:
        raise ValueError("weights must have one entry per grid point")
    return auxiliary_coulomb_potential.mT @ (weights * density)


def solve_auxiliary_metric(
    metric_cholesky: torch.Tensor,
    rhs: torch.Tensor,
) -> torch.Tensor:
    """Solve the positive-definite Coulomb metric from its Cholesky factor."""

    intermediate = torch.linalg.solve_triangular(
        metric_cholesky,
        rhs[:, None],
        upper=False,
    )
    return torch.linalg.solve_triangular(
        metric_cholesky.mT,
        intermediate,
        upper=True,
    )[:, 0]


def auxiliary_hartree_potential(
    auxiliary_coulomb_potential: torch.Tensor,
    coefficients: torch.Tensor,
) -> torch.Tensor:
    return auxiliary_coulomb_potential @ coefficients


def backproject_hartree_matrix(
    ao_values: torch.Tensor,
    hartree_potential: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Backproject a local Hartree potential into the AO basis."""

    weighted = ao_values * (weights * hartree_potential)[:, None]
    coulomb = ao_values.mT @ weighted
    return 0.5 * (coulomb + coulomb.mT)


def build_grid_contracted_rij(
    density_matrix: torch.Tensor,
    ao_values: torch.Tensor,
    auxiliary_coulomb_potential: torch.Tensor,
    weights: torch.Tensor,
    metric_cholesky: torch.Tensor,
) -> GridContractedRIJResult:
    """Evaluate the complete variational sparse-grid RI-J chain."""

    density = grid_density(ao_values, density_matrix)
    rhs = project_density_to_auxiliary(
        density, auxiliary_coulomb_potential, weights
    )
    coefficients = solve_auxiliary_metric(metric_cholesky, rhs)
    potential = auxiliary_hartree_potential(
        auxiliary_coulomb_potential, coefficients
    )
    coulomb = backproject_hartree_matrix(
        ao_values, potential, weights
    )
    energy = 0.5 * torch.dot(rhs, coefficients)
    return GridContractedRIJResult(
        energy=energy,
        coulomb=coulomb,
        density=density,
        auxiliary_rhs=rhs,
        auxiliary_coefficients=coefficients,
        hartree_potential=potential,
    )
