"""Electronic residuals of the self-consistent-field solver."""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = [
    "SCFResidual",
    "commutator_residual",
    "occupied_virtual_residual",
    "orthonormal_fock_density",
]


@dataclass(frozen=True)
class SCFResidual:
    """Residual scalar plus its orthonormal AO matrix representation."""

    rms: torch.Tensor
    matrix: torch.Tensor


def orthonormal_fock_density(
    fock: torch.Tensor,
    density: torch.Tensor,
    overlap: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transform an AO Fock/density pair with ``S=L L^T``.

    The returned matrices are ``L^-1 F L^-T`` and ``L^T P L``.  This avoids
    an overlap eigendecomposition and supports arbitrary leading batches.
    """

    cholesky = torch.linalg.cholesky(
        0.5 * (overlap + overlap.transpose(-1, -2).conj())
    )
    left = torch.linalg.solve_triangular(
        cholesky, fock, upper=False
    )
    orthonormal_fock = torch.linalg.solve_triangular(
        cholesky,
        left.transpose(-1, -2).conj(),
        upper=False,
    ).transpose(-1, -2).conj()
    orthonormal_fock = 0.5 * (
        orthonormal_fock
        + orthonormal_fock.transpose(-1, -2).conj()
    )
    orthonormal_density = (
        cholesky.transpose(-1, -2).conj()
        @ density
        @ cholesky
    )
    orthonormal_density = 0.5 * (
        orthonormal_density
        + orthonormal_density.transpose(-1, -2).conj()
    )
    return orthonormal_fock, orthonormal_density


def commutator_residual(
    fock: torch.Tensor,
    density: torch.Tensor,
    overlap: torch.Tensor,
    *,
    nocc: int,
) -> SCFResidual:
    """Return the AO-commutator residual normalized to OV RMS.

    For an idempotent restricted density ``D=2 Pi``,

    ``||[F,D]||_F^2 = 8 ||F_ov||_F^2``.

    The normalization below therefore agrees exactly with the
    occupied--virtual RMS while remaining valid for damped, non-idempotent
    intermediate densities.
    """

    orbitals = fock.shape[-1]
    nvirt = orbitals - int(nocc)
    if nocc <= 0 or nvirt <= 0:
        raise ValueError("SCF residual needs occupied and virtual spaces")
    orthonormal_fock, orthonormal_density = orthonormal_fock_density(
        fock, density, overlap
    )
    residual = (
        orthonormal_fock @ orthonormal_density
        - orthonormal_density @ orthonormal_fock
    )
    rms = torch.sqrt(
        residual.abs().square().sum(dim=(-2, -1))
        / float(8 * nocc * nvirt)
    )
    return SCFResidual(rms=rms, matrix=residual)


def occupied_virtual_residual(
    fock: torch.Tensor,
    occupied: torch.Tensor,
    virtual: torch.Tensor,
) -> SCFResidual:
    """Return the paper's plain occupied--virtual Fock RMS."""

    block = (
        occupied.transpose(-1, -2).conj() @ fock @ virtual
    )
    return SCFResidual(
        rms=block.abs().square().mean(dim=(-2, -1)).sqrt(),
        matrix=block,
    )
