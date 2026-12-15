"""Matched scalar/operator target decomposition for the PBE control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "PBEClosedShellTargets",
    "orthogonal_operator",
    "pbe_closed_shell_targets",
    "symmetric_power",
]


def symmetric_power(matrix: np.ndarray, power: float) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    values, vectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    if values[0] <= 0:
        raise ValueError("overlap matrix is not positive definite")
    return (vectors * values**power) @ vectors.T


def orthogonal_operator(operator: np.ndarray, overlap: np.ndarray) -> np.ndarray:
    inverse_half = symmetric_power(overlap, -0.5)
    return inverse_half @ operator @ inverse_half


@dataclass(frozen=True)
class PBEClosedShellTargets:
    energy_total: float
    energy_xc: float
    energy_known: float
    energy_reconstruction_error: float
    overlap: np.ndarray
    hcore: np.ndarray
    coulomb: np.ndarray
    p_alpha: np.ndarray
    p_beta: np.ndarray
    d_alpha: np.ndarray
    d_beta: np.ndarray
    fock: np.ndarray
    v_xc_alpha: np.ndarray
    v_xc_beta: np.ndarray
    fock_reconstruction_error: float


def pbe_closed_shell_targets(mean_field: Any) -> PBEClosedShellTargets:
    """Extract one internally matched PBE energy/operator decomposition.

    The numerical integration call uses the converged RKS object's own grid and
    NumInt implementation.  Using ``nr_uks`` at half-spin densities also makes
    the derivative convention consumed by the spin-resolved Torch models
    explicit.
    """

    molecule = mean_field.mol
    total_density = np.asarray(mean_field.make_rdm1(), dtype=np.float64)
    p_alpha = 0.5 * total_density
    p_beta = 0.5 * total_density
    overlap = np.asarray(mean_field.get_ovlp(), dtype=np.float64)
    hcore = np.asarray(mean_field.get_hcore(), dtype=np.float64)
    coulomb = np.asarray(mean_field.get_j(molecule, total_density), dtype=np.float64)
    _, energy_xc, v_xc = mean_field._numint.nr_uks(
        molecule,
        mean_field.grids,
        mean_field.xc,
        np.stack((p_alpha, p_beta)),
        hermi=1,
        max_memory=mean_field.max_memory,
    )
    v_xc = np.asarray(v_xc, dtype=np.float64)
    fock = np.asarray(mean_field.get_fock(dm=total_density), dtype=np.float64)
    reconstructed_fock = hcore + coulomb + v_xc[0]
    nuclear = float(molecule.energy_nuc())
    one_electron = float(np.einsum("ij,ji->", total_density, hcore))
    hartree = 0.5 * float(np.einsum("ij,ji->", total_density, coulomb))
    energy_known = one_electron + hartree + nuclear
    energy_total = float(mean_field.e_tot)
    s_half = symmetric_power(overlap, 0.5)
    return PBEClosedShellTargets(
        energy_total=energy_total,
        energy_xc=float(energy_xc),
        energy_known=energy_known,
        energy_reconstruction_error=energy_known + float(energy_xc) - energy_total,
        overlap=overlap,
        hcore=hcore,
        coulomb=coulomb,
        p_alpha=p_alpha,
        p_beta=p_beta,
        d_alpha=s_half @ p_alpha @ s_half,
        d_beta=s_half @ p_beta @ s_half,
        fock=fock,
        v_xc_alpha=v_xc[0],
        v_xc_beta=v_xc[1],
        fock_reconstruction_error=float(
            np.max(np.abs(reconstructed_fock - fock))
        ),
    )
