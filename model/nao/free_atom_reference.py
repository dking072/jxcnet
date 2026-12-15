"""Spherical atomic-DFT preprocessing for the FHI-aims Hartree solver."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import types

import numpy as np
import torch
from pyscf import dft, gto
from pyscf.data import elements
from pyscf.scf.atom_hf import AtomSphAverageRHF

from model.nao.aims_hartree import (
    FreeAtomRadialTable,
    dense_radial_mesh,
)

__all__ = [
    "build_pyscf_free_atom_table",
    "build_pyscf_free_atom_tables",
    "build_pyscf_pbc_pseudo_free_atom_table",
    "build_pyscf_pbc_pseudo_free_atom_tables",
    "sphericalize_one_center_density_matrix",
]


class _AtomSphAverageRKS(dft.rks.RKS):
    """RKS potential with PySCF's spherical fractional occupations."""

    eig = AtomSphAverageRHF.eig
    get_occ = AtomSphAverageRHF.get_occ
    get_grad = AtomSphAverageRHF.get_grad
    check_sanity = AtomSphAverageRHF.check_sanity

    def __init__(self, molecule, xc: str) -> None:
        super().__init__(molecule, xc=xc)
        self.atomic_configuration = elements.NRSRHF_CONFIGURATION


def _atomic_symbol(atomic_number: int) -> str:
    if not 0 < int(atomic_number) < len(elements.ELEMENTS):
        raise ValueError(f"invalid atomic number {atomic_number}")
    return elements.ELEMENTS[int(atomic_number)]


def build_pyscf_free_atom_table(
    atomic_number: int,
    *,
    basis: str = "def2-svp",
    xc: str = "pbe",
    radial_points: int = 2048,
    maximum_radius_bohr: float = 30.0,
    grid_level: int = 7,
    convergence_tolerance: float = 1.0e-12,
    dtype: torch.dtype = torch.float64,
    configuration: Sequence[int] | None = None,
) -> FreeAtomRadialTable:
    """Run one neutral spherical atom and tabulate ``n_free`` and ``v_H``.

    The density is evaluated from the converged fractional-occupation AO
    density matrix.  A final scalar renormalization enforces the exact atomic
    electron count on the stored radial mesh.  ``configuration`` optionally
    replaces PySCF's spherical-RHF ground configuration (``NRSRHF``) of this
    element by explicit electron counts per angular momentum ``[s, p, d, f]``
    (e.g. ``[8, 12, 6, 0]`` for Fe 4s2 3d6); the open shells are still
    averaged spherically with fractional occupations.
    """

    number = int(atomic_number)
    symbol = _atomic_symbol(number)
    molecule = gto.M(
        atom=[(symbol, (0.0, 0.0, 0.0))],
        unit="Bohr",
        basis=basis,
        charge=0,
        spin=number % 2,
        cart=False,
        verbose=0,
    )
    mean_field = _AtomSphAverageRKS(molecule, xc=xc)
    if configuration is not None:
        counts = [int(v) for v in configuration]
        if len(counts) != 4 or sum(counts) != number:
            raise ValueError(f"configuration {counts} must give [s, p, d, f] counts summing to Z={number}")
        table = [list(row) for row in elements.NRSRHF_CONFIGURATION]
        table[number] = counts
        mean_field.atomic_configuration = table
    mean_field.grids.level = int(grid_level)
    mean_field.grids.alignment = 1
    mean_field.conv_tol = float(convergence_tolerance)
    mean_field.conv_tol_grad = max(float(convergence_tolerance) ** 0.5, 1.0e-8)
    mean_field.max_cycle = 200
    mean_field.verbose = 0
    mean_field.kernel()
    if not mean_field.converged:
        raise RuntimeError(f"spherical atomic DFT did not converge for {symbol}")
    radius = dense_radial_mesh(
        radial_points,
        maximum_radius_bohr,
        dtype=dtype,
        device="cpu",
    )
    coordinates = np.zeros((radial_points, 3), dtype=np.float64)
    coordinates[:, 2] = radius.numpy()
    ao = dft.numint.eval_ao(molecule, coordinates, deriv=0)
    density_matrix = np.asarray(mean_field.make_rdm1())
    density = np.einsum("gi,ij,gj->g", ao, density_matrix, ao, optimize=True)
    density = torch.as_tensor(density, dtype=dtype)
    radial_integrand = 4.0 * torch.pi * radius.square() * density
    integrated = torch.trapezoid(radial_integrand, radius)
    if not bool(torch.isfinite(integrated)) or float(integrated) <= 0.0:
        raise RuntimeError(f"invalid free-atom radial density for {symbol}")
    normalization = float(molecule.nelectron) / float(integrated)
    density = density * normalization
    # Preserve the converged AO density matrix itself.  Its electron count is
    # exact in the AO-overlap metric; only the separately tabulated radial
    # density needs the tiny numerical quadrature renormalization above.
    density_matrix = torch.as_tensor(density_matrix, dtype=dtype)
    return FreeAtomRadialTable.from_density(
        number,
        float(molecule.nelectron),
        radius,
        density,
        density_matrix,
    )


def build_pyscf_free_atom_tables(
    atomic_numbers: Iterable[int],
    **kwargs,
) -> dict[int, FreeAtomRadialTable]:
    return {
        int(number): build_pyscf_free_atom_table(int(number), **kwargs)
        for number in sorted(set(int(value) for value in atomic_numbers))
    }


def sphericalize_one_center_density_matrix(
    molecule,
    density_matrix: np.ndarray,
) -> np.ndarray:
    """Project a one-centre AO density onto its rotational scalar part.

    Shell pairs of different angular momentum are removed.  For equal
    angular momentum, every magnetic-component block is replaced by its
    trace average.  Radial/zeta mixing is retained exactly.  The operation is
    useful for pseudopotential atoms in a finite periodic box, where a cubic
    FFT mesh can otherwise leave tiny orientation-dependent components in an
    otherwise spherical ensemble calculation.
    """

    density = np.asarray(density_matrix, dtype=np.float64)
    ao_locations = np.asarray(molecule.ao_loc_nr(), dtype=np.int64)
    ao_count = int(ao_locations[-1])
    if density.shape != (ao_count, ao_count):
        raise ValueError(
            f"one-centre density has shape {density.shape}, expected "
            f"{(ao_count, ao_count)}"
        )
    output = np.zeros_like(density)
    for left in range(int(molecule.nbas)):
        left_degree = int(molecule.bas_angular(left))
        left_contractions = int(molecule.bas_nctr(left))
        components = 2 * left_degree + 1
        left_slice = slice(int(ao_locations[left]), int(ao_locations[left + 1]))
        for right in range(int(molecule.nbas)):
            if int(molecule.bas_angular(right)) != left_degree:
                continue
            right_contractions = int(molecule.bas_nctr(right))
            right_slice = slice(
                int(ao_locations[right]), int(ao_locations[right + 1])
            )
            block = density[left_slice, right_slice].reshape(
                left_contractions,
                components,
                right_contractions,
                components,
            )
            radial = np.einsum("ambm->ab", block, optimize=True) / components
            scalar = np.einsum(
                "ab,mn->ambn",
                radial,
                np.eye(components, dtype=np.float64),
                optimize=True,
            )
            output[left_slice, right_slice] = scalar.reshape(
                left_contractions * components,
                right_contractions * components,
            )
    return 0.5 * (output + output.T)


def build_pyscf_pbc_pseudo_free_atom_table(
    atomic_number: int,
    *,
    pseudo_path: str,
    occupations: Sequence[float],
    basis: str = "gth-tzv2p",
    xc: str = "revpbe",
    cell_length_bohr: float = 18.0,
    mesh: Sequence[int] = (81, 81, 81),
    radial_points: int = 2048,
    maximum_radius_bohr: float = 8.0,
    convergence_tolerance: float = 1.0e-10,
    dtype: torch.dtype = torch.float64,
) -> FreeAtomRadialTable:
    """Build a spherical valence-only atom for a GTH periodic basis.

    ``occupations`` declares the scalar ensemble occupations in ascending
    orbital-energy order.  For example, the GTH-revPBE-q6 oxygen reference
    uses ``(2, 4/3, 4/3, 4/3)``.  Equal occupation of the three p orbitals is
    the periodic pseudopotential analogue of the spherical fractional-
    occupation atom used by :func:`build_pyscf_free_atom_table`.
    """

    from pyscf.pbc import dft as pbc_dft
    from pyscf.pbc import gto as pbc_gto

    number = int(atomic_number)
    symbol = _atomic_symbol(number)
    if cell_length_bohr <= 2.0 * maximum_radius_bohr:
        raise ValueError("pseudo free-atom cell must exceed twice the radial support")
    mesh_shape = tuple(int(value) for value in mesh)
    if len(mesh_shape) != 3 or any(value < 8 for value in mesh_shape):
        raise ValueError("pseudo free-atom mesh must contain three dimensions >= 8")
    pseudo = pbc_gto.pseudo.load(str(pseudo_path), symbol)
    cell = pbc_gto.Cell()
    cell.unit = "Bohr"
    centre = 0.5 * float(cell_length_bohr)
    cell.atom = [(symbol, (centre, centre, centre))]
    cell.a = np.eye(3) * float(cell_length_bohr)
    cell.basis = {symbol: basis}
    cell.pseudo = {symbol: pseudo}
    cell.spin = int(round(float(sum(occupations)))) % 2
    cell.precision = max(float(convergence_tolerance), 1.0e-10)
    cell.mesh = np.asarray(mesh_shape, dtype=np.int32)
    cell.verbose = 0
    cell.build()
    requested_electrons = float(sum(float(value) for value in occupations))
    if abs(requested_electrons - float(cell.nelectron)) > 1.0e-10:
        raise ValueError(
            f"declared occupations contain {requested_electrons:g} electrons, "
            f"but {symbol} GTH atom has {cell.nelectron}"
        )

    mean_field = (
        pbc_dft.UKS(cell).multigrid_numint()
        if cell.spin
        else pbc_dft.RKS(cell).multigrid_numint()
    )
    mean_field.xc = xc
    mean_field.conv_tol = float(convergence_tolerance)
    mean_field.conv_tol_grad = max(float(convergence_tolerance) ** 0.5, 1.0e-8)
    mean_field.max_cycle = 200
    mean_field.verbose = 0

    occupation_values = np.asarray(tuple(float(value) for value in occupations))

    def get_occ(self, mo_energy=None, mo_coeff=None):
        energy = np.asarray(self.mo_energy if mo_energy is None else mo_energy)
        if occupation_values.size > energy.size:
            raise ValueError("atomic occupation list exceeds the orbital count")
        result = np.zeros_like(energy)
        order = np.argsort(energy)
        result[order[: occupation_values.size]] = occupation_values
        return result

    # The unrestricted odd-electron path already has the uniquely requested
    # H-q1 occupation.  Even-electron open shells use the explicit scalar
    # ensemble above (not an orientation-breaking unrestricted determinant).
    if not cell.spin:
        mean_field.get_occ = types.MethodType(get_occ, mean_field)
    mean_field.kernel()
    if not mean_field.converged:
        raise RuntimeError(f"periodic spherical atomic DFT did not converge for {symbol}")
    density_matrix = np.asarray(mean_field.make_rdm1(), dtype=np.float64)
    if density_matrix.ndim == 3:
        density_matrix = density_matrix.sum(axis=0)
    density_matrix = sphericalize_one_center_density_matrix(cell, density_matrix)
    overlap = np.asarray(mean_field.get_ovlp(), dtype=np.float64)
    overlap_count = float(np.einsum("ij,ji->", density_matrix, overlap, optimize=True))
    if not np.isfinite(overlap_count) or overlap_count <= 0.0:
        raise RuntimeError(f"invalid periodic free-atom AO density for {symbol}")
    density_matrix *= float(cell.nelectron) / overlap_count

    radius = dense_radial_mesh(
        radial_points,
        maximum_radius_bohr,
        dtype=dtype,
        device="cpu",
    )
    coordinates = np.zeros((radial_points, 3), dtype=np.float64)
    coordinates[:, 0] = centre
    coordinates[:, 1] = centre
    coordinates[:, 2] = centre + radius.numpy()
    ao = np.asarray(
        cell.pbc_eval_gto("GTOval_sph", coordinates, kpt=np.zeros(3))
    ).real
    density = np.einsum(
        "gi,ij,gj->g", ao, density_matrix, ao, optimize=True
    )
    density = torch.as_tensor(density, dtype=dtype)
    integrated = torch.trapezoid(
        4.0 * torch.pi * radius.square() * density, radius
    )
    if not bool(torch.isfinite(integrated)) or float(integrated) <= 0.0:
        raise RuntimeError(f"invalid periodic radial density for {symbol}")
    density = density * (float(cell.nelectron) / float(integrated))
    return FreeAtomRadialTable.from_density(
        number,
        float(cell.nelectron),
        radius,
        density,
        torch.as_tensor(density_matrix, dtype=dtype),
    )


def build_pyscf_pbc_pseudo_free_atom_tables(
    atomic_numbers: Iterable[int],
    *,
    occupations: Mapping[int, Sequence[float]],
    **kwargs,
) -> dict[int, FreeAtomRadialTable]:
    """Build several periodic pseudopotential free-atom references."""

    numbers = sorted(set(int(value) for value in atomic_numbers))
    missing = [number for number in numbers if number not in occupations]
    if missing:
        raise ValueError(f"missing spherical occupations for Z={missing[0]}")
    return {
        number: build_pyscf_pbc_pseudo_free_atom_table(
            number,
            occupations=occupations[number],
            **kwargs,
        )
        for number in numbers
    }


