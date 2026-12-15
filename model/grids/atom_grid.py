"""Atom-centered grid: fixed per-element offsets + raw quadrature weights.

The radial scheme (Treutler-Ahlrichs), angular Lebedev sets, and nwchem pruning
are taken verbatim from PySCF's ``gen_atomic_grids`` so the quadrature matches the
reference PBE calculation exactly. These per-element offsets and weights are
geometry-INDEPENDENT constants; the geometry-dependent Becke partition (which
moves with the nuclei and carries the grid-response force) is reimplemented in
torch in ``becke.py`` and validated against PySCF's ``get_partition``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

__all__ = [
    "AtomicGrid",
    "build_atomic_grid",
    "cap_angular_orbits",
    "bragg_a_matrix",
]


@dataclass
class AtomicGrid:
    offsets: torch.Tensor  # (ngrid, 3) grid point offset from its parent atom (Bohr)
    atom_weights: torch.Tensor  # (ngrid,) raw atomic quadrature weight (pre-partition)
    parent: torch.Tensor  # (ngrid,) long, parent atom index of each grid point


def cap_angular_orbits(coords, weights, angular_cap: int):
    """Cap each radial shell with one complete Lebedev orbit.

    Existing low-cardinality shells are retained verbatim. Larger angular
    shells are replaced by a rotationally symmetric PySCF Lebedev orbit while
    preserving that radial shell's total volume weight exactly.
    """
    from pyscf.dft import gen_grid

    if angular_cap <= 0:
        raise ValueError("angular_cap must be positive")
    angular = np.asarray(gen_grid.MakeAngularGrid(angular_cap))
    directions = angular[:, :3]
    angular_weights = angular[:, 3]
    angular_weights = angular_weights / angular_weights.sum()
    radii = np.linalg.norm(coords, axis=1)
    # Atomic-grid radii are repeated exactly within a generated shell. Rounding
    # only supplies a stable grouping key across NumPy/PySCF versions.
    keys = np.round(radii, decimals=13)
    capped_coords = []
    capped_weights = []
    for key in np.unique(keys):
        indices = np.flatnonzero(keys == key)
        if len(indices) <= len(angular_weights):
            capped_coords.append(coords[indices])
            capped_weights.append(weights[indices])
            continue
        radius = float(radii[indices].mean())
        shell_weight = float(weights[indices].sum())
        capped_coords.append(radius * directions)
        capped_weights.append(shell_weight * angular_weights)
    return np.vstack(capped_coords), np.hstack(capped_weights)


def build_atomic_grid(
    mol,
    level: int = 4,
    dtype=torch.float64,
    device="cpu",
    *,
    angular_cap: int | None = None,
) -> AtomicGrid:
    """Concatenated per-atom offsets/weights using PySCF's atomic grids (matches
    the Grids defaults: Treutler radial, nwchem pruning)."""
    from pyscf.dft import gen_grid, radi

    atom_grids_tab = gen_grid.gen_atomic_grids(
        mol, level=level, radi_method=radi.treutler, prune=gen_grid.nwchem_prune
    )
    offs, wts, par = [], [], []
    for ia in range(mol.natm):
        symb = mol.atom_symbol(ia)
        coords, vol = atom_grids_tab[symb]
        if angular_cap is not None:
            coords, vol = cap_angular_orbits(
                coords, vol, angular_cap
            )
        offs.append(coords)
        wts.append(vol)
        par.append(np.full(len(vol), ia, dtype=np.int64))
    return AtomicGrid(
        offsets=torch.as_tensor(np.vstack(offs), dtype=dtype, device=device),
        atom_weights=torch.as_tensor(np.hstack(wts), dtype=dtype, device=device),
        parent=torch.as_tensor(np.hstack(par), dtype=torch.long, device=device),
    )


def bragg_a_matrix(numbers, dtype=torch.float64, device="cpu") -> torch.Tensor:
    """Treutler size-adjustment matrix a[i,j].

    a[i,j] = clip(0.25 (rad[j]/rad[i] - rad[i]/rad[j]), -0.5, 0.5),
    rad = sqrt(BRAGG_RADII[Z]). Constant in geometry (element property only).

    Port of ``treutler_atomic_radii_adjust`` of pyscf/dft/radi.py of PySCF (Apache License 2.0; the notice
    is at the top of becke.py, the licence text in LICENSES/).
    """
    from pyscf.dft.radi import BRAGG_RADII

    z = [int(v) for v in (numbers.tolist() if torch.is_tensor(numbers) else numbers)]
    rad = np.sqrt(np.array([BRAGG_RADII[zi] for zi in z])) + 1e-200
    rr = rad.reshape(-1, 1) * (1.0 / rad)  # rr[i,j] = rad[i]/rad[j]
    a = 0.25 * (rr.T - rr)
    a = np.clip(a, -0.5, 0.5)
    return torch.as_tensor(a, dtype=dtype, device=device)
