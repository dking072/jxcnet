#!/usr/bin/env python3
"""Spherical reference atom densities P0 for periodic GTH cells (the K0 / deformation reference).

Each element is an isolated restricted atom with fractional, spherically equal occupations of its valence shell
(O: 2s^2 2p^{4/3,4/3,4/3}; H: 1s^1), solved self-consistently in the cell's basis and pseudopotential with a fixed
functional (PBE0 by default).  The block-diagonal superposition P0 = sum_A P_A is geometry-independent per atom, so
the reference exchange K[P0] and the deformation P - P0 are well defined at every geometry.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_VALENCE = {1: [1.0], 8: [2.0, 4.0 / 3.0, 4.0 / 3.0, 4.0 / 3.0]}
# GTH-PBE valence of the HSE06 MatPES elements (Li q3: semicore 1s^2 plus 2s^1; Al q3 .. Cl q7: ns^2 np^(q-2))
_VALENCE.update({3: [2.0, 1.0]})
_VALENCE.update({z: [2.0] + [(q - 2) / 3.0] * 3 for z, q in ((5, 3), (6, 4), (7, 5), (9, 7), (13, 3), (14, 4), (15, 5),
                                                          (16, 6), (17, 7))})


def atomic_density(symbol: str, basis: str, pseudo_path: Path, xc: str = "pbe0", conv_tol: float = 1e-11):
    """Spherical fractional-occupation atomic density matrix (atom AO order) of one element."""
    from pyscf import dft, gto
    from pyscf.pbc.gto import pseudo as pbc_pseudo
    occupations = np.asarray(_VALENCE[int(gto.charge(symbol))])
    # restricted (spin-averaged) fractional occupations; an odd valence count is held in a closed-shell frame
    # (charge -1, never occupied beyond ``occupations``) so that the one-electron H atom is a plain RKS problem
    odd = int(round(occupations.sum())) % 2
    # a CP2K potential file, or a PySCF name such as "gth-pbe"
    pp = pbc_pseudo.load(str(pseudo_path), symbol) if Path(pseudo_path).is_file() else str(pseudo_path)
    mol = gto.M(atom=f"{symbol} 0 0 0", basis=basis, pseudo={symbol: pp}, charge=-odd, spin=0, verbose=0)
    mf = dft.RKS(mol)
    mf.xc = xc
    mf.conv_tol = conv_tol

    def get_occ(mo_energy=None, mo_coeff=None):
        occ = np.zeros_like(mo_energy)
        occ[np.argsort(mo_energy)[:len(occupations)]] = occupations
        return occ

    mf.get_occ = get_occ
    mf.kernel(dm0=np.zeros((mol.nao, mol.nao)))
    if not mf.converged:
        raise RuntimeError(f"reference atom {symbol} did not converge")
    dm = mf.make_rdm1()
    s = mol.intor_symmetric("int1e_ovlp")
    assert abs(float(np.vdot(dm, s)) - occupations.sum()) < 1e-8, (symbol, float(np.vdot(dm, s)))
    return dm


def reference_density(cell, pseudo_path: Path, xc: str = "pbe0", cache: dict | None = None):
    """Block-diagonal P0 [nao, nao] of a PySCF cell (AO order of cell.aoslice_by_atom)."""
    cache = {} if cache is None else cache
    nao = cell.nao_nr()
    p0 = np.zeros((nao, nao))
    basis = cell.basis if isinstance(cell.basis, str) else None
    for atom, (_, _, a0, a1) in enumerate(cell.aoslice_by_atom()):
        symbol = cell.atom_pure_symbol(atom)
        if symbol not in cache:
            cache[symbol] = atomic_density(symbol, basis or cell.basis[symbol], pseudo_path, xc)
        p0[a0:a1, a0:a1] = cache[symbol]
    return p0


__all__ = ["atomic_density", "reference_density"]
