#!/usr/bin/env python3
"""Fig. 1a state depictions: densities of methyl salicylate in the states the model is used for, with the teacher
functional (wB97X-D/def2-SVPD, PySCF on the CPU; an illustration, not a model result).

    cation   spin density rho_a - rho_b of the UKS doublet at N-1
    triplet  spin density of the UKS triplet (M_S = 1)
    S1       TDA singlet: the leading natural transition orbitals, hole |psi_h|^2 and electron |psi_e|^2

Each is integrated along the normal of the molecular plane (column density) on a 2D grid in the frame of
plot_paper_figures.orient (centroid, principal axes in the plane).  Writes tex/paper/figures/data/ms_state_densities.npz.

Usage (repository root):  python scripts/fig1_state_densities.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    from pyscf import dft, gto, tdscf
    import plot_paper_figures as P

    ms = P.grid_dump("methyl_salicylate", "k", "trained")
    pos = P.orient(ms["positions_ang"])                       # the frame the figure draws in
    z = [int(v) for v in ms["numbers"]]
    mol = gto.M(atom=[(int(zz), tuple(p)) for zz, p in zip(z, pos)], basis="def2-svpd", unit="Angstrom", verbose=3)
    xc = "wb97xd"
    lo, hi = pos[:, :2].min(0) - 2.4, pos[:, :2].max(0) + 2.4
    nx = 150
    ny = int(round(nx * (hi[1] - lo[1]) / (hi[0] - lo[0])))
    gx, gy = np.linspace(lo[0], hi[0], nx), np.linspace(lo[1], hi[1], ny)
    gz = np.linspace(-4.0, 4.0, 41)
    dz = gz[1] - gz[0]
    plane = np.stack(np.meshgrid(gx, gy, indexing="xy"), -1).reshape(-1, 2)

    def column(mats):
        """Column densities of AO density matrices `mats` on the plane grid (Å^-2)."""
        out = np.zeros((len(mats), len(plane)))
        bohr = 0.529177210903
        for zz in gz:
            pts = np.c_[plane, np.full(len(plane), zz)] / bohr
            ao = mol.eval_gto("GTOval_sph", pts)
            for k, m in enumerate(mats):
                out[k] += np.einsum("pi,ij,pj->p", ao, m, ao, optimize=True) * dz / bohr ** 3
        return out.reshape(len(mats), ny, nx)

    rks = dft.RKS(mol, xc=xc).run()
    td = tdscf.TDA(rks)
    td.nstates = 3
    td.kernel()
    x = td.xy[0][0]                                          # nocc x nvir, the S1 amplitudes
    u, s, vt = np.linalg.svd(x)
    nocc = x.shape[0]
    hole = rks.mo_coeff[:, :nocc] @ u[:, 0]
    elec = rks.mo_coeff[:, nocc:] @ vt[0]
    cat = dft.UKS(mol.copy().set(charge=1, spin=1), xc=xc).run()
    tri = dft.UKS(mol.copy().set(spin=2), xc=xc).run()
    spin = lambda mf: mf.make_rdm1()[0] - mf.make_rdm1()[1]  # noqa: E731
    dens = column([spin(cat), spin(tri), np.outer(hole, hole), np.outer(elec, elec)])
    out = dict(positions_ang=pos, numbers=np.array(z), x=gx, y=gy, cation_spin=dens[0], triplet_spin=dens[1],
               s1_hole=dens[2], s1_electron=dens[3], s1_ev=float(td.e[0] * 27.211386245988),
               s1_nto_weight=float(s[0] ** 2 / (s ** 2).sum()),
               source=f"scripts/fig1_state_densities.py: PySCF {xc}/def2-SVPD (RKS + TDA, UKS N-1 doublet, UKS triplet) "
                      "at the methyl salicylate geometry of the K-chart grid dump; column densities along the plane "
                      "normal (-4..4 A)")
    path = P.PDATA / "ms_state_densities.npz"
    np.savez_compressed(path, **out)
    print("wrote", path, "S1", out["s1_ev"], "eV, NTO weight", out["s1_nto_weight"])


if __name__ == "__main__":
    main()
