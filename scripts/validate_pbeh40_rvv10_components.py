#!/usr/bin/env python3
"""Molecule-in-box validation of the periodic rVV10 and truncated-exchange components.

Checks (CPU, NumPy; small systems):

* ``vv10``   : the exact VV10 double sum written here reproduces PySCF's molecular
               ``_vv10nlc`` (validates the VV10 ingredients and units).
* ``rvv10``  : the CP2K-port periodic rVV10 (Roman-Perez/Soler FFT, CP2K kernel table)
               for a water cluster in a large cubic box agrees with the exact rVV10
               real-space double sum (same q saturation) on a molecular Becke grid;
               its AO operator and fixed-P force pass central finite differences.
* ``exx``    : the truncated-Coulomb FFT exchange for a molecule in a box larger than
               R_c + molecule matches the molecular analytic exchange (all images lie
               beyond R_c), the ACE operator is exact on the occupied space, and the
               fixed-P force passes central finite differences.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from scripts.periodic_rvv10_cp2k import (
    EPSR,
    M_CUT,
    PAPER_B,
    PAPER_C,
    RVV10_KERNEL_SHA256,
    load_kernel,
    rvv10_energy_potential,
    vdw_mesh_for_cutoff,
)
from scripts.periodic_truncated_exx import (
    ANGSTROM_TO_BOHR,
    CP2K_TRUNCATION_RADIUS_ANGSTROM,
    TruncatedExchange,
    mesh_for_cutoff,
    uniform_coords,
)

ROOT = Path(__file__).resolve().parents[1]
PSEUDO = ROOT / "data/pseudopotentials/GTH_PBE0_UZH_H_O"
KERNEL = Path(os.environ.get("RVV10_KERNEL", "rVV10_kernel_table.dat"))

# Water dimer + a third molecule (Angstrom); compact cluster for the double sum.
WATER_TRIMER = [
    ("O", (0.000, 0.000, 0.000)),
    ("H", (0.757, 0.586, 0.000)),
    ("H", (-0.757, 0.586, 0.000)),
    ("O", (0.000, 2.900, 0.300)),
    ("H", (0.000, 3.500, 1.050)),
    ("H", (0.000, 3.450, -0.450)),
    ("O", (2.600, 1.400, -0.400)),
    ("H", (1.800, 0.900, -0.250)),
    ("H", (3.150, 0.950, 0.250)),
]


def _pseudo():
    from pyscf.pbc import gto as pgto

    return {s: pgto.pseudo.load(str(PSEUDO), s) for s in ("H", "O")}


def _molecule(atoms, basis="gth-dzvp"):
    from pyscf import gto

    mol = gto.Mole()
    mol.atom = atoms
    mol.basis = basis
    mol.pseudo = _pseudo()
    mol.unit = "Angstrom"
    mol.verbose = 0
    mol.build()
    return mol


def _boxed_cell(mol, box_bohr, basis="gth-dzvp", precision=1e-10):
    from pyscf.pbc import gto as pgto

    coords = mol.atom_coords()  # bohr
    center = 0.5 * (coords.max(0) + coords.min(0))
    shifted = coords - center + 0.5 * box_bohr
    cell = pgto.Cell()
    cell.atom = [(mol.atom_symbol(i), shifted[i]) for i in range(mol.natm)]
    cell.unit = "Bohr"
    cell.a = np.eye(3) * box_bohr
    cell.basis = basis
    cell.pseudo = _pseudo()
    cell.precision = precision
    cell.verbose = 0
    cell.build()
    return cell


def _density(mol):
    from pyscf import dft

    mf = dft.RKS(mol)
    mf.xc = "pbe"
    mf.conv_tol = 1e-11
    mf.kernel()
    return mf


# ---------------------------------------------------------------- exact VV10 / rVV10 double sums
def _ingredients(rho, grad):
    g2 = (grad**2).sum(0)
    w0 = np.sqrt(PAPER_C * (g2 / rho**2) ** 2 + 4.0 * np.pi / 3.0 * rho)
    kappa = PAPER_B * 1.5 * np.pi * (rho / (9.0 * np.pi)) ** (1.0 / 6.0)
    return w0, kappa


def saturate(q, q_cut=0.5, q_min=1e-4):
    x = q / q_cut
    expo = sum(x**m / m for m in range(1, M_CUT + 1))
    return np.maximum(q_cut * (1.0 - np.exp(-expo)), q_min)


def exact_double_sum(coords, weights, rho, grad, kind="vv10", saturated=True, chunk=1024):
    mask = rho > (1e-8 if kind == "vv10" else EPSR)
    r, w, n, gr = coords[mask], weights[mask], rho[mask], grad[:, mask]
    w0, kappa = _ingredients(n, gr)
    q = w0 / kappa
    if kind == "rvv10" and saturated:
        q = saturate(q)
    beta = (3.0 / PAPER_B**2) ** 0.75 / 32.0
    wn = w * n
    total = 0.0
    for s in range(0, r.shape[0], chunk):
        e = min(r.shape[0], s + chunk)
        r2 = (r[s:e] ** 2).sum(1)[:, None] + (r**2).sum(1)[None, :] - 2.0 * (r[s:e] @ r.T)
        np.maximum(r2, 0.0, out=r2)
        if kind == "vv10":
            g1 = w0[s:e, None] * r2 + kappa[s:e, None]
            g2 = w0[None, :] * r2 + kappa[None, :]
            phi = -1.5 / (g1 * g2 * (g1 + g2))
        else:
            a1 = q[s:e, None] * r2 + 1.0
            a2 = q[None, :] * r2 + 1.0
            phi = -1.5 / ((kappa[s:e, None] * kappa[None, :]) ** 1.5 * a1 * a2 * (a1 + a2))
        total += float(wn[s:e] @ (phi @ wn))
    return beta * float(wn.sum()) + 0.5 * total


def check_vv10(args):
    from pyscf import dft
    from pyscf.dft import numint

    mol = _molecule(WATER_TRIMER)
    mf = _density(mol)
    grids = dft.gen_grid.Grids(mol)
    grids.level = args.grid_level
    grids.build()
    ao = numint.eval_ao(mol, grids.coords, deriv=1)
    rho = numint.eval_rho(mol, ao, mf.make_rdm1(), xctype="GGA")
    mine = exact_double_sum(grids.coords, grids.weights, rho[0], rho[1:4], "vv10")
    exc, _ = numint._vv10nlc(rho, grids.coords, rho, grids.weights, grids.coords, (PAPER_B, PAPER_C))
    ref = float((rho[0] * grids.weights * exc).sum())
    return {"check": "vv10", "npoints": int(grids.weights.size), "mine_ha": mine, "pyscf_ha": ref,
            "abs_diff_ha": abs(mine - ref)}


def _mesh_density(cell, dm, mesh, block=200000):
    coords = uniform_coords(cell.lattice_vectors(), mesh)
    rho = np.empty(coords.shape[0])
    for s in range(0, coords.shape[0], block):
        ao = np.asarray(cell.pbc_eval_gto("GTOval_sph", coords[s:s + block]))
        rho[s:s + block] = np.einsum("gi,ij,gj->g", ao, dm, ao, optimize=True)
    return rho.reshape(tuple(int(n) for n in mesh))


def _mesh_operators(cell, dm, mesh, v, block=100000):
    """V_mu nu = dV sum_g v phi phi and the fixed-P force -dE/dR for an LDA-like mesh potential."""
    coords = uniform_coords(cell.lattice_vectors(), mesh)
    dv = cell.vol / np.prod(mesh)
    v = v.reshape(-1) * dv
    nao = cell.nao_nr()
    vmat = np.zeros((nao, nao))
    tmp = np.zeros((3, nao))
    for s in range(0, coords.shape[0], block):
        ao = np.asarray(cell.pbc_eval_gto("GTOval_sph_deriv1", coords[s:s + block]))
        vmat += (ao[0].T * v[s:s + block]) @ ao[0]
        rhs = (ao[0] @ dm) * v[s:s + block, None]  # (g, mu): sum_nu phi_nu P_nu mu v
        tmp += np.einsum("xgi,gi->xi", ao[1:4], rhs, optimize=True)
    # dE/dR_A = 2 sum_{mu in A} sum_g v (-grad phi_mu) (P phi)_mu  ->  F = -dE/dR = 2 sum grad phi ...
    force = np.zeros((cell.natm, 3))
    for a, (_, _, p0, p1) in enumerate(cell.aoslice_by_atom()):
        force[a] = 2.0 * tmp[:, p0:p1].sum(axis=1)
    return vmat, force


def _displaced(cell, atom, xyz, step):
    c2 = cell.copy()
    coords = cell.atom_coords().copy()
    coords[atom, xyz] += step
    c2.atom = [(cell.atom_symbol(i), coords[i]) for i in range(cell.natm)]
    c2.unit = "Bohr"
    c2.build()
    return c2


def check_rvv10(args):
    from pyscf import dft
    from pyscf.dft import numint

    kernel = load_kernel(KERNEL)
    assert kernel.sha256 == RVV10_KERNEL_SHA256, kernel.sha256
    mol = _molecule(WATER_TRIMER)
    mf = _density(mol)
    dm = mf.make_rdm1()
    grids = dft.gen_grid.Grids(mol)
    grids.level = args.grid_level
    grids.build()
    ao = numint.eval_ao(mol, grids.coords, deriv=1)
    rho = numint.eval_rho(mol, ao, dm, xctype="GGA")
    del ao
    t0 = time.perf_counter()
    exact_sat = exact_double_sum(grids.coords, grids.weights, rho[0], rho[1:4], "rvv10", True)
    exact_raw = exact_double_sum(grids.coords, grids.weights, rho[0], rho[1:4], "rvv10", False)
    t_exact = time.perf_counter() - t0
    cell = _boxed_cell(mol, args.box_bohr)
    out = {"check": "rvv10", "box_bohr": args.box_bohr, "becke_points": int(grids.weights.size),
           "exact_saturated_ha": exact_sat, "exact_unsaturated_ha": exact_raw, "exact_seconds": t_exact,
           "kernel_sha256": kernel.sha256, "meshes": []}
    for cutoff in args.vdw_cutoffs:
        mesh = vdw_mesh_for_cutoff(cell.lattice_vectors(), cutoff)
        t0 = time.perf_counter()
        res = rvv10_energy_potential(_mesh_density(cell, dm, mesh), cell.lattice_vectors(), kernel, energy_only=True)
        out["meshes"].append({
            "ke_cutoff_ha": cutoff, "mesh": mesh.tolist(), "energy_ha": res.energy,
            "error_vs_exact_saturated_ha": res.energy - exact_sat,
            "electrons": res.integrated_electrons, "saturated_fraction": res.saturated_fraction,
            "seconds": time.perf_counter() - t0})
        print(json.dumps(out["meshes"][-1]), flush=True)
    # finite differences: one water in a smaller box on a coarse mesh (exactness is mesh independent)
    mol1 = _molecule(WATER_TRIMER[:3])
    dm1 = _density(mol1).make_rdm1()
    cell1 = _boxed_cell(mol1, args.fd_box_bohr)
    mesh = vdw_mesh_for_cutoff(cell1.lattice_vectors(), args.fd_cutoff)
    lat = cell1.lattice_vectors()
    res = rvv10_energy_potential(_mesh_density(cell1, dm1, mesh), lat, kernel)
    vmat, force = _mesh_operators(cell1, dm1, mesh, res.potential)
    rng = np.random.default_rng(7)
    d = rng.standard_normal(dm1.shape)
    d = 0.5 * (d + d.T) * 1e-2
    eps = 1e-3
    ep = rvv10_energy_potential(_mesh_density(cell1, dm1 + eps * d, mesh), lat, kernel, energy_only=True).energy
    em = rvv10_energy_potential(_mesh_density(cell1, dm1 - eps * d, mesh), lat, kernel, energy_only=True).energy
    out["operator_fd"] = {"mesh": mesh.tolist(), "fd": (ep - em) / (2 * eps), "analytic": float(np.vdot(vmat, d))}
    h = 1e-3
    rows = []
    for atom in args.fd_atoms:
        for xyz in range(3):
            vals = [rvv10_energy_potential(_mesh_density(_displaced(cell1, atom, xyz, sg * h), dm1, mesh), lat,
                                           kernel, energy_only=True).energy for sg in (1, -1)]
            rows.append({"atom": atom, "xyz": xyz, "fd_force": -(vals[0] - vals[1]) / (2 * h),
                         "analytic_force": float(force[atom, xyz])})
    out["force_fd"] = rows
    return out


def check_exx(args):
    from pyscf import scf

    mol = _molecule(WATER_TRIMER[: 3 * args.waters])
    mf = _density(mol)
    dm = mf.make_rdm1()
    nocc = mol.nelectron // 2
    c_occ = mf.mo_coeff[:, :nocc]
    vk_mol = scf.hf.get_jk(mol, dm, hermi=1, with_j=False)[1]
    ek_mol = -0.25 * float(np.vdot(dm, vk_mol))
    cell = _boxed_cell(mol, args.box_bohr)
    s = cell.pbc_intor("int1e_ovlp", hermi=1)
    rcut = CP2K_TRUNCATION_RADIUS_ANGSTROM * ANGSTROM_TO_BOHR
    out = {"check": "exx", "box_bohr": args.box_bohr, "rcut_bohr": rcut, "molecular_ek_ha": ek_mol,
           "meshes": []}
    for cutoff in args.exx_cutoffs:
        mesh = mesh_for_cutoff(cell.lattice_vectors(), cutoff)
        ex = TruncatedExchange(cell, mesh, rcut, np, ao_block=65536)
        t0 = time.perf_counter()
        state = ex.apply_occupied(c_occ, np.full(nocc, 2.0))
        kace = ex.ace_matrix(state)
        kfull, nfft, _ = ex.full_matrix(mf.mo_coeff, state, s)
        out["meshes"].append({
            "ke_cutoff_ha": cutoff, "mesh": mesh.tolist(), "energy_unit_ha": state.energy_unit_fraction,
            "energy_error_ha": state.energy_unit_fraction - ek_mol,
            "k_full_max_abs_error": float(np.abs(kfull - vk_mol).max()),
            "k_full_rms_error": float(np.sqrt(np.mean((kfull - vk_mol) ** 2))),
            "ace_occ_projection_max_error": float(np.abs((kace - kfull) @ c_occ).max()),
            "energy_from_full_k_ha": -0.25 * float(np.vdot(dm, kfull)),
            "seconds": time.perf_counter() - t0})
    mesh = mesh_for_cutoff(cell.lattice_vectors(), args.fd_cutoff)
    ex = TruncatedExchange(cell, mesh, rcut, np, ao_block=65536)
    state = ex.apply_occupied(c_occ, np.full(nocc, 2.0))
    force = ex.fixed_p_force(state, alpha=1.0)
    h = 1e-3
    rows = []
    for atom in args.fd_atoms:
        if atom >= cell.natm:
            continue
        for xyz in range(3):
            vals = [TruncatedExchange(_displaced(cell, atom, xyz, sg * h), mesh, rcut, np, ao_block=65536)
                    .apply_occupied(c_occ, np.full(nocc, 2.0)).energy_unit_fraction for sg in (1, -1)]
            rows.append({"atom": atom, "xyz": xyz, "fd_force": -(vals[0] - vals[1]) / (2 * h),
                         "analytic_force": float(force[atom, xyz])})
    out["force_fd"] = rows
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checks", nargs="+", choices=["vv10", "rvv10", "exx"])
    p.add_argument("--box-bohr", type=float, default=28.0)
    p.add_argument("--grid-level", type=int, default=3)
    p.add_argument("--vdw-cutoffs", type=float, nargs="+", default=[100.0, 200.0])
    p.add_argument("--exx-cutoffs", type=float, nargs="+", default=[50.0, 100.0, 200.0])
    p.add_argument("--waters", type=int, default=1)
    p.add_argument("--fd-atoms", type=int, nargs="+", default=[0, 1])
    p.add_argument("--fd-box-bohr", type=float, default=20.0)
    p.add_argument("--fd-cutoff", type=float, default=60.0)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    results = []
    for check in args.checks:
        t0 = time.perf_counter()
        r = {"vv10": check_vv10, "rvv10": check_rvv10, "exx": check_exx}[check](args)
        r["wall_seconds"] = time.perf_counter() - t0
        print(json.dumps(r, indent=1), flush=True)
        results.append(r)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
