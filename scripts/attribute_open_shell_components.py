#!/usr/bin/env python3
"""Component attribution of the model's open-shell (UKS) energies at the teacher's UKS densities.

For each species: teacher wB97X-D/def2-SVPD UKS/RKS (GPU4PySCF, grid 4) gives P_alpha, P_beta.  At those densities:

* B97: learned tiled quadrature E_B97(P_a, P_b) vs the dense-grid semilocal wB97X-D energy (nr_uks, grid 4);
* exchange: K0 affine v_K0:(P - P0/2) + sum_s E_THC[P_s - P0/2] vs exact -1/2 sum_s P_s : K_w[P_s],
  K_w = 0.222036 K(erfc) + K(erf, omega 0.2)... as the teacher (SR fraction, omega from LibXC);
* J: the learned cell-J energy vs exact (Delta|Delta)/2, Delta = P - P0 (V_NA is exact in both);
  plus the total-energy difference (model readout at the teacher density - teacher total).

Usage: attribute_open_shell_components.py <checkpoint> <gmtkn55 manifest> --output rows.jsonl [--only ids...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def teacher_uks(numbers, positions_ang, charge, unpaired):
    import cupy as cp
    from gpu4pyscf import dft
    from model.integrals.one_electron import build_mol
    mol = build_mol(tuple(numbers), np.asarray(positions_ang) / 0.529177210903, "def2-svpd", charge=charge,
                    spin=unpaired)
    mf = dft.UKS(mol, xc="wb97xd")
    mf.grids.level = 4
    mf.conv_tol = 1e-10
    mf.verbose = 0
    mf.kernel()
    dm = cp.asnumpy(mf.make_rdm1())
    omega, alpha, sr = mf._numint.rsh_and_hybrid_coeff("wb97xd", spin=1)
    exc_sl = float(cp.asnumpy(mf._numint.nr_uks(mol, mf.grids, "wb97xd", cp.asarray(dm))[1]))
    ex = 0.0
    for s in range(2):
        d = cp.asarray(dm[s])
        k_lr = cp.asnumpy(mf.get_k(mol, d, omega=omega))
        k_sr = cp.asnumpy(mf.get_k(mol, d, omega=-omega))
        ex += -0.5 * float(np.vdot(dm[s], sr * k_sr + alpha * k_lr))
    return mol, dm, float(mf.e_tot), exc_sl, ex, bool(mf.converged)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("manifest", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--only", nargs="*", default=None)
    a = p.parse_args()
    import cupy as cp
    from gpu4pyscf import scf as gscf
    import torch
    from pyscf.data.elements import charge as atomic_number
    from model.hybrid.chg_dispersion import chg_dispersion
    from scripts.check_qm9_cs_dense_scf import load_model
    from scripts.check_qm9_cs_linear_runtime import configure
    from scripts.qm9_cs_open_shell import UnrestrictedFock
    from scripts.qm9_cs_runtime import GeometryContext
    model = load_model(a.checkpoint)
    options = configure(model, "linear")
    manifest = json.loads(a.manifest.read_text())
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("a") as log:
        for name, sp in manifest["species"].items():
            if (a.only and name not in a.only) or len(sp["symbols"]) < 2:
                continue
            numbers = [atomic_number(s) for s in sp["symbols"]]
            row = dict(species=name, charge=sp["charge"], unpaired=sp["unpaired"], atoms=len(numbers))
            try:
                mol, dm, e_teacher, exc_sl, ex, converged = teacher_uks(numbers, sp["positions_ang"], sp["charge"],
                                                                          sp["unpaired"])
                ctx = GeometryContext(model, numbers, sp["positions_ang"], k0_mode="pair_ri",
                                      one_electron=options["one_electron"], charge=sp["charge"], spin=sp["unpaired"])
                fock = UnrestrictedFock(ctx)
                pa, pb = (torch.as_tensor(d, dtype=torch.float64, device=ctx.device) for d in dm)
                e_model = fock(pa, pb)[0]
                parts = fock.last_parts
                delta = cp.asarray(dm[0] + dm[1] - ctx.p0.double().cpu().numpy())
                j_exact = 0.5 * float(np.vdot(cp.asnumpy(delta), cp.asnumpy(gscf.RHF(mol).get_j(mol, delta))))
                disp = float(chg_dispersion(mol.atom_charges(), mol.atom_coords()).energy_ha)
                row.update(teacher_converged=converged, e_teacher_ha=e_teacher, e_model_at_teacher_ha=e_model,
                           total_error_mha=1e3 * (e_model - e_teacher),
                           b97_error_mha=1e3 * (parts["b97"] - exc_sl),
                           k_error_mha=1e3 * (parts["reference"] + parts["k_learned"] - ex),
                           j_error_mha=1e3 * (parts["j"] - j_exact),
                           check_dispersion_ha=disp)
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
            cp.get_default_memory_pool().free_all_blocks()


if __name__ == "__main__":
    main()
