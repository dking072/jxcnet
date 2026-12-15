#!/usr/bin/env python3
"""Teacher wB97X-D energies for the GMTKN55 H/C/N/O/F IP/EA/DIP species (CPU PySCF).

The teacher functional of the QM9 scheme: PySCF/LibXC ``wb97xd`` (HYB_GGA_XC_WB97X_D, which carries no dispersion)
plus the original Chai--Head-Gordon dispersion (model.hybrid.chg_dispersion), grid level 4.  Closed shells
RKS (internal and RKS->UKS stability checked), open shells UKS (internal stability, re-optimized when unstable),
unpaired electrons from the GMTKN55 .UHF files.  Output: one JSON row per species x basis (total energy, HOMO/LUMO,
<S^2>, stability).

Usage: gmtkn55_ipea_teacher.py <manifest.json> --basis def2-svpd [--basis def2-qzvppd] --output rows.jsonl
       [--task i --tasks n]  (array split over species)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

BOHR_ANG = 0.529177210903


def run(species, basis, grid_level=4, conv_tol=1e-10):
    from pyscf import gto, dft
    from model.hybrid.chg_dispersion import chg_dispersion
    mol = gto.M(atom=[(s, tuple(p)) for s, p in zip(species["symbols"], species["positions_ang"])], unit="Angstrom",
                basis=basis, charge=species["charge"], spin=species["unpaired"], verbose=0)
    closed = species["unpaired"] == 0
    mf = (dft.RKS if closed else dft.UKS)(mol, xc="wb97xd")
    mf.grids.level = grid_level
    mf.conv_tol = conv_tol
    mf.max_cycle = 200
    tick = time.perf_counter()
    mf.kernel()
    notes = []
    if not mf.converged:
        mf = mf.newton()
        mf.kernel()
        notes.append("second-order rerun")
    stable = None
    for attempt in range(3):
        try:
            if closed:
                mo_i, mo_e, stable_i, stable_e = mf.stability(internal=True, external=True, return_status=True)
                stable = dict(internal=bool(stable_i), rks_to_uks=bool(stable_e))
                if stable_i:
                    break
                dm = mf.make_rdm1(mo_i, mf.mo_occ)
            else:
                mo_i, _, stable_i, _ = mf.stability(internal=True, external=False, return_status=True)
                stable = dict(internal=bool(stable_i))
                if stable_i:
                    break
                dm = mf.make_rdm1(mo_i, mf.mo_occ)
            notes.append(f"internal instability, re-optimized ({attempt + 1})")
            mf.kernel(dm0=dm)
        except Exception as error:   # noqa: BLE001
            notes.append("stability check failed: " + repr(error)[:120])
            break
    seconds = time.perf_counter() - tick
    if closed:
        nocc = mol.nelectron // 2
        homo, lumo = float(mf.mo_energy[nocc - 1]), float(mf.mo_energy[nocc]) if len(mf.mo_energy) > nocc else None
        s2 = 0.0
    else:
        occ, eps = mf.mo_occ, mf.mo_energy
        homo = float(max(eps[s][occ[s] > 0.5].max() for s in (0, 1) if (occ[s] > 0.5).any()))
        lumo = float(min(eps[s][occ[s] < 0.5].min() for s in (0, 1)))
        s2 = float(mf.spin_square()[0])
    disp = chg_dispersion(np.asarray(mol.atom_charges()), mol.atom_coords()).energy_ha if mol.natm > 1 else 0.0
    return dict(e_electronic_ha=float(mf.e_tot), e_dispersion_ha=float(disp), e_total_ha=float(mf.e_tot + disp),
                homo_ha=homo, lumo_ha=lumo, s2=s2, converged=bool(mf.converged), stable=stable, notes=notes,
                nao=int(mol.nao), seconds=seconds, method="RKS" if closed else "UKS")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--basis", action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--tasks", type=int, default=1)
    a = p.parse_args()
    manifest = json.loads(a.manifest.read_text())
    keys = sorted(manifest["species"])[a.task::a.tasks]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.output.exists():
        done = {(r["id"], r["basis"]) for r in map(json.loads, a.output.open())}
    with a.output.open("a") as log:
        for basis in a.basis:
            for key in keys:
                if (key, basis) in done:
                    continue
                row = dict(id=key, basis=basis)
                try:
                    row.update(run(manifest["species"][key], basis))
                except Exception as error:   # noqa: BLE001
                    row["error"] = repr(error)[:300]
                log.write(json.dumps(row) + "\n"); log.flush()
                print(json.dumps(row)[:240], flush=True)


if __name__ == "__main__":
    main()
