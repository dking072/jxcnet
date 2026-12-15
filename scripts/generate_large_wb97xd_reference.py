#!/usr/bin/env python3
"""GPU4PySCF wB97X-D/def2-SVPD ground-state teacher records for large molecules (teacher side).

Same protocol as the QM9 teacher bank (wB97X-D via LibXC, def2-SVPD, grid level 4, CHG
dispersion added to energies and forces), written in the QM9 teacher-record format that
scripts/check_qm9_cs_linear_runtime.py --teacher-dir reads.  Self-contained apart from the repository's
CHG dispersion.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

BOHR_ANG = 0.529177210903


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("geometries", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--only", nargs="+")
    p.add_argument("--grid-level", type=int, default=4)
    p.add_argument("--gpu-memory-fraction", type=float, default=0.0,
                   help="cap the CuPy memory pool at this fraction of device memory (0: no cap)")
    a = p.parse_args()
    import cupy as cp
    if a.gpu_memory_fraction > 0:
        cp.get_default_memory_pool().set_limit(fraction=a.gpu_memory_fraction)
    from gpu4pyscf import dft
    from pyscf import gto
    from model.hybrid.chg_dispersion import chg_dispersion
    a.output.mkdir(parents=True, exist_ok=True)
    rows = json.loads(a.geometries.read_text())
    device = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    for cid, row in rows.items():
        if a.only and cid not in a.only:
            continue
        out = a.output / f"{cid}.npz"
        if out.exists():
            continue
        numbers = np.asarray(row["numbers"])
        positions = np.asarray(row["positions_ang"])
        mol = gto.M(atom=[(int(z), tuple(x)) for z, x in zip(numbers, positions)],
                    unit="Angstrom", basis="def2-svpd", verbose=0, max_memory=64000)
        timing = {}

        def timed(name, fn):
            cp.cuda.Device().synchronize()
            tick = time.perf_counter()
            value = fn()
            cp.cuda.Device().synchronize()
            timing[name] = time.perf_counter() - tick
            return value
        mf = dft.RKS(mol, xc="wb97xd")
        mf.grids.level = a.grid_level
        mf.conv_tol = 1e-9
        mf.max_cycle = 100
        timed("scf_seconds", mf.kernel)
        gradient = timed("gradient_seconds", lambda: mf.nuc_grad_method().kernel())
        get = lambda x: np.asarray(x.get() if hasattr(x, "get") else x)  # noqa: E731
        gradient = get(gradient)
        p_total = get(mf.make_rdm1())
        disp = chg_dispersion(mol.atom_charges(), mol.atom_coords())
        electronic_forces = -gradient / BOHR_ANG                                   # Ha/A
        dispersion_forces = -np.asarray(disp.gradient_ha_per_bohr) / BOHR_ANG
        np.savez(out, numbers=numbers, positions_ang=positions,
                 p_alpha=0.5 * p_total, p_beta=0.5 * p_total,
                 mo_coeff=get(mf.mo_coeff), mo_energy=get(mf.mo_energy), mo_occ=get(mf.mo_occ),
                 overlap=mol.intor_symmetric("int1e_ovlp"),
                 energy_electronic_no_dispersion_ha=np.asarray(float(mf.e_tot)),
                 energy_dispersion_chg_ha=np.asarray(float(disp.energy_ha)),
                 energy_total_ha=np.asarray(float(mf.e_tot) + float(disp.energy_ha)),
                 forces_electronic_ha_per_ang=electronic_forces,
                 forces_dispersion_chg_ha_per_ang=dispersion_forces,
                 forces_ha_per_ang=electronic_forces + dispersion_forces)
        meta = dict(config_id=cid, atoms=int(mol.natm), nao=int(mol.nao_nr()), device=device,
                    grid_level=a.grid_level, scf_converged=bool(mf.converged), smiles=row.get("smiles"), **timing)
        (a.output / f"{cid}.meta.json").write_text(json.dumps(meta))
        print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
