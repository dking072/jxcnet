#!/usr/bin/env python3
"""GPU4PySCF singlet TDA excited-state force references (teacher side).

Self-contained (gpu4pyscf + numpy).  Default settings follow the M1 ground-state teacher bank
(scripts/generate_qm9_wb97xd_bank.py: wB97X-D/def2-SVPD, grid level 4, tight SCF); the transition-metal teacher is
``--xc b3lyp5 --basis def2-tzvp --ecp`` (scripts/generate_tm_teacher_labels.py: all-electron 3d metals, grid level 4)
with the charge of each structure.  Dispersion (CHG, D3(BJ)) is geometry-only and cancels in excitation forces, so it
is omitted.  Per molecule: SCF, ground gradient, the TDA roots, and the total excited-state gradients of the
requested roots, with stage timings.

Geometries: JSON {config_id: {numbers, positions_ang[, charge]}} or extended XYZ (keys id, charge; the test-suite
inputs).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def read_geometries(path):
    """{id: {numbers, positions_ang, charge}} from the JSON format or an extended-XYZ file (test-suite inputs)."""
    if path.suffix != ".extxyz":
        return json.loads(path.read_text())
    from pyscf.data.elements import charge as atomic_number
    rows, lines = {}, path.read_text().splitlines()
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i])
        keys = dict(item.split("=", 1) for item in lines[i + 1].split() if "=" in item and not item.startswith(("Properties", "pbc")))
        atoms = [line.split() for line in lines[i + 2:i + 2 + n]]
        rows[keys["id"]] = dict(numbers=[atomic_number(a[0]) for a in atoms],
                                positions_ang=[[float(x) for x in a[1:4]] for a in atoms],
                                charge=int(keys.get("charge", 0)))
        i += 2 + n
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("geometries", type=Path, help="JSON {config_id: {numbers, positions_ang}}")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--states", type=int, nargs="+", default=[1, 2])
    p.add_argument("--roots", type=int, default=5)
    p.add_argument("--grid-level", type=int, default=4)
    p.add_argument("--xc", default="wb97xd", help="spell B3LYP5 as b3lyp5 (plain b3lyp is the VWN3 variant)")
    p.add_argument("--basis", default="def2-svpd")
    p.add_argument("--ecp", action="store_true", help="the basis's ECP keyword (none for H-Kr in def2)")
    p.add_argument("--conv-tol", type=float, default=1e-10)
    p.add_argument("--initial-from", type=Path, nargs="+", default=[],
                   help="teacher label directories (<id>.npz with mo_coeff_occ, or p_alpha/p_beta): start the SCF "
                        "from the teacher's density, so that the reference is the teacher's state")
    p.add_argument("--only", nargs="+")
    p.add_argument("--shard", default="", help="i/n: every n-th structure from i, largest first")
    p.add_argument("--smallest-first", action="store_true",
                   help="work through the (shard's) structures from the smallest: a second worker on a preemptible "
                        "queue that shares the output directory with a largest-first one")
    p.add_argument("--gpu-memory-fraction", type=float, default=0.0,
                   help="cap the CuPy memory pool at this fraction of device memory (0: no cap)")
    a = p.parse_args()
    import cupy as cp
    if a.gpu_memory_fraction > 0:
        cp.get_default_memory_pool().set_limit(fraction=a.gpu_memory_fraction)
    from gpu4pyscf import dft
    from pyscf import gto
    a.output.mkdir(parents=True, exist_ok=True)
    rows = read_geometries(a.geometries)
    order = sorted(rows, key=lambda k: (-len(rows[k]["numbers"]), k))
    if a.shard:
        index, count = (int(v) for v in a.shard.split("/"))
        order = order[index::count]
    if a.smallest_first:
        order = order[::-1]
    rows = {k: rows[k] for k in order}
    device = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    for cid, row in rows.items():
        if a.only and cid not in a.only:
            continue
        out = a.output / f"{cid}.npz"
        if out.exists():
            continue
        mol = gto.M(atom=[(int(z), tuple(x)) for z, x in zip(row["numbers"], row["positions_ang"])],
                    unit="Angstrom", basis=a.basis, ecp=a.basis if a.ecp else None,
                    charge=int(row.get("charge", 0)), spin=0, verbose=0)
        timing = {}

        def timed(name, fn):
            cp.cuda.Device().synchronize()
            tick = time.perf_counter()
            value = fn()
            cp.cuda.Device().synchronize()
            timing[name] = time.perf_counter() - tick
            return value
        mf = dft.RKS(mol, xc=a.xc)
        mf.grids.level = a.grid_level
        mf.conv_tol = a.conv_tol
        dm0, guess = None, "minao"
        for directory in a.initial_from:
            if (directory / f"{cid}.npz").exists():
                label = np.load(directory / f"{cid}.npz")
                if "mo_coeff_occ" in label.files:
                    c_occ = np.asarray(label["mo_coeff_occ"], dtype=np.float64)
                    dm0 = 2.0 * c_occ @ c_occ.T
                else:
                    dm0 = np.asarray(label["p_alpha"] + label["p_beta"], dtype=np.float64)
                guess = f"teacher density ({directory.name})"
                break
        timed("scf_seconds", lambda: mf.kernel(dm0=None if dm0 is None else cp.asarray(dm0)))
        if not mf.converged:            # the teacher's fallback (scripts/generate_tm_teacher_labels.py)
            mf.level_shift, mf.damp, mf.max_cycle = 0.4, 0.5, 2 * mf.max_cycle
            mf.kernel(dm0=mf.make_rdm1())
            mf.level_shift, mf.damp, mf.max_cycle = 0.0, 0.0, mf.max_cycle // 2
            mf.kernel(dm0=mf.make_rdm1())
        if dm0 is not None:
            p_final = cp.asnumpy(mf.make_rdm1())
            s_ao = mol.intor_symmetric("int1e_ovlp")
            timing["teacher_density_change"] = float(np.abs(s_ao @ (p_final - dm0)).max())
        ground = timed("ground_gradient_seconds", lambda: mf.nuc_grad_method().kernel())
        td = mf.TDA()
        td.nstates = a.roots
        timed("tda_seconds", td.kernel)
        energies = np.asarray(td.e.get() if hasattr(td.e, "get") else td.e)
        excited = {}
        for s in a.states:
            g = timed(f"excited_gradient_s{s}_seconds", lambda: td.nuc_grad_method().kernel(state=s))
            excited[s] = np.asarray(g.get() if hasattr(g, "get") else g)
        ground = np.asarray(ground.get() if hasattr(ground, "get") else ground)
        np.savez(out, numbers=np.asarray(row["numbers"]), positions_ang=np.asarray(row["positions_ang"]),
                 charge=int(row.get("charge", 0)), energy_ground_ha=float(mf.e_tot),
                 roots_ha=energies, ground_gradient_ha_per_bohr=ground, scf_converged=bool(mf.converged),
                 tda_converged=np.asarray(td.converged.get() if hasattr(td.converged, "get") else td.converged),
                 **{f"excited_gradient_s{s}_ha_per_bohr": v for s, v in excited.items()})
        (a.output / f"{cid}.meta.json").write_text(json.dumps(dict(config_id=cid, device=device, xc=a.xc,
                                                                     basis=a.basis, grid_level=a.grid_level,
                                                                     initial_guess=guess, **timing)))
        print(json.dumps(dict(config_id=cid, atoms=mol.natm, device=device,
                              roots_ev=(energies * 27.211386245988).tolist(), **timing)), flush=True)


if __name__ == "__main__":
    main()
