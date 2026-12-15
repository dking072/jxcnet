#!/usr/bin/env python3
"""Exact S1 - S0 gap at the fast-runtime ESMD geometries (crossings and running-trajectory checkpoints).

For each trajectory directory with a checkpoint (the geometry of its last evaluated step and its converged ROKS S1
orbitals) this writes a geometry npz, a closed-shell guess (the S1 core + hole density), and an exact-ROKS start
file; ``--run`` then evaluates
  - the exact S0: a self-consistent PBEh(40)-rVV10 record (scripts/generate_periodic_pbeh40_rvv10_record.py);
  - the exact S1: ROKS from the model's orbitals (scripts/pbeh40_exact_roks.py, shared-core exchange);
and ``--summarize`` compares the exact gap with the model's (the md.jsonl row of that step).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

BOHR_ANG = 0.529177210903
HA_EV = 27.211386245988


def last_row(md, step):
    rows = {}
    for line in Path(md).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if "step" in r:
                rows[r["step"]] = r
    return rows.get(step)


def prepare(esmd_dir, out_dir, ids, si_npz):
    import torch
    z = np.load(si_npz)
    numbers = np.asarray(z["numbers"])
    cell = np.asarray(z["cell_angstrom"])
    for n in ids:
        d = Path(esmd_dir) / f"traj_{n}"
        ck = torch.load(d / "checkpoint.pt", weights_only=False, map_location="cpu")
        step = int(ck["step"])
        row = last_row(d / "md.jsonl", step) or {}
        o = Path(out_dir) / f"traj_{n}_step{step}"
        o.mkdir(parents=True, exist_ok=True)
        pos = np.asarray(ck["x"]) * BOHR_ANG
        np.savez(o / "geometry.npz", atomic_numbers=numbers, positions_angstrom=pos, cell_angstrom=cell)
        c = ck["roks_c"].double()
        nocc = int(round(float(numbers.sum() - 2 * (numbers == 8).sum()))) // 2   # GTH valence: O 6, H 1
        occ = c[:, :nocc]
        np.savez(o / "guess.npz", density_matrix=(2.0 * occ @ occ.T).numpy())
        torch.save(dict(numbers=numbers, positions_angstrom=pos, cell_angstrom=cell, c=c, record=str(o / "s0_record.npz"),
                        model=dict(step=step, crossed=(d / "CROSSED").exists(), s1_energy=row.get("potential_ha"),
                                   s0_energy=row.get("s0_energy_ha"), gap_ev=row.get("gap_ev"),
                                   s0_converged=row.get("s0_converged"))), o / "start.pt")
        print(json.dumps(dict(prepared=str(o), step=step, nocc=nocc, model_gap_ev=row.get("gap_ev"))), flush=True)


def run(out_dir, rvv10_kernel):
    for o in sorted(Path(out_dir).glob("traj_*_step*")):
        if not (o / "s0_record.npz").exists():
            subprocess.run([sys.executable, "-W", "ignore", "-u", "-m", "scripts.generate_periodic_pbeh40_rvv10_record",
                            "--geometry-npz", str(o / "geometry.npz"), "--guess-npz", str(o / "guess.npz"),
                            "--output", str(o / "s0_record.npz"), "--rvv10-kernel", str(rvv10_kernel)], check=False)
        if not (o / "start_exact.pt").exists():
            subprocess.run([sys.executable, "-W", "ignore", "-u", "-m", "scripts.pbeh40_exact_roks", str(o / "start.pt"),
                            "--output", str(o), "--rvv10-kernel", str(rvv10_kernel), "--exchange", "shared",
                            "--tol", "1e-4", "--max-iter", "80"], check=False)


def model_forces(esmd_dir, traj, step):
    """Model S1 forces (eV/A) of one step from the run's extended XYZ."""
    from scripts.hydrated_electron_esmd_analysis import read_xyz
    path = Path(esmd_dir) / f"traj_{traj}" / "trajectory.xyz"
    lines = path.read_text().splitlines()
    i, k = 0, 0
    while i < len(lines):
        n = int(lines[i].split()[0])
        if f"step={step} " in lines[i + 1]:
            return np.array([[float(v) for v in l.split()[4:7]] for l in lines[i + 2:i + 2 + n]])
        i += 2 + n
    return None


def summarize(out_dir, esmd_dir=None):
    import torch
    rows = []
    for o in sorted(Path(out_dir).glob("traj_*_step*")):
        start = torch.load(o / "start.pt", weights_only=False)
        m = start["model"]
        row = dict(frame=o.name, crossed=m["crossed"], model_gap_ev=m["gap_ev"])
        if (o / "s0_record.npz").exists():
            with np.load(o / "s0_record.npz") as z:
                row["exact_s0"] = float(z["energy_total_ha"])
        if (o / "start_exact.pt").exists():
            ex = torch.load(o / "start_exact.pt", weights_only=False)
            row.update(exact_s1=float(ex["energy"]), exact_s1_converged=bool(ex["converged"]))
            if esmd_dir is not None:
                traj = int(o.name.split("_")[1])
                fm = model_forces(esmd_dir, traj, m["step"])
                if fm is not None:
                    fe = np.asarray(ex["forces_ha_per_bohr"]) * HA_EV / BOHR_ANG
                    d = (fm - fe) * 1000.0
                    row.update(s1_force_rmse_mev_per_ang=float(np.sqrt((d ** 2).mean())),
                               s1_force_max_mev_per_ang=float(np.abs(d).max()),
                               exact_s1_force_rms_mev_per_ang=float(np.sqrt((fe ** 2).mean()) * 1000.0))
        if "exact_s0" in row and "exact_s1" in row:
            row["exact_gap_ev"] = (row["exact_s1"] - row["exact_s0"]) * HA_EV
            if m["s1_energy"] is not None and m["s0_energy"] is not None:
                row["s1_model_minus_exact_ev"] = (m["s1_energy"] - row["exact_s1"]) * HA_EV
                row["s0_model_minus_exact_ev"] = (m["s0_energy"] - row["exact_s0"]) * HA_EV
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--esmd-dir", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ids", type=int, nargs="*", default=None, help="default: every crossed trajectory")
    p.add_argument("--si-npz", type=Path)
    p.add_argument("--rvv10-kernel", type=Path)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--summarize", action="store_true")
    a = p.parse_args()
    if a.prepare:
        ids = a.ids if a.ids else sorted(int(d.name.split("_")[1]) for d in a.esmd_dir.glob("traj_*")
                                         if (d / "CROSSED").exists())
        prepare(a.esmd_dir, a.out, ids, a.si_npz)
    if a.run:
        run(a.out, a.rvv10_kernel)
    if a.summarize:
        summarize(a.out, a.esmd_dir)


if __name__ == "__main__":
    main()
