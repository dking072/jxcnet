#!/usr/bin/env python3
"""Vertical S1 - S0 (ROKS) of the fast PBEh(40)-rVV10 runtime at the initial geometries of the deposited
excited-state MD trajectories (Diaz Miron et al., Nat. Commun. 2026; Zenodo 17714130, 01_ESMDtrajectories), against the
CP2K values in energies_<n>.dat (t = 0: E_S0 = 0, E_S1 = the vertical energy).

Input: an .npz made by --pack from the SI directory (positions of frames 0 and 1 of every trajectory, reference gaps),
so the cluster jobs need no SI copy.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

BOHR_ANG = 0.529177210903
BOX_ANG = 12.42


def read_frames(path, count=2):
    """First ``count`` frames (192 atoms; the trailing Cl marks the electron centre and is dropped)."""
    lines = Path(path).read_text().splitlines()
    frames, symbols, i = [], None, 0
    while i < len(lines) and len(frames) < count:
        n = int(lines[i].split()[0])
        rows = [l.split() for l in lines[i + 2:i + 2 + n]]
        keep = [r for r in rows if r[0] in ("O", "H")]
        symbols = [r[0] for r in keep]
        frames.append(np.array([[float(v) for v in r[1:4]] for r in keep]))
        i += 2 + n
    return symbols, frames


def pack(si_dir, output):
    trajectories = sorted(Path(si_dir).glob("trajectory_*.xyz"), key=lambda p: int(re.findall(r"\d+", p.name)[-1]))
    ids, x0, x1, gaps, symbols = [], [], [], [], None
    for path in trajectories:
        n = int(re.findall(r"\d+", path.name)[-1])
        symbols, frames = read_frames(path)
        energies = np.loadtxt(Path(si_dir) / f"energies_{n}.dat")
        ids.append(n); x0.append(frames[0]); x1.append(frames[1]); gaps.append(energies[0, 2] - energies[0, 1])
    numbers = np.array([8 if s == "O" else 1 for s in symbols])
    np.savez(output, ids=np.array(ids), x0=np.array(x0), x1=np.array(x1), reference_gap_ev=np.array(gaps),
             numbers=numbers, cell_angstrom=np.eye(3) * BOX_ANG)
    print(json.dumps(dict(packed=len(ids), output=str(output))))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pack", type=Path, default=None, help="SI 01_ESMDtrajectories directory -> write --input")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, default=None, help="jsonl of per-trajectory vertical energies")
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--tasks", type=int, default=1)
    p.add_argument("--checkpoint", default="runs/m2_joint/c2oo_s4000/best_xc.pt")
    p.add_argument("--k0-tables", default="runs/pbeh40_k0/pair_ri_k0_gth_dzvp_b17.pt")
    p.add_argument("--rvv10-kernel", default="runs/pbeh40_k0/rVV10_kernel_table.dat")
    p.add_argument("--exchange-checkpoint", default="runs/m2_joint/c2oo_s4000/best_x.pt")
    p.add_argument("--exchange-rule", type=int, nargs=3, default=(8, 4, 50))
    p.add_argument("--architecture-config", default=None)
    a = p.parse_args()
    if a.pack is not None:
        pack(a.pack, a.input)
        return
    import torch
    from scripts.pbeh40_fast_roks import FastPBEh40ROKS
    z = np.load(a.input)
    rec = dict(atomic_numbers=z["numbers"], positions_angstrom=z["x0"][0], cell_angstrom=z["cell_angstrom"],
               cell_bohr=z["cell_angstrom"] / BOHR_ANG, basis_id=np.asarray("gth-dzvp"))
    kw = dict(checkpoint=a.checkpoint, k0_tables=a.k0_tables, rvv10_kernel=a.rvv10_kernel,
              exchange_checkpoint=a.exchange_checkpoint, exchange_rule=tuple(a.exchange_rule))
    if a.architecture_config:
        kw["architecture_config"] = a.architecture_config
    model = FastPBEh40ROKS(rec, **kw)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.output.exists():
        done = {json.loads(l)["id"] for l in a.output.read_text().splitlines() if l}
    log = a.output.open("a")
    for k in range(a.task, len(z["ids"]), a.tasks):
        n = int(z["ids"][k])
        if n in done:
            continue
        tick = time.perf_counter()
        r = torch.as_tensor(z["x0"][k] / BOHR_ANG, dtype=torch.float64, device=model.dev)
        model.prepare(r)
        s0 = model.scf(model.cold_orbitals(), tol_grad=1e-5, max_cycle=80)
        s1 = model.roks(s0["mo_coeff"], tol=1e-4, max_iter=200)
        row = dict(id=n, s0_energy=s0["energy"], s1_energy=s1["energy"], s0_cycles=s0["cycles"],
                   s1_evaluations=s1["iterations"], converged=bool(s0["converged"] and s1["converged"]),
                   vertical_ev=(s1["energy"] - s0["energy"]) * 27.211386245988,
                   reference_ev=float(z["reference_gap_ev"][k]), seconds=round(time.perf_counter() - tick, 1))
        log.write(json.dumps(row) + "\n"); log.flush()
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
