#!/usr/bin/env python3
"""Exact-component ROKS S1 dynamics (the teacher) from the deposited hydrated-electron ESMD initial conditions: the
trajectory-level check of the fast runtime's HAT / PCET branching (scripts/hydrated_electron_esmd_analysis.py).

Same protocol as scripts/pbeh40_fast_md.py --state s1 --si-id N --masses ase: x0 and v0 from the deposited frames 0
and 1 (v0 = (x1 - x0) / dt - F0 dt / 2m), velocity Verlet with 0.5 fs, E_S1 = 2 E[M] - E[T]
(scripts/pbeh40_exact_roks.ExactPBEh40ROKS, every term exact).  The vertical S1 state is the fast model's ROKS
solution at x0 from its S0 HOMO -> LUMO (exactly the fast ESMD start), then optimized with the exact functional, so
both runs leave from the same S1 state; every later step starts from the previous step's exact orbitals
(ROKSMixin.predict; default), or with ``--extrapolate 1`` / ``--warm-metric 1`` under the fast MD's own warm policy
(scripts/pbeh40_fast_md.py --state s1 defaults): the previous orbitals projected on the Kolafa ASPC-extrapolated class
projectors, and the previous step's L-BFGS pairs seeding the metric, both reset when the hole or electron changes
character (open-orbital overlap < 0.9).  ``step_s`` is the step's whole wall time (cell and mesh setup, SCF, forces).  No S0 (an exact S0 SCF costs ~25 min); the run is compared with the fast and the deposited
CP2K trajectories by geometry offline.  Writes md.jsonl, trajectory.xyz (positions, forces) and checkpoint.pt every
step, and restarts from the checkpoint.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from gpu4pyscf import dft as _gpu  # noqa: F401  (before torch)
import cupy as cp
import torch

BOHR_ANG = 0.529177210903
FS_AU = 1.0 / 0.024188843265857
AMU_ME = 1822.888486209
KB_HA = 3.166811563e-6
MASS_ASE = {1: 1.008, 8: 15.999}


def minimum_image(d, lengths):
    return d - lengths * np.round(d / lengths)


def vertical_s1(numbers, x0_ang, cell_ang, a):
    """The fast model's S1 orbitals at x0 from its converged S0 (as scripts/pbeh40_fast_md.py --state s1)."""
    from scripts.pbeh40_fast_roks import FastPBEh40ROKS
    rec = dict(atomic_numbers=numbers, positions_angstrom=x0_ang, cell_angstrom=cell_ang,
               cell_bohr=cell_ang / BOHR_ANG, basis_id=np.asarray("gth-dzvp"))
    model = FastPBEh40ROKS(rec, checkpoint=a.checkpoint, k0_tables=a.k0_tables, rvv10_kernel=a.rvv10_kernel,
                           architecture_config=a.architecture_config, exchange_checkpoint=a.exchange_checkpoint,
                           work_dir=a.output / "build", mesh=a.mesh[0] if len(a.mesh) == 1 else list(a.mesh))
    model.prepare(torch.as_tensor(x0_ang / BOHR_ANG, dtype=torch.float64, device=model.dev))
    s0 = model.scf(model.cold_orbitals(), tol_grad=1e-5, max_cycle=80)
    res = model.roks(s0["mo_coeff"], tol=1e-4)
    out = dict(c=res["c"].detach().cpu(), s0_energy=s0["energy"], s1_energy=res["energy"])
    del model
    torch.cuda.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("si_npz", type=Path)
    p.add_argument("--mesh", type=int, nargs="+", default=[161],
                   help="uniform mesh of the fast model that supplies the start orbitals and the t = 0 forces (one size, "
                        "cubic, or three for a supercell)")
    p.add_argument("--si-id", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=140)
    p.add_argument("--dt-fs", type=float, default=0.5)
    p.add_argument("--tol", type=float, default=1e-4)
    p.add_argument("--max-iter", type=int, default=60)
    p.add_argument("--exchange", choices=["shared", "channels"], default="shared")
    p.add_argument("--wall-limit-hours", type=float, default=1e9)
    p.add_argument("--extrapolate", type=int, default=0, choices=[0, 1],
                   help="1: ASPC-extrapolated start orbitals (the fast MD default); 0: previous orbitals only")
    p.add_argument("--aspc", type=int, default=2, help="Kolafa ASPC predictor order K (uses K + 2 past projectors)")
    p.add_argument("--warm-metric", type=int, default=0, choices=[0, 1],
                   help="1: the previous step's L-BFGS pairs seed the metric (the fast MD default)")
    p.add_argument("--rvv10-kernel", type=Path, default=Path("runs/pbeh40_k0/rVV10_kernel_table.dat"))
    p.add_argument("--checkpoint", type=Path, default=Path("runs/m2_joint/c2oo_s4000/best_xc.pt"))
    p.add_argument("--k0-tables", type=Path, default=Path("runs/pbeh40_k0/pair_ri_k0_gth_dzvp_b17.pt"))
    p.add_argument("--exchange-checkpoint", type=Path, default=Path("runs/m2_joint/c2oo_s4000/best_x.pt"))
    p.add_argument("--architecture-config", type=Path,
                   default=Path("runs/w64_spherical_transport_pilot_20261006/parent/w64-qualify-o16-h8-a110.json"))
    a = p.parse_args()
    from scripts.pbeh40_exact_roks import ExactPBEh40ROKS
    from scripts.pbeh40_rvv10_periodic import Contract
    t_start = time.perf_counter()
    a.output.mkdir(parents=True, exist_ok=True)
    z = np.load(a.si_npz)
    k = int(np.nonzero(z["ids"] == a.si_id)[0][0])
    numbers = np.asarray(z["numbers"])
    cell = np.asarray(z["cell_angstrom"])
    lengths = np.diag(cell) / BOHR_ANG
    masses = np.array([MASS_ASE[int(q)] for q in numbers])[:, None] * AMU_ME
    dt = a.dt_fs * FS_AU
    contract = Contract(rvv10_kernel=str(a.rvv10_kernel))
    ck_path, log_path, xyz_path = a.output / "checkpoint.pt", a.output / "md.jsonl", a.output / "trajectory.xyz"

    from scripts.pbeh40_fast_md import aspc_coefficients
    warm = dict(history=[], pairs=None)       # ASPC projector history (newest first) and L-BFGS pairs, on the host

    def evaluate(x_bohr, c):
        torch.cuda.synchronize()
        t_step = time.perf_counter()
        x_ang = (x_bohr % lengths) * BOHR_ANG
        exact = ExactPBEh40ROKS(numbers, x_ang, cell, contract=contract, exchange=a.exchange)
        cp.cuda.get_current_stream().synchronize()
        t0 = time.perf_counter()
        dev = exact.dev
        c_prev = torch.as_tensor(c, dtype=torch.float64, device=dev)
        hist = [q.to(dev) for q in warm["history"]]
        order = min(a.aspc, len(hist) - 2) if a.extrapolate else -1
        c_dev = exact.predict(c_prev, hist, aspc_coefficients(order) if order >= 0 else None)
        pairs = [tuple(v.to(dev) for v in pr) for pr in warm["pairs"]] if a.warm_metric and warm["pairs"] else None
        res = exact.roks(c_dev, tol=a.tol, max_iter=a.max_iter, lagged_rvv10=False, pairs=pairs)
        cp.cuda.get_current_stream().synchronize()
        t_scf = time.perf_counter() - t0
        nc = exact.nocc - 1
        ov = (c_prev[:, nc:nc + 2].mT @ exact.g["s"] @ res["c"][:, nc:nc + 2]).diagonal().abs()
        jump = float(ov.min())
        if jump < 0.9:                      # the hole or electron changed character: restart extrapolation and metric
            hist, new_pairs = [], None
        else:
            new_pairs = res.get("pairs")
        warm["history"] = [q.cpu() for q in ([exact.projectors(res["c"])] + hist)[:a.aspc + 2]] if a.extrapolate else []
        warm["pairs"] = [tuple(v.detach().cpu() for v in pr) for pr in new_pairs] if a.warm_metric and new_pairs else None
        force, _ = exact.roks_forces()
        cp.cuda.get_current_stream().synchronize()
        now = time.perf_counter()
        out = dict(energy=float(res["energy"]), converged=bool(res["converged"]), evaluations=int(res["iterations"]),
                   gradient=float(res["gradient"]), scf_s=t_scf, total_s=now - t0, setup_s=t0 - t_step,
                   step_s=now - t_step, open_overlap=jump)
        c_new = res["c"].detach().cpu()
        del exact, res
        cp.get_default_memory_pool().free_all_blocks()
        torch.cuda.empty_cache()
        return np.asarray(force), c_new, out

    def log(step, x, v, force, energy, info):
        ekin = 0.5 * float((masses * v ** 2).sum())
        row = dict(step=step, time_fs=step * a.dt_fs, potential_ha=energy, kinetic_ha=ekin, conserved_ha=energy + ekin,
                   temperature_k=2.0 * ekin / ((3 * len(numbers) - 3) * KB_HA), **info)
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        with open(xyz_path, "a") as f:
            f.write(f"{len(numbers)}\nLattice=\"{cell[0, 0]:.6f} 0 0 0 {cell[1, 1]:.6f} 0 0 0 {cell[2, 2]:.6f}\" "
                    f"Properties=species:S:1:pos:R:3:forces:R:3 step={step} energy={energy:.10f} pbc=\"T T T\"\n")
            for q, r, fr in zip(numbers, x * BOHR_ANG, force * 27.211386245988 / BOHR_ANG):
                f.write(f"{'O' if q == 8 else 'H'} {r[0]:.6f} {r[1]:.6f} {r[2]:.6f} {fr[0]:.6f} {fr[1]:.6f} {fr[2]:.6f}\n")
        print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)

    if ck_path.exists():
        ck = torch.load(ck_path, weights_only=False)
        x, v, force, c, step = ck["x"], ck["v"], ck["force"], ck["c"], ck["step"]
        print(json.dumps(dict(event="restart", step=step)), flush=True)
    else:
        x0 = np.asarray(z["x0"][k]) / BOHR_ANG
        x1 = np.asarray(z["x1"][k]) / BOHR_ANG
        start = vertical_s1(numbers, (x0 % lengths) * BOHR_ANG, cell, a)
        print(json.dumps(dict(event="vertical_start", fast_s0_ha=start["s0_energy"], fast_s1_ha=start["s1_energy"],
                              fast_vertical_ev=(start["s1_energy"] - start["s0_energy"]) * 27.211386245988)), flush=True)
        x, step = x0, 0
        force, c, info = evaluate(x, start["c"])
        v = minimum_image(x1 - x0, lengths) / dt - 0.5 * dt * force / masses
        log(step, x, v, force, info.pop("energy"), info)
        torch.save(dict(x=x, v=v, force=force, c=c, step=step), ck_path)
    while step < a.steps:
        if (time.perf_counter() - t_start) / 3600.0 > a.wall_limit_hours:
            print(json.dumps(dict(event="wall_limit", step=step)), flush=True)
            break
        v_half = v + 0.5 * dt * force / masses
        x = x + dt * v_half
        step += 1
        force, c, info = evaluate(x, c)
        v = v_half + 0.5 * dt * force / masses
        log(step, x, v, force, info.pop("energy"), info)
        torch.save(dict(x=x, v=v, force=force, c=c, step=step), ck_path)


if __name__ == "__main__":
    main()
