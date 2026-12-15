#!/usr/bin/env python3
"""Does the canonical-orthogonalization cleanup (overlap directions below a threshold dropped) keep ground-state dynamics
smooth and conservative?  Velocity-Verlet NVE on S0 with the production runtime (ModelEngine settings: linear
runtime, pair-RI K0, the configured lindep threshold), logging every step:

  removed   number of dropped overlap directions (a change = a jump in the variational space)
  threshold the lindep threshold the SCF ended with (the auto cascade may fall back from 1e-4 to 1e-3)
  e_pot, e_kin, e_tot (Ha)
  work_err  dE_pot - (-(F_n + F_n+1)/2 . dx): the step's energy change against the work of the forces (Ha); its
            systematic part is the force term the truncated basis omits, a spike marks a jump in the energy.

Usage: check_lindep_dynamics.py CHECKPOINT --geometry G.json [--tag T] --output out.jsonl [--steps 300] [--dt-fs 0.5]
       [--temperature 300] [--seed 0] [--lindep auto|none|<threshold>] [--resume]
G.json: {"numbers": [...], "positions_ang": [[...]]} or a list of such (with "tag"), as the F4 frame files.
--resume: the NVE state (positions, velocities, forces) is saved next to the output every --restart-every steps and an
interrupted run continues from it (models with a free-atom SCF start at every step: the continuation is the same
trajectory up to GPU round-off).

Any model (scripts/runtime_model.py loads the checkpoint with its runtime settings; the family is detected, --tm is
accepted for compatibility): the production runtime (local one-electron + J0, pair-RI K0, the force Lagrangian),
--one-electron dense / --k0 exact as comparison modes.  The transition-metal model (M3) warm-starts each SCF from the
previous step's density; --free-atoms / --pair-ri-tables override its runtime settings.  --record takes the geometry
and charge from a teacher record (npz).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

BOHR_ANG = 0.529177210903
AMU = 1822.888486209
FS = 41.341373335


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--geometry", type=Path, default=None)
    p.add_argument("--record", type=Path, default=None, help="teacher record npz (numbers, positions_ang, charge)")
    p.add_argument("--tm", action="store_true", help="transition-metal model (see above)")
    p.add_argument("--free-atoms", type=Path, default=None)
    p.add_argument("--pair-ri-tables", default="")
    p.add_argument("--j", choices=("exact", "learned"), default="learned")
    p.add_argument("--k0", choices=("exact", "pair_ri"), default="pair_ri", help="K0 (pair_ri: integral-free)")
    p.add_argument("--one-electron", choices=("local", "dense"), default=None,
                   help="default: the model's runtime settings (local)")
    p.add_argument("--lindep-mode", choices=("hard", "smooth"), default=None,
                   help="MLES_LINDEP_MODE (smooth: scripts/smooth_metric.py with lindep auto)")
    p.add_argument("--smooth-taus", default=None, help="MLES_SMOOTH_TAUS (TM default 1e-3; the runtime ladder 1e-4,1e-3 is M1's)")
    p.add_argument("--smooth-profile", choices=("gauss", "step"), default=None,
                   help="MLES_SMOOTH_PROFILE (scripts/smooth_metric.py; default gauss)")
    p.add_argument("--smooth-width", default=None, help="MLES_SMOOTH_WIDTH (step profile, relative)")
    p.add_argument("--shard", default="", help="ignored (evaluation-runner compatibility)")
    p.add_argument("--tag", default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--dt-fs", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=300.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lindep", default=None, help="override MLES_LINDEP_THRESHOLD (auto, none, or a number)")
    p.add_argument("--fd", type=int, default=0, help="instead of NVE: central finite differences of the energy for "
                   "this many random (atom, axis) components against the analytic force")
    p.add_argument("--fd-step", type=float, default=0.005, help="bohr")
    p.add_argument("--resume", action="store_true", help="NVE: continue from <output>.restart.npz if it exists")
    p.add_argument("--restart-every", type=int, default=20, help="NVE with --resume: steps between restart files")
    a = p.parse_args()
    if a.lindep is not None:
        os.environ["MLES_LINDEP_THRESHOLD"] = a.lindep
    if a.lindep_mode:
        os.environ["MLES_LINDEP_MODE"] = a.lindep_mode
    if a.smooth_taus:
        os.environ["MLES_SMOOTH_TAUS"] = a.smooth_taus
    if a.smooth_profile:
        os.environ["MLES_SMOOTH_PROFILE"] = a.smooth_profile
    if a.smooth_width:
        os.environ["MLES_SMOOTH_WIDTH"] = a.smooth_width
    if a.free_atoms:
        os.environ["MLES_FREE_ATOMS"] = str(a.free_atoms)
    if a.pair_ri_tables:
        os.environ["MLES_PAIR_RI_TABLES"] = a.pair_ri_tables
    # the model's runtime settings (functional, free atoms, J grid, pair-RI tables, near-null tau) before any runtime
    # module is imported (MLES_FUNCTIONAL is read at import)
    from scripts.runtime_model import load_runtime_model, prepare_runtime
    family = prepare_runtime(a.checkpoint, a.j)["family"]
    try:
        from gpu4pyscf import dft as _gpu  # noqa: F401
    except ImportError:
        pass
    import torch
    from pyscf.data import elements
    from scripts.qm9_cs_excited_force import ground_and_excited_forces
    from scripts.qm9_cs_runtime import GeometryContext
    from scripts.qm9_cs_tda import QM9TDA
    charge = 0
    if a.record is not None:
        rec = np.load(a.record)
        row = dict(numbers=rec["numbers"].tolist(), positions_ang=np.asarray(rec["positions_ang"]).tolist())
        charge = int(json.loads(str(rec["meta"]))["charge"])
    else:
        data = json.loads(a.geometry.read_text())
        rows = data if isinstance(data, list) else data.get("frames", [data])
        row = next(r for r in rows if a.tag is None or r.get("tag") == a.tag)
        charge = int(row.get("charge", 0))
    numbers = [int(z) for z in row["numbers"]]
    x = np.asarray(row["positions_ang"], dtype=np.float64) / BOHR_ANG                 # bohr
    mass = np.array([elements.MASSES[z] for z in numbers]) * AMU
    model, settings, options = load_runtime_model(a.checkpoint, j_mode=a.j)
    one_electron = a.one_electron or options["one_electron"]
    warm = family == "tm"          # TM: warm start from the previous step (M1 keeps the free-atom start of its runs)
    previous = {}

    def evaluate(xb):
        # the Lagrangian force path: it maps the smooth-metric Pulay term (MLES_LINDEP_MODE=smooth); the energy is its
        # ground-state readout (h:P + ref:(P - P0/2) + E_learned + E_nn + dispersion, the penalty included in h)
        ctx = GeometryContext(model, numbers, xb * BOHR_ANG, charge=charge, k0_mode=a.k0, one_electron=one_electron,
                              j_mode=a.j, keep_force_graph=True)
        scf = ctx.scf(tolerance=5e-7, solver=options["solver"], lindep_threshold=options.get("lindep"),
                      guess=previous.get("density") if warm else None)
        if warm:
            previous["density"] = scf.density.detach().double().clone()
        tda = QM9TDA(ctx, scf)        # the orbital space of the force Lagrangian (no roots solved: S0 only)
        out, _ = ground_and_excited_forces(ctx, scf, tda, torch.zeros(0, 1, 1, device=ctx.device),
                                           release_caches=True)       # (the context is discarded after the step)
        info = dict(removed=int(ctx.timings.get("lindep_removed", 0)), threshold=ctx.timings.get("lindep_threshold"),
                    tau=ctx.timings.get("smooth_tau"), builds=int(ctx.timings.get("fock_builds", 0)),
                    scf_restarts=int(ctx.timings.get("smooth_restarts", 0) + ctx.timings.get("lindep_restarts", 0)))
        energy, force = float(out[0]["ground_energy_ha"]), np.asarray(out[0]["force"], dtype=np.float64)
        if warm:
            del ctx, scf, tda
            torch.cuda.empty_cache()
        return energy, force, info

    rng = np.random.default_rng(a.seed)
    if a.fd:
        e0, f0, info0 = evaluate(x)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        with a.output.open("w") as log:
            for _ in range(a.fd):
                atom, axis = int(rng.integers(len(numbers))), int(rng.integers(3))
                xp, xm = x.copy(), x.copy()
                xp[atom, axis] += a.fd_step
                xm[atom, axis] -= a.fd_step
                ep, _, infop = evaluate(xp)
                em, _, infom = evaluate(xm)
                fd = -(ep - em) / (2 * a.fd_step)
                row = dict(atom=atom, axis=axis, analytic=float(f0[atom, axis]), fd=fd,
                           error_mev_ang=(float(f0[atom, axis]) - fd) * 27211.386 / BOHR_ANG,
                           removed=[info0["removed"], infop["removed"], infom["removed"]],
                           threshold=info0["threshold"])
                log.write(json.dumps(row) + "\n"); log.flush()
        return
    kt = a.temperature / 315775.02480407
    v = rng.normal(size=x.shape) * np.sqrt(kt / mass)[:, None]
    v -= (mass[:, None] * v).sum(0) / mass.sum()
    dt = a.dt_fs * FS
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.resume and warm:
        raise ValueError("--resume needs a model whose SCF starts from the free atoms at every step")
    restart = a.output.with_name(a.output.name + ".restart.npz")
    first = 0
    if a.resume and restart.exists() and a.output.exists():
        state = np.load(restart)
        if not np.array_equal(state["numbers"], numbers) or float(state["dt_fs"]) != a.dt_fs:
            raise ValueError(f"{restart} belongs to another run")
        first, x, v, f = int(state["step"]), state["x"], state["v"], state["f"]
        e, e0, info = float(state["e"]), float(state["e0"]), json.loads(str(state["info"]))
        kept = [line for line in a.output.read_text().splitlines() if line.strip() and json.loads(line)["step"] < first]
        a.output.write_text("".join(line + "\n" for line in kept))
        log = a.output.open("a")
    else:
        log = a.output.open("w")
        e, f, info = evaluate(x)
        e0 = None
    for step in range(first, a.steps + 1):
        e_kin = float(0.5 * (mass[:, None] * v * v).sum())
        e0 = e + e_kin if e0 is None else e0
        row = dict(step=step, time_fs=step * a.dt_fs, e_pot=e, e_kin=e_kin, e_tot=e + e_kin,
                   drift_mha=1000 * (e + e_kin - e0), **info)
        if step == a.steps:
            log.write(json.dumps(row) + "\n"); log.flush()
            break
        tick = time.perf_counter()
        v_half = v + 0.5 * dt * f / mass[:, None]
        dx = dt * v_half
        x = x + dx
        e_new, f_new, info = evaluate(x)
        v = v_half + 0.5 * dt * f_new / mass[:, None]
        row["work_err_ha"] = (e_new - e) + float((0.5 * (f + f_new) * dx).sum())
        row["step_s"] = round(time.perf_counter() - tick, 2)
        log.write(json.dumps(row) + "\n"); log.flush()
        e, f = e_new, f_new
        if a.resume and (step + 1) % a.restart_every == 0:
            scratch = restart.with_name(restart.name + ".tmp.npz")
            np.savez(scratch, step=step + 1, x=x, v=v, f=f, e=e, e0=e0, info=json.dumps(info), numbers=numbers,
                     dt_fs=a.dt_fs)
            os.replace(scratch, restart)


if __name__ == "__main__":
    main()
