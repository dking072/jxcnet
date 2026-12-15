#!/usr/bin/env python3
"""Step scan of the ground-state finite-difference check: the S0 energy along random unit directions at several
steps, with repeated cold solves at every geometry, against the analytic force (the force Lagrangian of
scripts/check_lindep_dynamics.py, the energy its ground-state readout).

  run        every geometry x0 + s h u (s = +-1, each step h, each direction u) and x0 itself, --repeats cold solves
             each (free-atom start, fresh context); per solve the energy, the analytic force along u and the SCF
             telemetry of the near-null treatment (dropped count, threshold, smooth tau / softened count, restarts,
             spurious-virtual restart and near-null virtual weight), the Fock builds and the K pair list.
  summarize  per direction and step: D(h) = F_analytic(0) - FD(h) (meV/A) and the Simpson work mismatch
             W(h) = E(+h) - E(-h) + h/3 [F(-h) + 4 F(0) + F(+h)].u (Ha; O(h^5) for an exact force).  Fitted over the
             steps, W(h) = 2 h b + n(h): b is a step-independent force term that is not the derivative of the
             energy (meV/A) and n the energy roughness of the pair of geometries (Ha), compared with the
             same-geometry repeat noise; D(h) - b falls as 1/h where the roughness dominates and grows as h^2 where
             the truncation error of the central difference does.

  line       for a scan on a dense set of steps (a line through x0): along each direction the work mismatch
             W(s) = E(s) - E(0) + int_0^s F.u ds' (--integrate trapezoid, or spline: the integral of the cubic spline
             through the analytic forces, O(ds^4), for long lines with coarse spacing): its slope is the force term
             averaged over the line (meV/A, with its least-squares standard error from the scatter), its scatter about
             the fitted line the energy roughness (Ha), with the lag-1 autocorrelation of that scatter (near 0:
             point-to-point jitter, near 1: steps) and the median same-geometry repeat spread; with --compare, the
             correlation of the roughness between two scans of the same line (e.g. two SCF tolerances: near 1 = a
             function of the geometry, not of the SCF stopping point).  --quantity picks the energy and force:
             ground (the runtime's reported S0 energy), precise (the same energy with FP64 grid terms and FP64
             exchange, run --precise-readout), readout (ground_energy_readout in the FP64 grid mode, FP32 exchange) or
             state (the TDA state of run --state).  The slope resolution is the roughness over the line length, so
             a line of +-0.4 bohr resolves a force term ten times smaller than one of +-0.04 bohr.  Per direction
             also the force's own rounding noise per evaluation (third differences of F along the line; it repeats
             at one geometry, so repeated solves do not show it) and the slope uncertainty it implies (the work
             integral turns it into a random walk: sd ~ noise * sqrt(ds / range), force_term_se_walk_mev_ang, usually
             above the least-squares standard error); --range LO HI fits one continuous segment (a UKS line whose
             SCF switched solution part of the way).

  run --precise-readout  also records, per solve, the S0 energy at the converged density with the grid terms in FP64
             (GeometryContext.precise_point_energy) and the THC exchange in FP64 (energy_precise_ha), and the FP32 and
             FP64 exchange energies: the part of the roughness that is the rounding of the exchange contraction.
  run --state N [--roots R]  also the total energy and analytic force of TDA state N (R roots, residual 1e-7) at
             every point (the S1 force of scripts/qm9_cs_excited_force.py); --z-tolerance / --z-k64: a tighter
             Z-vector solve and FP64 K in the state's force pass (its per-evaluation noise).

Usage: check_fd_step_scan.py run CKPT (--geometry F.json --tag T | --record R.npz) [--directions 4]
           [--steps 0.0025 0.005 0.01 0.02 0.04 | --line H N] [--repeats 2] [--scf-tol 1e-8] [--seed 7]
           [--precise-readout] [--state 1 --roots 3] --output scan.jsonl
       check_fd_step_scan.py summarize scan.jsonl [...] [--json out.json]
       check_fd_step_scan.py line scan.jsonl [--compare other.jsonl] [--integrate trapezoid|spline]
           [--quantity ground|precise|readout|state] [--json out.json]
--line H N: the steps H, 2H, ..., NH (bohr).
Directions: rng(seed).normal((directions, natoms, 3)), each normalized over all atoms (default seed 7);
displacement h u bohr.  The near-null treatment is the model's runtime setting
(MLES_LINDEP_MODE / MLES_LINDEP_THRESHOLD / MLES_SMOOTH_TAUS / MLES_SMOOTH_MIN_ATOMS as in production).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BOHR_ANG = 0.52917721092
HA_MEV_ANG = 27211.386245988 / BOHR_ANG
TELEMETRY = ("lindep_threshold", "lindep_removed", "lindep_restarts", "smooth_tau", "smooth_softened", "smooth_smin",
             "smooth_restarts", "spurious_virtual_restart", "near_null_virtual_weight", "fock_builds",
             "precise_fock_builds", "k_pairs_kept", "k_pairs_total")


def _plain(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def run(a):
    from scripts.runtime_model import load_runtime_model, prepare_runtime
    prepare_runtime(a.checkpoint, "learned")
    try:
        from gpu4pyscf import dft as _gpu  # noqa: F401  (before torch)
    except ImportError:
        pass
    import torch
    from scripts.qm9_cs_excited_force import ground_and_excited_forces
    from scripts.qm9_cs_runtime import GeometryContext
    from scripts.qm9_cs_tda import QM9TDA

    charge = 0
    if a.record is not None:
        rec = np.load(a.record)
        numbers, x0 = rec["numbers"].tolist(), np.asarray(rec["positions_ang"], dtype=np.float64)
        charge = int(json.loads(str(rec["meta"]))["charge"])
        tag = a.tag or a.record.stem
    else:
        data = json.loads(a.geometry.read_text())
        rows = data if isinstance(data, list) else data.get("frames", [data])
        row = next(r for r in rows if a.tag is None or r.get("tag") == a.tag)
        numbers, x0 = row["numbers"], np.asarray(row["positions_ang"], dtype=np.float64)
        charge, tag = int(row.get("charge", 0)), row.get("tag", a.tag)
    numbers = [int(z) for z in numbers]
    model, settings, options = load_runtime_model(a.checkpoint, j_mode="learned")
    rng = np.random.default_rng(a.seed)
    directions = [u / np.linalg.norm(u) for u in rng.normal(size=(a.directions, *x0.shape))]

    def solve(x_ang):
        ctx = GeometryContext(model, numbers, x_ang, charge=charge, k0_mode=str(options["k0_mode"]),
                              one_electron=str(options["one_electron"]), j_mode="learned", keep_force_graph=True)
        scf = ctx.scf(tolerance=a.scf_tol, solver=str(options["solver"]), lindep_threshold=options.get("lindep"))
        extra = _precise_energies(ctx, scf.density) if a.precise_readout else {}
        tda = QM9TDA(ctx, scf)        # the orbital space of the force Lagrangian (no roots: S0 only)
        state_force = None
        if a.state:
            sol = tda.solve(roots=a.roots, tolerance=1e-7, maximum_subspace=200)
            zkw = dict(z_tolerance=a.z_tolerance) if a.z_tolerance else {}
            if a.z_k64:
                zkw["k_dtype"] = torch.float64
            st, _ = ground_and_excited_forces(ctx, scf, tda, sol.eigenvectors[[a.state - 1]], **zkw)
            state_force = np.asarray(st[0]["force"], dtype=np.float64)
            extra.update(state_energy_ha=float(st[0]["energy_ha"]),
                         omegas_ev=[float(w) * 27.211386245988 for w in sol.eigenvalues.flatten()])
            del sol, st
        out, _ = ground_and_excited_forces(ctx, scf, tda, torch.zeros(0, 1, 1, device=ctx.device), release_caches=True)
        info = {k: _plain(ctx.timings[k]) for k in TELEMETRY if k in ctx.timings}
        info.update(extra)
        energy, force = float(out[0]["ground_energy_ha"]), np.asarray(out[0]["force"], dtype=np.float64)
        del ctx, scf, tda, out
        torch.cuda.empty_cache()
        return energy, force, info, state_force

    steps = [round(a.line[0] * k, 10) for k in range(1, int(a.line[1]) + 1)] if a.line else a.steps
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w") as log:
        log.write(json.dumps(dict(kind="meta", checkpoint=str(a.checkpoint), tag=tag, atoms=len(numbers),
                                  steps_bohr=steps, directions=a.directions, repeats=a.repeats, seed=a.seed,
                                  scf_tol=a.scf_tol, lindep=options.get("lindep"),
                                  lindep_mode=settings.get("lindep_mode"),
                                  smooth_taus=settings.get("smooth_taus"), state=a.state,
                                  precise_readout=bool(a.precise_readout))) + "\n")
        for r in range(a.repeats):
            e, f, info, fs = solve(x0)
            if fs is not None:
                info["state_force_along"] = [float((fs * u).sum()) for u in directions]
            log.write(json.dumps(dict(kind="solve", step_bohr=0.0, sign=0, repeat=r, energy_ha=e,
                                      force_along=[float((f * u).sum()) for u in directions],
                                      force_ha_bohr=f.tolist() if r == 0 else None, **info)) + "\n")
            log.flush()
        for h in steps:
            for k, u in enumerate(directions):
                for s in (1, -1):
                    for r in range(a.repeats):
                        e, f, info, fs = solve(x0 + s * h * u * BOHR_ANG)
                        if fs is not None:
                            info["state_force_along"] = float((fs * u).sum())
                        log.write(json.dumps(dict(kind="solve", step_bohr=h, direction=k, sign=s, repeat=r,
                                                  energy_ha=e, force_along=float((f * u).sum()), **info)) + "\n")
                        log.flush()


def _precise_energies(ctx, density):
    """The S0 energy at the converged density as ground_energy_readout reports it in the FP64 grid mode, and the same
    with the THC exchange energy contracted in FP64 (energy_precise_ha); the FP32 / FP64 exchange energies.  Taken
    before the force pass releases the SCF caches."""
    import torch
    from scripts.qm9_cs_runtime import ground_energy_readout
    from scripts.qm9_k_thc_linear import k_context_to
    total, parts = ground_energy_readout(ctx, density, mode="fp64", parts=True)
    p = (0.5 * (density + density.mT)).to(ctx.h)
    with torch.no_grad():
        k64 = 2.0 * float(k_context_to(ctx.k, torch.float64)._single_operator_energy(
            ((p - ctx.p0) * 0.5).double(), operator=False)[0])
    grid64 = getattr(ctx, "b97_tiled", None) is not None and getattr(ctx, "fused", None) is not None
    return dict(energy_readout_ha=total, energy_precise_ha=total - parts["k"] + k64, k_fp32_ha=parts["k"],
                k_fp64_ha=k64, grid_fp64=bool(grid64), parts={k: float(v) for k, v in parts.items()})


def summarize(paths, out_json=None, quantity="ground"):
    ekey, fkey = QUANTITIES[quantity]
    report = {}
    for path in paths:
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        meta = next(r for r in rows if r["kind"] == "meta")
        solves = [r for r in rows if r["kind"] == "solve"]
        center = [r for r in solves if r["sign"] == 0]
        e0 = np.array([r[ekey] for r in center])
        f0 = np.array([r[fkey] for r in center])                      # (repeats, directions), Ha/bohr
        out = dict(tag=meta["tag"], atoms=meta["atoms"], scf_tol=meta["scf_tol"], lindep=meta.get("lindep"),
                   lindep_mode=meta.get("lindep_mode"),
                   center_repeat_spread_ha=float(e0.max() - e0.min()),
                   center_force_repeat_spread_mev_ang=float((f0.max(0) - f0.min(0)).max() * HA_MEV_ANG),
                   telemetry_center={k: center[0].get(k) for k in TELEMETRY if k in center[0]}, directions={})
        noise = []
        changed = []
        for k in range(meta["directions"]):
            per = {}
            hs, ws = [], []
            for h in meta["steps_bohr"]:
                sel = {s: [r for r in solves if r.get("direction") == k and r["step_bohr"] == h and r["sign"] == s]
                       for s in (1, -1)}
                if not sel[1] or not sel[-1]:
                    continue
                ep = np.array([r[ekey] for r in sel[1]])
                em = np.array([r[ekey] for r in sel[-1]])
                fp = np.mean([r[fkey] for r in sel[1]])
                fm = np.mean([r[fkey] for r in sel[-1]])
                noise += [float(ep.max() - ep.min()), float(em.max() - em.min())]
                for r in sel[1] + sel[-1]:
                    for key in ("lindep_removed", "smooth_softened", "spurious_virtual_restart", "lindep_threshold",
                                "k_pairs_kept"):
                        if key in r and r[key] != center[0].get(key):
                            changed.append(dict(direction=k, step_bohr=h, sign=r["sign"], key=key, value=r[key],
                                                center=center[0].get(key)))
                fd = -(ep.mean() - em.mean()) / (2 * h)
                fa = float(f0[:, k].mean())
                w = (ep.mean() - em.mean()) + h / 3 * (fm + 4 * fa + fp)
                per[str(h)] = dict(fd_mev_ang=fd * HA_MEV_ANG, analytic_mev_ang=fa * HA_MEV_ANG,
                                   deviation_mev_ang=(fa - fd) * HA_MEV_ANG, simpson_mismatch_ha=float(w),
                                   repeat_spread_ha=[float(ep.max() - ep.min()), float(em.max() - em.min())])
                hs.append(h)
                ws.append(w)
            hs, ws = np.array(hs), np.array(ws)
            entry: dict = dict(steps=per)
            if len(hs) >= 2:
                b = float((2 * hs * ws).sum() / (4 * hs * hs).sum())    # W = 2 h b + n, least squares through 0
                n = ws - 2 * hs * b
                entry.update(force_term_mev_ang=b * HA_MEV_ANG, roughness_rms_ha=float(np.sqrt((n ** 2).mean())))
            out["directions"][str(k)] = entry
        out["repeat_spread_ha_median_max"] = [float(np.median(noise)), float(np.max(noise))] if noise else None
        out["telemetry_changes"] = changed
        report[meta["tag"] + ":" + Path(path).stem] = out
    text = json.dumps(report, indent=1)
    if out_json:
        Path(out_json).write_text(text + "\n")
    print(text)


QUANTITIES = dict(ground=("energy_ha", "force_along"), precise=("energy_precise_ha", "force_along"),
                  readout=("energy_readout_ha", "force_along"), state=("state_energy_ha", "state_force_along"))


def _line_points(path, quantity="ground", max_residual=None):
    """{direction: (s, E, F.u)} of a line scan: per displacement s (bohr) the mean energy and analytic force over the
    repeats, plus the median same-geometry repeat spread.  ``max_residual``: leave out solves whose SCF residual is
    above it (the force is exact only at a stationary density)."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    meta = next(r for r in rows if r["kind"] == "meta")
    solves = [r for r in rows if r["kind"] == "solve"]
    ekey, fkey = QUANTITIES[quantity]
    out, spreads = {}, []
    for k in range(meta["directions"]):
        pts = {}
        for r in solves:
            if max_residual is not None and r.get("residual", 0.0) > max_residual:
                continue
            if r["sign"] == 0:
                s, f = 0.0, r[fkey][k]
            elif r.get("direction") != k:
                continue
            else:
                s, f = r["sign"] * r["step_bohr"], r[fkey]
            pts.setdefault(round(s, 8), []).append((r[ekey], f))
        s = np.array(sorted(pts))
        e = np.array([np.mean([v[0] for v in pts[x]]) for x in s])
        f = np.array([np.mean([v[1] for v in pts[x]]) for x in s])
        spreads += [float(np.ptp([v[0] for v in pts[x]])) for x in s if len(pts[x]) > 1]
        out[k] = (s, e, f)
    return meta, out, (float(np.median(spreads)) if spreads else None)


def _work_residual(s, e, f, integrate="trapezoid"):
    """Slope of the work mismatch W(s) = E(s) - E(0) + int_0^s F ds' (Ha/bohr), its least-squares standard error, the
    residual about the fitted line (Ha) and W itself.  A segment without s = 0 is referred to its point nearest to 0
    (the slope does not depend on the reference point)."""
    i0 = int(np.argmin(np.abs(s)))
    if integrate == "spline":
        from scipy.interpolate import CubicSpline
        integral = CubicSpline(s, f).antiderivative()(s)
    else:
        integral = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(s))])
    w = (e - e[i0]) + (integral - integral[i0])
    slope, intercept = np.polyfit(s, w, 1)
    rough = w - (slope * s + intercept)
    se = float(np.sqrt((rough ** 2).sum() / max(len(s) - 2, 1) / ((s - s.mean()) ** 2).sum()))
    return slope, rough, se, w


def line(path, compare=None, out_json=None, integrate="trapezoid", quantity="ground", window=None, max_residual=None):
    meta, dirs, spread = _line_points(path, quantity, max_residual)
    other = _line_points(compare, quantity, max_residual)[1] if compare else None
    if window is not None:
        lo, hi = window
        keep = {k: (s >= lo - 1e-9) & (s <= hi + 1e-9) for k, (s, _, _) in dirs.items()}
        dirs = {k: tuple(x[keep[k]] for x in v) for k, v in dirs.items()}
        if other is not None:
            other = {k: tuple(x[keep[k]] for x in v) for k, v in other.items()}
    out = dict(tag=meta["tag"], atoms=meta["atoms"], scf_tol=meta["scf_tol"], points=int(len(dirs[0][0])),
               quantity=quantity, integrate=integrate, line_bohr=[float(dirs[0][0].min()), float(dirs[0][0].max())],
               window_bohr=list(window) if window else None, max_residual=max_residual,
               repeat_spread_ha_median=spread, directions={})
    for k, (s, e, f) in dirs.items():
        slope, rough, se, w = _work_residual(s, e, f, integrate)
        # per-evaluation force noise from third differences (the smooth part cancels to third order in ds)
        noise = float(np.sqrt((np.diff(f, 3) ** 2).mean() / 20)) if len(f) > 4 else float("nan")
        walk = noise * float(np.sqrt(np.diff(s).mean() / np.ptp(s)))
        entry = dict(force_term_mev_ang=float(slope * HA_MEV_ANG), force_term_se_mev_ang=float(se * HA_MEV_ANG),
                     force_noise_mev_ang=noise * HA_MEV_ANG, force_term_se_walk_mev_ang=walk * HA_MEV_ANG,
                     roughness_rms_ha=float(np.sqrt((rough ** 2).mean())),
                     roughness_lag1_autocorrelation=float(np.corrcoef(rough[:-1], rough[1:])[0, 1]),
                     energy_range_mha=float(1000 * np.ptp(e)), force_range_mev_ang=float(np.ptp(f) * HA_MEV_ANG))
        if other is not None:
            entry["roughness_correlation_with_compare"] = float(
                np.corrcoef(rough, _work_residual(*other[k], integrate)[1])[0, 1])
        out["directions"][str(k)] = entry
    text = json.dumps(out, indent=1)
    if out_json:
        Path(out_json).write_text(text + "\n")
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("run")
    q.add_argument("checkpoint")
    q.add_argument("--geometry", type=Path, default=None)
    q.add_argument("--record", type=Path, default=None, help="teacher record npz (numbers, positions_ang, meta)")
    q.add_argument("--tag", default=None)
    q.add_argument("--directions", type=int, default=4)
    q.add_argument("--steps", type=float, nargs="+", default=[0.0025, 0.005, 0.01, 0.02, 0.04])
    q.add_argument("--repeats", type=int, default=2)
    q.add_argument("--scf-tol", type=float, default=1e-8)
    q.add_argument("--seed", type=int, default=7)
    q.add_argument("--line", type=float, nargs=2, default=None, metavar=("H", "N"),
                   help="steps H, 2H, ..., NH bohr instead of --steps")
    q.add_argument("--precise-readout", action="store_true")
    q.add_argument("--state", type=int, default=0, help="also TDA state N (0: S0 only)")
    q.add_argument("--roots", type=int, default=3)
    q.add_argument("--z-tolerance", type=float, default=None, help="--state: Z-vector tolerance (default the "
                   "runtime's 1e-5)")
    q.add_argument("--z-k64", action="store_true", help="--state: the force pass with FP64 K (CPHF and kernels)")
    q.add_argument("--output", type=Path, required=True)
    s = sub.add_parser("summarize")
    s.add_argument("scans", nargs="+")
    s.add_argument("--quantity", default="ground", choices=("ground", "precise", "readout", "state"))
    s.add_argument("--json", default=None)
    w = sub.add_parser("line")
    w.add_argument("scan")
    w.add_argument("--compare", default=None)
    w.add_argument("--integrate", default="trapezoid", choices=("trapezoid", "spline"))
    w.add_argument("--quantity", default="ground", choices=tuple(QUANTITIES))
    w.add_argument("--range", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    w.add_argument("--max-residual", type=float, default=None, help="leave out solves with a larger SCF residual")
    w.add_argument("--json", default=None)
    a = p.parse_args()
    if a.cmd == "run":
        run(a)
    elif a.cmd == "line":
        line(a.scan, a.compare, a.json, a.integrate, a.quantity, a.range, a.max_residual)
    else:
        summarize(a.scans, a.json, a.quantity)


if __name__ == "__main__":
    main()
