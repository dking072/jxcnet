#!/usr/bin/env python3
"""Like-for-like force accuracy and cost of the model vs the teacher on frames of the organic-photochemistry runs.

Frames (numbers, positions, electronic state) come from the ESIPT driver (scripts/espt_methyl_salicylate.py: S0 / S1
minima, S1-relaxed scan points, keto*) or from kappa-TSH trajectories (scripts/nonadiabatic_ktsh.py, frames saved
with --save-positions-every).  Each frame is evaluated by
  model   : the linear runtime (SCF + TDA roots + the analytic force of the state), nonadiabatic_ktsh.ModelEngine;
  teacher : GPU4PySCF wB97X-D/def2-SVPD RKS + TDA + TDA gradient (grid 4) + CHG, nonadiabatic_ktsh.TeacherEngine,
on the same GPU in the same job; the first frame is evaluated once more before timing (compilation / CuPy kernel
caches).  Per frame: S0..Sn energies, the force of the state, wall time of each engine (synchronized).  The teacher
keeps TDA roots below 1e-3 Ha (GPU4PySCF drops them by default, the model does not; --teacher-positive-roots for the
GPU4PySCF default): at a singlet instability of the closed-shell reference the lowest root is near zero or negative,
and dropping it pairs the model's S1 with the teacher's S2.

Usage:
  organics_force_audit.py frames --espt result.json [--engine model] [--ktsh DIR --every 20] --output frames.json
  organics_force_audit.py frames --conditions DIR [DIR ...] [--states 0 1] --output frames.json
      (DIR/conditions.npz of nonadiabatic_ktsh prepare, e.g. --temperature 1000: every sample in each state)
  organics_force_audit.py run <checkpoint> frames.json --output audit.jsonl [--roots 3] [--engines model teacher]
  organics_force_audit.py summarize audit.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

HA_EV = 27.211386245988
BOHR_ANG = 0.529177210903
MEV_ANG = 1000 * HA_EV / BOHR_ANG          # Ha/bohr -> meV/A


def espt_frames(path, engine, roots):
    r = json.loads(Path(path).read_text())
    numbers, rr = r["numbers"], r[engine]
    name = Path(path).stem
    out = []

    def add(tag, positions, state):
        out.append(dict(tag=f"{name}:{tag}:S{state}", numbers=numbers, positions_ang=positions, state=state,
                        roots=roots))
    for key, state in (("s0_min", 0), ("s1_relaxed", 1), ("keto_s1", 1)):
        if key in rr:
            add(key, rr[key]["positions"], state)
            if key != "s0_min":
                add(key, rr[key]["positions"], 0)
    for row in rr.get("scan", []):
        if "positions" in row and row.get("converged", True):
            add(f"d={row['d']:+.2f}", row["positions"], 1)
    return out


def ktsh_frames(directory, every, roots, engine="model"):
    from glob import glob
    cond = np.load(Path(directory) / "conditions.npz") if (Path(directory) / "conditions.npz").exists() else None
    out = []
    for f in sorted(glob(str(Path(directory) / f"{engine}_*.jsonl"))):
        numbers = None
        for line in Path(f).read_text().splitlines():
            row = json.loads(line)
            if "positions_ang" not in row or row["step"] % every:
                continue
            if numbers is None:
                numbers = row.get("numbers") or [int(z) for z in cond["numbers"]]
            out.append(dict(tag=f"{Path(f).stem}:t={row['time_fs']:.1f}", numbers=numbers,
                            positions_ang=row["positions_ang"], state=int(row["active"]), roots=roots))
    return out


def condition_frames(directory, states, roots):
    """Every sampled geometry of a nonadiabatic_ktsh prepare directory (conditions.npz), once per state."""
    with np.load(Path(directory) / "conditions.npz") as z:
        numbers, positions, name = [int(n) for n in z["numbers"]], z["positions_ang"], str(z["smiles"])
    return [dict(tag=f"{name}:{Path(directory).name}:{i}:S{state}", numbers=numbers, positions_ang=x.tolist(),
                 state=int(state), roots=roots) for i, x in enumerate(positions) for state in states]


def frames_cmd(a):
    frames = []
    for directory in a.conditions or []:
        frames += condition_frames(directory, a.states, a.roots)
    for path in a.espt or []:
        frames += espt_frames(path, a.engine, a.roots)
    for directory in a.ktsh or []:
        frames += ktsh_frames(directory, a.every, a.roots_ktsh)
    a.output.write_text(json.dumps(frames))
    print(len(frames), "frames")


def run_cmd(a):
    from gpu4pyscf import dft as _gpu  # noqa: F401  (before torch: shared cuSOLVER)
    import cupy as cp
    import torch
    from scripts.nonadiabatic_ktsh import ModelEngine, TeacherEngine
    frames = json.loads(a.frames.read_text())
    if a.limit:
        frames = frames[a.offset:a.offset + a.limit]
    done = set()
    if a.output.exists():
        done = {(json.loads(l)["tag"], json.loads(l)["engine"]) for l in a.output.read_text().splitlines() if l.strip()}
    gpu = torch.cuda.get_device_name(0)

    def sync():
        torch.cuda.synchronize()
        cp.cuda.Device().synchronize()
    with a.output.open("a") as log:
        for which in a.engines:
            engines = {}
            warmed = set()
            for fr in frames:
                if (fr["tag"], which) in done:
                    continue
                roots = int(fr.get("roots", a.roots))
                if roots not in engines:
                    engines[roots] = ModelEngine(a.checkpoint, roots, tda_tolerance=a.tda_tolerance) \
                        if which == "model" else TeacherEngine(roots, density_fit=a.auxbasis,
                                                               all_roots=not a.teacher_positive_roots) \
                        if which == "teacher_df" else TeacherEngine(roots, all_roots=not a.teacher_positive_roots)
                engine = engines[roots]
                numbers, x, state = fr["numbers"], np.asarray(fr["positions_ang"]), int(fr["state"])
                if (roots, len(numbers)) not in warmed:          # compile / kernel caches, untimed
                    # (the teacher's CuPy kernel compilation is seconds: skipped for large molecules, where one
                    # GPU4PySCF frame takes an hour)
                    if which == "model" or len(numbers) <= a.teacher_warm_max_atoms:
                        engine(numbers, x, state)
                    warmed.add((roots, len(numbers)))
                times = []
                pool = cp.get_default_memory_pool()
                pool.free_all_blocks()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                try:
                    for _ in range(a.repeat):
                        sync(); tick = time.perf_counter()
                        e, f, _ = engine(numbers, x, state)
                        sync(); times.append(time.perf_counter() - tick)
                except Exception as error:            # noqa: BLE001  (e.g. out of GPU memory: a result, not a crash)
                    row = dict(tag=fr["tag"], engine=which, gpu=gpu, atoms=len(numbers), state=state, roots=roots,
                               error=f"{type(error).__name__}: {str(error)[:300]}",
                               cupy_pool_gib=pool.total_bytes() / 2 ** 30,
                               torch_peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
                    log.write(json.dumps(row) + "\n"); log.flush()
                    print(json.dumps(dict(tag=row["tag"], engine=which, error=row["error"][:120])), flush=True)
                    del engine
                    engines.pop(roots, None)
                    pool.free_all_blocks()
                    torch.cuda.empty_cache()
                    continue
                # GPU memory high-water marks of the timed calls: torch's allocator (model) and the CuPy pool
                # (GPU4PySCF; the pool keeps its blocks until freed, so its size is the peak it reached).
                row = dict(tag=fr["tag"], engine=which, gpu=gpu, atoms=len(numbers), state=state, roots=roots,
                           energies_ha=np.asarray(e).tolist(), force_ha_per_bohr=np.asarray(f).tolist(),
                           seconds=float(np.min(times)), seconds_all=times,
                           timing=getattr(engine, "last_timing", None),
                           torch_peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                           cupy_pool_gib=pool.total_bytes() / 2 ** 30)
                log.write(json.dumps(row) + "\n"); log.flush()
                print(json.dumps(dict(tag=row["tag"], engine=which, seconds=round(row["seconds"], 3),
                                      excitation_ev=((np.asarray(e)[1:] - e[0]) * HA_EV).round(3).tolist())), flush=True)
            del engines
            torch.cuda.empty_cache()
            cp.get_default_memory_pool().free_all_blocks()


def summarize_rows(rows):
    by = {}
    for r in rows:
        by.setdefault(r["tag"], {})[r["engine"]] = r
    pairs = [(t, v["model"], v["teacher"]) for t, v in by.items() if "model" in v and "teacher" in v]
    out = []
    for tag, m, t in pairs:
        fm, ft = np.asarray(m["force_ha_per_bohr"]), np.asarray(t["force_ha_per_bohr"])
        em, et = np.asarray(m["energies_ha"]), np.asarray(t["energies_ha"])
        out.append(dict(tag=tag, state=m["state"], atoms=m["atoms"],
                        force_rmse_mev_ang=float(np.sqrt(np.mean((fm - ft) ** 2)) * MEV_ANG),
                        force_max_mev_ang=float(np.abs(fm - ft).max() * MEV_ANG),
                        teacher_force_rms_mev_ang=float(np.sqrt(np.mean(ft ** 2)) * MEV_ANG),
                        excitation_error_ev=(((em[1:] - em[0]) - (et[1:] - et[0])) * HA_EV).tolist(),
                        model_s=m["seconds"], teacher_s=t["seconds"], ratio=t["seconds"] / m["seconds"],
                        gpu=(m["gpu"], t["gpu"])))
    return out


def summarize_df(rows):
    """Model and density-fitted teacher against the direct teacher, per frame (same job, same GPU)."""
    by = {}
    for r in rows:
        by.setdefault(r["tag"], {})[r["engine"]] = r
    out = []
    for tag, v in by.items():
        if not {"model", "teacher", "teacher_df"} <= set(v):
            continue
        t, d, m = v["teacher"], v["teacher_df"], v["model"]
        ft, fd, fm = (np.asarray(x["force_ha_per_bohr"]) for x in (t, d, m))
        et, ed, em = (np.asarray(x["energies_ha"]) for x in (t, d, m))
        out.append(dict(tag=tag, state=t["state"], atoms=t["atoms"], gpu=t["gpu"],
                        df_force_rmse_mev_ang=float(np.sqrt(np.mean((fd - ft) ** 2)) * MEV_ANG),
                        model_force_rmse_mev_ang=float(np.sqrt(np.mean((fm - ft) ** 2)) * MEV_ANG),
                        df_s1_error_ev=float(((ed[1] - ed[0]) - (et[1] - et[0])) * HA_EV),
                        model_s1_error_ev=float(((em[1] - em[0]) - (et[1] - et[0])) * HA_EV),
                        direct_s=t["seconds"], df_s=d["seconds"], model_s=m["seconds"],
                        direct_timing=t.get("timing"), df_timing=d.get("timing"),
                        direct_over_model=t["seconds"] / m["seconds"], df_over_model=d["seconds"] / m["seconds"],
                        direct_over_df=t["seconds"] / d["seconds"]))
    return out


def summarize_cmd(a):
    rows = [json.loads(l) for path in a.audit for l in Path(path).read_text().splitlines() if l.strip()]
    for r in sorted(rows, key=lambda r: (r["atoms"], r["tag"], r["engine"])):   # time and memory per engine
        memory = max(r.get("torch_peak_gib") or 0.0, r.get("cupy_pool_gib") or 0.0)
        what = f"FAILED {r['error'][:80]}" if "error" in r else f"{r['seconds']:9.2f} s"
        print(f"{r['tag']:32s} {r['atoms']:4d} {r['engine']:11s} {what}  peak {memory:6.1f} GiB  {r['gpu']}")
    rows = [r for r in rows if "error" not in r]
    for r in summarize_df(rows):
        print(f"{r['tag']:40s} {r['atoms']:4d} atoms S{r['state']}  direct {r['direct_s']:8.2f} s  DF {r['df_s']:8.2f} s  "
              f"model {r['model_s']:6.2f} s  direct/model x{r['direct_over_model']:.0f}  DF/model x{r['df_over_model']:.0f}  "
              f"| DF force {r['df_force_rmse_mev_ang']:.2f} model {r['model_force_rmse_mev_ang']:.1f} meV/A  "
              f"dS1 DF {1000 * r['df_s1_error_ev']:+.1f} model {1000 * r['model_s1_error_ev']:+.1f} meV")
    out = summarize_rows(rows)
    for r in out:
        print(f"{r['tag']:40s} S{r['state']} force RMSE {r['force_rmse_mev_ang']:7.2f} max {r['force_max_mev_ang']:7.1f} "
              f"(|F| rms {r['teacher_force_rms_mev_ang']:7.1f}) meV/A  dω(S1) {r['excitation_error_ev'][0]:+.3f} eV  "
              f"model {r['model_s']:.2f} s teacher {r['teacher_s']:.2f} s  x{r['ratio']:.0f}")
    if out:
        f = np.array([r["force_rmse_mev_ang"] for r in out])
        ratio = np.array([r["ratio"] for r in out])
        print(json.dumps(dict(frames=len(out), force_rmse_mev_ang=float(np.sqrt(np.mean(f ** 2))),
                              force_rmse_max_frame=float(f.max()),
                              cost_ratio_median=float(np.median(ratio)),
                              cost_ratio_total=float(sum(r["teacher_s"] for r in out) / sum(r["model_s"] for r in out)),
                              model_s_median=float(np.median([r["model_s"] for r in out])),
                              teacher_s_median=float(np.median([r["teacher_s"] for r in out])),
                              gpus=sorted({g for r in out for g in r["gpu"]}))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("frames")
    q.add_argument("--espt", nargs="*", default=None)
    q.add_argument("--engine", default="model")
    q.add_argument("--roots", type=int, default=3)
    q.add_argument("--ktsh", nargs="*", default=None)
    q.add_argument("--every", type=int, default=20)
    q.add_argument("--conditions", nargs="*", default=None, help="nonadiabatic_ktsh prepare directories")
    q.add_argument("--states", type=int, nargs="+", default=[0, 1], help="states of the --conditions frames")
    q.add_argument("--roots-ktsh", type=int, default=4)
    q.add_argument("--output", type=Path, required=True)
    q = sub.add_parser("run")
    q.add_argument("checkpoint")
    q.add_argument("frames", type=Path)
    q.add_argument("--output", type=Path, required=True)
    q.add_argument("--engines", nargs="+", default=["model", "teacher"],
                   help="model, teacher (GPU4PySCF direct J/K), teacher_df (GPU4PySCF density-fitted J/K)")
    q.add_argument("--auxbasis", default="def2-universal-jkfit", help="auxiliary basis of the teacher_df engine")
    q.add_argument("--roots", type=int, default=3)
    q.add_argument("--repeat", type=int, default=1)
    q.add_argument("--offset", type=int, default=0)
    q.add_argument("--limit", type=int, default=0)
    q.add_argument("--teacher-positive-roots", action="store_true",
                   help="drop teacher TDA roots <= 1e-3 Ha (the GPU4PySCF default; audits before 2026-10-16 ran so)")
    q.add_argument("--teacher-warm-max-atoms", type=int, default=100000,
                   help="skip the untimed teacher warm-up call above this size")
    q.add_argument("--tda-tolerance", type=float, default=1e-5,
                   help="model Davidson residual tolerance; 1e-5 = GPU4PySCF's TDA residual tolerance (lr_eigh "
                        "tol_residual); vs 1e-6: forces <= 0.09 meV/A RMS, roots <= 4e-5 eV on 33-162 atoms")
    q = sub.add_parser("summarize")
    q.add_argument("audit", nargs="+")
    a = p.parse_args()
    {"frames": frames_cmd, "run": run_cmd, "summarize": summarize_cmd}[a.cmd](a)


if __name__ == "__main__":
    main()
