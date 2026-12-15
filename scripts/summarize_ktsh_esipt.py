#!/usr/bin/env python3
"""Excited-state proton transfer in kappa-TSH swarms (scripts/nonadiabatic_ktsh.py run --save-positions-every k):
proton-transfer coordinate d(t) = r(donor-H) - r(H...acceptor) from the saved positions, per engine and paired.

Per trajectory: ESIPT time (first time d > --threshold while the active state is excited), the time on S1 before
the first S1 -> S0 hop, S1->S0 hop time; per engine: keto fraction (d > threshold) vs time, the S0 population,
energy drift, median step time; paired: model - teacher ESIPT time differences.

Usage: summarize_ktsh_esipt.py --swarm DIR --roles start_geometry.json [--steps 600] [--threshold 0.0] [--json out]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HA_EV = 27.211386245988


def load(path, steps):
    lines = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    rows = [r for r in lines if "event" not in r]
    if steps is not None and len(rows) < steps + 1:
        return None
    return rows[:steps + 1] if steps is not None else rows


def trajectory_stats(rows, roles, threshold):
    o1, h, o2 = roles["o_phenol"], roles["h"], roles["o_carbonyl"]
    t_d, d = [], []
    for r in rows:
        if "positions_ang" in r:
            x = np.asarray(r["positions_ang"])
            t_d.append(r["time_fs"]); d.append(float(np.linalg.norm(x[o1] - x[h]) - np.linalg.norm(x[o2] - x[h])))
    t_d, d = np.asarray(t_d), np.asarray(d)
    active = {r["time_fs"]: r["active"] for r in rows}
    excited = np.array([active[t] > 0 for t in t_d])
    hit = np.where((d > threshold) & excited)[0]
    to_s0 = next((r["time_fs"] for r in rows if r["active"] == 0 and rows[0]["active"] > 0), None)
    total = np.array([r["total_ha"] for r in rows])
    return dict(t=t_d.tolist(), d=d.tolist(), esipt_fs=float(t_d[hit[0]]) if len(hit) else None, s0_hop_fs=to_s0,
                start=rows[0]["active"], drift_ev=float((total[-1] - total[0]) * HA_EV),
                step_s=float(np.median([r["step_seconds"] for r in rows if r.get("step_seconds")] or [np.nan])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--swarm", type=Path, required=True)
    p.add_argument("--roles", type=Path, required=True)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--threshold", type=float, default=0.0)
    p.add_argument("--json", type=Path, default=None)
    a = p.parse_args()
    roles = json.loads(a.roles.read_text())["roles"]
    out, raw = {}, {}
    for engine in ("model", "teacher"):
        trajs = {}
        for f in sorted(a.swarm.glob(f"{engine}_*.jsonl")):
            rows = load(f, a.steps)
            if rows:
                trajs[int(f.stem.split("_")[-1])] = trajectory_stats(rows, roles, a.threshold)
        if not trajs:
            continue
        raw[engine] = trajs
        n_t = min(len(s["t"]) for s in trajs.values())
        times = np.asarray(next(iter(trajs.values()))["t"][:n_t])
        keto = np.mean([np.asarray(s["d"][:n_t]) > a.threshold for s in trajs.values()], axis=0)
        e = [s["esipt_fs"] for s in trajs.values()]
        s0 = [s["s0_hop_fs"] for s in trajs.values()]
        out[engine] = dict(trajectories=len(trajs), ids=sorted(trajs),
                           esipt_fraction=float(np.mean([x is not None for x in e])),
                           esipt_fs_median=float(np.median([x for x in e if x is not None])) if any(x is not None for x in e) else None,
                           esipt_fs_mean=float(np.mean([x for x in e if x is not None])) if any(x is not None for x in e) else None,
                           s0_hop_fraction=float(np.mean([x is not None for x in s0])),
                           s0_hop_fs_median=float(np.median([x for x in s0 if x is not None])) if any(x is not None for x in s0) else None,
                           drift_ev_mean_abs=float(np.mean([abs(s["drift_ev"]) for s in trajs.values()])),
                           drift_ev_max_abs=float(np.max([abs(s["drift_ev"]) for s in trajs.values()])),
                           step_s_median=float(np.nanmedian([s["step_s"] for s in trajs.values()])),
                           time_fs=times.tolist(), keto_fraction=keto.tolist(),
                           per_trajectory={k: dict(esipt_fs=v["esipt_fs"], s0_hop_fs=v["s0_hop_fs"], drift_ev=v["drift_ev"])
                                           for k, v in trajs.items()})
        r = out[engine]
        marks = [t for t in (0, 10, 20, 30, 50, 75, 100, 150, 200, 250, 300) if t <= times[-1]]
        print(f"{engine}: {r['trajectories']} trajectories; ESIPT in {r['esipt_fraction']:.2f}, median "
              f"{r['esipt_fs_median']} fs; S1->S0 hop in {r['s0_hop_fraction']:.2f} (median {r['s0_hop_fs_median']} fs); "
              f"drift {r['drift_ev_mean_abs']:.3f} / {r['drift_ev_max_abs']:.3f} eV; step {r['step_s_median']:.2f} s")
        print("   keto fraction: " + "  ".join(f"{t}fs {keto[int(np.argmin(np.abs(times - t)))]:.2f}" for t in marks))
    # bootstrap 95% intervals (trajectories resampled; paired: the same initial conditions resampled jointly)
    rng = np.random.default_rng(0)
    marks = [50, 100, 150, 200]

    def stats_of(engine, ids):
        per = out[engine]["per_trajectory"]
        t = np.asarray(out[engine]["time_fs"])
        keto = {m: np.array([np.asarray(raw[engine][i]["d"])[int(np.argmin(np.abs(np.asarray(raw[engine][i]["t"]) - m)))]
                             > a.threshold for i in ids]) for m in marks if m <= t[-1]}
        return dict(esipt=np.array([per[i]["esipt_fs"] is not None for i in ids]),
                    s0=np.array([per[i]["s0_hop_fs"] is not None for i in ids]), keto=keto)
    for engine in [e for e in ("model", "teacher") if e in out]:
        ids = out[engine]["ids"]
        st = stats_of(engine, ids)
        boot = {k: [] for k in ["esipt", "s0"] + [f"keto{m}" for m in st["keto"]]}
        for _ in range(4000):
            b = rng.integers(0, len(ids), len(ids))
            boot["esipt"].append(st["esipt"][b].mean()); boot["s0"].append(st["s0"][b].mean())
            for m, v in st["keto"].items():
                boot[f"keto{m}"].append(v[b].mean())
        ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boot.items()}
        out[engine]["ci95"] = ci
        print(f"{engine} 95% CI: PT fraction {st['esipt'].mean():.2f} {np.round(ci['esipt'], 2).tolist()}; S1->S0 yield "
              f"{st['s0'].mean():.2f} {np.round(ci['s0'], 2).tolist()}; " +
              "; ".join(f"keto@{m}fs {v.mean():.2f} {np.round(ci[f'keto{m}'], 2).tolist()}" for m, v in st["keto"].items()))
    if "model" in out and "teacher" in out:
        common = sorted(set(out["model"]["ids"]) & set(out["teacher"]["ids"]))
        sm, st = stats_of("model", common), stats_of("teacher", common)
        diffs = {"esipt": [], "s0": [], **{f"keto{m}": [] for m in sm["keto"]}}
        for _ in range(4000):
            b = rng.integers(0, len(common), len(common))
            diffs["esipt"].append(sm["esipt"][b].mean() - st["esipt"][b].mean())
            diffs["s0"].append(sm["s0"][b].mean() - st["s0"][b].mean())
            for m in sm["keto"]:
                diffs[f"keto{m}"].append(sm["keto"][m][b].mean() - st["keto"][m][b].mean())
        paired_ci = {k: [float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                     for k, v in diffs.items()}
        print("paired model - teacher (mean, 95% CI): " + "; ".join(f"{k} {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"
                                                                   for k, v in paired_ci.items()))
        dt = [out["model"]["per_trajectory"][i]["esipt_fs"] - out["teacher"]["per_trajectory"][i]["esipt_fs"]
              for i in common if out["model"]["per_trajectory"][i]["esipt_fs"] is not None
              and out["teacher"]["per_trajectory"][i]["esipt_fs"] is not None]
        out["paired"] = dict(trajectories=len(common), esipt_both=len(dt),
                             esipt_diff_fs_median=float(np.median(dt)) if dt else None,
                             esipt_diff_fs_mean=float(np.mean(dt)) if dt else None, ci95=paired_ci)
        print("paired", out["paired"])
    if a.json:
        a.json.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
