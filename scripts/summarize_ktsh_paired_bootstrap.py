#!/usr/bin/env python3
"""Paired bootstrap of kappa-TSH active-state populations (model vs teacher on identical initial conditions).

Per trajectory pair (scripts/nonadiabatic_ktsh.py run output: model_NNN.jsonl, teacher_NNN.jsonl, complete runs only):
S1 fraction at the requested times and averaged over the run, model - teacher with 95% bootstrap intervals over the
initial conditions (fixed seed), the time at which the initial-state (S3+S4) fraction falls below 0.5, the paired
first-hop time difference, and the same differences for the S0, S2 and S3+S4 fractions.

Usage: summarize_ktsh_paired_bootstrap.py SWARM_DIR [--steps 200] [--dt-fs 0.5] [--times 25 50 75 100]
       [--samples 5000] [--json out.json]
"""
import argparse
import glob
import json

import numpy as np


def load(swarm, engine, steps):
    out = {}
    for f in sorted(glob.glob(f"{swarm}/{engine}_*.jsonl")):
        rows = [json.loads(line) for line in open(f) if line.startswith('{"step')]
        if len(rows) < steps + 1:
            continue
        out[int(f.split("_")[-1].split(".")[0])] = np.array([r["active"] for r in rows[:steps + 1]])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("swarm")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--dt-fs", type=float, default=0.5)
    p.add_argument("--times", type=float, nargs="+", default=[25, 50, 75, 100])
    p.add_argument("--samples", type=int, default=5000)
    p.add_argument("--json")
    a = p.parse_args()
    rng = np.random.default_rng(0)
    m, t = load(a.swarm, "model", a.steps), load(a.swarm, "teacher", a.steps)
    ids = sorted(set(m) & set(t))
    M, T = np.array([m[i] for i in ids]), np.array([t[i] for i in ids])

    def ci(d, stat=np.mean):
        b = [stat(d[rng.integers(0, len(d), len(d))]) for _ in range(a.samples)]
        return [float(stat(d)), *map(float, np.percentile(b, [2.5, 97.5]))]

    out = dict(pairs=len(ids), s1_fraction={})
    for fs in a.times:
        step = int(round(fs / a.dt_fs))
        dm, dt = (M[:, step] == 1).astype(float), (T[:, step] == 1).astype(float)
        out["s1_fraction"][str(fs)] = dict(model=float(dm.mean()), teacher=float(dt.mean()), difference=ci(dm - dt))
        print(f"{fs:g} fs: S1 model {dm.mean():.2f} teacher {dt.mean():.2f} diff %+.2f [%+.2f, %+.2f]"
              % tuple(out["s1_fraction"][str(fs)]["difference"]))
    out["s1_time_average_difference"] = ci((M == 1).mean(1) - (T == 1).mean(1))
    print("time-averaged S1 difference %+.3f [%+.3f, %+.3f]" % tuple(out["s1_time_average_difference"]))
    for name, A in (("model", M), ("teacher", T)):
        upper = (A >= 3).mean(0)
        out[f"{name}_upper_below_half_fs"] = float(np.argmax(upper < 0.5) * a.dt_fs)
        out[f"{name}_first_hop_median_fs"] = float(np.median([np.argmax(r != r[0]) * a.dt_fs for r in A]))
        print(name, "S3+S4 < 0.5 at %.1f fs, first hop median %.2f fs" % (out[f"{name}_upper_below_half_fs"],
                                                                      out[f"{name}_first_hop_median_fs"]))
    fh = np.array([np.argmax(r != r[0]) * a.dt_fs for r in M]) - np.array([np.argmax(r != r[0]) * a.dt_fs for r in T])
    out["first_hop_difference_median_fs"] = ci(fh, np.median)
    print("paired first-hop difference median %.2f [%.2f, %.2f] fs" % tuple(out["first_hop_difference_median_fs"]))
    # the other populations: S0, S2 and the bright states (S3 and S4), at the same times and averaged over the run
    out["state_fraction"] = {}
    for label, member in (("S0", lambda A: A == 0), ("S2", lambda A: A == 2), ("S3+S4", lambda A: A >= 3)):
        rows = {}
        for fs in a.times:
            step = int(round(fs / a.dt_fs))
            dm, dt = member(M[:, step]).astype(float), member(T[:, step]).astype(float)
            rows[str(fs)] = dict(model=float(dm.mean()), teacher=float(dt.mean()), difference=ci(dm - dt))
            print(f"{fs:g} fs: {label} model {dm.mean():.2f} teacher {dt.mean():.2f} diff %+.2f [%+.2f, %+.2f]"
                  % tuple(rows[str(fs)]["difference"]))
        rows["time_average_difference"] = ci(member(M).mean(1) - member(T).mean(1))
        print(f"time-averaged {label} difference %+.3f [%+.3f, %+.3f]" % tuple(rows["time_average_difference"]))
        out["state_fraction"][label] = rows
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
