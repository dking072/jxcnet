#!/usr/bin/env python3
"""Test 6 paired statistics beyond the branching ratio (test-suite/06_hydrated_electron README), from
the ``paired.rows`` of scripts/hydrated_electron_esmd_analysis.py output ([mechanism, sub-mechanism, crossing fs] per
trajectory id for the model and the deposited reference; mechanism None = stayed on S1, time = the 1 ps cap):

- on the ids classified in both: paired bootstrap 95% intervals (10,000 resamples of ids, seed 0) of the model -
  reference difference of the HAT share and of its cavity / via-H3O parts;
- crossing times of the trajectories with the same mechanism in both: median model - reference shift and the
  Wilcoxon signed-rank p value, per mechanism;
- S1 survival over all ids (crossed after t counts as surviving at t; never crossed = survives to 1 ps): model -
  reference at 200 and 400 fs and the restricted mean S1 time over 1 ps, with paired bootstrap intervals.

Usage: python scripts/esmd_paired_stats.py ANALYSIS.json [--output OUT.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("analysis", type=Path)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-fs", type=float, default=1000.0)
    a = p.parse_args()
    from scipy.stats import wilcoxon
    rows = json.loads(a.analysis.read_text())["paired"]["rows"]
    rng = np.random.default_rng(a.seed)
    both = [r for r in rows if r["model"][0] and r["reference"][0]]
    n = len(both)
    idx = rng.integers(0, n, size=(a.resamples, n))

    def share(side, test):
        return np.array([1.0 if test(r[side]) else 0.0 for r in both])
    out = dict(source=str(a.analysis), n_classified_in_both=n, resamples=a.resamples, seed=a.seed)
    tests = {"hat": lambda m: m[0] == "HAT", "hat_cavity": lambda m: m[0] == "HAT" and m[1] == "cavity",
             "hat_h3o": lambda m: m[0] == "HAT" and m[1] != "cavity"}
    for key, t in tests.items():
        d = share("model", t) - share("reference", t)
        boot = d[idx].mean(1)
        out[f"{key}_share_difference"] = dict(value=float(d.mean()), ci95=[float(np.percentile(boot, 2.5)),
                                                                            float(np.percentile(boot, 97.5))])
    for mech in ("HAT", "PCET"):
        same = [r for r in both if r["model"][0] == mech and r["reference"][0] == mech]
        dt = np.array([r["model"][2] - r["reference"][2] for r in same])
        res = dict(n=len(same), median_shift_fs=float(np.median(dt)) if len(dt) else None)
        if len(dt) > 1 and np.any(dt != 0):
            res["wilcoxon_p"] = float(wilcoxon(dt).pvalue)
        out[f"crossing_time_{mech.lower()}"] = res
    tm = np.array([r["model"][2] if r["model"][0] else a.max_fs for r in rows])
    tr = np.array([r["reference"][2] if r["reference"][0] else a.max_fs for r in rows])
    ia = rng.integers(0, len(rows), size=(a.resamples, len(rows)))
    for t in (200.0, 400.0):
        d = (tm > t).astype(float) - (tr > t).astype(float)
        boot = d[ia].mean(1)
        out[f"survival_difference_{int(t)}fs"] = dict(
            model=float((tm > t).mean()), reference=float((tr > t).mean()), value=float(d.mean()),
            ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])
    cm, cr = np.minimum(tm, a.max_fs), np.minimum(tr, a.max_fs)
    d = cm - cr
    boot = d[ia].mean(1)
    out["restricted_mean_s1_time_fs"] = dict(model=float(cm.mean()), reference=float(cr.mean()), value=float(d.mean()),
                                             ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])
    text = json.dumps(out, indent=1)
    if a.output:
        a.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
