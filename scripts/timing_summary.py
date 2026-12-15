#!/usr/bin/env python3
"""Matched-policy MD-step benchmark summary (one GPU, one job): per engine
the per-step wall times (``step_s``, setup included) with the median, mean, minimum and maximum over the steps counted (model: steps
>= 2; exact: steps >= 1; step 0 is the cold start and compilation), and the exact / model ratios of the matched
pairs (S1: exact under the model's warm policy against the model's warm policy; S1, previous orbitals; S0).

Usage: python scripts/timing_summary.py BENCH_DIR [--output OUT.json]
       (BENCH_DIR = <bench directory> with fast_s1_warm/ fast_s1_prev/ exact_s1_warm/ fast_s0_warm/
        exact_s0_warm/, each with md.jsonl and meta.txt)
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

FIRST = {"fast_s1_warm": 2, "fast_s1_prev": 2, "fast_s0_warm": 2, "exact_s1_warm": 1, "exact_s0_warm": 1}


def steps(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("{") and '"step"' in line:
            r = json.loads(line)
            if r.get("step_s") is not None:
                out[int(r["step"])] = float(r["step_s"])        # restarts rewrite a step: keep the last
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bench", type=Path)
    p.add_argument("--output", type=Path, default=None)
    a = p.parse_args()
    out = dict(bench=str(a.bench), engines={})
    for name, first in FIRST.items():
        f = a.bench / name / "md.jsonl"
        if not f.exists():
            continue
        s = steps(f)
        counted = [v for k, v in sorted(s.items()) if k >= first]
        meta = (a.bench / name / "meta.txt").read_text().strip() if (a.bench / name / "meta.txt").exists() else ""
        out["engines"][name] = dict(steps=len(s), counted_from_step=first, counted=len(counted),
                                    median_s=round(st.median(counted), 3) if counted else None,
                                    mean_s=round(st.mean(counted), 3) if counted else None,
                                    min_s=round(min(counted), 3) if counted else None,
                                    max_s=round(max(counted), 3) if counted else None,
                                    first_step_s=s.get(0), meta=meta)
    e = out["engines"]
    pairs = {"s1_warm": ("exact_s1_warm", "fast_s1_warm"), "s1_exact_warm_vs_model_prev": ("exact_s1_warm", "fast_s1_prev"),
             "s0": ("exact_s0_warm", "fast_s0_warm")}
    out["ratios"] = {}
    for key, (x, m) in pairs.items():
        if x in e and m in e and e[x]["median_s"] and e[m]["median_s"]:
            out["ratios"][key] = dict(median=round(e[x]["median_s"] / e[m]["median_s"], 1),
                                      mean=round(e[x]["mean_s"] / e[m]["mean_s"], 1),
                                      min=round(e[x]["min_s"] / e[m]["min_s"], 1))
    text = json.dumps(out, indent=1)
    if a.output:
        a.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
