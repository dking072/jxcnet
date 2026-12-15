"""C5 context: S1 NVE energy conservation of the model against the exact reference and CP2K from the same starts.

Same-start ESMD runs of the hydrated-electron trajectories (0.5 fs, converged ROKS every step):
  model  scripts/pbeh40_fast_md.py --state s1            <dir>/traj_<id>/md.jsonl   (conserved_ha, time_fs)
         (--model: the test-6 runs, rVV10 carry on; --model-nocarry: the same starts with --rvv10-carry 0)
  exact  scripts/pbeh40_exact_esmd.py                   <dir>/traj_<id>/md.jsonl
  CP2K   scripts/cp2k_pbeh40_teacher md --s1 (teacher 900 Ry settings, and the deposited settings)   *.ener
Per run: least-squares slope of the conserved energy against time (mHa/ps per W64 cell) and the standard deviation
about that line, over the whole run and over a common window (default the first 60 fs, where every engine has data).
The CP2K step-0 conserved quantity is a start-up artefact (forces of the input state) and is dropped.
``--s0 label=dir ...``: ground-state NVE runs of the model from one checkpoint (e.g. rVV10 carry on / off), fitted over
their common steps.

Usage:
  python -m scripts.controls_m2_nve_engines --ids 2 9 29 32 --model <esmd dir> --exact <exact_esmd dir> \
      --cp2k <dir with cp2k_<id>.ener> --cp2k-deposited <dir with cp2kdep_<id>.ener> [--model-nocarry <dir>] \
      [--s0 carry=<dir> nocarry=<dir>] --output m2_c5_engines.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def read_jsonl(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "conserved_ha" in r and r.get("step") is not None:
            rows[int(r["step"])] = r
    keys = sorted(rows)
    return np.array([rows[k]["time_fs"] for k in keys]), np.array([rows[k]["conserved_ha"] for k in keys])


def read_ener(path):
    a = np.loadtxt(path)
    a = a[a[:, 0] >= 1]
    return a[:, 1], a[:, 5]


def fit(t_fs, e_ha):
    if len(t_fs) < 20:
        return None
    t, e = t_fs / 1000.0, e_ha * 1000.0
    c = np.polyfit(t, e, 1)
    return dict(slope_mha_per_ps=float(c[0]), fluctuation_mha=float((e - np.polyval(c, t)).std()),
                span_fs=float(t_fs[-1] - t_fs[0]), points=int(len(t)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ids", type=int, nargs="+", required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--exact", type=Path, required=True)
    p.add_argument("--cp2k", type=Path, required=True)
    p.add_argument("--cp2k-deposited", type=Path, required=True)
    p.add_argument("--model-nocarry", type=Path, default=None)
    p.add_argument("--s0", nargs="*", default=[], metavar="LABEL=DIR")
    p.add_argument("--window-fs", type=float, default=60.0)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    engines = {"model": lambda i: read_jsonl(a.model / f"traj_{i}" / "md.jsonl"),
               "exact": lambda i: read_jsonl(a.exact / f"traj_{i}" / "md.jsonl"),
               "cp2k_teacher": lambda i: read_ener(a.cp2k / f"cp2k_{i}.ener"),
               "cp2k_deposited": lambda i: read_ener(a.cp2k_deposited / f"cp2kdep_{i}.ener")}
    if a.model_nocarry is not None:
        engines["model_nocarry"] = lambda i: read_jsonl(a.model_nocarry / f"traj_{i}" / "md.jsonl")
    runs, summary = [], {}
    for name, load in engines.items():
        whole, window = [], []
        for i in a.ids:
            t, e = load(i)
            w = t <= a.window_fs
            row = dict(engine=name, trajectory=i, whole=fit(t, e), window=fit(t[w], e[w]))
            runs.append(row)
            for key, acc in (("whole", whole), ("window", window)):
                if row[key]:
                    acc.append(row[key])
        summary[name] = {key: dict(n=len(acc), median_slope_mha_per_ps=float(np.median([r["slope_mha_per_ps"] for r in acc])),
                                   median_abs_slope_mha_per_ps=float(np.median([abs(r["slope_mha_per_ps"]) for r in acc])),
                                   median_fluctuation_mha=float(np.median([r["fluctuation_mha"] for r in acc])))
                         for key, acc in (("whole", whole), ("window", window)) if acc}
    s0 = {}
    if a.s0:
        series = {lab: read_jsonl(Path(d) / "md.jsonl") for lab, d in (x.split("=", 1) for x in a.s0)}
        common = sorted(set.intersection(*[set(np.round(t, 3)) for t, _ in series.values()]))
        for lab, (t, e) in series.items():
            keep = np.isin(np.round(t, 3), common)
            s0[lab] = fit(t[keep], e[keep])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(ids=a.ids, window_fs=a.window_fs, runs=runs, summary=summary, s0=s0), indent=1))
    for lab, r in s0.items():
        print(f"S0 {lab:12s} {r['points']} steps: slope {r['slope_mha_per_ps']:+7.2f} mHa/ps  fluct {r['fluctuation_mha']:.3f} mHa")
    for name, s in summary.items():
        for key, v in s.items():
            print(f"{name:15s} {key:6s} n={v['n']} median slope {v['median_slope_mha_per_ps']:+7.2f}  "
                  f"median |slope| {v['median_abs_slope_mha_per_ps']:6.2f} mHa/ps  fluct {v['median_fluctuation_mha']:.3f} mHa")


if __name__ == "__main__":
    main()
