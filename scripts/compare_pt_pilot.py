#!/usr/bin/env python3
"""Model vs teacher on the proton-transfer pilot frames: S0 force RMSE per frame type and split, and the S0 energy
profile along the S0-relaxed scans (relative to each molecule's S0 minimum; the PT barrier on S0) and at the
S1-relaxed scan geometries.

Inputs: model audit rows (organics_force_audit.py run --engines model on the pilot frames) and the teacher's
energies and forces of the same frames ({tag: {energy_total_ha, forces_ha_per_ang}}); split from the frames file.
Usage: compare_pt_pilot.py --model audit.jsonl --teacher bank_scalars.json --frames frames.json [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

HA_EV = 27.211386245988
BOHR_ANG = 0.529177210903
MEV_ANG = 1000 * HA_EV


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, nargs="+", required=True)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--json", type=Path, default=None)
    a = p.parse_args()
    teacher = json.loads(a.teacher.read_text())
    split = {f["tag"]: f.get("split", "train") for f in json.loads(a.frames.read_text())}
    model = {}
    for path in a.model:
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                model[r["tag"]] = r
    rows = []
    for tag, m in model.items():
        if tag not in teacher:
            continue
        t = teacher[tag]
        fm = np.asarray(m["force_ha_per_bohr"]) / BOHR_ANG       # Ha/A
        ft = np.asarray(t["forces_ha_per_ang"])
        mol, kind = re.match(r"pt_(.+)_(s0min|s1min|s1scan_d[+-][0-9.]+|s0scan_d[+-][0-9.]+|rattle\d)$", tag).groups()
        rows.append(dict(tag=tag, molecule=mol, kind=kind, split=split.get(tag, "train"),
                         rmse=float(np.sqrt(np.mean((fm - ft) ** 2)) * MEV_ANG),
                         e_model=float(m["energies_ha"][0]), e_teacher=float(t["energy_total_ha"])))
    def group(name):
        return ("minima" if name in ("s0min", "s1min") else "rattle" if name.startswith("rattle")
                else ("shared proton |d|<=0.2" if abs(float(name.split("_d")[1])) <= 0.21 else "scan |d|>=0.4"))
    out = dict(frames=len(rows))
    print(f"{len(rows)} frames compared")
    for sp in ("train", "validation"):
        for g in ("minima", "rattle", "scan |d|>=0.4", "shared proton |d|<=0.2"):
            v = np.array([r["rmse"] for r in rows if r["split"] == sp and group(r["kind"]) == g])
            if len(v):
                out[f"{sp}:{g}"] = dict(n=len(v), rms=float(np.sqrt(np.mean(v ** 2))), max=float(v.max()))
                print(f"  {sp:10s} {g:24s} n={len(v):3d} S0 force RMSE {np.sqrt(np.mean(v ** 2)):6.1f} meV/A (max frame {v.max():.1f})")
    # S0 barrier along the S0-relaxed scan: max over d of E(d) - E(s0min), model vs teacher
    by = defaultdict(dict)
    for r in rows:
        by[r["molecule"]][r["kind"]] = r
    barrier = []
    for mol, k in by.items():
        if "s0min" not in k:
            continue
        scan = [r for kind, r in k.items() if kind.startswith("s0scan")]
        if len(scan) < 3:
            continue
        dm = [(r["e_model"] - k["s0min"]["e_model"]) * HA_EV for r in scan]
        dt = [(r["e_teacher"] - k["s0min"]["e_teacher"]) * HA_EV for r in scan]
        err = np.array(dm) - np.array(dt)
        barrier.append(dict(molecule=mol, split=k["s0min"]["split"], max_model=max(dm), max_teacher=max(dt),
                            profile_rms=float(np.sqrt(np.mean(err ** 2))), profile_max=float(np.abs(err).max())))
    for sp in ("train", "validation"):
        b = [x for x in barrier if x["split"] == sp]
        if b:
            e = np.array([x["max_model"] - x["max_teacher"] for x in b])
            prof = np.array([x["profile_rms"] for x in b])
            out[f"{sp}:s0_scan"] = dict(n=len(b), top_error_mean=float(e.mean()), top_error_rms=float(np.sqrt((e ** 2).mean())),
                                        profile_rms=float(np.sqrt((prof ** 2).mean())))
            print(f"  {sp:10s} S0-relaxed PT scan (rel. S0 min): top-of-scan error mean {e.mean():+.3f} RMS "
                  f"{np.sqrt((e ** 2).mean()):.3f} eV; profile RMS {np.sqrt((prof ** 2).mean()):.3f} eV (n={len(b)})")
    out["barrier"] = barrier
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
