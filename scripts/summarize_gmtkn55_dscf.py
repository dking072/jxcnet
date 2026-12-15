#!/usr/bin/env python3
"""Model Delta-SCF on the GMTKN55 H/C/N/O/F G21IP / G21EA / DIPCS10 reactions vs the teacher and the references.

Inputs: the manifest (scripts/build_gmtkn55_ipea_manifest.py), teacher rows (scripts/gmtkn55_ipea_teacher.py, CPU
PySCF wB97X-D/def2-SVPD + CHG, e_total_ha) and model rows (scripts/qm9_cs_open_shell.py: energy_ha; with
--teacher-timing also the same-job GPU4PySCF energy / seconds).  Reaction energy = sum_i c_i E_i (kcal/mol).
Reactions with a species without a converged model row are skipped for the model columns.
Usage: summarize_gmtkn55_dscf.py <manifest> --teacher rows_*.jsonl --model rows.jsonl [atoms.jsonl ...] [--json out]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HA_KCAL = 627.5094740631


def stats(v):
    v = np.asarray(v, float)
    if not len(v):
        return dict(n=0)
    return dict(n=int(len(v)), md=float(v.mean()), mad=float(np.abs(v).mean()), rms=float(np.sqrt((v ** 2).mean())),
                max=float(np.abs(v).max()))


def fmt(s):
    return "—" if not s.get("n") else f"{s['n']} | {s['md']:+.2f} | {s['mad']:.2f} | {s['rms']:.2f} | {s['max']:.2f}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--teacher", type=Path, nargs="+", required=True)
    p.add_argument("--model", type=Path, nargs="+", required=True,
                   help="model rows (several files are pooled, e.g. the molecules and the single atoms)")
    p.add_argument("--reference", default="reference_v1", choices=("reference_v1", "reference_v2"))
    p.add_argument("--json", type=Path, default=None)
    a = p.parse_args()
    man = json.loads(a.manifest.read_text())
    teacher = {}
    for path in a.teacher:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("basis", "def2-svpd") == "def2-svpd" and "e_total_ha" in r:
                teacher[r["id"]] = r["e_total_ha"]
    model, gpu_teacher, times = {}, {}, []
    for line in (line for path in a.model for line in path.read_text().splitlines()):
        r = json.loads(line)
        if "energy_ha" in r and r.get("converged", True):
            model[r["species"]] = r["energy_ha"]
        if "teacher_energy_ha" in r:
            gpu_teacher[r["species"]] = r["teacher_energy_ha"]
            times.append((r["species"], r["atoms"], r["total_seconds"], r["teacher_seconds"], r.get("gpu")))
    out = dict(subsets={}, reactions=[])
    print(f"| subset | model − teacher n / MD / MAD / RMS / max | model − ref | teacher − ref (same reactions) |"
          f" teacher − ref (all) |")
    print("|---|---|---|---|---|")
    for subset in ("G21IP", "G21EA", "DIPCS10"):
        mt, mr, tr_same, tr_all = [], [], [], []
        for rx in man["reactions"]:
            if rx["subset"] != subset:
                continue
            if not all(s in teacher for s in rx["species"]):
                continue
            t = HA_KCAL * sum(c * teacher[s] for c, s in zip(rx["coefficients"], rx["species"]))
            ref = rx[a.reference]
            tr_all.append(t - ref)
            row = dict(id=rx["id"], subset=subset, kind=rx.get("kind"), reference=ref, teacher=t)
            if all(s in model for s in rx["species"]):
                m = HA_KCAL * sum(c * model[s] for c, s in zip(rx["coefficients"], rx["species"]))
                row["model"] = m
                mt.append(m - t); mr.append(m - ref); tr_same.append(t - ref)
                if all(s in gpu_teacher for s in rx["species"]):
                    row["teacher_gpu"] = HA_KCAL * sum(c * gpu_teacher[s] for c, s in zip(rx["coefficients"],
                                                                                         rx["species"]))
            out["reactions"].append(row)
        out["subsets"][subset] = dict(model_teacher=stats(mt), model_ref=stats(mr), teacher_ref_same=stats(tr_same),
                                      teacher_ref_all=stats(tr_all))
        s = out["subsets"][subset]
        print(f"| {subset} | {fmt(s['model_teacher'])} | {fmt(s['model_ref'])} | {fmt(s['teacher_ref_same'])} |"
              f" {fmt(s['teacher_ref_all'])} |")
    if times:
        ratio = np.array([t[3] / t[2] for t in times])
        out["timing"] = dict(species=len(times), gpu=sorted({t[4] for t in times if t[4]}),
                             model_s_median=float(np.median([t[2] for t in times])),
                             teacher_s_median=float(np.median([t[3] for t in times])),
                             ratio_median=float(np.median(ratio)), ratio_min=float(ratio.min()),
                             ratio_total=float(sum(t[3] for t in times) / sum(t[2] for t in times)),
                             rows=[dict(species=t[0], atoms=t[1], model_s=t[2], teacher_s=t[3]) for t in times])
        print(json.dumps({k: v for k, v in out["timing"].items() if k != "rows"}))
        diff = [HA_KCAL * (gpu_teacher[k] - teacher[k]) for k in gpu_teacher if k in teacher]
        if diff:
            print("GPU4PySCF (same job) - CPU teacher, kcal/mol: max |d| %.3f" % np.abs(diff).max())
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
