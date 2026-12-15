#!/usr/bin/env python3
"""QUEST states without a matching model root in the ten-root run: the root's energy from a run with more roots.

In the ten-root runs (scripts/benchmark_quest_fidelity.py --roots 10) a few assigned QUEST states have no model root
with transition-density overlap >= 0.5: the teacher root is among the teacher's ten lowest, but the matching model
root is not among the model's ten (it is the eleventh or twelfth where roots a few hundredths of an eV apart come in
another order, or the ten-root Davidson solve missed it).  For these states the model root is taken from a run with
more roots, in which the same teacher root (identified by its energy) is matched again:
  --states-more  a states CSV of such a run (scripts/summarize_quest_benchmark.py; e.g. singlet_r40.states.csv)
  --rows         rows.jsonl files of benchmark_quest_fidelity.py runs with --roots N --only <molecules>
A degenerate state (several teacher roots) takes the mean energy and the smallest overlap of its roots.

Usage: summarize_quest_more_roots.py <ten-root states.csv> [--states-more CSV ...] [--rows JSONL ...] --csv OUT
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

OVERLAP = 0.5        # as scripts/summarize_quest_benchmark.py MODEL_OVERLAP
TOL_EV = 2e-3        # the same teacher root in two runs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("states", type=Path)
    p.add_argument("--states-more", type=Path, nargs="*", default=[])
    p.add_argument("--rows", type=Path, nargs="*", default=[])
    p.add_argument("--csv", type=Path, required=True)
    a = p.parse_args()
    more = [(path.name, r) for path in a.states_more for r in csv.DictReader(open(path)) if r["status"] == "assigned"]
    runs = {}
    for path in a.rows:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            runs[row["id"]] = (path.name, row)
    out, missing = [], []
    for r in csv.DictReader(open(a.states)):
        if r["status"] != "assigned" or float(r["model_overlap"] or 0.0) >= OVERLAP:
            continue
        teacher = float(r["teacher_ev"])
        found = None
        for name, q in more:
            if (q["molecule"], q["state"]) == (r["molecule"], r["state"]) and abs(float(q["teacher_ev"]) - teacher) < TOL_EV \
                    and float(q["model_overlap"] or 0.0) >= OVERLAP:
                found = (float(q["model_ev"]), float(q["model_overlap"]), name)
        if found is None and r["molecule"] in runs:
            name, row = runs[r["molecule"]]
            roots = [k for k, e in enumerate(row["teacher_roots_ev"]) if abs(e - teacher) < TOL_EV]
            match = {m["teacher"]: m for m in row["matched"]}
            if len(roots) == len(r["teacher_roots"].split()) and all(k in match for k in roots):
                overlap = min(match[k]["overlap"] for k in roots)
                if overlap >= OVERLAP:
                    energy = sum(row["model_roots_ev"][match[k]["model"]] for k in roots) / len(roots)
                    found = (energy, overlap, f"{name} ({len(row['model_roots_ev'])} roots)")
        if found is None:
            missing.append((r["molecule"], r["state"]))
            continue
        out.append(dict(molecule=r["molecule"], state=r["state"], teacher_ev=r["teacher_ev"], model_ev=repr(found[0]),
                        model_overlap=repr(found[1]), ten_root_overlap=r["model_overlap"], source=found[2]))
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["molecule", "state", "teacher_ev", "model_ev", "model_overlap",
                                          "ten_root_overlap", "source"])
        w.writeheader()
        w.writerows(out)
    for row in out:
        print(f"{row['molecule']:18s} {row['state']:14s} model - teacher {float(row['model_ev']) - float(row['teacher_ev']):+.4f} eV, "
              f"overlap {float(row['model_overlap']):.4f}  [{row['source']}]")
    if missing:
        print("no match with more roots:", missing)


if __name__ == "__main__":
    main()
