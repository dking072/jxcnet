#!/usr/bin/env python3
"""Train / validation / test split of tmQM wave 1 frozen at one moment of the label pool (2026-10-13):

  train       every complex labelled at the freeze time, except validation and the reserved transfer-test complexes;
  validation  a small set (default 50) of labelled complexes, round-robin over metals (at most a quarter of a metal's
              labelled complexes), size bins interleaved, in a seeded SHA-256 order;
  test        every complex not labelled at the freeze time (whatever the pool labels later), plus the tmQM complexes
              of the transfer-test sets (Delta-SCF, broken-symmetry, TDA, special targets), so those transfer tests
              stay on complexes never trained on.

The overlap set at the second level of theory (wb97xd) is not a test set and stays where its complexes fall.
Output format as scripts/build_tm_split.py (complexes: {code: {split, metal, charge, natoms, size_bin}}).

Usage: build_tm_split_labelled.py --labelled LIST --banked LIST --freeze-time ISO --output JSON
       [--manifest data/manifests/tmqm_3d_wave1_20261012.json] [--transfer data/manifests/tm_transfer_selection_20261013.json]
       [--validation 50] [--seed 20261013]
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from scripts.build_tm_split import SIZE_BINS, size_bin

RESERVED_SETS = ("dscf", "bs", "tda", "special")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labelled", type=Path, required=True, help="CSD codes with a teacher record, one per line")
    p.add_argument("--banked", type=Path, required=True, help="CSD codes with a reference-bank entry")
    p.add_argument("--freeze-time", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path("data/manifests/tmqm_3d_wave1_20261012.json"))
    p.add_argument("--transfer", type=Path, default=Path("data/manifests/tm_transfer_selection_20261013.json"))
    p.add_argument("--validation", type=int, default=50)
    p.add_argument("--seed", type=int, default=20261013)
    a = p.parse_args()
    manifest = json.loads(a.manifest.read_text())
    rows = manifest["complexes"] if isinstance(manifest, dict) and "complexes" in manifest else manifest
    if isinstance(rows, list):
        rows = {r["code"] if "code" in r else r["csd_code"]: r for r in rows}
    info = {}
    for code, r in rows.items():
        natoms = int(r.get("natoms", len(r.get("numbers", []))))
        info[code] = dict(metal=r["metal"], charge=int(r.get("charge", 0)), natoms=natoms, size_bin=size_bin(natoms))
    labelled = {c.strip() for c in a.labelled.read_text().split() if c.strip()} & set(info)
    banked = {c.strip() for c in a.banked.read_text().split() if c.strip()}
    transfer = json.loads(a.transfer.read_text())
    reserved = {i.split(":")[0] for s in RESERVED_SETS for i in transfer.get(s, {}).get("ids", [])} & set(info)
    key = lambda c: hashlib.sha256(f"{a.seed}:{c}".encode()).hexdigest()  # noqa: E731
    by_metal = {}
    for c in sorted(labelled - reserved, key=key):
        by_metal.setdefault(info[c]["metal"], []).append(c)
    # inside a metal: size bins interleaved (0, 1, 2, 0, ...) in hash order; a metal gives at most a quarter of its
    # labelled complexes to validation, so every metal keeps training data
    for metal, codes in by_metal.items():
        bins = [[c for c in codes if info[c]["size_bin"] == b] for b in range(len(SIZE_BINS))]
        by_metal[metal] = [bins[b][i] for i in range(max(map(len, bins))) for b in range(len(bins)) if i < len(bins[b])]
    cap = {m: len(codes) // 4 for m, codes in by_metal.items()}
    taken = {m: 0 for m in by_metal}
    validation = []
    while len(validation) < a.validation and any(taken[m] < cap[m] for m in by_metal):
        for metal in sorted(by_metal):
            if taken[metal] < cap[metal] and len(validation) < a.validation:
                validation.append(by_metal[metal][taken[metal]])
                taken[metal] += 1
    validation = set(validation)
    complexes = {}
    for code in sorted(info):
        split = ("validation" if code in validation else "train" if code in labelled and code not in reserved
                 else "test")
        complexes[code] = dict(split=split, **info[code])
    summary = {}
    for split in ("train", "validation", "test"):
        members = [c for c, r in complexes.items() if r["split"] == split]
        summary[split] = dict(count=len(members),
                              by_metal=dict(sorted(Counter(info[c]["metal"] for c in members).items())),
                              by_size_bin={str(k): v for k, v in sorted(Counter(info[c]["size_bin"]
                                                                               for c in members).items())},
                              by_charge={str(k): v for k, v in sorted(Counter(info[c]["charge"]
                                                                             for c in members).items())},
                              banked=sum(c in banked for c in members))
    summary["test"]["reserved_transfer"] = len(reserved)
    meta = dict(manifest=str(a.manifest), seed=a.seed, freeze_time=a.freeze_time, labelled_at_freeze=len(labelled),
                banked_at_freeze=len(banked & set(info)), validation_size=a.validation, size_bins=SIZE_BINS,
                transfer_selection=str(a.transfer), reserved_sets=RESERVED_SETS,
                note="train = labelled at the freeze minus validation and the reserved transfer-test complexes; "
                     "test = not labelled at the freeze (later labels) plus the reserved complexes; test is "
                     "qualification only")
    a.output.write_text(json.dumps(dict(meta=meta, summary=summary, complexes=complexes), indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
