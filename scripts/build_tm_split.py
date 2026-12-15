#!/usr/bin/env python3
"""Fixed train/validation/test split of the tmQM wave-1 manifest for the transition-metal model.

The split is defined on the whole 4,000-complex wave-1 manifest, not on the records labelled so far, so it never
changes while the label pool fills: a complex keeps its split when its label arrives.  Strata are metal x size bin
(atoms <= 40, 41-70, > 70); inside a stratum the order is a seeded SHA-256 hash of the CSD code, and the first
round(f_test n) codes go to test, the next round(f_val n) to validation (at least one each when n >= 4), the rest to
train.  Charges are not stratified (the -1 / 0 / +1 mix follows the manifest) and are reported per split.

Stability flags are properties of the labels, not of the split; scripts/train_tm_cs.py reads them from the
records.

Usage: build_tm_split.py [--manifest data/manifests/tmqm_3d_wave1_20261012.json] [--output ...] [--seed 20261013]
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

SIZE_BINS = ((0, 40), (41, 70), (71, 10**6))


def size_bin(natoms):
    return next(i for i, (lo, hi) in enumerate(SIZE_BINS) if lo <= natoms <= hi)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("data/manifests/tmqm_3d_wave1_20261012.json"))
    p.add_argument("--output", type=Path, default=Path("data/manifests/tm_wave1_split_20261013.json"))
    p.add_argument("--seed", type=int, default=20261013)
    p.add_argument("--test-fraction", type=float, default=0.1)
    p.add_argument("--validation-fraction", type=float, default=0.1)
    a = p.parse_args()
    complexes = json.loads(a.manifest.read_text())["complexes"]
    strata = {}
    for c in complexes:
        strata.setdefault((c["metal"], size_bin(c["natoms"])), []).append(c)
    split = {}
    for key, members in sorted(strata.items()):
        members.sort(key=lambda c: hashlib.sha256(f"{a.seed}:{c['code']}".encode()).hexdigest())
        n = len(members)
        n_test = round(a.test_fraction * n)
        n_val = round(a.validation_fraction * n)
        if n >= 4:
            n_test, n_val = max(1, n_test), max(1, n_val)
        for i, c in enumerate(members):
            split[c["code"]] = "test" if i < n_test else "validation" if i < n_test + n_val else "train"
    rows = {c["code"]: dict(split=split[c["code"]], metal=c["metal"], charge=c["charge"], natoms=c["natoms"],
                            size_bin=size_bin(c["natoms"])) for c in complexes}
    summary = {}
    for name in ("train", "validation", "test"):
        mine = [r for r in rows.values() if r["split"] == name]
        summary[name] = dict(count=len(mine), by_metal=dict(sorted(Counter(r["metal"] for r in mine).items())),
                             by_size_bin=dict(sorted(Counter(r["size_bin"] for r in mine).items())),
                             by_charge={str(k): v for k, v in sorted(Counter(r["charge"] for r in mine).items())})
    out = dict(meta=dict(manifest=str(a.manifest), seed=a.seed, test_fraction=a.test_fraction,
                         validation_fraction=a.validation_fraction, size_bins=SIZE_BINS,
                         strata="metal x size bin; seeded SHA-256 order of the CSD code inside a stratum",
                         note="test is qualification only: never trained on, never used for selection"),
               summary=summary, complexes=rows)
    a.output.write_text(json.dumps(out, indent=0))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
