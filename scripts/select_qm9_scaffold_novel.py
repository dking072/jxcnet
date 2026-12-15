#!/usr/bin/env python3
"""A scaffold-novel QM9 test set (control E1): QM9 molecules whose Bemis-Murcko framework, both
element-labelled and generic, occurs in none of the training molecules, as frames for
scripts/organics_force_audit.py (S0 and S1 frame per molecule).

Source: the MoleculeNet copy of QM9 (gdb9.sdf, B3LYP geometries at 4 decimals; gdb_N = QM9 index N). The published
Figshare archive could not be downloaded (bot challenge), so the uncharacterized-molecule exclusion list is not applied;
it does not matter for a model-vs-teacher comparison at fixed geometry.

Training set for the novelty test: the 2092-molecule baseline plus the whole 8000-molecule extension pool (a superset
of the labelled extension), validation and test excluded as well. At most one molecule per generic scaffold; the
heavy-atom-count distribution follows the original 100-molecule test set where novel candidates exist (the rest
is filled from the largest molecules); C1 point group as in the training cohort
(PySCF detect_symm at 1e-4 and 1e-3).

Usage: python scripts/select_qm9_scaffold_novel.py gdb9.sdf --count 100 --output frames.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.analyze_qm9_test_generalization import EXTENSION, SOURCE, SPLIT, scaffolds

SYMBOL = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}


def read_sdf(path):
    lines = Path(path).read_text().splitlines()
    i = 0
    while i < len(lines):
        name = lines[i].strip()
        counts = lines[i + 3]
        natoms, nbonds = int(counts[0:3]), int(counts[3:6])
        atoms = [lines[i + 4 + k].split() for k in range(natoms)]
        yield name, [SYMBOL[a[3]] for a in atoms], [[float(a[0]), float(a[1]), float(a[2])] for a in atoms]
        j = i + 4 + natoms + nbonds
        while lines[j].strip() != "$$$$":
            j += 1
        i = j + 1


def is_c1(numbers, positions):
    """C1 at both tolerances of the training cohort (pyscf.symm.detect_symm on Angstrom coordinates)."""
    from pyscf.symm import geom
    names = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F"}
    atoms = [(names[int(z)], np.asarray(x, dtype=float)) for z, x in zip(numbers, positions)]
    saved = geom.TOLERANCE
    try:
        for tol in (1e-4, 1e-3):
            geom.TOLERANCE = tol
            if geom.detect_symm(atoms)[0] != "C1":
                return False
    finally:
        geom.TOLERANCE = saved
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sdf", type=Path)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--seed", type=int, default=20261012)
    p.add_argument("--roots", type=int, default=3)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()

    records = {r["config_id"]: r for r in json.loads(SOURCE.read_text())["records"]}
    records.update({r["config_id"]: r for r in json.loads(EXTENSION.read_text())["records"]})
    split = json.loads(SPLIT.read_text())["selected_ids"]
    excluded = set(records)                                # every molecule of the 3000 and 8000 pools
    train = list(split["train"]) + [r["config_id"] for r in json.loads(EXTENSION.read_text())["records"]]
    seen_exact, seen_generic = set(), set()
    for cid in train:
        e, g = scaffolds(records[cid]["numbers"], records[cid]["positions_ang"])
        seen_exact.add(e); seen_generic.add(g)
    target = Counter(int(sum(1 for z in records[cid]["numbers"] if z > 1)) for cid in split["test"])

    candidates = {}
    for name, numbers, positions in read_sdf(a.sdf):
        cid = f"qm9_{int(name.split('_')[1]):06d}"
        if cid in excluded:
            continue
        e, g = scaffolds(numbers, positions)
        if not e or e in seen_exact or g in seen_generic:
            continue
        heavy = sum(1 for z in numbers if z > 1)
        candidates.setdefault(heavy, []).append((cid, numbers, positions, e, g))

    rng = np.random.default_rng(a.seed)
    chosen, used_generic = [], set()
    scale = a.count / sum(target.values())
    for heavy in sorted(target):
        want = int(round(target[heavy] * scale))
        pool = candidates.get(heavy, [])
        for k in rng.permutation(len(pool)):
            if want == 0:
                break
            cid, numbers, positions, e, g = pool[k]
            if g in used_generic or not is_c1(numbers, positions):
                continue
            used_generic.add(g)
            chosen.append(dict(config_id=cid, numbers=numbers, positions_ang=positions, scaffold=e,
                               generic_scaffold=g, heavy=heavy))
            want -= 1
    for heavy in sorted(candidates, reverse=True):      # bins without novel candidates: fill from the largest molecules
        pool = candidates[heavy]
        for k in rng.permutation(len(pool)):
            if len(chosen) >= a.count:
                break
            cid, numbers, positions, e, g = pool[k]
            if g in used_generic or not is_c1(numbers, positions):
                continue
            used_generic.add(g)
            chosen.append(dict(config_id=cid, numbers=numbers, positions_ang=positions, scaffold=e,
                               generic_scaffold=g, heavy=heavy))
    frames = []
    for c in chosen:
        for state in (0, 1):
            frames.append(dict(tag=f"qm9novel:{c['config_id']}:S{state}", numbers=c["numbers"],
                               positions_ang=c["positions_ang"], state=state, roots=a.roots))
    a.output.write_text(json.dumps(frames))
    meta = a.output.with_suffix(".meta.json")
    meta.write_text(json.dumps(dict(source="MoleculeNet gdb9.sdf", seed=a.seed, count=len(chosen),
                                    candidates_by_heavy={h: len(v) for h, v in sorted(candidates.items())},
                                    training_generic_scaffolds=len(seen_generic),
                                    training_exact_scaffolds=len(seen_exact),
                                    molecules=[{k: c[k] for k in ("config_id", "heavy", "scaffold", "generic_scaffold")}
                                               for c in chosen]), indent=1))
    print(len(chosen), "molecules;", "candidates by heavy-atom count:",
          {h: len(v) for h, v in sorted(candidates.items())}, "generic scaffolds used:", len(used_generic))


if __name__ == "__main__":
    main()
