#!/usr/bin/env python3
"""tmQM (2024 release, 108k GFN2-xTB geometries) -> manifests of CSD codes for the transition-metal teacher labels.

The geometries are not copied: the label generator (scripts/generate_tm_teacher_labels.py) reads them from the
tmQM_X{1,2,3}.xyz.gz files.  A manifest is a JSON list of {code, metal, charge, natoms, elements} plus the filter
settings, small enough for data/manifests/.

Filters: metal in --metals (default the 3d series Sc-Zn); every other element in --ligand-elements; natoms in
[--min-atoms, --max-atoms]; charge in --charges; CSD codes in --exclude (one per line, e.g. complexes that also appear
in the evaluation sets) removed.  tmQM is closed-shell singlets with charge -1..+1 by construction.

--pilot N: a stratified sample of about N complexes (metal x size bin x charge), for timing and storage.
--sample N: a random sample of N of the filtered complexes (--seed), else all of them.

Usage: build_tmqm_manifest.py <tmQM dir> <output.json> [--ligand-elements H C N O F] [--pilot 40 | --sample 5000]
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import re
from pathlib import Path

import numpy as np

TM3D = ("Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn")
TM = TM3D + ("Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
             "La", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg")
FILES = ("tmQM_X1.xyz.gz", "tmQM_X2.xyz.gz", "tmQM_X3.xyz.gz")


def _field(header: str, pattern: str) -> str:
    match = re.search(pattern, header)
    if match is None:
        raise ValueError(f"tmQM header without {pattern!r}: {header}")
    return match.group(1)


def read_tmqm(root: Path):
    """Yield (code, charge, spin, elements, positions_ang) for every tmQM complex."""
    for name in FILES:
        with gzip.open(root / name, "rt") as fh:
            lines = fh.read().splitlines()
        i = 0
        while i < len(lines):
            if not lines[i].strip():
                i += 1
                continue
            n = int(lines[i])
            header = lines[i + 1]
            rows = [line.split() for line in lines[i + 2:i + 2 + n]]
            code, charge, spin = (_field(header, pattern) for pattern in (r"CSD_code = (\S+)", r"q = (-?\d+)",
                                                                           r"S = (\d+)"))
            yield code, int(charge), int(spin), [r[0] for r in rows], np.array([[float(x) for x in r[1:4]] for r in rows])
            i += 2 + n


def size_bin(n, edges=(40, 70)):
    return sum(n > e for e in edges)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tmqm", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--metals", nargs="+", default=list(TM3D))
    p.add_argument("--ligand-elements", nargs="+", default=["H", "C", "N", "O", "F"])
    p.add_argument("--charges", type=int, nargs="+", default=[-1, 0, 1])
    p.add_argument("--min-atoms", type=int, default=1)
    p.add_argument("--max-atoms", type=int, default=100)
    p.add_argument("--exclude", type=Path, default=None, help="file of CSD codes to drop")
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    metals, ligands = set(a.metals), set(a.ligand_elements)
    exclude = set(a.exclude.read_text().split()) if a.exclude else set()
    rows, counts = [], collections.Counter()
    for code, charge, spin, elements, _ in read_tmqm(a.tmqm):
        counts["all"] += 1
        found = [e for e in elements if e in TM]
        if len(found) != 1 or found[0] not in metals:
            continue
        counts["metal"] += 1
        if not set(e for e in elements if e not in TM) <= ligands:
            continue
        counts["ligands"] += 1
        if not (a.min_atoms <= len(elements) <= a.max_atoms) or charge not in a.charges or spin != 0:
            continue
        counts["size_charge"] += 1
        if code in exclude:
            counts["excluded"] += 1
            continue
        rows.append(dict(code=code, metal=found[0], charge=charge, natoms=len(elements),
                         elements=sorted(set(elements))))
    rng = np.random.default_rng(a.seed)
    if a.pilot:
        # neutral complexes stratified by (metal, size bin); one charged complex per metal on top
        strata = collections.defaultdict(list)
        for r in rows:
            strata[(r["metal"], size_bin(r["natoms"]) if r["charge"] == 0 else "charged")].append(r)
        neutral = [k for k in strata if k[1] != "charged"]
        per = max(1, (a.pilot - len(metals)) // max(1, len(neutral)))
        picked = []
        for k in sorted(strata, key=str):
            take = 1 if k[1] == "charged" else per
            idx = rng.choice(len(strata[k]), min(take, len(strata[k])), replace=False)
            picked += [strata[k][i] for i in sorted(idx)]
        rows = picked
    elif a.sample and a.sample < len(rows):
        rows = [rows[i] for i in sorted(rng.choice(len(rows), a.sample, replace=False))]
    meta = dict(source="tmQM 2024 release (github.com/uiocompcat/tmQM, MIT), GFN2-xTB geometries",
                metals=sorted(metals), ligand_elements=sorted(ligands), charges=a.charges,
                atoms=[a.min_atoms, a.max_atoms], exclude=str(a.exclude) if a.exclude else None,
                pilot=a.pilot, sample=a.sample, seed=a.seed, funnel=dict(counts), count=len(rows),
                by_metal=dict(collections.Counter(r["metal"] for r in rows)),
                by_charge=dict(collections.Counter(r["charge"] for r in rows)))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(meta=meta, complexes=rows), indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
