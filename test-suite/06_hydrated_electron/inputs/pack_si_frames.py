#!/usr/bin/env python3
"""deposited_frames01.extxyz -> si_frames.npz, the file `scripts.hydrated_electron_vertical --pack` writes from the
deposit (ids, x0, x1, numbers, cell_angstrom, reference_gap_ev), so the tests need no copy of the deposit.

reference_gap_ev (the deposited CP2K vertical S1 - S0 at t = 0, from energies_<k>.dat) is not stored here: pass
--deposit <deposit>/01_ESMDtrajectories to fill it, otherwise it is NaN.  The dynamics and the model verticals do
not read it; only the vertical comparison against CP2K does.

Usage (from the repository root):
    python -I test-suite/06_hydrated_electron/inputs/pack_si_frames.py \
        test-suite/06_hydrated_electron/inputs/deposited_frames01.extxyz si_frames.npz \
        [--deposit <deposit>/01_ESMDtrajectories]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

BOX_ANG = 12.42


def read_frames(path):
    lines = Path(path).read_text().splitlines()
    frames, i = {}, 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i])
        info = dict(re.findall(r'(\w+)=("[^"]*"|\S+)', lines[i + 1]))
        rows = [line.split() for line in lines[i + 2:i + 2 + n]]
        frames[(int(info["trajectory"]), int(info["frame"]))] = (
            [r[0] for r in rows], np.array([[float(v) for v in r[1:4]] for r in rows]))
        i += 2 + n
    return frames


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("frames", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--deposit", type=Path, default=None, help="the deposit's 01_ESMDtrajectories (energies_<k>.dat)")
    a = p.parse_args()
    frames = read_frames(a.frames)
    ids = sorted({k for k, _ in frames})
    symbols = frames[(ids[0], 0)][0]
    assert all(frames[(k, f)][0] == symbols for k in ids for f in (0, 1))
    gaps = np.full(len(ids), np.nan)
    if a.deposit is not None:
        for j, k in enumerate(ids):
            e = np.loadtxt(a.deposit / f"energies_{k}.dat")
            gaps[j] = e[0, 2] - e[0, 1]
    np.savez(a.output, ids=np.array(ids), x0=np.array([frames[(k, 0)][1] for k in ids]),
             x1=np.array([frames[(k, 1)][1] for k in ids]), reference_gap_ev=gaps,
             numbers=np.array([8 if s == "O" else 1 for s in symbols]), cell_angstrom=np.eye(3) * BOX_ANG)
    print(json.dumps(dict(packed=len(ids), output=str(a.output), reference_gaps=a.deposit is not None)))


if __name__ == "__main__":
    main()
