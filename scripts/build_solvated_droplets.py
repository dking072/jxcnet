#!/usr/bin/env python3
"""Solvated-chromophore droplets for the large end of the S1-frame cost curve (controls/timing_organic).

The chromophore frame (default: 3-hydroxyflavone of the S1 speed probes, `inputs/s1_frames_upto76.json`) is placed at
the centre of a 64-water liquid configuration (default: frame 0 of `data/third_party/zenodo17509496_water/`, a
12.42 A cubic cell at 1 g/cm3; the first frame of an extended-XYZ file is read) tiled periodically to a cube large enough for the biggest droplet. Waters that overlap the chromophore are removed, the
rest are ranked by their closest approach to any chromophore atom, and each droplet keeps the N closest whole waters,
so the solvent grows as shells around the solute. The source configurations sample many thermodynamic states and
their waters are strongly distorted (O-H 0.84-1.18 A in frame 0), so each water is set to the TIP3P geometry (O-H
0.9572 A, H-O-H 104.52 deg) with its oxygen position, bisector and molecular plane kept. N is chosen per droplet to reach a target number of def2-SVPD basis
functions (39 per water). The chromophore's S1 lies well below the water excitations, so the lowest TDA roots stay on
the solute.

Usage: build_solvated_droplets.py --targets 4000 7000 10500 --output s1_frames_droplets.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
Z = {"H": 1, "C": 6, "N": 7, "O": 8}
SVPD = {1: 8, 6: 20, 7: 20, 8: 23}            # def2-SVPD basis functions per element (PySCF, spherical)


def read_box(path):
    with open(path) as fh:
        n = int(fh.readline())
        lines = [str(n), fh.readline()] + [fh.readline() for _ in range(n)]
    lattice = [float(v) for v in lines[1].split('Lattice="')[1].split('"')[0].split()]
    side = lattice[0]
    assert np.allclose(np.array(lattice).reshape(3, 3), side * np.eye(3)), "cubic box expected"
    sym = [ln.split()[0] for ln in lines[2:2 + n]]
    pos = np.array([[float(v) for v in ln.split()[1:4]] for ln in lines[2:2 + n]])
    return sym, pos, side


def waters(sym, pos, side):
    """Whole water molecules (O, H, H) unwrapped about their oxygen."""
    o = [i for i, s in enumerate(sym) if s == "O"]
    h = np.array([i for i, s in enumerate(sym) if s == "H"])
    out, used = [], set()
    for i in o:
        d = pos[h] - pos[i]
        d -= side * np.round(d / side)
        r = np.linalg.norm(d, axis=1)
        pick = np.argsort(r)[:2]
        assert r[pick].max() < 1.25, f"O {i}: no two hydrogens within 1.25 A"
        used.update(int(h[k]) for k in pick)
        out.append(np.vstack([pos[i], pos[i] + d[pick]]))
    assert len(used) == 2 * len(o), "a hydrogen is shared by two oxygens"
    return np.array(out)                                            # (n_water, 3, 3)


def tip3p(w, r_oh=0.9572, angle_deg=104.52):
    """Each water at the TIP3P geometry, keeping its oxygen, bisector and molecular plane."""
    o, h1, h2 = w[:, 0], w[:, 1], w[:, 2]
    u1 = (h1 - o) / np.linalg.norm(h1 - o, axis=1, keepdims=True)
    u2 = (h2 - o) / np.linalg.norm(h2 - o, axis=1, keepdims=True)
    b = u1 + u2
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    q = u1 - u2
    q -= (q * b).sum(1, keepdims=True) * b
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    half = np.radians(angle_deg) / 2
    return np.stack([o, o + r_oh * (np.cos(half) * b + np.sin(half) * q),
                     o + r_oh * (np.cos(half) * b - np.sin(half) * q)], axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", type=Path, default=ROOT / "test-suite/controls/timing_organic/inputs/s1_frames_upto76.json")
    p.add_argument("--solute", default="probe:3hf:S1")
    p.add_argument("--box", type=Path, default=ROOT / "data/third_party/zenodo17509496_water/w64_admitted_1309.extxyz")
    p.add_argument("--targets", type=int, nargs="+", default=[4000, 7000, 10500])
    p.add_argument("--tag", default="droplet:3hf")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()

    solute = next(f for f in json.loads(a.frames.read_text()) if f["tag"] == a.solute)
    zs = np.array(solute["numbers"])
    xs = np.array(solute["positions_ang"], float)
    xs -= xs.mean(0)
    nbf_solute = int(sum(SVPD[int(z)] for z in zs))

    sym, pos, side = read_box(a.box)
    w = tip3p(waters(sym, pos, side))
    need = max(int(np.ceil((t - nbf_solute) / 39)) for t in a.targets)
    reps = 1
    while True:                                                     # tile until a sphere holds every needed water
        if (4 / 3 * np.pi * (0.45 * reps * side) ** 3) * len(w) / side ** 3 > 2 * need:
            break
        reps += 1
    shifts = np.array([[i, j, k] for i in range(reps) for j in range(reps) for k in range(reps)], float) * side
    tiled = (w[None] + shifts[:, None, None, :]).reshape(-1, 3, 3)
    tiled -= reps * side / 2                                        # tile centre at the origin (the solute centroid)

    heavy = zs > 1
    d = np.linalg.norm(tiled[:, :, None, :] - xs[None, None], axis=-1)        # (n_water, 3, n_solute)
    o_heavy, o_h = d[:, 0][:, heavy].min(1), d[:, 0][:, ~heavy].min(1)
    h_heavy, h_h = d[:, 1:][:, :, heavy].min((1, 2)), d[:, 1:][:, :, ~heavy].min((1, 2))
    clash = (o_heavy < 2.6) | (o_h < 1.7) | (h_heavy < 1.7) | (h_h < 1.9)
    reach = d.min((1, 2))
    order = [i for i in np.argsort(reach) if not clash[i]]

    frames = []
    for t in a.targets:
        n = int(round((t - nbf_solute) / 39))
        keep = tiled[order[:n]]
        numbers = list(map(int, zs)) + [8, 1, 1] * n
        positions = np.vstack([xs, keep.reshape(-1, 3)])
        oo = keep[:, 0]
        doo = np.linalg.norm(oo[:, None] - oo[None], axis=-1) + 1e9 * np.eye(n)
        frames.append(dict(tag=f"{a.tag}_w{n}:S1", numbers=numbers, positions_ang=positions.round(6).tolist(),
                           state=solute.get("state", 1), roots=solute.get("roots", 3),
                           source=dict(solute=a.solute, box=str(a.box.relative_to(ROOT)), waters=n,
                                       tiles=reps, removed_overlapping=int(clash.sum()),
                                       radius_angstrom=round(float(reach[order[n - 1]]), 3),
                                       min_oo_angstrom=round(float(doo.min()), 3),
                                       min_solute_water_angstrom=round(float(reach[order[0]]), 3),
                                       basis_functions_def2_svpd=nbf_solute + 39 * n)))
        print(f"{frames[-1]['tag']}: {len(numbers)} atoms, {nbf_solute + 39 * n} basis functions, "
              f"shell reach {reach[order[n - 1]]:.2f} A, min O-O {doo.min():.2f} A")
    a.output.write_text(json.dumps(frames))


if __name__ == "__main__":
    main()
