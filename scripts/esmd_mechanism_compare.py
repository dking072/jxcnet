#!/usr/bin/env python3
"""Same-start ESMD comparison of one hydrated-electron trajectory across engines: the fast model
(scripts/pbeh40_fast_md.py), the exact-component teacher (scripts/pbeh40_exact_esmd.py), CP2K at the teacher settings
(scripts/cp2k_pbeh40_teacher.py md --s1) and the deposited CP2K run (Zenodo 01_ESMDtrajectories, NN10 / 400 Ry).

Geometric mechanism markers from positions alone (bond cutoff 1.38 A as scripts/hydrated_electron_esmd_analysis.py):
- free H: an H with no O within the cutoff; the HAT marker is the first time one stays free for --persist-fs;
- hydronium: an O carrying three H; the first time one persists marks proton transfer (PCET or the transient H3O
  route to HAT);
- the largest H-to-nearest-O distance along the run, and which H it is;
- RMSD (minimum image, all atoms) of each run against the first one listed, at common times.

Usage: --run model=traj.xyz --run exact=traj.xyz --run cp2k=md-pos-1.xyz --run deposited=trajectory_2.xyz
[--deposited-energies energies_2.dat] [--output out.json] [--plot out.png].  Frames carry "step=N" tags (fast and
exact runs, 0.5 fs each), "i = N" (CP2K, 0.5 fs) or are timed by the energies file (deposited).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from scripts.hydrated_electron_esmd_analysis import R_BOND, mic

DT_FS = 0.5
COLORS = dict(model="C0", exact="C1", cp2k="C2", deposited="C3")


def read_frames(path, energies=None):
    """(times fs, symbols, positions [T, N, 3]); Cl (the deposited electron centre) is dropped."""
    lines = Path(path).read_text().splitlines()
    i, times, frames, sym = 0, [], [], None
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i].split()[0])
        head = lines[i + 1]
        rows = [l.split() for l in lines[i + 2:i + 2 + n]]
        s = np.array([r[0] for r in rows])
        x = np.array([[float(v) for v in r[1:4]] for r in rows])
        tag = re.search(r"step=(\d+)", head) or re.search(r"\bi\s*=\s*(\d+)", head)
        times.append(int(tag.group(1)) * DT_FS if tag else None)
        keep = s != "Cl"
        sym = s[keep]
        frames.append(x[keep])
        i += 2 + n
    if energies is not None:
        t = np.loadtxt(energies)[:, 0]
        times = list(t[:len(frames)])
    elif any(t is None for t in times):
        times = [k * DT_FS for k in range(len(frames))]
    last = {t: k for k, t in enumerate(times)}     # a restart re-writes its checkpoint step: keep the last copy
    order = sorted(last)
    return np.array(order), sym, np.array([frames[last[t]] for t in order])


def markers(times, sym, pos, persist_fs) -> tuple[dict, np.ndarray]:
    o, h = np.flatnonzero(sym == "O"), np.flatnonzero(sym == "H")
    d = np.linalg.norm(mic(pos[:, h][:, :, None] - pos[:, o][:, None]), axis=-1)     # [T, H, O]
    nearest = d.min(-1)                                                                # [T, H]
    count = (d < R_BOND).sum(1)                                                        # [T, O]
    free = (nearest > R_BOND).sum(1)
    hydronium = (count == 3).sum(1)
    hydroxyl = (count == 1).sum(1)
    k = int(np.ceil(persist_fs / max(np.median(np.diff(times)), 1e-9))) if len(times) > 1 else 1

    def first_persistent(flag):
        for i in range(len(flag) - k + 1):
            if flag[i:i + k].all():
                return float(times[i])
        return None

    worst = nearest.max(1)
    return dict(n_frames=int(len(times)), t_end_fs=float(times[-1]), first_free_h_fs=first_persistent(free > 0),
                first_hydronium_fs=first_persistent(hydronium > 0), max_free_h=int(free.max()),
                max_h_o_distance=float(worst.max()), max_h_o_time_fs=float(times[int(worst.argmax())]),
                max_h_index=int(h[int(nearest.max(0).argmax())]),
                end=dict(free_h=int(free[-1]), hydronium=int(hydronium[-1]), hydroxyl=int(hydroxyl[-1]))), worst


def rmsd(a_t, a_x, b_t, b_x):
    common = np.intersect1d(np.round(a_t, 3), np.round(b_t, 3))
    ia = np.searchsorted(np.round(a_t, 3), common)
    ib = np.searchsorted(np.round(b_t, 3), common)
    d = mic(a_x[ia] - b_x[ib])
    return common, np.sqrt((d ** 2).sum(-1).mean(-1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, help="label=path (the first is the RMSD reference)")
    p.add_argument("--deposited-energies", type=Path, default=None, help="energies_N.dat timing the 'deposited' run")
    p.add_argument("--persist-fs", type=float, default=10.0)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--plot", type=Path, default=None)
    p.add_argument("--plot-tmax-fs", type=float, default=None)
    a = p.parse_args()
    runs = {}
    for spec in a.run:
        label, path = spec.split("=", 1)
        runs[label] = read_frames(path, a.deposited_energies if label == "deposited" else None)
    ref_label = next(iter(runs))
    out, curves = {}, {}
    for label, (t, sym, x) in runs.items():
        row, worst = markers(t, sym, x, a.persist_fs)
        if label != ref_label:
            ct, r = rmsd(runs[ref_label][0], runs[ref_label][2], t, x)
            if len(ct):
                row["rmsd_vs_" + ref_label] = {f"{tt:g}": float(rr) for tt, rr in zip(ct[::20], r[::20])}
                row["rmsd_vs_" + ref_label + "_end"] = [float(ct[-1]), float(r[-1])]
        out[label] = row
        curves[label] = (t, worst)
        print(json.dumps({label: row}))
    if a.output:
        a.output.write_text(json.dumps(out, indent=1))
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3.4))
        for label, (t, w) in curves.items():
            ax.plot(t, w, label=label, lw=1.2, color=COLORS.get(label))
        ax.axhline(R_BOND, color="0.5", lw=0.8, ls="--")
        if a.plot_tmax_fs:
            ax.set_xlim(0, a.plot_tmax_fs)
        ax.set_xlabel("time (fs)")
        ax.set_ylabel("largest H to nearest O (Å)")
        ax.set_ylim(0.9, max(3.0, min(6.0, max(w.max() for _, w in curves.values()) + 0.2)))
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(a.plot, dpi=160)


if __name__ == "__main__":
    main()
