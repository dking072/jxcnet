#!/usr/bin/env python3
"""Photochemical birth of the hydrated electron: the same mechanism analysis on the deposited CP2K ROKS
excited-state trajectories (Diaz Miron et al., Nat. Commun. 2026; Zenodo 01_ESMDtrajectories, electron centre as
the trailing Cl atom) and on the fast-runtime trajectories (scripts/pbeh40_fast_md.py --state s1 --s0-gap
--gap-stop-ev 0.2 --electron-every N).

Definitions (paper, Methods):
- crossing: first step with E_S1 - E_S0 < 0.2 eV; otherwise the trajectory is propagated to 1 ps;
- HAT if the electron centre is within 0.6 A of the nearest H at the crossing geometry, else PCET;
- HAT sub-pathways: H atom formed in an empty cavity vs through a transient H3O radical: an O with three H (C_NO ~ 3,
  bond cutoff r_c = 1.38 A) appears at some frame before the crossing;
- species by coordination (bond cutoff 1.38 A): HO (one H), H3O (three H);
- HO-H3O+ distance (O-O) along the PCET trajectories, its histogram and minima (paper: 2.6, 4.3, 6.2 A).

``--recompute-crossing`` (GPU): for model trajectories whose crossing step has no electron analysis (runs before it
was logged at the crossing), evaluate it from checkpoint.pt (the crossing geometry and its S1 orbitals) and write
crossing_electron.json.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

BOX = 12.42
R_BOND = 1.38
HAT_CUTOFF = 0.6
GAP_STOP = 0.2


def mic(d):
    return d - BOX * np.round(d / BOX)


def species(pos, symbols):
    """Bond topology at one geometry: per-O H counts (cutoff R_BOND), hydroxyl / hydronium oxygens, unbonded H."""
    o = np.flatnonzero(symbols == "O"); h = np.flatnonzero(symbols == "H")
    d = np.linalg.norm(mic(pos[h][:, None] - pos[o][None]), axis=-1)       # [H, O]
    bonded = d < R_BOND
    count = bonded.sum(0)
    return dict(o=o, h=h, d_ho=d, count=count, hydroxyl=o[count == 1], hydronium=o[count == 3],
                free_h=h[~bonded.any(1)])


def classify(pos, symbols, centre, hydronium_before=False):
    sp = species(pos, symbols)
    h = sp["h"]
    d_eh = np.linalg.norm(mic(pos[h] - centre), axis=-1)
    k = int(np.argmin(d_eh))
    out = dict(electron_h_distance=float(d_eh[k]), n_hydroxyl=int(len(sp["hydroxyl"])),
               n_hydronium=int(len(sp["hydronium"])), n_free_h=int(len(sp["free_h"])))
    if d_eh[k] < HAT_CUTOFF:
        out["mechanism"] = "HAT"
        out["pathway"] = "H3O" if hydronium_before or len(sp["hydronium"]) else "cavity"
        out["h_nearest_o"] = float(sp["d_ho"][k].min())
    else:
        out["mechanism"] = "PCET"
        out["pathway"] = "PCET"
    return out


def hydronium_frames(frames):
    """Times (frame indices) with an O carrying three H."""
    return [i for i, (sym, pos) in enumerate(frames) if len(species(pos[sym != "Cl"], sym[sym != "Cl"])["hydronium"])]


def ho_h3o_distances(pos, symbols):
    sp = species(pos, symbols)
    if len(sp["hydroxyl"]) != 1 or len(sp["hydronium"]) != 1:
        return None
    return float(np.linalg.norm(mic(pos[sp["hydroxyl"][0]] - pos[sp["hydronium"][0]])))


def read_xyz(path, keep_cl=True):
    """Frames (symbols, positions); with "step=N" comment tags (fast-runtime runs) one frame per step, the last
    written (a restart re-writes its checkpoint step)."""
    lines = Path(path).read_text().splitlines()
    i, frames, steps = 0, [], []
    while i < len(lines):
        if not lines[i].strip():
            i += 1; continue
        n = int(lines[i].split()[0])
        tag = re.search(r"step=(\d+)", lines[i + 1])
        rows = [l.split() for l in lines[i + 2:i + 2 + n]]
        frames.append((np.array([r[0] for r in rows]), np.array([[float(v) for v in r[1:4]] for r in rows])))
        steps.append(int(tag.group(1)) if tag else None)
        i += 2 + n
    if steps and all(s_ is not None for s_ in steps):
        last = {s_: k for k, s_ in enumerate(steps)}
        frames = [frames[last[s_]] for s_ in sorted(last)]
    return frames


# ---------------------------------------------------------------- reference (CP2K)
def reference(si_dir, every):
    out = []
    for path in sorted(Path(si_dir).glob("trajectory_*.xyz"), key=lambda p: int(re.findall(r"\d+", p.name)[-1])):
        n = int(re.findall(r"\d+", path.name)[-1])
        e = np.loadtxt(Path(si_dir) / f"energies_{n}.dat")
        gap = e[:, 2] - e[:, 1]
        frames = read_xyz(path)
        crossed = bool(gap[-1] < GAP_STOP)
        sym, pos = frames[-1]
        centre = pos[sym == "Cl"][0]
        mask = sym != "Cl"
        row = dict(id=n, crossed=crossed, time_fs=float(e[-1, 0]), vertical_ev=float(gap[0]), frames=len(frames))
        if crossed:
            h3o = hydronium_frames(frames)
            row.update(classify(pos[mask], sym[mask], centre, bool(h3o)))
            row["first_hydronium_fs"] = float(e[h3o[0], 0]) if h3o else None
        dists = [ho_h3o_distances(p[s != "Cl"], s[s != "Cl"]) for s, p in frames[::every]]
        row["ho_h3o"] = [x for x in dists if x is not None]
        out.append(row)
    return out


# ---------------------------------------------------------------- model (fast runtime)
def model_rows(md_path):
    rows = {}
    for line in Path(md_path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if "step" in r:
                rows[r["step"]] = r                 # restarts re-log the restart step: keep the last
    return [rows[k] for k in sorted(rows)]


def crossing_step(d, mode, mark_ev=GAP_STOP):
    """Step of the crossing: "stop" the run's final CROSSED; "mark" the first step at or below the reference
    threshold on the raw gap (CROSSED_MARK, or CROSSED of a run that stopped there)."""
    files = [d / "CROSSED_MARK", d / "CROSSED"] if mode == "mark" else [d / "CROSSED"]
    for f in files:
        if f.exists():
            info = json.loads(f.read_text())
            if mode == "stop" or f.name == "CROSSED_MARK" or info["gap_ev"] <= mark_ev:
                return int(info["step"])
    return None


def model(esmd_dir, every, max_fs, mode="mark"):
    out = []
    for d in sorted(Path(esmd_dir).glob("traj_*"), key=lambda p: int(p.name.split("_")[1])):
        if not (d / "md.jsonl").exists():
            continue
        rows = model_rows(d / "md.jsonl")
        if not rows:
            continue
        step = crossing_step(d, mode)
        crossed = step is not None
        if crossed:
            rows = [r for r in rows if r["step"] <= step]
        last = rows[-1]
        row = dict(id=int(d.name.split("_")[1]), crossed=crossed, time_fs=float(last["time_fs"]),
                   vertical_ev=rows[0]["gap_ev"], frames=len(rows),
                   finished=crossed or (d / "CROSSED").exists() or last["time_fs"] >= max_fs,
                   max_drift_mha=float(max(abs(r["drift_mha"]) for r in rows)),
                   s0_failures=int(sum(1 for r in rows if r.get("s0_converged") is False)),
                   open_jumps=int(sum(1 for r in rows if (r.get("open_overlap") or 1.0) < 0.9)),
                   rg=[(r["time_fs"], r["electron_rg_angstrom"]) for r in rows if r.get("electron_rg_angstrom")],
                   rg_orbital=[(r["time_fs"], r["electron_orbital_rg_angstrom"]) for r in rows
                               if r.get("electron_orbital_rg_angstrom")])
        frames = read_xyz(d / "trajectory.xyz") if (d / "trajectory.xyz").exists() else []
        frames = frames[:len(rows)] if crossed else frames
        if crossed and frames:
            sym, pos = frames[-1]
            centre, orbital = last.get("electron_centre_angstrom"), last.get("electron_orbital_centre_angstrom")
            ce_path = d / "crossing_electron.json"
            if ce_path.exists():
                ce = json.loads(ce_path.read_text())
                if ce.get("step") == step:          # recomputed at this crossing (the hole-located radical O)
                    centre = ce["electron_centre_angstrom"]
                    orbital = ce.get("electron_orbital_centre_angstrom") or orbital
                    row["rg_crossing"] = ce.get("electron_rg_angstrom")
            if centre is not None:
                h3o = hydronium_frames(frames)
                row.update(classify(pos, sym, np.asarray(centre), bool(h3o)))
                row["first_hydronium_fs"] = float(rows[h3o[0]]["time_fs"]) if h3o and h3o[0] < len(rows) else None
                row["rg_crossing"] = last.get("electron_rg_angstrom") or row.get("rg_crossing")
                if orbital is not None:         # robustness: the electron orbital's own centroid (no sphere)
                    alt = classify(pos, sym, np.asarray(orbital), bool(h3o))
                    row.update(mechanism_orbital=alt["mechanism"], pathway_orbital=alt["pathway"],
                               electron_orbital_h_distance=alt["electron_h_distance"])
            else:
                row["mechanism"] = "unknown (no electron centre at the crossing)"
        dists = [ho_h3o_distances(p, s) for s, p in frames[::every]]
        row["ho_h3o"] = [x for x in dists if x is not None]
        out.append(row)
    return out


def summary(rows, label):
    done = [r for r in rows if r.get("finished", True)]
    crossed = [r for r in done if r["crossed"] and r.get("mechanism") in ("HAT", "PCET")]
    n = len(done)
    s = dict(label=label, trajectories=len(rows), finished=n, crossed=len(crossed),
             stayed_s1=sum(1 for r in done if not r["crossed"]))
    for key, sel in (("HAT", lambda r: r["mechanism"] == "HAT"), ("HAT_cavity", lambda r: r.get("pathway") == "cavity"),
                     ("HAT_H3O", lambda r: r.get("pathway") == "H3O"), ("PCET", lambda r: r["mechanism"] == "PCET")):
        sub = [r for r in crossed if sel(r)]
        s[key] = dict(count=len(sub), fraction=round(len(sub) / max(n, 1), 3),
                      mean_time_fs=round(float(np.mean([r["time_fs"] for r in sub])), 1) if sub else None,
                      median_time_fs=round(float(np.median([r["time_fs"] for r in sub])), 1) if sub else None)
    alt = [r for r in crossed if r.get("mechanism_orbital")]
    if alt:                                     # the electron orbital's centroid instead of the sphere-cut spin density
        s["orbital_definition"] = {k: sum(1 for r in alt if r["mechanism_orbital"] == k) for k in ("HAT", "PCET")}
    v = np.array([r["vertical_ev"] for r in rows if r.get("vertical_ev") is not None])
    s["vertical_ev"] = dict(mean=round(float(v.mean()), 3), sd=round(float(v.std()), 3)) if len(v) else None
    hist_d = np.concatenate([np.asarray(r["ho_h3o"]) for r in rows if r.get("mechanism") == "PCET"] or [np.zeros(0)])
    if len(hist_d):
        edges = np.arange(2.0, 9.01, 0.1)
        h, _ = np.histogram(hist_d, edges)
        centres = 0.5 * (edges[1:] + edges[:-1])
        smooth = np.convolve(h, np.ones(5) / 5, mode="same")
        peaks = [float(centres[i]) for i in range(1, len(smooth) - 1)
                 if smooth[i] > smooth[i - 1] and smooth[i] >= smooth[i + 1] and smooth[i] > 0.15 * smooth.max()]
        s["ho_h3o"] = dict(samples=int(len(hist_d)), histogram=h.tolist(), edges=edges.tolist(), maxima_angstrom=peaks)
    return s


def recompute_crossing(esmd_dir, si_npz, checkpoint_kw, overwrite=False):
    import torch
    from scripts.pbeh40_fast_md import electron_analysis
    from scripts.pbeh40_fast_roks import FastPBEh40ROKS
    z = np.load(si_npz)
    rec = dict(atomic_numbers=z["numbers"], positions_angstrom=z["x0"][0], cell_angstrom=z["cell_angstrom"],
               cell_bohr=z["cell_angstrom"] / 0.529177210903, basis_id=np.asarray("gth-dzvp"))
    built = None
    for d in sorted(Path(esmd_dir).glob("traj_*")):
        if not (d / "CROSSED").exists() or ((d / "crossing_electron.json").exists() and not overwrite):
            continue
        rows = model_rows(d / "md.jsonl")
        if not overwrite and rows and rows[-1].get("electron_orbital_centre_angstrom") is not None:
            continue
        if built is None:
            built = FastPBEh40ROKS(rec, **checkpoint_kw)
        ck = torch.load(d / "checkpoint.pt", weights_only=False)
        built.prepare(torch.as_tensor(ck["x"], dtype=torch.float64, device=built.dev))
        res = electron_analysis(built, ck["roks_c"].to(built.dev), ck["x"], z["numbers"])
        res["step"] = int(ck["step"])
        (d / "crossing_electron.json").write_text(json.dumps(res) + "\n")
        print(json.dumps(dict(trajectory=d.name, **res)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--si-dir", type=Path, default=None, help="Zenodo 01_ESMDtrajectories (reference)")
    p.add_argument("--esmd-dir", type=Path, default=None, help="directory of traj_N model runs")
    p.add_argument("--vertical", type=Path, nargs="*", default=(), help="hydrated_electron_vertical jsonl files")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--every", type=int, default=2, help="frame stride for the HO-H3O+ distances")
    p.add_argument("--max-fs", type=float, default=1000.0)
    p.add_argument("--crossing", choices=["mark", "stop"], default="mark",
                   help="model crossing: the first raw gap <= 0.2 eV (mark) or the run's final stop (offset-corrected)")
    p.add_argument("--recompute-crossing", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="--recompute-crossing: also redo existing files")
    p.add_argument("--si-npz", type=Path, default=None)
    p.add_argument("--checkpoint", default="runs/m2_joint/c2oo_s4000/best_xc.pt")
    p.add_argument("--k0-tables", default="runs/pbeh40_k0/pair_ri_k0_gth_dzvp_b17.pt")
    p.add_argument("--rvv10-kernel", default="runs/pbeh40_k0/rVV10_kernel_table.dat")
    p.add_argument("--exchange-checkpoint", default="runs/m2_joint/c2oo_s4000/best_x.pt")
    p.add_argument("--architecture-config", default=None)
    a = p.parse_args()
    if a.recompute_crossing:
        kw = dict(checkpoint=a.checkpoint, k0_tables=a.k0_tables, rvv10_kernel=a.rvv10_kernel,
                  exchange_checkpoint=a.exchange_checkpoint, exchange_rule=(8, 4, 50))
        if a.architecture_config:
            kw["architecture_config"] = a.architecture_config
        recompute_crossing(a.esmd_dir, a.si_npz, kw, overwrite=a.overwrite)
        return
    out = {}
    if a.si_dir:
        ref = reference(a.si_dir, a.every)
        out["reference"] = dict(summary=summary(ref, "CP2K ROKS (deposited)"), trajectories=ref)
    if a.esmd_dir:
        mod = model(a.esmd_dir, a.every, a.max_fs, a.crossing)
        out["model"] = dict(summary=summary(mod, "fast runtime"), trajectories=mod)
        if a.si_dir:                                    # paired comparison on the finished, crossed trajectories
            by_id = {r["id"]: r for r in out["reference"]["trajectories"]}
            pairs = [(r, by_id[r["id"]]) for r in mod if r.get("finished") and r["id"] in by_id]
            agree = [m.get("mechanism") == c.get("mechanism") for m, c in pairs if m["crossed"] and c["crossed"]]
            out["paired"] = dict(n=len(pairs), mechanism_agreement=round(float(np.mean(agree)), 3) if agree else None,
                                 rows=[dict(id=m["id"], model=(m.get("mechanism"), m.get("pathway"), m["time_fs"]),
                                            reference=(c.get("mechanism"), c.get("pathway"), c["time_fs"]))
                                       for m, c in pairs])
    if a.vertical:
        rows = [json.loads(l) for f in a.vertical for l in Path(f).read_text().splitlines() if l.strip()]
        v = np.array([r["vertical_ev"] for r in rows]); ref_v = np.array([r["reference_ev"] for r in rows])
        out["vertical"] = dict(n=len(rows), model_mean=float(v.mean()), model_sd=float(v.std()),
                               reference_mean=float(ref_v.mean()), reference_sd=float(ref_v.std()),
                               mean_difference=float((v - ref_v).mean()), sd_difference=float((v - ref_v).std()),
                               correlation=float(np.corrcoef(v, ref_v)[0, 1]))
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(out))
    brief = {k: v["summary"] for k, v in out.items() if isinstance(v, dict) and "summary" in v}
    for s in brief.values():
        if "ho_h3o" in s:
            s["ho_h3o"] = dict(samples=s["ho_h3o"]["samples"], maxima_angstrom=s["ho_h3o"]["maxima_angstrom"])
    print(json.dumps(dict(brief, vertical=out.get("vertical"),
                          paired=None if "paired" not in out else dict(n=out["paired"]["n"],
                                                                         agreement=out["paired"]["mechanism_agreement"])),
                     indent=1))


if __name__ == "__main__":
    main()
