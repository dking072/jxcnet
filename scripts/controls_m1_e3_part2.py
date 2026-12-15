#!/usr/bin/env python3
"""Control E3 part 2 (model M1): stretched bonds and 1000 K normal-mode samples, model vs teacher.

Reads the audits of scripts/organics_force_audit.py run (stretched | hot) and
pools per stretch factor (stretched set) and per frame class (1000 K set: frames with an H atom further than 1.5 A from
every heavy atom, from the linear normal-mode displacement of a torsion, vs the rest):
  - S0 / S1 force RMSE (all atoms and components), the worst frame, the largest component error;
  - stretched set: the RMSE on the stretched H atom and on the other atoms;
  - S1 and roots 1-3 excitation errors (from the S0 rows; both engines give all roots of the same SCF).
--teacher-override: audit rows that replace the teacher rows of the same tag (the 1000 K frames at a singlet instability,
rerun with every TDA root kept; the as-run teacher dropped roots below 1e-3 Ha).  The cost ratio is the median of
teacher / model wall time over the frames of the main audits (same job, same GPU).

  python -m scripts.controls_m1_e3_part2 --stretched stretched_audit.jsonl inputs/m1_e3_stretched_frames.json \\
      --hot hot1000_audit.jsonl inputs/hot1000_frames.json --teacher-override hot1000_teacher_allroots.jsonl \\
      --output m1_e3_part2.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

HA_EV = 27.211386245988
MEV_ANG = 1000 * HA_EV / 0.529177210903          # Ha/bohr -> meV/A


def rows_of(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def frames_of(path):
    return {f["tag"]: f for f in json.loads(Path(path).read_text())}


def paired(rows, override=()):
    by = {}
    for r in rows:
        by.setdefault(r["tag"], {})[r["engine"]] = r
    ratios = [v["teacher"]["seconds"] / v["model"]["seconds"] for v in by.values() if {"model", "teacher"} <= set(v)]
    for r in override:
        by[r["tag"]]["teacher"] = r
    return {t: (v["model"], v["teacher"]) for t, v in by.items() if {"model", "teacher"} <= set(v)}, ratios


def frame(tag, m, t, fr):
    fm, ft = np.asarray(m["force_ha_per_bohr"]), np.asarray(t["force_ha_per_bohr"])
    em, et = np.asarray(m["energies_ha"]), np.asarray(t["energies_ha"])
    x, z = np.asarray(fr["positions_ang"]), np.asarray(fr["numbers"])
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    xh = max(d[h][z > 1].min() for h in np.flatnonzero(z == 1))
    return dict(tag=tag, mol=tag.split(":")[0], state=int(fr["state"]), sq=(fm - ft) ** 2,
                roots_err=((em[1:] - em[0]) - (et[1:] - et[0])) * HA_EV, model_roots=(em[1:] - em[0]) * HA_EV,
                teacher_roots=(et[1:] - et[0]) * HA_EV, xh_max_ang=float(xh))


def rms(sq):
    return float(np.sqrt(np.mean(sq)) * MEV_ANG)


def pool(group):
    out = {}
    for state in (0, 1):
        g = [s for s in group if s["state"] == state]
        out[f"S{state}"] = dict(frames=len(g), force_rmse_mev_ang=rms(np.concatenate([s["sq"].ravel() for s in g])),
                                worst_frame_mev_ang=max(rms(s["sq"]) for s in g),
                                max_component_mev_ang=float(np.sqrt(max(s["sq"].max() for s in g)) * MEV_ANG))
    g0 = [s for s in group if s["state"] == 0]
    s1 = np.abs([s["roots_err"][0] for s in g0])
    every = np.abs(np.concatenate([s["roots_err"] for s in g0]))
    out.update(s1_mae_ev=float(s1.mean()), s1_max_ev=float(s1.max()), roots_mae_ev=float(every.mean()),
               roots_max_ev=float(every.max()))
    return out


def per_frame(s, **extra):
    return dict(tag=s["tag"], force_rmse_mev_ang=rms(s["sq"]), s1_error_ev=float(s["roots_err"][0]),
                xh_max_ang=s["xh_max_ang"], **extra)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stretched", nargs=2, metavar=("AUDIT", "FRAMES"), required=True)
    p.add_argument("--hot", nargs=2, metavar=("AUDIT", "FRAMES"), required=True)
    p.add_argument("--teacher-override", default=None)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = {}

    pairs, ratios = paired(rows_of(a.stretched[0]))
    frames = frames_of(a.stretched[1])
    stretched = []
    for tag, (m, t) in pairs.items():
        mol, cls, _ = tag.split(":")
        bond, factor = re.fullmatch(r"([A-Z]+(\d+))x([\d.]+)", cls).group(1, 3)
        if mol == "qm9_000568" and bond == "XH8" and factor == "1.00":
            continue                                   # the same geometry as qm9_000568:CH6x1.00
        s = frame(tag, m, t, frames[tag])
        atom = int(re.search(r"\d+", bond).group())
        s.update(factor=factor, h_sq=s["sq"][atom], rest_sq=np.delete(s["sq"], atom, axis=0))
        stretched.append(s)
    out = {}
    for factor in sorted({s["factor"] for s in stretched}):
        g = [s for s in stretched if s["factor"] == factor]
        out[factor] = pool(g)
        for state in (0, 1):
            gs = [s for s in g if s["state"] == state]
            out[factor][f"S{state}"].update(stretched_h_mev_ang=rms(np.concatenate([s["h_sq"] for s in gs])),
                                            other_atoms_mev_ang=rms(np.concatenate([s["rest_sq"].ravel() for s in gs])))
    out["all"] = pool(stretched)
    out["cost_ratio_median"] = float(np.median(ratios))
    out["per_frame"] = [per_frame(s, stretched_h_mev_ang=rms(s["h_sq"])) for s in stretched]
    result["stretched"] = out

    override = rows_of(a.teacher_override) if a.teacher_override else []
    pairs, ratios = paired(rows_of(a.hot[0]), override)
    frames = frames_of(a.hot[1])
    hot = [frame(tag, m, t, frames[tag]) for tag, (m, t) in pairs.items()]
    detached = [s for s in hot if s["xh_max_ang"] > 1.5]
    out = dict(all=pool(hot), bonded=pool([s for s in hot if s["xh_max_ang"] <= 1.5]), h_detached=pool(detached))
    out["h_detached_frames"] = sorted({s["tag"].rsplit(":", 1)[0] for s in detached})
    out["per_molecule"] = {mol: pool([s for s in hot if s["mol"] == mol]) for mol in sorted({s["mol"] for s in hot})}
    out["overridden"] = [per_frame(s, model_roots_ev=s["model_roots"].round(4).tolist(),
                                   teacher_roots_ev=s["teacher_roots"].round(4).tolist())
                         for s in hot if s["tag"] in {r["tag"] for r in override}]
    out["cost_ratio_median"] = float(np.median(ratios))
    out["per_frame"] = [per_frame(s) for s in hot]
    result["hot1000"] = out
    a.output.write_text(json.dumps(result, indent=1) + "\n")

    def line(name, r):
        print(f"{name:14s} S0 {r['S0']['force_rmse_mev_ang']:6.1f} (worst {r['S0']['worst_frame_mev_ang']:6.1f}) "
              f"S1 {r['S1']['force_rmse_mev_ang']:6.1f} (worst {r['S1']['worst_frame_mev_ang']:6.1f}) meV/A  "
              f"S1 root MAE / max {r['s1_mae_ev']:.3f} / {r['s1_max_ev']:.3f} eV  roots 1-3 max {r['roots_max_ev']:.3f}")
    for factor, r in result["stretched"].items():
        if isinstance(r, dict) and "S0" in r:
            line(f"x{factor}", r)
            if "stretched_h_mev_ang" in r["S0"]:
                print(f"{'':14s} stretched H S0 {r['S0']['stretched_h_mev_ang']:.1f} / other atoms "
                      f"{r['S0']['other_atoms_mev_ang']:.1f}; S1 {r['S1']['stretched_h_mev_ang']:.1f} / "
                      f"{r['S1']['other_atoms_mev_ang']:.1f}")
    for name in ("all", "bonded", "h_detached"):
        line(f"1000 K {name}", result["hot1000"][name])
    for mol, r in result["hot1000"]["per_molecule"].items():
        line(mol, r)
    for r in result["hot1000"]["overridden"]:
        print(r["tag"], "model", r["model_roots_ev"], "teacher", r["teacher_roots_ev"], f"{r['force_rmse_mev_ang']:.1f}")
    print(f"cost ratio (median) stretched x{result['stretched']['cost_ratio_median']:.0f}, "
          f"1000 K x{result['hot1000']['cost_ratio_median']:.0f}")


if __name__ == "__main__":
    main()
