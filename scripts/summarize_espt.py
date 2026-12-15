#!/usr/bin/env python3
"""ESIPT model vs teacher tables from scripts/espt_methyl_salicylate.py results (several files per engine are merged:
minima, scan points of array tasks, keto*).

Per engine: S0 minimum (O-H, H...O), absorption (vertical S1 at the S0 minimum), S1 relaxed from the Franck-Condon
point (enol*), emission and Stokes shift; keto* (S1 relaxed from the largest-d scan point), its energy relative to
enol*, keto emission; S1-relaxed scan along d with S0 at the same geometries: the S1 barrier (highest point between
enol* and keto* on the scan, relative to the lowest S1 point at d < 0) and the S0 vertical profile.

Usage: summarize_espt.py --model a.json [b.json ...] --teacher c.json [d.json ...] [--name MS] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HA_EV = 27.211386245988


def merge(paths, engine):
    out = {}
    scan = {}
    for path in paths:
        r = json.loads(Path(path).read_text())
        if engine not in r:
            continue
        e = r[engine]
        for k, v in e.items():
            if k == "scan":
                for row in v:
                    key = round(row["d"], 4)
                    if key not in scan or (row.get("converged") and not scan[key].get("converged")):
                        scan[key] = row
            elif k not in out:
                out[k] = v
    out["scan"] = [scan[k] for k in sorted(scan)]
    return out


def bond(entry):
    return entry["r_ophenol_h"], entry["r_ocarbonyl_h"]


def summary(e):
    s = {}
    if "s0_min" in e:
        s["s0_oh"], s["s0_ho"] = bond(e["s0_min"])
        s["absorption_ev"] = e["absorption_ev"]
        s["enol_s1_oh"], s["enol_s1_ho"] = bond(e["s1_relaxed"])
        s["emission_ev"] = e["emission_ev"]
        s["stokes_ev"] = e["stokes_shift_ev"]
        s["s0_min_ha"] = e["s0_min"]["energy_ha"]
        s["enol_s1_ha"] = e["s1_relaxed"]["energy_ha"]
        s["adiabatic_s1_ev"] = (e["s1_relaxed"]["energy_ha"] - e["s0_min"]["energy_ha"]) * HA_EV
    if "keto_s1" in e:
        s["keto_s1_oh"], s["keto_s1_ho"] = bond(e["keto_s1"])
        s["keto_is_tautomer"] = e["keto_is_tautomer"]
        s["keto_emission_ev"] = e["keto_emission_ev"]
        s["keto_s1_ha"] = e["keto_s1"]["energy_ha"]
        if "s1_relaxed" in e:
            s["keto_minus_enol_s1_ev"] = (e["keto_s1"]["energy_ha"] - e["s1_relaxed"]["energy_ha"]) * HA_EV
        if "s0_min" in e:
            s["keto_s0_vertical_minus_s0min_ev"] = (e["s0_at_keto_s1"]["energy_ha"] - e["s0_min"]["energy_ha"]) * HA_EV
        k0 = e.get("keto_s0_relaxed")
        if k0:
            s["keto_s0_relaxed_oh"], s["keto_s0_relaxed_ho"] = bond(k0)
            s["keto_s0_relaxed_is_tautomer"] = k0["r_ocarbonyl_h"] < k0["r_ophenol_h"]
            if "s0_min" in e:
                s["keto_s0_relaxed_minus_s0min_ev"] = (k0["energy_ha"] - e["s0_min"]["energy_ha"]) * HA_EV
    scan = [r for r in e.get("scan", []) if r.get("converged")]
    if scan:
        d = np.array([r["d"] for r in scan])
        s1 = np.array([r["s1_ha"] for r in scan])
        s0 = np.array([r["s0_ha"] for r in scan])
        # references: this engine's enol* (unconstrained S1 minimum) and S0 minimum when present
        enol = e["s1_relaxed"]["energy_ha"] if "s1_relaxed" in e else (s1[d < 0].min() if (d < 0).any() else s1.min())
        ground = e["s0_min"]["energy_ha"] if "s0_min" in e else s0.min()
        s["scan_d"] = d.tolist()
        s["scan_s1_rel_ev"] = ((s1 - enol) * HA_EV).tolist()
        s["scan_s0_rel_ev"] = ((s0 - ground) * HA_EV).tolist()
        s["scan_gap_ev"] = ((s1 - s0) * HA_EV).tolist()
        # barrier: highest S1 point between the enol-side minimum and the keto-side minimum of the scan
        i_enol = int(np.argmin(np.where(d < 0, s1, np.inf)))
        gap = (s1 - s0) * HA_EV
        # keto basin: the proton nearer the carbonyl O, away from S1/S0 near-degeneracies (gap < 2 eV)
        right = np.where((d > 0) & (gap > 2.0))[0]
        s["near_degenerate_points"] = [dict(d=float(d[i]), gap_ev=float(gap[i]), s1_rel_ev=float((s1[i] - enol) * HA_EV))
                                       for i in np.where(gap <= 2.0)[0]]
        if len(right):
            i_keto = right[int(np.argmin(s1[right]))]
            between = np.arange(i_enol, i_keto + 1)
            s["scan_barrier_ev"] = float((s1[between].max() - min(s1[i_enol], enol)) * HA_EV)
            s["scan_barrier_d"] = float(d[between][np.argmax(s1[between])])
            s["scan_keto_minus_enol_ev"] = float((s1[i_keto] - min(s1[i_enol], enol)) * HA_EV)
            s["scan_keto_d"] = float(d[i_keto])
            s["scan_enol_d"] = float(d[i_enol])
        s["unconverged_points"] = [r["d"] for r in e.get("scan", []) if not r.get("converged")]
    return s


ROWS = [("S0 minimum O–H / H···O (Å)", ("s0_oh", "s0_ho")),
        ("absorption, vertical S1 at S0 min (eV)", "absorption_ev"),
        ("enol* (S1 from the FC point) O–H / H···O (Å)", ("enol_s1_oh", "enol_s1_ho")),
        ("enol* emission (eV)", "emission_ev"),
        ("Stokes shift, enol (eV)", "stokes_ev"),
        ("adiabatic S1 − S0, enol (eV)", "adiabatic_s1_ev"),
        ("keto* O–H / H···O (Å)", ("keto_s1_oh", "keto_s1_ho")),
        ("keto* is the proton-transferred tautomer", "keto_is_tautomer"),
        ("keto* − enol* (S1, eV)", "keto_minus_enol_s1_ev"),
        ("keto* emission (eV)", "keto_emission_ev"),
        ("S1 barrier on the scan (eV) [at d]", ("scan_barrier_ev", "scan_barrier_d")),
        ("scan keto − enol (S1, eV) [keto d]", ("scan_keto_minus_enol_ev", "scan_keto_d")),
        ("S0 relaxed from keto*: O–H / H···O (Å)", ("keto_s0_relaxed_oh", "keto_s0_relaxed_ho")),
        ("S0 relaxed from keto* − S0 min (eV)", "keto_s0_relaxed_minus_s0min_ev")]


def cell(s, key):
    if isinstance(key, tuple):
        if any(k not in s for k in key):
            return "—"
        return " / ".join(f"{s[k]:.3f}" for k in key)
    v = s.get(key)
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "no"
    return f"{v:.3f}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", nargs="+", required=True)
    p.add_argument("--teacher", nargs="+", default=[])
    p.add_argument("--name", default="")
    p.add_argument("--json", type=Path, default=None)
    a = p.parse_args()
    m, t = summary(merge(a.model, "model")), summary(merge(a.teacher, "teacher")) if a.teacher else {}
    print(f"\n### {a.name}\n\n| quantity | model | teacher |\n|---|---|---|")
    for label, key in ROWS:
        print(f"| {label} | {cell(m, key)} | {cell(t, key)} |")
    if "scan_d" in m:
        print("\n| d (Å) | S1 model | S1 teacher | S0 model | S0 teacher | gap model | gap teacher |\n|---|---|---|---|---|---|---|")
        td = {round(d, 4): i for i, d in enumerate(t.get("scan_d", []))}
        for i, d in enumerate(m["scan_d"]):
            j = td.get(round(d, 4))
            g = lambda s, k, idx: "—" if idx is None else f"{s[k][idx]:.3f}"  # noqa: E731
            print(f"| {d:+.2f} | {m['scan_s1_rel_ev'][i]:.3f} | {g(t, 'scan_s1_rel_ev', j)} | {m['scan_s0_rel_ev'][i]:.3f} "
                  f"| {g(t, 'scan_s0_rel_ev', j)} | {m['scan_gap_ev'][i]:.3f} | {g(t, 'scan_gap_ev', j)} |")
        # profile agreement on the common d points away from S1/S0 near-degeneracies (gap > 2 eV in both)
        common = [(i, td[round(d, 4)]) for i, d in enumerate(m["scan_d"]) if round(d, 4) in td
                  and m["scan_gap_ev"][i] > 2.0 and t["scan_gap_ev"][td[round(d, 4)]] > 2.0]
        if common:
            dev = {k: np.array([m[k][i] - t[k][j] for i, j in common])
                   for k in ("scan_s1_rel_ev", "scan_s0_rel_ev", "scan_gap_ev")}
            m["profile_deviation"] = {k: dict(n=len(common), mean=float(v.mean()), rms=float(np.sqrt((v ** 2).mean())),
                                              max=float(np.abs(v).max())) for k, v in dev.items()}
            print("\nmodel − teacher along the scan (common points, gap > 2 eV), eV mean / RMS / max:",
                  "; ".join(f"{k.replace('scan_', '').replace('_ev', '')} {s['mean']:+.3f} / {s['rms']:.3f} / {s['max']:.3f}"
                            for k, s in m["profile_deviation"].items()), f"(n = {len(common)})")
    print("unconverged: model", m.get("unconverged_points"), "teacher", t.get("unconverged_points"))
    print("S1/S0 near-degenerate scan points (gap < 2 eV): model", m.get("near_degenerate_points"),
          "teacher", t.get("near_degenerate_points"))
    if a.json:
        a.json.write_text(json.dumps(dict(model=m, teacher=t), indent=1))


if __name__ == "__main__":
    main()
