#!/usr/bin/env python3
"""Merge sharded TM evaluation outputs (scripts/tm_eval_tda.py, tm_eval_dscf.py, tm_eval_groundstate.py) and print
markdown tables.

Usage: summarize_tm_transfer.py tda|dscf|ground FILE [FILE ...] [--label NAME] [--json out.json] [--rows]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def merge(files):
    rows, header = {}, None
    for f in files:
        d = json.loads(Path(f).read_text())
        header = header or {k: v for k, v in d.items() if k not in ("rows", "summary")}
        for r in d.get("rows", []):
            if r["code"] not in rows or "error" in rows[r["code"]]:
                rows[r["code"]] = r
    return header or {}, list(rows.values())


def fmt(s, scale=1.0, digits=3):
    if not s:
        return "–"
    return (f"{s['n']} | {scale * s['mae']:.{digits}f} | {scale * s['rmse']:.{digits}f} | {scale * s['max']:.{digits}f}"
            f" | {scale * s['mse']:+.{digits}f}")


def inline(s, digits=3):
    if not s:
        return "–"
    return (f"n {s['n']}, MAE {s['mae']:.{digits}f}, RMSE {s['rmse']:.{digits}f}, max {s['max']:.{digits}f}, "
            f"MSE {s['mse']:+.{digits}f}")


def tda_tables(label, header, rows, show_rows):
    from scripts.tm_eval_tda import summarize
    s = summarize(rows)
    out = [f"**{label}** (step {header.get('step')}, J {header.get('j')}): {s['complexes']} complexes "
           f"({s['stable']} stable, {s['unstable']} teacher-unstable), {s['failures']} failed",
           "", "| quantity | n | MAE | RMSE | max | MSE |", "|---|---|---|---|---|---|"]
    for key, name in (("singlets", "S"), ("triplets", "T")):
        stats = s.get(key, {})
        for root in sorted((k for k in stats if k.startswith("root")), key=lambda k: int(k[4:])):
            out.append(f"| {name}{root[4:]} (eV) | {fmt(stats[root])} |")
        if "all" in stats:
            out.append(f"| all {key} (eV) | {fmt(stats['all'])} |")
    for key in ("gap", "homo", "lumo"):
        if s.get(f"{key}_ev"):
            out.append(f"| {key.upper() if key != 'gap' else 'HOMO-LUMO gap'} (eV) | {fmt(s[f'{key}_ev'])} |")
    for key in ("singlets_teacher_unstable", "triplets_teacher_unstable"):
        if key in s and "all" in s[key]:
            out.append(f"| {key.replace('_', ' ')}: root 1 (eV) | {fmt(s[key].get('root1'))} |")
    fails = [r for r in rows if "error" in r]
    if fails:
        out.append("")
        out.append("Failures: " + "; ".join(f"{r['code']} ({r.get('natoms')} atoms): {r['error'][:120]}" for r in fails))
    unstable = [r for r in rows if r.get("teacher_unstable")]
    if unstable:
        out.append("")
        out.append("Teacher-unstable: " + "; ".join(
            f"{r['code']} T1 {r['model_triplets_ev'][0]:+.3f} vs {r['teacher_triplets_ev'][0]:+.3f} eV" for r in unstable))
    worst = sorted((r for r in rows if "error" not in r and not r.get("teacher_unstable")),
                   key=lambda r: -max(abs(r.get("s1_error_ev") or 0), abs(r.get("t1_error_ev") or 0),
                                      abs(r.get("gap_error_ev") or 0)))[:5]
    if worst:
        out.append("")
        out.append("Largest errors: " + "; ".join(
            f"{r['code']} ({r['metal']}, {r['natoms']} at.) S1 {r.get('s1_error_ev', float('nan')):+.3f} "
            f"T1 {r.get('t1_error_ev', float('nan')):+.3f} gap {r.get('gap_error_ev', float('nan')):+.3f}" for r in worst))
    if show_rows:
        out += ["", "| code | metal | atoms | S1 err | T1 err | gap err |", "|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: r.get("natoms") or 0):
            if "error" in r:
                out.append(f"| {r['code']} | | {r.get('natoms')} | failed | | |")
                continue
            out.append(f"| {r['code']} | {r['metal']} | {r['natoms']} | {r.get('s1_error_ev', float('nan')):+.3f} | "
                       f"{r.get('t1_error_ev', float('nan')):+.3f} | {r.get('gap_error_ev', float('nan')):+.3f} |")
    return "\n".join(out), s


def dscf_tables(label, header, rows, show_rows):
    from scripts.tm_eval_dscf import summarize
    s = summarize(rows)
    out = [f"**{label}** (step {header.get('step')}, J {header.get('j')}): {len(rows)} complexes", "",
           "| state | labels | converged | other solution | n | ΔE MAE (eV) | RMSE | max | MSE | same-solution n / MAE / MSE "
           "| Koopmans MAE / MSE (eV) | fixed-density B97 / K / J MAE (eV) | relaxation MAE (eV) "
           "| total-energy error MSE (mHa) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for kind in ("ox", "red", "triplet", "bs"):
        e = s.get(kind)
        if not e:
            continue
        koop = e.get("koopmans_ev")
        comps = " / ".join(f"{e[f'fixed_density_{c}_ev']['mae']:.3f}" if e.get(f"fixed_density_{c}_ev") else "–"
                           for c in ("b97", "k", "j"))
        relax = e.get("relaxation_ev")
        energy = e.get("energy_mha")
        koop_text = f"{koop['mae']:.3f} / {koop['mse']:+.3f}" if koop else "–"
        relax_text = f"{relax['mae']:.3f}" if relax else "–"
        energy_text = f"{energy['mse']:+.1f}" if energy else "–"
        m = e.get("delta_matched_ev")
        matched_text = f"{m['n']} / {m['mae']:.3f} / {m['mse']:+.3f}" if m else "–"
        conv = f"{e['converged']}" + (f" ({e['stalled_included']} stalled)" if e.get("stalled_included") else "")
        out.append(f"| {kind} | {e['labels']} | {conv} | {e.get('mismatched', 0)} | {fmt(e['delta_ev'])} | "
                   f"{matched_text} | {koop_text} | {comps} | {relax_text} | {energy_text} |")
    if s.get("rks_energy_mha"):
        out.append("")
        out.append(f"Parent RKS: total-energy error {inline(s['rks_energy_mha'], 1)} mHa; HOMO {inline(s['rks_homo_ev'])} "
                   f"eV; LUMO {inline(s['rks_lumo_ev'])} eV")
    fails = [(r["code"], k, v.get("error") or f"not converged ({v.get('iterations')} it, residual "
                                                 f"{v.get('residual', float('nan')):.1e})")
             for r in rows for k, v in r.get("states", {}).items()
             if v.get("teacher_converged") and ("error" in v or v.get("converged") is False)]
    fails += [(r["code"], "parent", r["error"]) for r in rows if "error" in r]
    if fails:
        out.append("")
        out.append("Failures: " + "; ".join(f"{c} {k}: {str(m)[:100]}" for c, k, m in fails))
    if show_rows:
        out += ["", "| code | metal | atoms | q | ox | red | triplet | bs (model / teacher eV) |", "|---|---|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: r.get("natoms") or 0):
            cells = []
            for kind in ("ox", "red", "triplet"):
                v = r.get("states", {}).get(kind)
                cells.append(f"{v['delta_error_ev']:+.3f}" if v and "delta_error_ev" in v and v.get("converged")
                             else ("–" if not v else "x"))
            v = r.get("states", {}).get("bs")
            cells.append(f"{v['delta_ev']:+.3f} / {v['teacher_delta_ev']:+.3f}" if v and "delta_ev" in v else
                         ("–" if not v else "x"))
            out.append(f"| {r['code']} | {r.get('metal')} | {r.get('natoms')} | {r.get('charge')} | " + " | ".join(cells) + " |")
    return "\n".join(out), s


def ground_tables(label, header, rows, show_rows):
    from scripts.tm_eval_groundstate import summarize
    s = summarize(rows)
    out = [f"**{label}** (step {header.get('step')}, J {header.get('j')}): {s['complexes']} complexes, "
           f"{s['failures']} failed", "", "| quantity | n | MAE | RMSE | max | MSE |", "|---|---|---|---|---|---|"]
    names = dict(energy_error_mha="total energy (mHa)", fixed_density_energy_error_mha="energy at teacher P (mHa)",
                 gap_error_ev="HOMO-LUMO gap (eV)", homo_error_ev="HOMO (eV)", lumo_error_ev="LUMO (eV)",
                 force_rmse_mev_per_ang="force RMSE per complex (meV/Å)", density_orth_max="density max |dP| (orth.)")
    for key, name in names.items():
        if s.get(key):
            out.append(f"| {name} | {fmt(s[key], digits=3 if 'ev' in key or 'density' in key else 1)} |")
    for comp in ("b97", "k", "j", "one_electron"):
        if s.get(f"fixed_{comp}_mha"):
            out.append(f"| {comp} energy at teacher P (mHa) | {fmt(s[f'fixed_{comp}_mha'], digits=2)} |")
    if s.get("force_rmse_pooled_mev_per_ang"):
        out.append("")
        out.append(f"Pooled force RMSE {s['force_rmse_pooled_mev_per_ang']:.1f} meV/Å.  By metal (force RMSE mean, "
                   "gap MAE): " + "; ".join(
                       f"{m} {v['force_rmse']['mae']:.1f} / {v['gap']['mae']:.3f}" for m, v in s["by_metal"].items()
                       if v.get("force_rmse") and v.get("gap")))
    fails = [r for r in rows if "error" in r]
    if fails:
        out.append("")
        out.append("Failures: " + "; ".join(f"{r['code']} ({r.get('natoms')} atoms): {r['error'][:120]}" for r in fails))
    if show_rows:
        out += ["", "| code | metal | atoms | builds | E err (mHa) | F RMSE | gap err |", "|---|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: r.get("natoms") or 0):
            if "error" in r:
                continue
            out.append(f"| {r['code']} | {r['metal']} | {r['natoms']} | {r.get('scf_builds')} | "
                       f"{r['energy_error_mha']:+.1f} | {r.get('force_rmse_mev_per_ang', float('nan')):.1f} | "
                       f"{r['gap_error_ev']:+.3f} |")
    return "\n".join(out), s


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("tda", "dscf", "ground"))
    p.add_argument("files", nargs="+")
    p.add_argument("--label", default="")
    p.add_argument("--rows", action="store_true")
    p.add_argument("--json", type=Path, default=None)
    a = p.parse_args()
    header, rows = merge(a.files)
    text, summary = dict(tda=tda_tables, dscf=dscf_tables, ground=ground_tables)[a.kind](
        a.label or a.kind, header, rows, a.rows)
    print(text)
    if a.json:
        a.json.write_text(json.dumps(dict(**header, files=a.files, rows=rows, summary=summary), indent=1))


if __name__ == "__main__":
    main()
