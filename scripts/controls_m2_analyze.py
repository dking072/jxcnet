#!/usr/bin/env python3
"""Summaries of the M2 control runs (JSONL outputs of scripts/controls_m2_*.py) for the results doc and figures.

Reads a local mirror of the cluster output directory (``--runs DIR`` with a1/, a1rt/, b1/, c1/, c1rt/, c3/, cp2k/ ...)
and writes small JSON summaries to tex/paper/figures/data/m2_*.json.  Force RMSE pools squared errors
over all atoms, components and frames; energies per water.

Usage: controls_m2_analyze.py --runs DIR [--parts a1 b1 c1 ...]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

MEV = 27211.386245988 / 0.529177210903
HA_EV = 27.211386245988
OUT = Path("tex/paper/figures/data")


def rows(pattern):
    out = []
    for path in sorted(glob.glob(pattern)):
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def family(name, component):
    if name.startswith("trained_") or name.startswith("xchart_"):
        return "trained"
    if name.startswith("cold_") or name.startswith("xcold_"):
        return "cold"
    if name.startswith("perelem"):
        return "per-element"
    if name.startswith("xcgrid_"):
        return "trained XC grid as exchange points"
    if name.startswith("mesh_"):
        return "uniform mesh"
    if name.startswith("nwchem_"):
        return "standard, NWChem-pruned"
    if name.startswith("sg1_"):
        return "standard, SG-1-pruned"
    if name.startswith("ref_"):
        return "standard, dense reference"
    for prefix, label in (("stdbe_", "standard, Becke radial"), ("stdmu_", "standard, Mura-Knowles radial"),
                          ("stdde_", "standard, Delley radial")):
        if name.startswith(prefix):
            return label
    if name.startswith("std_") and "d" in name.split("_")[1][1:]:
        return "standard, inner shells removed"
    if name.startswith("std_"):
        return "standard"
    if name == "k0_only":
        return "K0 only (no deformation exchange)"
    return "other"


def rms(values):
    v = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(v ** 2))) if v.size else None


def summarize_fixed(rs, component):
    """Per spec over frames: pooled force RMSE (from per-frame RMSE, equal atoms per frame), energy offset mean and
    spread per water, OV RMSE, electrons."""
    by = defaultdict(list)
    for r in rs:
        by[r["spec"]].append(r)
    out = []
    for spec, group in by.items():
        e = [g["energy_error_mha_per_water"] for g in group]
        row = dict(spec=spec, family=family(spec, component), frames=len(group),
                   points_per_atom=float(np.mean([g["points_per_atom"] for g in group])),
                   energy_offset_mha_per_water=float(np.mean(e)),
                   energy_spread_mha_per_water=float(np.std(e)) if len(e) > 1 else None,
                   energy_abs_max_mha_per_water=float(np.max(np.abs(e))),
                   ov_rmse_mha=rms([g["ov_rmse_mha"] for g in group]),
                   seconds=float(np.mean([g["seconds"] for g in group])))
        if all("force_rmse_mev_per_ang" in g for g in group):
            row["force_rmse_mev_per_ang"] = rms([g["force_rmse_mev_per_ang"] for g in group])
            row["force_max_mev_per_ang"] = float(max(g["force_max_mev_per_ang"] for g in group))
            row["net_force_mev_per_ang_mean"] = float(np.mean([g["net_force_mev_per_ang"] for g in group]))
        if all("electrons" in g for g in group):
            row["electron_error_mean"] = float(np.mean([g["electrons"] - 512.0 for g in group]))
            row["electron_error_max"] = float(max(abs(g["electrons"] - 512.0) for g in group))
        if group[0].get("points_per_element"):
            row["points_per_element"] = group[0]["points_per_element"]
        out.append(row)
    return sorted(out, key=lambda r: (r["family"], r["points_per_atom"]))


def pareto(rows_, key):
    """Lower envelope (best error at <= points) of a family's specs."""
    pts = sorted((r["points_per_atom"], r[key], r["spec"]) for r in rows_ if r.get(key) is not None)
    best, env = math.inf, []
    for p, v, s in pts:
        if v < best:
            best = v
            env.append(dict(points_per_atom=p, value=v, spec=s))
    return env


def part_a1(runs):
    result = {}
    for component in ("semilocal", "exchange"):
        rs = rows(str(runs / "a1" / f"{component}_*.jsonl"))
        if not rs:
            continue
        summ = summarize_fixed(rs, component)
        fams = defaultdict(list)
        for r in summ:
            fams[r["family"]].append(r)
        best = [r for r in summ if r["family"].startswith("standard") and r["family"] != "standard, dense reference"]
        fams["best standard (any radial scheme, pruning, inner-shell removal)"] = best
        result[component] = dict(specs=summ, frames=sorted({Path(r["record"]).stem for r in rs}),
                                 pareto_force={f: pareto(v, "force_rmse_mev_per_ang") for f, v in fams.items()},
                                 pareto_energy_spread={f: pareto(v, "energy_spread_mha_per_water")
                                                       for f, v in fams.items()})
    return result


def part_b1(runs):
    rs = rows(str(runs / "b1" / "integrand_*.jsonl"))
    by = defaultdict(list)
    for r in rs:
        by[(r["integrand"], r["spec"])].append(r)
    out = []
    for (integrand, spec), group in sorted(by.items()):
        e = [g["energy_error_mha_per_water"] for g in group]
        row = dict(integrand=integrand, spec=spec, family=family(spec, "semilocal"), frames=len(group),
                   points_per_atom=float(np.mean([g["points_per_atom"] for g in group])),
                   energy_offset_mha_per_water=float(np.mean(e)),
                   energy_spread_mha_per_water=float(np.std(e)) if len(e) > 1 else None,
                   ov_rmse_mha=rms([g["ov_rmse_mha"] for g in group]))
        if all("force_rmse_mev_per_ang" in g for g in group):
            row["force_rmse_mev_per_ang"] = rms([g["force_rmse_mev_per_ang"] for g in group])
        out.append(row)
    return out


def _pooled(rows_, key):
    vals = [r[key] for r in rows_ if r.get(key) is not None]
    return rms(vals) if vals else None


def part_a1rt(runs):
    """Full-runtime swaps on the S1 frames: per (semilocal grid, exchange grid) S0 / S1 errors against the exact
    references, vertical-energy error, polarizability, density error, and the fixed-density budget."""
    rs = rows(str(runs / "a1rt" / "task_*.jsonl"))
    groups = defaultdict(list)
    budgets = defaultdict(list)
    for r in rs:
        key = (r.get("xc_spec", "production"), r.get("x_spec", "production"))
        (budgets if r.get("mode") == "budget" else groups)[key].append(r)
    out = []
    for key, g in sorted(groups.items()):
        row = dict(xc_spec=key[0], x_spec=key[1], frames=len(g), xc_points_per_atom=g[0]["xc_points"] / 192,
                   x_points_per_atom=g[0]["x_points"] / 192,
                   s0_force_rmse=_pooled(g, "s0_force_rmse_mev_per_ang"),
                   s1_force_rmse=_pooled(g, "s1_force_rmse_mev_per_ang"),
                   s1_minus_s0_force_rmse=_pooled(g, "s1_minus_s0_force_rmse_mev_per_ang"),
                   vertical_error_mean_ev=float(np.mean([x["vertical_error_ev"] for x in g if "vertical_error_ev" in x]))
                   if any("vertical_error_ev" in x for x in g) else None,
                   vertical_error_spread_ev=float(np.std([x["vertical_error_ev"] for x in g if "vertical_error_ev" in x]))
                   if sum("vertical_error_ev" in x for x in g) > 1 else None,
                   s0_energy_offset_mha_per_water=float(np.mean([x["s0_energy_error_mha_per_water"] for x in g])),
                   s0_energy_spread_mha_per_water=float(np.std([x["s0_energy_error_mha_per_water"] for x in g])),
                   density_abs_error=float(np.mean([x["density_abs_error_integral"] for x in g if "density_abs_error_integral" in x]))
                   if any("density_abs_error_integral" in x for x in g) else None,
                   s0_converged=all(x.get("s0_converged") for x in g),
                   s1_converged=all(x.get("s1_converged", True) for x in g),
                   per_frame=[dict(record=Path(x["record"]).stem, s0=x.get("s0_force_rmse_mev_per_ang"),
                                   s1=x.get("s1_force_rmse_mev_per_ang"), vertical_error=x.get("vertical_error_ev"),
                                   alpha=x.get("alpha")) for x in g])
        b = budgets.get(key, [])
        if b:
            comps = b[0]["force_error_rmse"].keys()
            row["budget_force_error_rmse"] = {c: rms([x["force_error_rmse"][c] for x in b]) for c in comps}
            row["budget_total"] = rms([x["force_error_total"] for x in b])
            row["budget_energy_error_mha"] = {c: float(np.mean([x["energy_error_mha"][c] for x in b]))
                                              for c in b[0]["energy_error_mha"]}
        out.append(row)
    return out


def _spread(group, key="s0_energy"):
    e = np.array([g[key] for g in group if g.get(key) is not None]) * 1000.0
    return dict(std_mha=float(e.std()), range_mha=float(e.max() - e.min()), n=int(e.size)) if e.size else None


def _force_spread(group, key):
    f = [np.asarray(g[key]) for g in group if g.get(key) is not None]
    if len(f) < 2:
        return None
    f = np.stack(f) * MEV
    dev = f - f.mean(0)
    return dict(rms_deviation_mev_per_ang=float(np.sqrt((dev ** 2).mean())),
                max_deviation_mev_per_ang=float(np.abs(dev).max()), n=len(f))


def _alpha_spread(group):
    a = [np.asarray(g["alpha"]) for g in group if g.get("alpha") is not None]
    if len(a) < 2:
        return None
    a = np.stack(a)
    dev = a - a.mean(0)
    iso = np.trace(a, axis1=1, axis2=2) / 3.0
    return dict(max_abs_deviation_bohr3=float(np.abs(dev).max()), rms_deviation_bohr3=float(np.sqrt((dev ** 2).mean())),
                isotropic_range_bohr3=float(iso.max() - iso.min()), n=len(a))


def _transform_summary(group):
    vert = [g["vertical_ev"] for g in group if g.get("vertical_ev") is not None]
    nw = 64
    s = dict(n=len(group), energy=_spread(group), s0_forces=_force_spread(group, "s0_forces"),
             s1_forces=_force_spread(group, "s1_forces"), alpha=_alpha_spread(group),
             vertical_range_mev=float(1000 * (max(vert) - min(vert))) if len(vert) > 1 else None,
             vertical_std_mev=float(1000 * np.std(vert)) if len(vert) > 1 else None,
             s0_net_force_mev_per_ang=dict(mean=float(np.mean([g["s0_net_force_mev_per_ang"] for g in group])),
                                           max=float(np.max([g["s0_net_force_mev_per_ang"] for g in group]))),
             s0_force_error_vs_exact=_pooled(group, "s0_force_rmse_mev_per_ang"),
             s1_force_error_vs_exact=_pooled(group, "s1_force_rmse_mev_per_ang"))
    if s["energy"]:
        s["energy"]["std_mha_per_water"] = s["energy"]["std_mha"] / nw
    return s


def part_c1(runs):
    """C1 / C4: spreads of energy, forces (rotated back), S1 vertical energy and the polarizability over the cubic
    group, grid rotations, translations, the mesh egg-box scan and group-averaged grids; fixed-density rotation
    spreads per quadrature; the exact reference under the same transforms."""
    rs = rows(str(runs / "c1rt" / "task_*.jsonl"))
    out = defaultdict(dict)
    for r in rs:
        if r.get("mode") == "budget":
            continue
        t = r["transform"]
        kind = "identity" if t == "none" else t.split(":")[0]
        out[Path(r["record"]).stem].setdefault(kind, []).append(r)
    summary = {}
    for rec, kinds in out.items():
        ident = kinds.get("identity", [])
        summary[rec] = {}
        for kind in ("cubic", "grid", "translate", "mesh"):
            group = kinds.get(kind, [])
            if kind in ("grid", "translate"):
                group = ident[:1] + group
            if group:
                summary[rec][kind] = _transform_summary(group)
        egg = sorted(kinds.get("mesh", []), key=lambda g: g["transform"])
        summary[rec]["eggbox_scan"] = [dict(transform=g["transform"], s0_energy_mha=1000 * g["s0_energy"],
                                            net_force=g["s0_net_force_mev_per_ang"],
                                            vertical_ev=g.get("vertical_ev")) for g in egg]
    avg = {}
    for path in sorted(glob.glob(str(runs / "c1rt" / "avg_M*.jsonl"))):
        g = [r for r in rows(path) if r.get("transform", "").startswith("grid:")]
        avg[Path(path).stem] = _transform_summary(g) if g else None
    # M = 1: the first 8 grid orientations of the grid-rotation runs (same orientations as the averaged runs)
    for rec, kinds in out.items():
        g1 = [g for g in kinds.get("grid", []) if g["transform"] in {f"grid:random:7:{k}" for k in range(8)}]
        if g1 and rec == "w64_esmd_t0_0000":
            avg["avg_M1"] = _transform_summary(g1)
    fixed = {}
    for comp in ("semilocal", "exchange"):
        for r in rows(str(runs / "c1" / f"rot_{comp}_*.jsonl")):
            base = r["spec"].rsplit("_", 1)[0]
            fixed.setdefault(comp, {}).setdefault(Path(r["record"]).stem, {}).setdefault(base, []).append(r)
    fixed_summary = {}
    for comp, recs in fixed.items():
        for rec, bases in recs.items():
            for base, group in bases.items():
                e = np.array([g["energy"] for g in group]) * 1000.0
                fs = _force_spread(group, "forces_ha_per_bohr")
                fixed_summary.setdefault(comp, {}).setdefault(rec, {})[base] = dict(
                    n=len(group), points_per_atom=group[0]["points_per_atom"], energy_std_mha=float(e.std()),
                    energy_range_mha=float(e.max() - e.min()), energy_std_mha_per_water=float(e.std() / 64),
                    force_rotation_rms_deviation=fs["rms_deviation_mev_per_ang"] if fs else None,
                    force_error_vs_exact=_pooled(group, "force_rmse_mev_per_ang"))
    exact = {}
    for r in rows(str(runs / "c1" / "exact_transforms_*.jsonl")):
        exact.setdefault(Path(r["record"]).stem, []).append(r)
    exact_summary = {}
    for rec, group in exact.items():
        e = np.array([g["energy"] for g in group]) * 1000.0
        f = np.stack([np.asarray(g["forces"]) for g in group]) * MEV
        exact_summary[rec] = dict(transforms=[g["transform"] for g in group], energy_mha=(e - e[0]).tolist(),
                                  force_dev_rms=[float(np.sqrt(((x - f[0]) ** 2).mean())) for x in f],
                                  net_force=[g["net_force_mev_per_ang"] for g in group],
                                  net_force_parts=[g["net_force_parts"] for g in group],
                                  force_vs_record=[g["force_rms_vs_record"] for g in group])
    return dict(runtime=summary, averaging=avg, fixed_density=fixed_summary, exact=exact_summary)


def part_c3(runs):
    out = {}
    for path in sorted(glob.glob(str(runs / "c3" / "scan_*.jsonl"))):
        rs = rows(path)
        head = [r for r in rs if r.get("mode") == "path"]
        pts = sorted([r for r in rs if "lam_bohr" in r], key=lambda r: r["lam_bohr"])
        if len(pts) < 3:
            continue
        lam = np.array([p["lam_bohr"] for p in pts])
        res = {}
        for state, ekey, fkey in (("s0", "s0_energy", "s0_force_along"), ("s1", "s1_energy", "s1_force_along")):
            if not all(ekey in p for p in pts):
                continue
            e = np.array([p[ekey] for p in pts])
            f = np.array([p[fkey] for p in pts])         # force along the path = -dE/dlambda
            h = np.diff(lam)
            trap = -(f[1:] + f[:-1]) * h / 2.0
            resid = (np.diff(e) - trap) * 1000.0
            integ = np.concatenate([[0.0], np.cumsum(trap)])
            d2 = np.diff(e, 2) * 1000.0
            res[state] = dict(lam_bohr=lam.tolist(), energy_mha=((e - e[0]) * 1000).tolist(),
                              integrated_force_mha=(integ * 1000).tolist(), force_along_mev_per_ang=(f * MEV).tolist(),
                              trapezoid_residual_max_mha=float(np.abs(resid).max()),
                              trapezoid_residual_rms_mha=float(np.sqrt((resid ** 2).mean())),
                              energy_minus_integral_end_mha=float(1000 * (e[-1] - e[0] - integ[-1])),
                              second_difference_max_mha=float(np.abs(d2).max()))
        res["vertical_ev"] = [p.get("vertical_ev") for p in pts]
        res["xc_points"] = sorted({p["xc_points"] for p in pts})
        res["extended_atoms"] = sorted({p["extended_atoms"] for p in pts})
        res["s1_evaluations"] = [p.get("s1_evaluations") for p in pts]
        res["path"] = head[0] if head else None
        res["donor_distance_ang"] = [p["donor_distance_ang"] for p in pts]
        res["acceptor_distance_ang"] = [p["acceptor_distance_ang"] for p in pts]
        out[Path(path).stem] = res
    return out


def part_e3(runs):
    rs = rows(str(runs / "e3" / "*.jsonl"))
    by = defaultdict(list)
    bud = defaultdict(list)
    for r in rs:
        cls = Path(r["record"]).parent.name
        (bud if r.get("mode") == "budget" else by)[cls].append(r)
    out = {}
    for cls, g in sorted(by.items()):
        e = [x["s0_energy_error_mha_per_water"] for x in g]
        out[cls] = dict(n=len(g), s0_force_rmse=_pooled(g, "s0_force_rmse_mev_per_ang"),
                        s0_force_max=float(max(x["s0_force_max_mev_per_ang"] for x in g)),
                        energy_offset_mha_per_water=float(np.mean(e)), energy_spread_mha_per_water=float(np.std(e)),
                        density_abs_error=float(np.mean([x["density_abs_error_integral"] for x in g if "density_abs_error_integral" in x])) if any("density_abs_error_integral" in x for x in g) else None,
                        scf_converged=sum(bool(x["s0_converged"]) for x in g), gap_min_ev=float(min(x["gap_ev"] for x in g)))
        b = bud.get(cls, [])
        if b:
            out[cls]["budget_force_error_rmse"] = {c: rms([x["force_error_rmse"][c] for x in b])
                                                   for c in b[0]["force_error_rmse"]}
            out[cls]["budget_total"] = rms([x["force_error_total"] for x in b])
            out[cls]["semilocal_exchange_correlation"] = float(np.mean([x["semilocal_exchange_error_correlation"] for x in b]))
            out[cls]["budget_energy_error_mha_per_water"] = {c: float(np.mean([x["energy_error_mha"][c] / 64 for x in b]))
                                                             for c in b[0]["energy_error_mha"]}
            out[cls]["budget_energy_spread_mha_per_water"] = {c: float(np.std([x["energy_error_mha"][c] / 64 for x in b]))
                                                              for c in b[0]["energy_error_mha"]}
    allg = [x for g in by.values() for x in g]
    if allg:
        e = [x["s0_energy_error_mha_per_water"] for x in allg]
        out["all"] = dict(n=len(allg), s0_force_rmse=_pooled(allg, "s0_force_rmse_mev_per_ang"),
                          energy_offset_mha_per_water=float(np.mean(e)), energy_spread_mha_per_water=float(np.std(e)))
    return out


def part_c5(runs):
    """S1 NVE energy conservation of the production ESMD trajectories (scripts/pbeh40_fast_md.py --state s1, 0.5 fs,
    converged ROKS every step): per trajectory the linear drift of the conserved energy and the residual
    fluctuation, over the whole run and over the part with S1-S0 gap > 0.5 eV."""
    out = []
    for path in sorted(glob.glob(str(runs / "esmd" / "traj_*" / "md.jsonl"))):
        steps = {}
        for line in Path(path).read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "conserved_ha" in r and r.get("step") is not None:
                steps[int(r["step"])] = r
        if len(steps) < 40:
            continue
        keys = sorted(steps)
        t = np.array([steps[k]["time_fs"] for k in keys]) / 1000.0
        e = np.array([steps[k]["conserved_ha"] for k in keys]) * 1000.0
        gap = np.array([steps[k].get("gap_ev") or np.nan for k in keys])

        def fit(mask):
            if mask.sum() < 20:
                return None, None
            c = np.polyfit(t[mask], e[mask], 1)
            res = e[mask] - np.polyval(c, t[mask])
            return float(c[0]), float(res.std())
        slope, fluct = fit(np.ones_like(t, dtype=bool))
        slope_g, fluct_g = fit(np.nan_to_num(gap, nan=0.0) > 0.5)
        out.append(dict(trajectory=Path(path).parent.name, steps=len(keys), duration_fs=float(t[-1] * 1000.0),
                        drift_slope_mha_per_ps=slope, drift_slope_mha_per_atom_ps=slope / 192 if slope else None,
                        fluctuation_mha=fluct, drift_slope_gap05_mha_per_ps=slope_g, fluctuation_gap05_mha=fluct_g,
                        end_drift_mha=float(e[-1] - e[0])))
    slopes = np.array([o["drift_slope_mha_per_ps"] for o in out])
    dur = np.array([o["duration_fs"] for o in out])
    long = dur >= 200
    return dict(trajectories=out, n=len(out), total_ps=float(dur.sum() / 1000.0),
                median_slope_mha_per_ps=float(np.median(slopes)) if len(out) else None,
                median_abs_slope_mha_per_ps=float(np.median(np.abs(slopes))) if len(out) else None,
                long_runs=int(long.sum()),
                median_abs_slope_long_mha_per_ps=float(np.median(np.abs(slopes[long]))) if long.any() else None,
                median_fluctuation_mha=float(np.median([o["fluctuation_mha"] for o in out])) if len(out) else None)


def _s0_force_array(r):
    f = r.get("s0_forces")
    if isinstance(f, str):
        f = json.loads(f)
    return None if f is None else np.asarray(f, dtype=float) * MEV


A3_ARMS = (  # (label, semilocal grid, exchange) -> rows; "learned" = production M2 parts
    ("both learned (production)", "production", "production"),
    ("learned semilocal, exact exchange", "production", "exact"),
    ("dense standard semilocal, learned exchange", "ref_o75h50_a302", "production"),
    ("dense standard semilocal, exact exchange", "ref_o75h50_a302", "exact"),
)


def part_a3(runs):
    """A3 self-consistent error budget on the 4 S1 frames: the 2 x 2 factorial of {learned semilocal grid, dense
    standard semilocal grid (Treutler 75/50 x 302, 17 617 points/atom)} x {learned exchange (pair-RI K0 + chart),
    exact FFT exchange}.  S0 SCF and forces against the exact reference.  Rows: a1rt/ (exact exchange off) and a3/
    (scripts.controls_m2_runtime --exact-exchange).  The force contribution of each learned part is the difference of
    the self-consistent forces from the arm with neither learned part (same frame, same atom order), so the
    non-additivity and the correlation of the two contributions are measured directly."""
    found = {}
    for r in rows(str(runs / "a1rt" / "task_*.jsonl")) + rows(str(runs / "a3" / "*.jsonl")):
        if r.get("mode") == "budget" or r.get("transform", "none") != "none":
            continue
        key = (r.get("xc_spec", "production"), r.get("x_spec", "production"))
        found[(key, Path(r["record"]).stem)] = r
    frames = sorted({f for (_, f) in found})
    arms = []
    for label, xc, x in A3_ARMS:
        g = [found[((xc, x), f)] for f in frames if ((xc, x), f) in found]
        e = [r["s0_energy_error_mha_per_water"] for r in g]
        arms.append(dict(arm=label, xc_spec=xc, x_spec=x, frames=len(g),
                         s0_force_rmse=_pooled(g, "s0_force_rmse_mev_per_ang"),
                         s0_energy_offset_mha_per_water=float(np.mean(e)),
                         s0_energy_spread_mha_per_water=float(np.std(e)),
                         s0_net_force_mean=float(np.mean([r["s0_net_force_mev_per_ang"] for r in g])),
                         per_frame=[dict(record=Path(r["record"]).stem, s0=r["s0_force_rmse_mev_per_ang"],
                                         energy_mha_per_water=r["s0_energy_error_mha_per_water"],
                                         s0_cycles=r.get("s0_cycles"), scf_seconds=r.get("scf_seconds"))
                                    for r in g]))
    # contributions as force differences from the arm with neither learned part
    keys = [(xc, x) for _, xc, x in A3_ARMS]
    d_sl, d_x, d_both, e_sl, e_x, e_both = [], [], [], [], [], []
    for f in frames:
        rs = [found.get((k, f)) for k in keys]
        if any(r is None for r in rs):
            continue
        fb, fs, fx, f0 = (_s0_force_array(r) for r in rs)
        d_both.append(fb - f0)
        d_sl.append(fs - f0)
        d_x.append(fx - f0)
        eb, es, ex, e0 = (r["s0_energy_error_mha_per_water"] for r in rs)
        e_both.append(eb - e0)
        e_sl.append(es - e0)
        e_x.append(ex - e0)
    ds, dx, db = (np.concatenate([a.ravel() for a in v]) for v in (d_sl, d_x, d_both))
    contrib = dict(frames=len(d_both),
                   semilocal_rms=rms(ds), exchange_rms=rms(dx), both_rms=rms(db),
                   quadrature_sum=float(np.hypot(rms(ds), rms(dx))), vector_sum_rms=rms(ds + dx),
                   non_additivity_rms=rms(db - ds - dx),
                   semilocal_exchange_correlation=float(ds @ dx / np.sqrt((ds @ ds) * (dx @ dx))),
                   energy_mha_per_water=dict(semilocal=float(np.mean(e_sl)), exchange=float(np.mean(e_x)),
                                             both=float(np.mean(e_both)),
                                             non_additivity=float(np.mean(np.array(e_both) - e_sl - e_x))))
    return dict(frames=frames, arms=arms, self_consistent_contributions=contrib)


def part_f3(runs):
    """F3: the full runtime (S0 SCF + forces, ROKS S1 + forces) on the ESMD start frame with the trained heads of one
    grid evaluated at other Lebedev orders (semilocal 50-302 directions, exchange chart 26-110), the other grid at
    production.  Three repeats per order in one process: the first includes setup and compilation, so the times are
    the mean of repeats 2-3; errors against the exact functional are the mean over the three."""
    out = []
    for path in sorted(glob.glob(str(runs / "f3" / "*.jsonl"))):
        rs = rows(path)
        if not rs:
            continue
        comp = "semilocal" if Path(path).stem.startswith("xc_") else "exchange"
        spec = rs[0]["xc_spec"] if comp == "semilocal" else rs[0]["x_spec"]
        warm = rs[1:] or rs
        tm = [r["timers"] if isinstance(r["timers"], dict) else json.loads(r["timers"].replace("'", '"'))
              for r in warm]
        mean = lambda key: float(np.mean([r[key] for r in warm]))
        out.append(dict(component=comp, spec=spec, directions=int(spec.split("a")[-1].split("d")[0]),
                        points_per_atom=(rs[0]["xc_points"] if comp == "semilocal" else rs[0]["x_points"]) / 192,
                        repeats=len(rs),
                        s0_force_rmse=float(np.mean([r["s0_force_rmse_mev_per_ang"] for r in rs])),
                        s1_force_rmse=float(np.mean([r["s1_force_rmse_mev_per_ang"] for r in rs])),
                        s1_minus_s0_force_rmse=float(np.mean([r["s1_minus_s0_force_rmse_mev_per_ang"] for r in rs])),
                        vertical_error_ev=float(np.mean([r["vertical_error_ev"] for r in rs])),
                        s0_energy_error_mha_per_water=float(np.mean([r["s0_energy_error_mha_per_water"] for r in rs])),
                        s0_cycles=[r["s0_cycles"] for r in rs], s1_evaluations=[r["s1_evaluations"] for r in rs],
                        warm_scf_seconds=mean("scf_seconds"),
                        warm_scf_seconds_per_cycle=float(np.mean([r["scf_seconds"] / r["s0_cycles"] for r in warm])),
                        warm_s0_force_seconds=mean("s0_force_seconds"), warm_s1_seconds=mean("s1_seconds"),
                        warm_s1_seconds_per_evaluation=float(np.mean([r["s1_seconds"] / r["s1_evaluations"]
                                                                      for r in warm])),
                        warm_total_seconds=mean("seconds"),
                        warm_timers={k: float(np.mean([t.get(k, 0.0) for t in tm])) for k in tm[0]}))
    return sorted(out, key=lambda r: (r["component"], r["directions"]))


def part_d(runs):
    """D: observables of the self-consistent model against the exact references (controls_m2_runtime --observables
    --density-error [--s1]; configs/controls_m2/d_observables_tasks.txt): density, per-water multipoles, the cell
    dipole, frontier orbitals (the SCF operator's ACE levels and the full operator's), ROKS S1 hole / particle."""
    frames = []
    for path in sorted(glob.glob(str(runs / "d" / "task_*.jsonl"))):
        if not Path(path).stem.split("_")[-1].isdigit():
            continue                                    # task_<k>.jsonl only (side runs carry a suffix)
        rs = [r for r in rows(path) if r.get("transform") == "none"]
        if rs:
            frames.append(rs[-1])
    keys = ("density_abs_error_integral", "water_dipole_mean_d", "water_dipole_exact_mean_d", "water_dipole_error_rms_d",
            "water_dipole_error_max_d", "water_charge_error_rms_e", "water_quadrupole_error_rms_d_ang",
            "water_quadrupole_exact_rms_d_ang", "cell_dipole_error_d", "homo_ev", "homo_exact_ev", "lumo_ev",
            "lumo_exact_ev", "gap_error_ev", "occ_top_mae_ev", "vir_low_mae_ev", "lumo_full_error_ev",
            "gap_full_error_ev", "vir_low_full_mae_ev", "full_operator_occupied_check_ev", "homo_overlap",
            "lumo_overlap", "occ_top_subspace_overlap", "vir_low_subspace_overlap", "occupied_subspace_overlap",
            "s0_force_rmse_mev_per_ang", "vertical_error_ev", "hole_overlap", "particle_overlap",
            "hole_density_abs_error", "particle_density_abs_error", "hole_centroid_shift_ang",
            "particle_centroid_shift_ang", "hole_particle_distance_ang", "hole_particle_distance_exact_ang")
    per = [dict(frame=Path(r["record"]).stem.replace("w64_", ""), **{k: r[k] for k in keys if k in r}) for r in frames]
    dmu = np.concatenate([np.linalg.norm(np.asarray(r["water_dipoles_d"]) - np.asarray(r["water_dipoles_exact_d"]),
                                         axis=1) for r in frames])
    mag = [np.linalg.norm(np.asarray(r[k]), axis=1) for r in frames for k in ("water_dipoles_d", "water_dipoles_exact_d")]
    s1 = [r for r in per if "hole_overlap" in r]

    def span(key, group=per):
        v = [r[key] for r in group if key in r]
        return [float(min(v)), float(max(v))] if v else None

    def mae(key, group=per):
        return float(np.mean([abs(r[key]) for r in group if key in r]))
    summary = dict(frames=len(per), s1_frames=len(s1), waters=int(dmu.size),
                   density_abs_error_e=span("density_abs_error_integral"),
                   water_dipole_error_rms_d=float(np.sqrt(np.mean(dmu ** 2))), water_dipole_error_max_d=float(dmu.max()),
                   water_dipole_exact_mean_d=float(np.mean(mag[1::2])),
                   water_dipole_exact_range_d=[float(np.min(np.concatenate(mag[1::2]))),
                                               float(np.max(np.concatenate(mag[1::2])))],
                   water_charge_error_rms_e=span("water_charge_error_rms_e"),
                   water_quadrupole_error_rms_d_ang=span("water_quadrupole_error_rms_d_ang"),
                   water_quadrupole_exact_rms_d_ang=span("water_quadrupole_exact_rms_d_ang"),
                   cell_dipole_error_d=span("cell_dipole_error_d"),
                   homo_error_mae_ev=float(np.mean([abs(r["homo_ev"] - r["homo_exact_ev"]) for r in per])),
                   homo_error_range_ev=[float(min(r["homo_ev"] - r["homo_exact_ev"] for r in per)),
                                        float(max(r["homo_ev"] - r["homo_exact_ev"] for r in per))],
                   occ_top_mae_ev=mae("occ_top_mae_ev"), lumo_full_error_range_ev=span("lumo_full_error_ev"),
                   lumo_full_error_mae_ev=mae("lumo_full_error_ev"), gap_full_error_range_ev=span("gap_full_error_ev"),
                   vir_low_full_mae_ev=mae("vir_low_full_mae_ev"),
                   lumo_ace_error_range_ev=[float(min(r["lumo_ev"] - r["lumo_exact_ev"] for r in per)),
                                            float(max(r["lumo_ev"] - r["lumo_exact_ev"] for r in per))],
                   full_operator_occupied_check_ev=span("full_operator_occupied_check_ev"),
                   homo_overlap=span("homo_overlap"), lumo_overlap=span("lumo_overlap"),
                   occ_top_subspace_overlap=span("occ_top_subspace_overlap"),
                   vir_low_subspace_overlap=span("vir_low_subspace_overlap"),
                   vertical_error_ev=span("vertical_error_ev", s1), hole_overlap=span("hole_overlap", s1),
                   particle_overlap=span("particle_overlap", s1),
                   hole_density_abs_error=span("hole_density_abs_error", s1),
                   particle_density_abs_error=span("particle_density_abs_error", s1),
                   hole_centroid_shift_ang=span("hole_centroid_shift_ang", s1),
                   particle_centroid_shift_ang=span("particle_centroid_shift_ang", s1))
    return dict(summary=summary, frames=per)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--parts", nargs="+", default=["a1", "b1"])
    p.add_argument("--out", type=Path, default=OUT, help="output directory (default: the figure data)")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for part in a.parts:
        data = globals()[f"part_{part}"](a.runs)
        (a.out / f"m2_{part}.json").write_text(json.dumps(data, indent=1))
        print(part, "written")


if __name__ == "__main__":
    main()
