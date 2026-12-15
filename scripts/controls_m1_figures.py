#!/usr/bin/env python3
"""Summaries and figures of the M1 controls.

a1   controls_a1_grid_errors.py rows -> per (component, family, grid): mean points per atom; force RMSE (pooled over
     atoms); OV RMS; energy error RMS raw and after a per-element offset fit (sum_Z n_Z c_Z, the part a constant
     atomic reference absorbs); first-order S1 / S2 errors (RMS over molecules whose teacher state is >= 0.1 eV from
     its neighbours).  Figure: error vs points per atom (log x), rows B97 / K / J, columns force / energy / S1.

c5-nve  scripts/check_lindep_dynamics.py NVE logs (TAG=FILE; --geometries the frame list, for the atom counts) -> per
     run: least-squares slope of the conserved energy (mHa/ps) over the run and per ps, its RMS fluctuation about the
     line, the largest |drift|, the per-step |dE_pot + work| (median / max) and its sum, the mean kinetic
     temperature and the time per step.  In velocity Verlet the total drift equals the summed per-step mismatch plus
     dt^2/8 sum_i (|f_i(end)|^2 - |f_i(0)|^2)/m_i, a bounded end term.

c6   density and stability rows (JSON lines) -> per group: electron-count errors on the learned B97 / J grids (P, P - P0) and
     on the teacher grid; integral |rho_model - rho_teacher| and dipole errors; the lowest singlet / triplet A+B
     eigenvalues (model - teacher MAE / max, counts below zero for each, sign agreement) and the lowest TDA roots.

Usage: controls_m1_figures.py a1 rows*.jsonl --geometries 00_qm9_test100/inputs/qm9_test100_geometries.json
       --json data/m1_a1_summary.json --pdf m1_a1_points_per_atom.pdf
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ELEMENTS = (1, 6, 7, 8, 9)


def load_rows(paths):
    rows = {}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "error" in r:
                continue
            rows[(r["id"], r["component"], r["family"], r["grid"])] = r      # last write wins (requeued jobs)
    return list(rows.values())


def nondegenerate(omegas_ev, n, gap=0.1):
    w = omegas_ev
    if n >= len(w):             # rows without excited states (controls_a1_grid_errors.py --nstates 0)
        return False
    left = w[n] - w[n - 1] if n > 0 else np.inf
    right = w[n + 1] - w[n] if n + 1 < len(w) else np.inf
    return min(left, right) >= gap


def summarize_a1(rows, numbers):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["component"], r["family"], r["grid"])].append(r)
    out = []
    for (component, family, grid), rs in sorted(groups.items()):
        ids = [r["id"] for r in rs]
        energy = np.array([r["energy_mha"] for r in rs])
        comp = np.array([[sum(int(z) == e for z in numbers[i]) for e in ELEMENTS] for i in ids], float)
        if len(rs) > len(ELEMENTS) + 2:
            coef, *_ = np.linalg.lstsq(comp, energy, rcond=None)
            corrected = energy - comp @ coef
        else:
            coef, corrected = np.zeros(len(ELEMENTS)), energy
        weights = np.array([3 * r["atoms"] for r in rs], float)
        force = float(np.sqrt((weights * np.array([r["force_mev_per_ang"] for r in rs]) ** 2).sum() / weights.sum()))
        s1 = [r["omega_mev"][0] for r in rs if nondegenerate(r["omegas_ev"], 0)]
        s2 = [r["omega_mev"][1] for r in rs if nondegenerate(r["omegas_ev"], 1)]
        out.append(dict(
            component=component, family=family, grid=grid, molecules=len(rs),
            points_per_atom=float(np.mean([r["points_per_atom"] for r in rs])),
            force_rmse_mev_per_ang=force,
            ov_rms_mha=float(np.sqrt(np.mean([r["ov_mha"] ** 2 for r in rs]))),
            oo_rms_mha=float(np.sqrt(np.mean([r["oo_mha"] ** 2 for r in rs]))),
            energy_mean_mha=float(energy.mean()), energy_rms_mha=float(np.sqrt((energy ** 2).mean())),
            energy_rms_after_element_offsets_mha=float(np.sqrt((corrected ** 2).mean())),
            element_offsets_mha=dict(zip(map(str, ELEMENTS), np.round(coef, 4).tolist())),
            s1_rms_mev=float(np.sqrt(np.mean(np.square(s1)))) if s1 else None, s1_n=len(s1),
            s2_rms_mev=float(np.sqrt(np.mean(np.square(s2)))) if s2 else None, s2_n=len(s2),
            s1_fock_rms_mev=float(np.sqrt(np.mean([r["omega_fock_mev"][0] ** 2 for r in rs
                                                   if nondegenerate(r["omegas_ev"], 0)]))) if s1 else None,
            s1_kernel_rms_mev=float(np.sqrt(np.mean([r["omega_kernel_mev"][0] ** 2 for r in rs
                                                     if nondegenerate(r["omegas_ev"], 0)]))) if s1 else None))
    return out


STYLE = {   # family: (label, marker, line, color)
    "treutler_lebedev": ("Treutler–Becke + Lebedev", "o", "-", "#4c72b0"),
    "treutler_lebedev_fixed_points": ("Treutler–Becke + Lebedev (fixed points)", "o", "-", "#4c72b0"),
    "nwchem_pruned": ("NWChem-pruned levels", "s", ":", "#55a868"),
    "nwchem_pruned_fixed_points": ("NWChem-pruned levels (fixed points)", "s", ":", "#55a868"),
    "sg1": ("SG-1", "^", "", "#8172b2"),
    "cold": ("architecture at initialization (cold heads)", "v", "--", "#c44e52"),
    "element_mean": ("one grid per element (no geometry)", "D", "", "#dd8452"),
    "trained_b97_heads": ("J on the trained B97 grid", "P", "", "#937860"),
    "trained": ("trained model", "*", "", "#000000"),
}


def plot_a1(summary, pdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    components = [("b97", "B97 XC grid"), ("k", "exchange (THC K) chart"), ("j", "J grid (cell J)")]
    metrics = [("force_rmse_mev_per_ang", "force RMSE (meV/Å)"),
               ("energy_rms_after_element_offsets_mha", "energy RMS after element offsets (mHa)"),
               ("s1_rms_mev", "S1 first-order error RMS (meV)")]
    fig, axes = plt.subplots(3, 3, figsize=(12, 10.5), sharex="row")
    for i, (component, title) in enumerate(components):
        for j, (key, ylabel) in enumerate(metrics):
            ax = axes[i, j]
            for family, (label, marker, line, color) in STYLE.items():
                pts = sorted([(s["points_per_atom"], s[key]) for s in summary
                              if s["component"] == component and s["family"] == family and s[key] is not None])
                if not pts:
                    continue
                x, y = zip(*pts)
                ax.plot(x, y, marker=marker, linestyle=line or "none", color=color, label=label,
                        markersize=13 if family == "trained" else 6, zorder=5 if family == "trained" else 3)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(alpha=0.3, which="both")
            if i == 2:
                ax.set_xlabel("points per atom")
            if j == 0:
                ax.set_ylabel(f"{title}\n{ylabel}")
            else:
                ax.set_ylabel(ylabel)
    handles, labels = {}, {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    fig.legend(list(handles.values()), list(handles.keys()), loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Learned quadratures of the organic model vs standard grids at the teacher density (QM9 test molecules)")
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(pdf)


HA_MEV, BOHR = 27211.386245988, 0.52917721092
AU_DEBYE = 2.541746473
HA_EV = HA_MEV / 1000


def load_frames(paths):
    out = defaultdict(dict)
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["id"]][r["frame"]] = r
    return out


def spread(frames, labels):
    """Spreads over the frames ``labels`` of one molecule (all quantities mapped to the reference frame)."""
    fs = [frames[k] for k in labels if k in frames]
    if len(fs) < 2:
        return None
    e = np.array([f["energy_ha"] for f in fs]) * 1000
    force = np.array([f["force_ha_bohr"] for f in fs]) * HA_MEV / BOHR             # [frames, atoms, 3] meV/A
    roots = (np.array([f["roots_ha"][:3] for f in fs]) - 0) * HA_MEV               # meV
    dip = np.array([f["dipole_au"] for f in fs]) * AU_DEBYE
    net = np.array([np.linalg.norm(f["net_force_ha_bohr"]) for f in fs]) * HA_MEV / BOHR
    torque = np.array([np.linalg.norm(f["net_torque_ha"]) for f in fs]) * HA_MEV
    return dict(frames=len(fs), energy_std_mha=float(e.std()), energy_range_mha=float(np.ptp(e)),
                force_std_mev_per_ang=float(np.sqrt((force.std(0) ** 2).mean())),
                force_range_max_mev_per_ang=float(np.ptp(force, axis=0).max()),
                roots_std_mev=roots.std(0).tolist(), roots_range_mev=np.ptp(roots, axis=0).tolist(),
                dipole_std_debye=float(np.sqrt((dip.std(0) ** 2).mean())),
                dipole_norm_range_debye=float(np.ptp(np.linalg.norm(dip, axis=1))),
                net_force_mean_mev_per_ang=float(net.mean()), net_force_max_mev_per_ang=float(net.max()),
                net_torque_mean_mev=float(torque.mean()), net_torque_max_mev=float(torque.max()))


def averaged_spread(frames, labels, sizes=(1, 2, 4, 8, 12), draws=200, seed=0):
    """Std of the average over M random rotations (test-time rotation averaging), per quantity."""
    rng = np.random.default_rng(seed)
    fs = [frames[k] for k in labels if k in frames]
    e = np.array([f["energy_ha"] for f in fs]) * 1000
    force = np.array([f["force_ha_bohr"] for f in fs]) * HA_MEV / BOHR
    roots = np.array([f["roots_ha"][:2] for f in fs]) * HA_MEV
    out = {}
    for m in sizes:
        if m > len(fs):
            continue
        picks = [rng.choice(len(fs), m, replace=False) for _ in range(draws)]
        ea = np.array([e[p].mean() for p in picks])
        fa = np.array([force[p].mean(0) for p in picks])
        ra = np.array([roots[p].mean(0) for p in picks])
        out[str(m)] = dict(energy_std_mha=float(ea.std()), force_std_mev_per_ang=float(np.sqrt((fa.std(0) ** 2).mean())),
                           roots_std_mev=ra.std(0).tolist())
    return out


def summarize_c1(model, teachers):
    """Per molecule: rotation / translation / permutation spreads (model, teachers), model error vs teacher."""
    rows = []
    rot = ["identity"] + [f"rotation{k}" for k in range(64)]
    tra = ["identity"] + [f"translation{k}" for k in range(16)]
    per = ["identity"] + [f"permutation{k}" for k in range(16)]
    for mid, frames in sorted(model.items()):
        row = dict(id=mid, atoms=frames["identity"]["atoms"] if "identity" in frames else None,
                   model=dict(rotation=spread(frames, rot), translation=spread(frames, tra),
                              permutation=spread(frames, per), averaging=averaged_spread(frames, rot[1:])))
        for name, data in teachers.items():
            if mid not in data:
                continue
            t = data[mid]
            row[name] = dict(rotation=spread(t, rot), translation=spread(t, tra), permutation=spread(t, per))
            if "identity" in t and "identity" in frames:
                fm = np.array(frames["identity"]["force_ha_bohr"]) * HA_MEV / BOHR
                ft = np.array(t["identity"]["force_ha_bohr"]) * HA_MEV / BOHR
                row[name]["model_minus_teacher"] = dict(
                    energy_mha=1000 * (frames["identity"]["energy_ha"] - t["identity"]["energy_ha"]),
                    force_rmse_mev_per_ang=float(np.sqrt(((fm - ft) ** 2).mean())),
                    roots_mev=((np.array(frames["identity"]["roots_ha"][:3])
                                - np.array(t["identity"]["roots_ha"][:3])) * HA_MEV).tolist(),
                    dipole_debye=float(np.linalg.norm(np.array(frames["identity"]["dipole_au"])
                                                      - np.array(t["identity"]["dipole_au"])) * AU_DEBYE))
        rows.append(row)
    return rows


def summarize_c1_angular(runs, teachers, rotations=24):
    """C1 at other B97 angular orders: per run (name -> frames), the medians over the molecules common to all runs of
    the spread over the identity frame and the rotations, and the identity-frame error against the level-4 teacher;
    per teacher (name -> frames), the same spreads over those molecules it has with every rotation."""
    teacher = teachers["level4"]
    ids = sorted(set.intersection(*(set(fr) for fr in runs.values())))
    rot = ["identity"] + [f"rotation{k}" for k in range(rotations)]
    out = {}
    for name, fr in runs.items():
        sp = [spread(fr[i], rot) for i in ids]
        err = [float(np.sqrt(((np.array(fr[i]["identity"]["force_ha_bohr"])
                               - np.array(teacher[i]["identity"]["force_ha_bohr"])) ** 2).mean()) * HA_MEV / BOHR)
               for i in ids]
        s1 = [abs(fr[i]["identity"]["roots_ha"][0] - teacher[i]["identity"]["roots_ha"][0]) * HA_MEV for i in ids]
        out[name] = dict(molecules=len(ids), frames=[s["frames"] for s in sp],
                         force_std_median=float(np.median([s["force_std_mev_per_ang"] for s in sp])),
                         force_std_per_molecule=[round(s["force_std_mev_per_ang"], 2) for s in sp],
                         energy_std_median_mha=float(np.median([s["energy_std_mha"] for s in sp])),
                         s1_std_median_mev=float(np.median([s["roots_std_mev"][0] for s in sp])),
                         torque_mean_median_mev=float(np.median([s["net_torque_mean_mev"] for s in sp])),
                         force_error_vs_teacher4_median=float(np.median(err)),
                         s1_error_vs_teacher4_mae_mev=float(np.mean(s1)))
    for name, data in teachers.items():
        have = [i for i in ids if i in data and set(rot) <= set(data[i])]
        spt = [spread(data[i], rot) for i in have]
        out[f"teacher {name.replace('level', 'level ')}"] = dict(molecules=len(have),
                                      force_std_median=float(np.median([s["force_std_mev_per_ang"] for s in spt])),
                                      force_std_per_molecule=[round(s["force_std_mev_per_ang"], 3) for s in spt],
                                      energy_std_median_mha=float(np.median([s["energy_std_mha"] for s in spt])),
                                      s1_std_median_mev=float(np.median([s["roots_std_mev"][0] for s in spt])))
    return dict(ids=ids, runs=out)


def summarize_c5_nve(path, atoms):
    text = gzip.open(path, "rt").read() if str(path).endswith(".gz") else Path(path).read_text()
    rows = [json.loads(l) for l in text.splitlines() if l.strip()]
    t = np.array([r["time_fs"] for r in rows]) / 1000
    drift = np.array([r["drift_mha"] for r in rows])
    work = np.array([r["work_err_ha"] for r in rows if "work_err_ha" in r]) * 1e6
    step_s = np.array([r["step_s"] for r in rows if "step_s" in r])
    slope, icept = np.polyfit(t, drift, 1)
    per_ps = [float(np.polyfit(t[(t >= k) & (t <= k + 1)], drift[(t >= k) & (t <= k + 1)], 1)[0])
              for k in range(int(t[-1]))]
    temp = 2 * np.array([r["e_kin"] for r in rows]) / (3 * atoms - 3) * 315775.02480407
    return dict(atoms=atoms, steps=len(rows) - 1, time_ps=float(t[-1]), slope_mha_per_ps=float(slope),
                slope_per_ps_window=per_ps, fluctuation_rms_mha=float((drift - slope * t - icept).std()),
                max_abs_drift_mha=float(np.abs(drift).max()), final_drift_mha=float(drift[-1]),
                step_mismatch_median_uha=float(np.median(np.abs(work))), step_mismatch_max_uha=float(np.abs(work).max()),
                step_mismatch_sum_mha=float(work.sum() / 1000), temperature_mean_k=float(temp.mean()),
                temperature_sd_k=float(temp.std()), step_s_median=float(np.median(step_s)),
                step_s_max=float(step_s.max()), scf_restarts=int(sum(r["scf_restarts"] for r in rows)),
                fock_builds_median=float(np.median([r["builds"] for r in rows])))


def summarize_c6(rows):
    out = {}
    for group in sorted({r["group"] for r in rows}):
        g = [r for r in rows if r["group"] == group]
        m, t, d = [r["model"] for r in g], [r["teacher"] for r in g], [r["density"] for r in g]
        n = np.array([r["electrons"] for r in g], dtype=float)
        o = dict(molecules=len(g), atoms=[min(r["atoms"] for r in g), max(r["atoms"] for r in g)])
        for grid in ("b97", "j"):
            if all(grid in x["electrons"] for x in m):
                err = np.array([x["electrons"][grid]["scf"] for x in m]) - n
                diff = np.array([x["electrons"][grid]["difference"] for x in m])
                o[f"{grid}_grid"] = dict(points_median=float(np.median([x["electrons"][grid]["points"] for x in m])),
                                         scf_count_error_median=float(np.median(err)),
                                         scf_count_error_max_abs=float(np.abs(err).max()),
                                         relative_error_median=float(np.median(err / n)),
                                         remainder_count_median=float(np.median(diff)),
                                         remainder_count_max_abs=float(np.abs(diff).max()))
        terr = np.array([x["electrons_grid"] for x in t]) - n
        o["teacher_grid"] = dict(points_median=float(np.median([x["grid_points"] for x in t])),
                                 count_error_max_abs=float(np.abs(terr).max()))
        o["model_trace_error_max_abs"] = float(np.abs(np.array([x["electrons_trace"] for x in m]) - n).max())
        drho = np.array([x["abs_difference_e"] for x in d])
        dmu = np.array([np.linalg.norm(np.subtract(a["dipole_debye"], b["dipole_debye"])) for a, b in zip(m, t)])
        o["density"] = dict(abs_difference_median_e=float(np.median(drho)), abs_difference_max_e=float(drho.max()),
                            per_electron_median=float(np.median(drho / n)), dipole_error_rms_debye=float(np.sqrt((dmu ** 2).mean())),
                            dipole_error_max_debye=float(dmu.max()))
        for key in ("ab_singlet_ha", "ab_triplet_ha", "tda_singlet_ha", "tda_triplet_ha"):
            mv = np.array([x[key][0] for x in m]) * HA_EV
            tv = np.array([x[key][0] for x in t]) * HA_EV
            e = mv - tv
            o[key.replace("_ha", "")] = dict(
                model_min_ev=float(mv.min()), teacher_min_ev=float(tv.min()), mean_error_ev=float(e.mean()),
                mae_ev=float(np.abs(e).mean()), max_abs_error_ev=float(np.abs(e).max()),
                model_negative=int((mv < 0).sum()), teacher_negative=int((tv < 0).sum()),
                sign_disagreements=int(((mv < 0) != (tv < 0)).sum()),
                negative_ids=sorted(r["id"] for r, a, b in zip(g, mv, tv) if a < 0 or b < 0))
        o["unconverged"] = sorted(r["id"] for r in g if not all(r["model"]["ab_converged"])
                                  or not all(r["teacher"][k] for k in r["teacher"] if k.endswith("_converged")))
        o["seconds_median"] = [float(np.median([x["seconds"] for x in m])), float(np.median([x["seconds"] for x in t]))]
        out[group] = o
    return out


def summarize_budget(rows, excited, ground):
    """A3 / B4 / A4: per-component fixed-density errors of the trained model, their sum, and the self-consistent
    model - teacher errors (QM9 test-100 runs) per molecule."""
    by = defaultdict(dict)
    for r in rows:
        if r["family"] == "trained" and "force_error_mev_per_ang" in r:
            by[r["id"]][r["component"]] = r
    ex = {r["config_id"]: r for r in excited["rows"]}
    gr = {r["config_id"]: r["linear"] for r in ground if "linear" in r}
    comps = ("b97", "k", "j")
    out = dict(molecules=[], components={})
    sq = defaultdict(float)
    n_force = 0
    for mid, c in sorted(by.items()):
        if not all(k in c for k in comps):
            continue
        f = {k: np.asarray(c[k]["force_error_mev_per_ang"]) for k in comps}
        total = sum(f.values())
        n = total.size
        n_force += n
        for k in comps:
            sq[f"force_{k}"] += float((f[k] ** 2).sum())
        sq["force_sum"] += float((total ** 2).sum())
        sq["force_quadrature"] += float(sum((f[k] ** 2).sum() for k in comps))
        row = dict(id=mid, atoms=c["b97"]["atoms"], omegas_ev=c["b97"]["omegas_ev"],
                   energy_mha={k: c[k]["energy_mha"] for k in comps},
                   omega_mev={k: c[k]["omega_mev"] for k in comps},
                   omega_sum_mev=[sum(c[k]["omega_mev"][n_] for k in comps) for n_ in range(len(c["b97"]["omega_mev"]))],
                   force_rms={k: float(np.sqrt((f[k] ** 2).mean())) for k in comps},
                   force_sum_rms=float(np.sqrt((total ** 2).mean())))
        if mid in ex:
            row["actual_root_error_mev"] = [1000 * ex[mid]["states"][s_]["root_error_ev"] for s_ in ("1", "2")
                                            if s_ in ex[mid]["states"]]
            row["near_degenerate"] = [ex[mid]["states"][s_]["near_degenerate"] for s_ in ("1", "2") if s_ in ex[mid]["states"]]
        if mid in gr:
            row["actual_s0_force_rmse"] = gr[mid]["force_rmse_mev_per_ang"]
        out["molecules"].append(row)
    mols = out["molecules"]
    for k in comps:
        e = np.array([m["energy_mha"][k] for m in mols])
        s1 = np.array([m["omega_mev"][k][0] for m in mols if not m.get("near_degenerate", [False])[0]])
        s2 = np.array([m["omega_mev"][k][1] for m in mols if len(m.get("near_degenerate", [])) > 1
                       and not m["near_degenerate"][1]])
        out["components"][k] = dict(force_rmse=float(np.sqrt(sq[f"force_{k}"] / n_force)),
                                    energy_mean_mha=float(e.mean()), energy_sd_mha=float(e.std()),
                                    s1_rms_mev=float(np.sqrt((s1 ** 2).mean())), s1_mean_mev=float(s1.mean()),
                                    s2_rms_mev=float(np.sqrt((s2 ** 2).mean())), s2_mean_mev=float(s2.mean()))
    s1_sum = np.array([m["omega_sum_mev"][0] for m in mols if not m.get("near_degenerate", [False])[0]])
    s1_act = np.array([m["actual_root_error_mev"][0] for m in mols if "actual_root_error_mev" in m
                       and not m["near_degenerate"][0]])
    s2_pairs = np.array([(m["omega_sum_mev"][1], m["actual_root_error_mev"][1]) for m in mols
                         if "actual_root_error_mev" in m and len(m["near_degenerate"]) > 1 and not m["near_degenerate"][1]])
    e_sum = np.array([sum(m["energy_mha"].values()) for m in mols])
    out["totals"] = dict(
        force_sum_rmse=float(np.sqrt(sq["force_sum"] / n_force)),
        force_quadrature_rmse=float(np.sqrt(sq["force_quadrature"] / n_force)),
        actual_s0_force_rmse=float(np.sqrt(np.mean([m["actual_s0_force_rmse"] ** 2 for m in mols
                                                    if "actual_s0_force_rmse" in m]))),
        energy_sum_mean_mha=float(e_sum.mean()), energy_sum_sd_mha=float(e_sum.std()),
        s1_first_order_rms_mev=float(np.sqrt((s1_sum ** 2).mean())),
        s1_actual_rms_mev=float(np.sqrt((s1_act ** 2).mean())),
        s1_components_quadrature_rms_mev=float(np.sqrt(sum(out["components"][k]["s1_rms_mev"] ** 2 for k in comps))),
        s1_correlation=float(np.corrcoef(s1_sum, s1_act)[0, 1]) if len(s1_sum) == len(s1_act) and len(s1_act) > 2 else None,
        s1_slope=float(np.polyfit(s1_sum, s1_act, 1)[0]) if len(s1_sum) == len(s1_act) and len(s1_act) > 2 else None,
        s2_correlation=float(np.corrcoef(s2_pairs[:, 0], s2_pairs[:, 1])[0, 1]) if len(s2_pairs) > 2 else None,
        s2_first_order_rms_mev=float(np.sqrt((s2_pairs[:, 0] ** 2).mean())) if len(s2_pairs) else None,
        s2_actual_rms_mev=float(np.sqrt((s2_pairs[:, 1] ** 2).mean())) if len(s2_pairs) else None,
        n_s1=len(s1_act), n_s2=len(s2_pairs))
    return out


def plot_budget(budget, pdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mols = budget["molecules"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for n_, ax in enumerate(axes):
        pts = [(m["omega_sum_mev"][n_], m["actual_root_error_mev"][n_], m["near_degenerate"][n_]) for m in mols
               if "actual_root_error_mev" in m and len(m["actual_root_error_mev"]) > n_]
        x = np.array([p_[0] for p_ in pts]); y = np.array([p_[1] for p_ in pts]); deg = np.array([p_[2] for p_ in pts])
        ax.scatter(x[~deg], y[~deg], s=14, label="isolated state (gap ≥ 0.1 eV)")
        ax.scatter(x[deg], y[deg], s=14, marker="x", color="#999999", label="near-degenerate")
        lim = max(np.abs(x).max(), np.abs(y).max()) * 1.05
        ax.plot([-lim, lim], [-lim, lim], "k:", lw=0.8)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_xlabel(f"first-order S{n_ + 1} error from the component Hessian errors (meV)")
        ax.set_ylabel(f"self-consistent model − teacher S{n_ + 1} (meV)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(pdf)


def averaged_error(model, teacher, sizes=(1, 2, 4, 8, 12, 24), draws=20, seed=0):
    """RMS force and S1 error against the teacher's identity frame of the model average over M random rotations."""
    rng = np.random.default_rng(seed)
    out = {}
    for m in sizes:
        fs, rs = [], []
        for mid, frames in model.items():
            t = teacher.get(mid, {}).get("identity")
            if t is None:
                continue
            ft = np.array(t["force_ha_bohr"]) * HA_MEV / BOHR
            rt = np.array(t["roots_ha"][:1]) * HA_MEV
            labels = [k for k in frames if k == "identity" or k.startswith("rotation")]
            if len(labels) < m:
                continue
            F = np.array([frames[k]["force_ha_bohr"] for k in labels]) * HA_MEV / BOHR
            R = np.array([frames[k]["roots_ha"][:1] for k in labels]) * HA_MEV
            for _ in range(draws if m < len(labels) else 1):
                idx = rng.choice(len(labels), m, replace=False)
                fs.append(((F[idx].mean(0) - ft) ** 2).mean())
                rs.append(((R[idx].mean(0) - rt) ** 2).mean())
        if fs:
            out[str(m)] = dict(force_rmse_mev_per_ang=float(np.sqrt(np.mean(fs))), s1_rms_mev=float(np.sqrt(np.mean(rs))))
    return out


def plot_c1(rows, avg_error, pdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ms = sorted({int(k) for r in rows for k in r["model"]["averaging"]})
    spread = [np.median([r["model"]["averaging"][str(m)]["force_std_mev_per_ang"] for r in rows
                         if str(m) in r["model"]["averaging"]]) for m in ms]
    ax = axes[0]
    ax.loglog(ms, spread, "o-", label="M1: spread of the M-rotation average")
    ax.loglog(ms, spread[0] / np.sqrt(np.array(ms)), "k:", label="M^-1/2")
    t4 = [r["level4"]["rotation"]["force_std_mev_per_ang"] for r in rows if r.get("level4", {}).get("rotation")]
    if t4:
        ax.axhline(np.median(t4), color="#55a868", ls="--", label="teacher, grid level 4 (one orientation)")
    t9 = [r["level9"]["rotation"]["force_std_mev_per_ang"] for r in rows if r.get("level9", {}).get("rotation")]
    if t9:
        ax.axhline(np.median(t9), color="#8172b2", ls="-.", label="teacher, grid level 9")
    ax.set_xlabel("number of averaged orientations M")
    ax.set_ylabel("force spread over orientations (meV/Å, median over molecules)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    ax = axes[1]
    mm = sorted(int(k) for k in avg_error)
    ax.plot(mm, [avg_error[str(m)]["force_rmse_mev_per_ang"] for m in mm], "o-", label="S0 force RMSE (meV/Å)")
    ax.plot(mm, [avg_error[str(m)]["s1_rms_mev"] for m in mm], "s-", label="S1 RMS error (meV)")
    ax.set_xscale("log")
    ax.set_xlabel("number of averaged orientations M")
    ax.set_ylabel("M1 − teacher (level 4, identity frame)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(pdf)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["a1", "a1-plot", "c1", "c1-angular", "c5-nve", "c6", "budget"])
    p.add_argument("rows", nargs="+", type=Path, help="c1-angular: NAME=FILE[,FILE...] per run (the molecules "
                   "common to all runs); c5-nve: TAG=FILE per run")
    p.add_argument("--geometries", type=Path, default=None)
    p.add_argument("--teacher", action="append", default=[], metavar="NAME=FILE[,FILE...]",
                   help="c1: teacher frame files, e.g. level4=t4_0.jsonl,t4_1.jsonl")
    p.add_argument("--json", type=Path, default=None)
    p.add_argument("--pdf", type=Path, default=None)
    p.add_argument("--excited", type=Path, default=None, help="budget: QM9 test-100 excited json")
    p.add_argument("--ground", type=Path, default=None, help="budget: QM9 test-100 ground json")
    p.add_argument("--model", action="append", default=[], metavar="NAME=FILE[,FILE...]",
                   help="a1: rows of another trained model, summarized on their own and written under 'models' with "
                        "the model name (e.g. learned grids trained at smaller sizes next to the resampled family)")
    a = p.parse_args()
    if a.what == "a1-plot":          # redraw the A1 figure from a committed summary (m1_a1_summary.json)
        plot_a1(json.loads(a.rows[0].read_text())["groups"], a.pdf)
        return
    if a.json is None:
        p.error("--json is required")
    if a.what == "budget":
        rows = load_rows(a.rows)
        budget = summarize_budget(rows, json.loads(a.excited.read_text()), json.loads(a.ground.read_text()))
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(budget, indent=1))
        if a.pdf:
            plot_budget(budget, a.pdf)
        print(json.dumps(dict(components=budget["components"], totals=budget["totals"]), indent=1))
        return
    if a.what == "c6":
        rows = {}
        for path in a.rows:
            for line in Path(path).read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    rows[(r["group"], r["id"])] = r
        out = summarize_c6(list(rows.values()))
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))
        return
    if a.what == "c5-nve":
        frames = {f["tag"]: f for f in json.loads(a.geometries.read_text())}
        out = {}
        for spec in map(str, a.rows):
            tag, path = spec.split("=", 1)
            out[tag] = summarize_c5_nve(path, len(frames[tag]["numbers"]))
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(out, indent=1))
        for tag, r in out.items():
            print(f"{tag}: {r['time_ps']:.1f} ps slope {r['slope_mha_per_ps']:+.4f} mHa/ps (per ps "
                  f"{', '.join(f'{x:+.4f}' for x in r['slope_per_ps_window'])}) fluct {r['fluctuation_rms_mha']:.4f} "
                  f"max {r['max_abs_drift_mha']:.3f} mHa; step mismatch {r['step_mismatch_median_uha']:.2f} / "
                  f"{r['step_mismatch_max_uha']:.2f} uHa, sum {r['step_mismatch_sum_mha']:+.4f} mHa; T "
                  f"{r['temperature_mean_k']:.0f} K; {r['step_s_median']:.2f} s/step")
        return
    if a.what == "c1-angular":
        runs = {str(r).split("=")[0]: load_frames(str(r).split("=", 1)[1].split(",")) for r in a.rows}
        teachers = {spec.split("=")[0]: load_frames(spec.split("=")[1].split(",")) for spec in a.teacher}
        out = summarize_c1_angular(runs, teachers)
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(out, indent=1))
        for name, r in out["runs"].items():
            print(f"{name:28s} force SD {r['force_std_median']:.2f} meV/A  S1 SD {r['s1_std_median_mev']:.2f} meV  "
                  f"E SD {r['energy_std_median_mha']:.3f} mHa")
        return
    if a.what == "c1":
        model = load_frames(a.rows)
        teachers = {spec.split("=")[0]: load_frames(spec.split("=")[1].split(",")) for spec in a.teacher}
        rows = summarize_c1(model, teachers)
        avg = averaged_error(model, teachers["level4"]) if "level4" in teachers else {}
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(dict(molecules=rows, rotation_averaged_error=avg), indent=1))
        if a.pdf:
            plot_c1(rows, avg, a.pdf)
        return
    numbers = {k: v["numbers"] for k, v in json.loads(a.geometries.read_text()).items()}
    rows = load_rows(a.rows)
    summary = summarize_a1(rows, numbers)
    out = dict(molecules=len({r["id"] for r in rows}), groups=summary)
    if a.model:
        out["models"] = []
        for spec in a.model:
            name, _, files = spec.partition("=")
            for s in summarize_a1(load_rows([Path(f) for f in files.split(",")]), numbers):
                out["models"].append(dict(model=name, **s))
    a.json.parent.mkdir(parents=True, exist_ok=True)
    a.json.write_text(json.dumps(out, indent=1))
    if a.pdf:
        plot_a1(summary, a.pdf)
    for s in summary:
        print(f"{s['component']:4s} {s['family']:32s} {s['grid']:16s} n={s['molecules']:3d} ppa={s['points_per_atom']:7.0f} "
              f"F={s['force_rmse_mev_per_ang']:7.1f} OV={s['ov_rms_mha']:6.3f} E={s['energy_mean_mha']:+8.2f}/"
              f"{s['energy_rms_mha']:7.2f}/{s['energy_rms_after_element_offsets_mha']:6.2f} "
              f"S1={s['s1_rms_mev'] or float('nan'):6.1f} S2={s['s2_rms_mev'] or float('nan'):6.1f}")


if __name__ == "__main__":
    main()
