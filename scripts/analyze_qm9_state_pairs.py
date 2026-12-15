#!/usr/bin/env python3
"""Near-degenerate excited states of the QM9 test set: individual-state forces against the pair-averaged force.

Input: scripts/compare_qm9_excited_forces.py outputs with ``--states 1 2 3`` (rows with ``pairs``). For consecutive
states (k, k+1) whose teacher roots are closer than a gap bin's upper edge, each state's force error is split into
the error of the pair-averaged force (F_k + F_k+1) / 2, which is the trace of the two-state block and does not depend
on how the two states mix, and the error of the half difference (F_k+1 - F_k) / 2, which does: near an avoided
crossing it is half the gradient of the gap, which a small error in the gap or the coupling rotates.

Output (``--output``): per gap bin and pair, pooled RMSEs of the individual states, the pair average and the half
difference; the S2 force RMSE with and without the near-degenerate states; and the per-molecule rows.

Clusters (``--forces``: the --save-forces directories, later ones overriding earlier ones per molecule): consecutive
teacher roots closer than ``--cluster-gap`` form a cluster; for S1 and S2 the total-force error of the state is set
against that of its cluster's average force (the trace of the cluster block over its size). A cluster that reaches
beyond the computed states is reported as incomplete.

Usage: analyze_qm9_state_pairs.py model_h0.json model_h1.json [model_s5.json] --forces forces_h0 forces_h1 [forces_s5]
           --output qm9_test100_state_pairs.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BINS = ((0.0, 0.1), (0.1, 0.2), (0.2, np.inf))


HA_MEV_A = 1000.0 * 27.211386245988 / 0.529177210903


def clusters(rows, dirs, gap):
    """Per molecule and for S1 / S2: the state's cluster (consecutive teacher roots within ``gap``), its total-force
    RMSE and that of the cluster-averaged force; pooled over isolated states and over clustered ones."""
    files = {}
    for d in dirs:
        for f in sorted(Path(d).glob("*.npz")):
            files[f.stem] = f
    per, pooled = [], {}
    for r in rows:
        if r["config_id"] not in files:
            continue
        z = np.load(files[r["config_id"]])
        have = [int(s) for s in z["states"]]
        t = np.asarray(z["teacher_roots_ev"])
        ground = z["model_ground"] - z["teacher_ground"]
        err = {s: ground + z[f"model_excitation_s{s}"] - z[f"teacher_excitation_s{s}"] for s in have}
        for state in (1, 2):
            lo = hi = state
            while lo > 1 and t[lo - 1] - t[lo - 2] < gap:
                lo -= 1
            while hi < len(t) and t[hi] - t[hi - 1] < gap:
                hi += 1
            members = list(range(lo, hi + 1))
            complete = all(m in have for m in members) and hi < len(t)
            entry = dict(config_id=r["config_id"], state=state, cluster=members, complete=bool(complete),
                         gaps_ev=np.round(np.diff(t), 3).tolist(),
                         state_rmse=float(np.sqrt(np.mean(err[state] ** 2)) * HA_MEV_A),
                         sq_state=float(np.sum(err[state] ** 2) * HA_MEV_A ** 2), count=int(err[state].size))
            if complete and len(members) > 1:
                avg = sum(err[m] for m in members) / len(members)
                entry.update(average_rmse=float(np.sqrt(np.mean(avg ** 2)) * HA_MEV_A),
                             sq_average=float(np.sum(avg ** 2) * HA_MEV_A ** 2))
            per.append(entry)
    for state in (1, 2):
        sub = [e for e in per if e["state"] == state]
        iso = [e for e in sub if len(e["cluster"]) == 1 and e["complete"]]
        clu = [e for e in sub if len(e["cluster"]) > 1 and e["complete"]]
        rm = lambda es, key: float(np.sqrt(sum(e[key] for e in es) / sum(e["count"] for e in es))) if es else None  # noqa: E731
        pooled[f"S{state}"] = dict(isolated=dict(molecules=len(iso), rmse=rm(iso, "sq_state")),
                                   clustered=dict(molecules=len(clu), state_rmse=rm(clu, "sq_state"),
                                                  cluster_average_rmse=rm(clu, "sq_average")),
                                   incomplete=[e["config_id"] for e in sub if not e["complete"]])
    return dict(gap_ev=gap, pooled=pooled, rows=per)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--forces", type=Path, nargs="*", default=[])
    p.add_argument("--cluster-gap", type=float, default=0.2)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    by_id = {}
    for f in a.inputs:                       # later inputs (more states) override earlier ones per molecule
        for r in json.loads(f.read_text())["rows"]:
            by_id[r["config_id"]] = r
    rows = list(by_id.values())
    out = dict(molecules=len(rows), bins=[list(b) for b in BINS], pairs={}, states={}, rows=[])

    def pooled(entries, key):
        n = sum(e["count"] for e in entries)
        return float(np.sqrt(sum(e[key] for e in entries) / n)) if n else None

    for pair in ("12", "23"):
        k, k1 = pair[0], pair[1]
        for lo, hi in BINS:
            sel = [r for r in rows if pair in r.get("pairs", {}) and lo <= r["pairs"][pair]["teacher_gap_ev"] < hi]
            if not sel:
                continue
            pe = [r["pairs"][pair] for r in sel]
            out["pairs"][f"{pair}_{lo:g}_{hi:g}"] = dict(
                molecules=len(sel),
                state_lower_rmse=pooled([r["states"][k] for r in sel], "sq_exc"),
                state_upper_rmse=pooled([r["states"][k1] for r in sel], "sq_exc"),
                average_rmse=0.5 * pooled(pe, "sq_sum"),
                half_difference_rmse=pooled(pe, "sq_half_diff"),
                teacher_half_difference_scale=float(np.sqrt(np.mean(
                    [e["teacher_half_difference_scale_mev_per_ang"] ** 2 for e in pe]))),
                gap_error_rms_ev=float(np.sqrt(np.mean([(e["model_gap_ev"] - e["teacher_gap_ev"]) ** 2 for e in pe]))))
    # S2 total-force RMSE by the distance of its teacher root from both neighbours
    for lo in (0.1, 0.2):
        sel = [r for r in rows if min(abs(r["teacher_roots_ev"][1] - r["teacher_roots_ev"][j]) for j in (0, 2)) >= lo]
        out["states"][f"S2_total_gap_ge_{lo:g}"] = dict(molecules=len(sel),
                                                        rmse=pooled([r["states"]["2"] for r in sel], "sq_tot"))
        sel = [r for r in rows if r["teacher_roots_ev"][1] - r["teacher_roots_ev"][0] >= lo]
        out["states"][f"S1_total_gap_ge_{lo:g}"] = dict(molecules=len(sel),
                                                        rmse=pooled([r["states"]["1"] for r in sel], "sq_tot"))
    for r in rows:
        t, m = r["teacher_roots_ev"], r["model_roots_ev"]
        out["rows"].append(dict(
            config_id=r["config_id"], atoms=r["atoms"], teacher_roots_ev=t[:4], model_roots_ev=m[:4],
            excitation_rmse={s: r["states"][s]["excitation_force_rmse_mev_per_ang"] for s in r["states"]},
            total_rmse={s: r["states"][s]["total_force_rmse_mev_per_ang"] for s in r["states"]},
            pairs={k: {q: v[q] for q in ("teacher_gap_ev", "model_gap_ev", "sum_force_rmse_mev_per_ang",
                                         "half_difference_force_rmse_mev_per_ang",
                                         "teacher_half_difference_scale_mev_per_ang")}
                   for k, v in r.get("pairs", {}).items()}))
    if a.forces:
        out["clusters"] = clusters(rows, a.forces, a.cluster_gap)
    a.output.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    worst = sorted(out["rows"], key=lambda q: -q["excitation_rmse"].get("2", 0))[:6]
    for q in worst:
        print(q["config_id"], {k: round(v, 1) for k, v in q["excitation_rmse"].items()},
              {k: {kk: round(vv, 3 if "gap" in kk else 1) for kk, vv in v.items()} for k, v in q["pairs"].items()})


if __name__ == "__main__":
    main()
