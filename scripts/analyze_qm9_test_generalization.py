#!/usr/bin/env python3
"""QM9 test-set error distributions, bootstrap intervals and the scaffold-novel subset (control E1).

Evaluation only, from saved results:
- ground: per-molecule force RMSE / OV block / gap / dipole errors (check_qm9_cs_linear_runtime output, a list of
  {config_id, atoms, linear: {...}});
- excited: per-molecule S1 / S2 total-force RMSE and root errors (compare_qm9_excited_forces output);
- the split manifests, for SMILES.

Scaffolds are Bemis-Murcko frameworks (ring systems + linkers) from the 3D connectivity, element-labelled and generic
(all atoms C); bond orders are ignored. A test molecule is
scaffold-novel when its scaffold occurs in none of the training molecules. The training set used for the comparison
is the 2092-molecule baseline plus the full 8000-molecule extension pool (a superset of the 4683 extension molecules
actually labelled), so "novel" is conservative. With --train-ids (a JSON list of config ids) the comparison uses those
molecules instead: the scaffolds the model was trained on. Acyclic molecules (empty scaffold) form their own group.

Intervals: 95% percentile bootstrap over molecules (10,000 resamples); the RMSE pools squared errors over atoms
(sum of per-molecule squared sums / sum of counts), as the qualification tables do.

Usage: python scripts/analyze_qm9_test_generalization.py --ground G.json --excited E.json --output out.json
           [--train-ids data/manifests/qm9_m1_train1314.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SPLIT = Path("data/manifests/qm9_wb97xd_def2svpd_c1_2092_100_100_20260927.json")
SOURCE = Path("data/manifests/qm9_wb97xd_def2svpd_3000_20260925.json")
EXTENSION = Path("data/manifests/qm9_wb97xd_def2svpd_c1_extra8000_20261004.json")


COVALENT = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57}


def scaffolds(numbers, positions):
    """(element scaffold, generic scaffold) canonical SMILES of the Bemis-Murcko framework (ring systems + linkers)
    from the 3D connectivity (bond if d < 1.15 (r_i + r_j)); bond orders are ignored, so the "exact" scaffold is the
    element-labelled framework graph and the generic one has every atom as C. QM9 SMILES are not used because some
    do not sanitize in RDKit."""
    from rdkit import Chem
    z = np.asarray(numbers); x = np.asarray(positions)
    heavy = np.flatnonzero(z > 1)
    r = np.array([COVALENT[int(q)] for q in z])
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    adj = (d < 1.15 * (r[:, None] + r[None])) & ~np.eye(len(z), dtype=bool)
    keep = set(int(i) for i in heavy)
    while True:                                       # strip terminal atoms until only rings and linkers remain
        terminal = [i for i in keep if sum(1 for j in keep if adj[i, j]) <= 1]
        if not terminal:
            break
        keep -= set(terminal)
    if not keep:
        return "", ""
    out = []
    for generic in (False, True):
        m = Chem.RWMol()
        index = {}
        for i in sorted(keep):
            atom = Chem.Atom(6 if generic else int(z[i]))
            atom.SetNoImplicit(True)
            index[i] = m.AddAtom(atom)
        for i in keep:
            for j in keep:
                if i < j and adj[i, j]:
                    m.AddBond(index[i], index[j], Chem.BondType.SINGLE)
        mol = m.GetMol()
        mol.UpdatePropertyCache(strict=False)
        out.append(Chem.MolToSmiles(mol))
    return out[0], out[1]


def pooled_rmse(sq, n, idx):
    return float(np.sqrt(sq[idx].sum() / n[idx].sum()))


def bootstrap(sq, n, rng, reps=10000):
    m = len(sq)
    if m == 0:
        return None
    draws = rng.integers(0, m, size=(reps, m))
    vals = np.sqrt(sq[draws].sum(1) / n[draws].sum(1))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def summarize(ids, sq, n, per, rng):
    if not len(ids):
        return dict(n=0)
    idx = np.arange(len(ids))
    return dict(n=int(len(ids)), rmse=pooled_rmse(sq, n, idx), ci95=bootstrap(sq, n, rng),
                median=float(np.median(per)), p90=float(np.percentile(per, 90)), max=float(per.max()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ground", type=Path, required=True)
    p.add_argument("--excited", type=Path, required=True)
    p.add_argument("--degenerate-gap-ev", type=float, default=0.1)
    p.add_argument("--train-ids", type=Path, default=None,
                   help="JSON list of the training molecules' config ids (default: the whole training pool)")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rng = np.random.default_rng(20261012)

    records = {r["config_id"]: r for r in json.loads(SOURCE.read_text())["records"]}
    records.update({r["config_id"]: r for r in json.loads(EXTENSION.read_text())["records"]})
    smiles = {cid: r["smiles"] for cid, r in records.items()}
    split = json.loads(SPLIT.read_text())["selected_ids"]
    train = list(split["train"]) + [r["config_id"] for r in json.loads(EXTENSION.read_text())["records"]]
    if a.train_ids is not None:
        train = list(json.loads(a.train_ids.read_text()))
    train_exact, train_generic = set(), set()
    for cid in train:
        e, g = scaffolds(records[cid]["numbers"], records[cid]["positions_ang"])
        train_exact.add(e); train_generic.add(g)

    ground = {r["config_id"]: r for r in json.loads(a.ground.read_text())}
    excited = {r["config_id"]: r for r in json.loads(a.excited.read_text())["rows"]}
    test = list(split["test"])
    groups = {}
    rows = []
    for cid in test:
        e, g = scaffolds(records[cid]["numbers"], records[cid]["positions_ang"])
        group = "acyclic" if not e else ("novel generic scaffold" if g not in train_generic else
                                         ("novel exact scaffold" if e not in train_exact else "seen scaffold"))
        groups[cid] = group
        gl = ground[cid]["linear"]
        row = dict(config_id=cid, smiles=smiles[cid], atoms=ground[cid]["atoms"], scaffold=e, group=group,
                   s0_rmse=gl["force_rmse_mev_per_ang"], s0_sq=gl["force_sq_sum"], s0_n=gl["force_count"],
                   ov_mha=gl["ov_mha"], homo_ev=gl["homo_error_ev"], lumo_ev=gl["lumo_error_ev"],
                   dipole_d=gl["dipole_error_debye"])
        ex = excited.get(cid)
        if ex:
            t = np.asarray(ex["teacher_roots_ev"])
            for s in ("1", "2"):
                st = ex["states"][s]
                i = int(s) - 1
                gap = float(np.abs(np.delete(t, i) - t[i]).min())
                row[f"s{s}_gap_ev"] = gap
                row[f"s{s}_root_err_ev"] = st["root_error_ev"]
                row[f"s{s}_rmse"] = st["total_force_rmse_mev_per_ang"]
                row[f"s{s}_sq"] = st["sq_tot"]
                row[f"s{s}_n"] = st["count"]
        rows.append(row)

    out: dict = dict(training_scaffolds=dict(exact=len(train_exact), generic=len(train_generic)),
               group_counts={k: sum(1 for r in rows if r["group"] == k) for k in sorted(set(groups.values()))},
               summary={}, worst={}, rows=rows)

    def block(sel, key, gap_key=None, min_gap=None):
        rr = [r for r in sel if key + "_sq" in r and (gap_key is None or r[gap_key] >= min_gap)]
        sq = np.array([r[key + "_sq"] for r in rr]); n = np.array([r[key + "_n"] for r in rr])
        per = np.array([r[key + "_rmse"] for r in rr])
        return summarize([r["config_id"] for r in rr], sq, n, per, rng)

    sets = {"all": rows, "seen scaffold": [r for r in rows if r["group"] == "seen scaffold"],
            "novel scaffold (exact or generic)": [r for r in rows if r["group"].startswith("novel")],
            "novel generic scaffold": [r for r in rows if r["group"] == "novel generic scaffold"],
            "acyclic": [r for r in rows if r["group"] == "acyclic"]}
    for name, sel in sets.items():
        out["summary"][name] = dict(
            s0=block(sel, "s0"),
            s1=block(sel, "s1", "s1_gap_ev", a.degenerate_gap_ev),
            s2=block(sel, "s2", "s2_gap_ev", a.degenerate_gap_ev),
            s2_gap_gt_0p2=block(sel, "s2", "s2_gap_ev", 0.2),
            ov_mha_mean=float(np.mean([r["ov_mha"] for r in sel])) if sel else None,
            gap_err_rms_ev=float(np.sqrt(np.mean([(r["lumo_ev"] - r["homo_ev"]) ** 2 for r in sel]))) if sel else None)
    for key in ("s0", "s1", "s2"):
        cand = [r for r in rows if key + "_rmse" in r and (key == "s0" or r[key + "_gap_ev"] >= a.degenerate_gap_ev)]
        cand.sort(key=lambda r: -r[key + "_rmse"])
        out["worst"][key] = [{k: r.get(k) for k in ("config_id", "smiles", "atoms", "group", key + "_rmse",
                                                     key + "_gap_ev", key + "_root_err_ev")} for r in cand[:5]]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(training_scaffolds=out["training_scaffolds"], group_counts=out["group_counts"],
                          summary=out["summary"]), indent=1))
    for key, w in out["worst"].items():
        print(key, json.dumps(w))


if __name__ == "__main__":
    main()
