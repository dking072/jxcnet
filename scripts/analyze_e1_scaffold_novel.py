"""Control E1 part 2: S0 / S1 force RMSE of the scaffold-novel QM9 frames, model against teacher.

Usage: python scripts/analyze_e1_scaffold_novel.py AUDIT.jsonl FRAMES.meta.json [OUT.json]
AUDIT.jsonl: scripts.organics_force_audit run output (model and teacher rows per tag "qm9novel:<id>:S0|S1").
Pooled RMSE over atoms and components (meV/A) with 95% bootstrap intervals over molecules (10,000 resamples, seed 0);
S1 subsets keep the frames whose teacher S1-S2 gap exceeds 0.1 / 0.2 eV, as in part 1.
"""
import json, sys
import numpy as np
HA_BOHR_TO_MEV_ANG = 27.211386245988 * 1000 / 0.529177210903
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
meta = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None
by = {}
for r in rows:
    by.setdefault(r["tag"], {})[r["engine"]] = r
frames = []
for tag, d in by.items():
    if "model" not in d or "teacher" not in d:
        continue
    fm, ft = np.asarray(d["model"]["force_ha_per_bohr"]), np.asarray(d["teacher"]["force_ha_per_bohr"])
    err = (fm - ft) * HA_BOHR_TO_MEV_ANG
    em, et = np.asarray(d["model"]["energies_ha"]), np.asarray(d["teacher"]["energies_ha"])
    xt = (et[1:] - et[0]) * 27.211386
    xm = (em[1:] - em[0]) * 27.211386
    frames.append(dict(tag=tag, mol=tag.split(":")[1], state=tag.split(":")[2], sq=float((err ** 2).sum()),
                       n=err.size, rmse=float(np.sqrt((err ** 2).mean())), gap12=float(xt[1] - xt[0]),
                       dex=(xm[:3] - xt[:3]).tolist()))
rng = np.random.default_rng(0)
def pooled(sel, boot=10000):
    sq = np.array([f["sq"] for f in sel]); n = np.array([f["n"] for f in sel])
    val = np.sqrt(sq.sum() / n.sum())
    idx = rng.integers(0, len(sel), size=(boot, len(sel)))
    b = np.sqrt(sq[idx].sum(1) / n[idx].sum(1))
    return val, np.percentile(b, 2.5), np.percentile(b, 97.5), len(sel)
out = {}
for name, sel in [("S0", [f for f in frames if f["state"] == "S0"]),
                  ("S1 all", [f for f in frames if f["state"] == "S1"]),
                  ("S1 gap>0.1", [f for f in frames if f["state"] == "S1" and f["gap12"] > 0.1]),
                  ("S1 gap>0.2", [f for f in frames if f["state"] == "S1" and f["gap12"] > 0.2])]:
    v, lo, hi, k = pooled(sel)
    out[name] = dict(rmse=v, ci=[lo, hi], n=k)
    print(f"{name:12s} n={k:3d}  {v:6.1f} [{lo:6.1f}, {hi:6.1f}] meV/A")
s1 = sorted([f for f in frames if f["state"] == "S1"], key=lambda f: -f["rmse"])
print("worst S1:", [(f["mol"], round(f["rmse"], 1), round(f["gap12"], 3)) for f in s1[:6]])
s0 = sorted([f for f in frames if f["state"] == "S0"], key=lambda f: -f["rmse"])
print("worst S0:", [(f["mol"], round(f["rmse"], 1)) for f in s0[:4]])
dex = np.array([f["dex"] for f in frames if f["state"] == "S0"])
print("excitation error (S0 frames) MAE / RMS eV, roots 1-3:", np.abs(dex).mean(0).round(3), np.sqrt((dex ** 2).mean(0)).round(3))
out["worst_s1"] = [(f["mol"], f["rmse"], f["gap12"]) for f in s1[:6]]
out["worst_s0"] = [(f["mol"], f["rmse"]) for f in s0[:4]]
out["excitation_mae_ev"] = np.abs(dex).mean(0).tolist()
out["excitation_rms_ev"] = np.sqrt((dex ** 2).mean(0)).tolist()
out["frames"] = frames
if len(sys.argv) > 3:
    json.dump(out, open(sys.argv[3], "w"), indent=1)
