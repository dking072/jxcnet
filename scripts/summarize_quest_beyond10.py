"""States outside the 10 teacher roots of the singlet benchmark, re-assigned with 40 roots: model vs teacher vs TBE.

Usage: summarize_quest_beyond10.py <10-root singlet assignment.json> <40-root assignment.json ...>
"""
import json, sys
import numpy as np
old_path, *new_paths = sys.argv[1:]
old = {m["id"]: m for m in json.load(open(old_path))}
rows = []
for path in new_paths:
    for m in json.load(open(path)):
        prev = {(s["state"], round(s["tbe"], 3)): s for s in old[m["id"]]["states"]}
        for s in m["states"]:
            p = prev.get((s["state"], round(s["tbe"], 3)))
            if p is None or p["status"] != "outside":
                continue
            rows.append(dict(id=m["id"], state=s["state"], nature=s["nature"], tbe=s["tbe"], status=s["status"],
                             teacher=s.get("teacher_ev"), model=s.get("model_ev"), overlap=s.get("model_overlap") or 0,
                             root=s.get("teacher_roots"), heavy=m["heavy_atoms"]))
def st(e):
    e = np.asarray(e, float)
    return "n=%d MSE %+.3f MAE %.3f RMSE %.3f max %.2f" % (len(e), e.mean(), np.abs(e).mean(), np.sqrt((e ** 2).mean()), np.abs(e).max()) if len(e) else "n=0"
print("previously outside:", len(rows), "now:", {k: sum(r["status"] == k for r in rows) for k in set(r["status"] for r in rows)})
a = [r for r in rows if r["status"] == "assigned"]
m = [r for r in a if r["model"] is not None and r["overlap"] >= 0.5]
for label, sel in (("all", lambda r: True), ("valence", lambda r: r["nature"] == "V"), ("Rydberg", lambda r: r["nature"] == "R")):
    aa = [r for r in a if sel(r)]; mm = [r for r in m if sel(r)]
    print(f"{label:8s} teacher-TBE {st([r['teacher'] - r['tbe'] for r in aa])} | model-teacher {st([r['model'] - r['teacher'] for r in mm])} | model-TBE {st([r['model'] - r['tbe'] for r in mm])}")
print("unmatched model:", [(r["id"], r["state"], round(r["overlap"], 2)) for r in a if r not in m])
print("still outside:", [(r["id"], r["state"]) for r in rows if r["status"] != "assigned"])
print("teacher root indices of the newly assigned:", sorted(r["root"] if not isinstance(r["root"], list) else max(r["root"]) for r in a))
for r in sorted(m, key=lambda r: abs(r["model"] - r["teacher"]))[-6:]:
    print("  largest", r["id"], r["state"], r["nature"], "teacher %.2f model %.2f TBE %.2f" % (r["teacher"], r["model"], r["tbe"]))
