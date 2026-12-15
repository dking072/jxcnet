"""Lowest-triplet errors of the tmQM validation complexes before and after the fine-tune of the Coulomb grid, with
the re-solved reference roots of the complexes whose labels lack their lowest root.

    python -m scripts.summarize_tm_validation_triplets BEFORE AFTER RESOLVED --output OUT

BEFORE and AFTER are validation records of scripts/tm_eval_tda.py, RESOLVED the record of
scripts/resolve_tm_reference_triplets.py.  A complex is unstable when the lowest triplet root of the reference is
negative (the re-solved root where there is one, the root of the label otherwise).
"""
import argparse
import json

import numpy as np


def load(path):
    rows = json.load(open(path))
    rows = rows if isinstance(rows, list) else rows["rows"]
    return {r["code"]: r for r in rows if "error" not in r}


def stats(errors):
    e = np.abs(np.asarray(errors))
    return dict(n=int(len(e)), mae=float(e.mean()), median=float(np.median(e)), max=float(e.max()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("resolved")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    resolved = {code: rec["roots12"]["ev"][0] for code, rec in json.load(open(a.resolved)).items()
                if isinstance(rec, dict)}
    out = dict(resolved_reference_t1_ev=resolved, relabelled=[], unstable=[])
    runs = dict(before=load(a.before), after=load(a.after))
    reference = {}
    for code, row in runs["after"].items():
        stored = row["teacher_triplets_ev"][0]
        reference[code] = resolved.get(code, stored)
        if code in resolved and abs(resolved[code] - stored) > 1e-3:
            out["relabelled"].append(dict(code=code, label_t1_ev=stored, resolved_t1_ev=resolved[code]))
    out["unstable"] = sorted(code for code, t1 in reference.items() if t1 < 0.0)
    for name, rows in runs.items():
        error = {code: rows[code]["model_triplets_ev"][0] - reference[code] for code in reference}
        out[name] = dict(stable=stats([e for c, e in error.items() if reference[c] >= 0.0]),
                         unstable=stats([e for c, e in error.items() if reference[c] < 0.0]),
                         all=stats(list(error.values())),
                         unstable_errors_ev={c: error[c] for c in out["unstable"]})
    json.dump(out, open(a.output, "w"), indent=1)
    for name in runs:
        print(name, {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in out[name].items()
                     if k != "unstable_errors_ev"})


if __name__ == "__main__":
    main()
