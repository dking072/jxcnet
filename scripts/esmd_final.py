#!/usr/bin/env python3
"""Test 6 final file (format of test-suite/06_hydrated_electron/final_mechanism_c2oo_20261027.json) from
the output of scripts/hydrated_electron_esmd_analysis.py (--si-dir and --esmd-dir, --crossing mark):

- model_summary / reference_summary: the analysis summaries (without the H-O-H3O+ histogram);
- paired: the per-trajectory rows of every finished model trajectory and, on the ids classified in both (crossed in
  both), the mechanism agreement, the discordant counts, the exact two-sided McNemar p (binomial, p = 1/2) and the
  HAT / cavity / via-H3O / PCET shares of each side.

Usage: python scripts/esmd_final.py ANALYSIS.json --note "..." --output FINAL.json
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("analysis", type=Path)
    p.add_argument("--note", default="")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    d = json.loads(a.analysis.read_text())
    strip = lambda s: {k: v for k, v in s.items() if k != "ho_h3o"}          # noqa: E731
    rows = d["paired"]["rows"]
    both = [r for r in rows if r["model"][0] and r["reference"][0]]
    n = len(both)
    hat = lambda side, sub=None: sum(1 for r in both if r[side][0] == "HAT" and (sub is None or (        # noqa: E731
        r[side][1] == "cavity" if sub == "cavity" else r[side][1] != "cavity"))) / n
    b = sum(1 for r in both if r["model"][0] == "HAT" and r["reference"][0] == "PCET")
    c = sum(1 for r in both if r["model"][0] == "PCET" and r["reference"][0] == "HAT")
    paired = dict(n_both_crossed=n,
                  mechanism_agreement=round(sum(r["model"][0] == r["reference"][0] for r in both) / n, 3),
                  discordant_model_hat_reference_pcet=b, discordant_model_pcet_reference_hat=c,
                  mcnemar_exact_p=round(mcnemar_exact(b, c), 3),
                  model_hat=round(hat("model"), 3), model_hat_cavity=round(hat("model", "cavity"), 3),
                  model_hat_h3o=round(hat("model", "h3o"), 3), model_pcet=round(1 - hat("model"), 3),
                  reference_hat=round(hat("reference"), 3), reference_hat_cavity=round(hat("reference", "cavity"), 3),
                  reference_hat_h3o=round(hat("reference", "h3o"), 3), reference_pcet=round(1 - hat("reference"), 3),
                  rows=rows)
    out = dict(note=a.note, model_summary=strip(d["model"]["summary"]),
               reference_summary=strip(d["reference"]["summary"]), paired=paired)
    if "vertical" in d:
        out["vertical"] = d["vertical"]
    a.output.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in paired.items() if k != "rows"}))


if __name__ == "__main__":
    main()
