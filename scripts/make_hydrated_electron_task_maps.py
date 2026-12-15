#!/usr/bin/env python3
"""Task maps (one relative geometry path per line) for the PBEh(40)-rVV10 label arrays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args()
    m = json.loads(a.manifest.read_text())
    recs = m["records"]
    w64 = [r for r in recs if r["id"].startswith("w64_")]
    w16 = [r for r in recs if r["id"].startswith("w16_")]
    pilot, seen = [], set()
    for r in w64:
        if r["class"] not in seen:
            seen.add(r["class"])
            pilot.append(r)
    # Campaign order interleaves classes so that a partial campaign is still balanced.
    by = {}
    for r in w64:
        by.setdefault(r["class"], []).append(r)
    order = []
    while any(by.values()):
        for k in list(by):
            if by[k]:
                order.append(by[k].pop(0))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("w64_pilot", pilot), ("w64_campaign_v1", order), ("w16_all", w16)):
        (a.out_dir / f"{name}.txt").write_text("".join(r["path"] + "\n" for r in rows))
        print(name, len(rows))


if __name__ == "__main__":
    main()
