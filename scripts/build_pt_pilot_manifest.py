#!/usr/bin/env python3
"""Teacher-bank manifest of the proton-transfer pilot from the model geometry runs (scripts/espt_methyl_salicylate.py
--stages minima scan scan0 per molecule of data/manifests/pt_pilot/index.json).

Frames per molecule: S0 minimum, S1-relaxed minimum (enol*), the S1- and S0-relaxed constrained scans along
d = r(X-H) - r(H...Y), and --rattles thermal-like random displacements of the S0 minimum (Gaussian, sigma 0.04 A
heavy / 0.08 A H).  Whole molecules are held out for validation (--validation).  Writes the
generate_qm9_wb97xd_bank.py manifest (schema qm9-wb97xd-def2svpd-selection-v1; molecular_identity is
"<smiles>#<frame>", unique per row) and split.json for train_qm9_cs.py (QM9_EXTRA_ROOT).

Usage: build_pt_pilot_manifest.py --index data/manifests/pt_pilot/index.json --geometry-dir DIR --output-dir ROOT
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

VALIDATION = ("hydroxychalcone", "hbi", "aminophenylbenzoxazole", "tropolone", "o_vanillin", "hydroxypicolinic_acid")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--geometry-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--rattles", type=int, default=2)
    p.add_argument("--validation", nargs="*", default=list(VALIDATION))
    p.add_argument("--seed", type=int, default=20261011)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    records, split, missing = [], dict(train=[], validation=[]), []
    for entry in json.loads(a.index.read_text()):
        name, smiles = entry["name"], entry["smiles"]
        path = a.geometry_dir / f"{name}.json"
        if not path.exists():
            missing.append(name)
            continue
        run = json.loads(path.read_text())
        m, numbers = run.get("model", {}), run["numbers"]
        frames = []
        for key, tag in (("s0_min", "s0min"), ("s1_relaxed", "s1min")):
            if key in m:
                frames.append((tag, m[key]["positions"]))
        for key, tag in (("scan", "s1scan"), ("scan_s0", "s0scan")):
            for row in m.get(key, []):
                frames.append((f"{tag}_d{row['d']:+.1f}", row["positions"]))
        if "s0_min" in m:
            x0 = np.asarray(m["s0_min"]["positions"])
            sigma = np.where(np.asarray(numbers) == 1, 0.08, 0.04)[:, None]
            for k in range(a.rattles):
                frames.append((f"rattle{k}", (x0 + sigma * rng.standard_normal(x0.shape)).tolist()))
        which = "validation" if name in a.validation else "train"
        for tag, x in frames:
            cid = f"pt_{name}_{tag}"
            x = np.round(np.asarray(x, dtype=float), 8)
            records.append(dict(config_id=cid, numbers=numbers, positions_ang=x.tolist(), smiles=smiles,
                                molecular_identity=f"{smiles}#{tag}", charge=0, spin=0, split=which,
                                n_heavy=int(sum(z > 1 for z in numbers)),
                                source_xyz_sha256=hashlib.sha256(x.tobytes()).hexdigest()))
            split[which].append(cid)
    counts = {s: len(v) for s, v in split.items()}
    counts["test"] = 0
    manifest = dict(schema="qm9-wb97xd-def2svpd-selection-v1", seed=a.seed,
                    source_url="model geometries (qualify/organics proton-transfer pilot)",
                    geometry_scope="S0/S1 minima, S0- and S1-relaxed constrained proton-transfer scans, rattles",
                    split_counts=counts, records=records)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / "manifest.json").write_text(json.dumps(manifest))
    (a.output_dir / "split.json").write_text(json.dumps(split))
    print(json.dumps(dict(frames=len(records), **counts, missing=missing)))


if __name__ == "__main__":
    main()
