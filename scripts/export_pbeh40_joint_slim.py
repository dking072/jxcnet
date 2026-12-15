#!/usr/bin/env python3
"""Slim copies of exact PBEh(40)-rVV10 W64 records for the joint trainer (scripts/train_w64_joint_grid.py), for
transfer to machines without the record bank: only the arrays its two loaders read
(train_w64_xc_tiled.component_record_tensors, train_w64_exchange_grid.load_frame).

Kept in FP64: energies, forces, the semilocal operator v_semilocal_ao and the occupied exchange columns
v_exact_exchange_weighted_occ = V_x C_occ (C_occ = mo_coeff[:, mo_occ > 0] in FP64, as load_frame forms it from a full
record).  FP32: density_matrix, mo_coeff, occupied_coeff (the model and its target are projected with the same
coefficients; the density's FP32 rounding moves the semilocal operator by ~1e-4 mHa).  ~39 MB per W64 record (173 MB
in full).

Usage: export_pbeh40_joint_slim.py --records DIR --output DIR [--exclude NAMES.txt]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

COPY64 = ("atomic_numbers", "positions_angstrom", "cell_angstrom", "cell_bohr", "basis_id", "mo_occ",
          "energy_semilocal_xc_ha", "v_semilocal_ao", "force_semilocal_fixed_p_ha_per_bohr",
          "energy_exact_exchange_weighted_ha", "force_exchange_weighted_fixed_p_ha_per_bohr")
COPY32 = ("density_matrix", "mo_coeff", "occupied_coeff")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--exclude", type=Path, default=None)
    a = p.parse_args()
    excluded = set()
    if a.exclude is not None:
        excluded = {line.strip().removesuffix(".npz") for line in a.exclude.read_text().splitlines() if line.strip()}
    files = sorted({f.resolve() for f in a.records.rglob("*.npz") if not f.name.endswith(".tmp.npz")})
    done = 0
    for f in files:
        if f.stem in excluded:
            continue
        out = a.output / f.parent.name / f.name
        if out.exists():
            continue
        with np.load(f) as z:
            row = {k: np.asarray(z[k]) for k in COPY64}
            row.update({k: np.asarray(z[k]).astype(np.float32) for k in COPY32})
            coeff = np.asarray(z["mo_coeff"])
            row["v_exact_exchange_weighted_occ"] = np.asarray(z["v_exact_exchange_weighted_ao"]) @ coeff[:, row["mo_occ"] > 0]
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, **row)
        os.replace(tmp, out)
        done += 1
        print(f"{done} {out}", flush=True)
    print(f"exported {done} records to {a.output}", flush=True)


if __name__ == "__main__":
    main()
