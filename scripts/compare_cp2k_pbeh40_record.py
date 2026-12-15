#!/usr/bin/env python3
"""Compare a PBEh(40)-rVV10 record with a CP2K single point at the same geometry.

Parses the CP2K energy breakdown (XC, HFX, dispersion, total) and ``ATOMIC FORCES`` and
reports energy and force differences (meV/Angstrom) against the record.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

CONV = 27211.386245988 / 0.529177210903  # Ha/bohr -> meV/A


def parse_cp2k(path: Path, natm: int):
    txt = path.read_text().splitlines()
    out = {}
    keys = {"Exchange-correlation energy:": "xc", "Hartree-Fock Exchange energy:": "hfx",
            "Dispersion energy:": "rvv10", "Total energy:": "total_scf"}
    for line in txt:
        for k, name in keys.items():
            if line.strip().startswith(k):
                out[name] = float(line.split()[-1])
        if "ENERGY| Total FORCE_EVAL" in line:
            out["total"] = float(line.split()[-1])
        m = re.search(r"SCF run converged in\s+(\d+) steps", line)
        if m:
            out["scf_steps"] = int(m.group(1))
    idx = [k for k, line in enumerate(txt) if "ATOMIC FORCES in [a.u.]" in line][-1]
    out["forces"] = np.array([[float(x) for x in line.split()[3:6]] for line in txt[idx + 3: idx + 3 + natm]])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", type=Path, required=True)
    p.add_argument("--cp2k", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    z = np.load(a.record)
    natm = z["atomic_numbers"].size
    numbers = z["atomic_numbers"]
    fo = z["forces_total_ha_per_bohr"]
    rows = []
    for path in a.cp2k:
        c = parse_cp2k(path, natm)
        d = fo - c["forces"]
        rows.append({
            "cp2k": str(path), "scf_steps": c.get("scf_steps"),
            "total_ours_minus_cp2k_ha": float(z["energy_total_ha"]) - c["total"],
            "xc_ours_minus_cp2k_ha": float(z["energy_semilocal_xc_ha"]) - c["xc"],
            "hfx_ours_minus_cp2k_ha": float(z["energy_exact_exchange_weighted_ha"]) - c["hfx"],
            "rvv10_ours_minus_cp2k_ha": float(z["energy_rvv10_ha"]) - c["rvv10"],
            "force_rms_diff_mev_ang": float(np.sqrt((d ** 2).mean()) * CONV),
            "force_max_diff_mev_ang": float(np.abs(d).max() * CONV),
            "force_rms_diff_O_mev_ang": float(np.sqrt((d[numbers == 8] ** 2).mean()) * CONV),
            "force_rms_diff_H_mev_ang": float(np.sqrt((d[numbers == 1] ** 2).mean()) * CONV),
            "force_rms_ours_mev_ang": float(np.sqrt((fo ** 2).mean()) * CONV),
            "net_force_ours_mev_ang": float(np.abs(fo.sum(0)).max() * CONV),
            "net_force_cp2k_mev_ang": float(np.abs(c["forces"].sum(0)).max() * CONV),
        })
        print(json.dumps(rows[-1]), flush=True)
    if a.output:
        a.output.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
