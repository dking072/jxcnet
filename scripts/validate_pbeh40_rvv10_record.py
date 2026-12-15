#!/usr/bin/env python3
"""Deep per-record audit of a PBEh(40)-rVV10 periodic record (CPU, NumPy).

Checks algebraic closure of the stored payload: electron count, idempotency,
orbital orthonormality, Fock reassembly from the component operators, energy
closure, force closure, operator/energy consistency (E_H = Tr(PJ)/2,
E_x = Tr(P V_x)/2, E_core = Tr(P h)), symmetric operators and the stored
convergence/translation diagnostics.  Exit status 0 = valid, 2 = invalid.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

OPERATORS = ("hcore", "coulomb", "v_semilocal_ao", "v_exact_exchange_weighted_ao", "v_rvv10_ao")
FORCES = ("force_core_fixed_p_ha_per_bohr", "force_hartree_fixed_p_ha_per_bohr",
          "force_semilocal_fixed_p_ha_per_bohr", "force_exchange_weighted_fixed_p_ha_per_bohr",
          "force_rvv10_fixed_p_ha_per_bohr", "force_nuclear_ha_per_bohr", "force_pulay_ha_per_bohr")
ENERGIES = ("energy_one_electron_ha", "energy_hartree_ha", "energy_semilocal_xc_ha",
            "energy_exact_exchange_weighted_ha", "energy_rvv10_ha", "energy_nuclear_repulsion_ha")


def audit(path: Path, net_force_limit: float = 2e-3, fock_ov_limit: float = 1e-6):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["metadata_json"]))
    p, s = z["density_matrix"], z["overlap"]
    nelec = int(round(float(np.sum(z["mo_occ"]))))
    c, occ = z["mo_coeff"], z["mo_occ"]
    co = c[:, occ > 0]
    fock = z["fock_matrix"]
    r = {}
    r["finite"] = bool(all(np.isfinite(z[k]).all() for k in z.files if z[k].dtype.kind == "f"))
    r["electrons"] = float(np.vdot(p, s))
    r["electron_error"] = abs(r["electrons"] - nelec)
    r["idempotency_max"] = float(np.abs(p @ s @ p - 2.0 * p).max())
    r["orthonormality_max"] = float(np.abs(c.T @ s @ c - np.eye(c.shape[1])).max())
    r["density_from_orbitals_max"] = float(np.abs(2.0 * co @ co.T - p).max())
    assembled = sum(z[k] for k in OPERATORS)
    r["fock_reassembly_max"] = float(np.abs(assembled - fock).max())
    r["operator_asymmetry_max"] = float(max(np.abs(z[k] - z[k].T).max() for k in OPERATORS))
    cv = c[:, occ == 0]
    r["fock_ov_max"] = float(np.abs(co.T @ fock @ cv).max())
    r["fock_eig_residual_occ_max"] = float(np.abs(fock @ co - s @ co * z["mo_energy"][occ > 0]).max())
    e_sum = float(sum(float(z[k]) for k in ENERGIES))
    r["energy_closure"] = e_sum - float(z["energy_total_ha"])
    r["one_electron_vs_trace"] = float(z["energy_one_electron_ha"]) - float(np.vdot(p, z["hcore"]))
    r["hartree_vs_trace"] = float(z["energy_hartree_ha"]) - 0.5 * float(np.vdot(p, z["coulomb"]))
    r["exchange_vs_trace"] = float(z["energy_exact_exchange_weighted_ha"]) - 0.5 * float(
        np.vdot(p, z["v_exact_exchange_weighted_ao"]))
    f_sum = sum(z[k] for k in FORCES)
    r["force_closure_max"] = float(np.abs(f_sum - z["forces_total_ha_per_bohr"]).max())
    r["net_force_max"] = float(np.abs(z["forces_total_ha_per_bohr"].sum(0)).max())
    r["homo_lumo_gap_ev"] = float((z["mo_energy"][occ == 0].min() - z["mo_energy"][occ > 0].max()) * 27.211386245988)
    checks = {
        "finite": r["finite"],
        "electrons": r["electron_error"] < 1e-6,
        "idempotent": r["idempotency_max"] < 1e-6,
        "orthonormal": r["orthonormality_max"] < 1e-8,
        "density_orbitals": r["density_from_orbitals_max"] < 1e-8,
        "fock_reassembly": r["fock_reassembly_max"] < 1e-9,
        "symmetric": r["operator_asymmetry_max"] < 1e-9,
        "stationary": r["fock_ov_max"] < fock_ov_limit,
        "energy_closure": abs(r["energy_closure"]) < 1e-7,
        "traces": max(abs(r["one_electron_vs_trace"]), abs(r["hartree_vs_trace"]), abs(r["exchange_vs_trace"])) < 1e-7,
        "force_closure": r["force_closure_max"] < 1e-9,
        "net_force": r["net_force_max"] < net_force_limit,
        "positive_gap": r["homo_lumo_gap_ev"] > 0.0,
        "method": meta.get("method_id", "").startswith("PBEh40-rVV10"),
    }
    return {"record": str(path), "valid": bool(all(checks.values())), "checks": checks, "values": r,
            "method_id": meta.get("method_id")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path, nargs="+")
    p.add_argument("--net-force-limit", type=float, default=2e-3)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    reports = [audit(r, a.net_force_limit) for r in a.records]
    for rep in reports:
        print(json.dumps(rep, default=float))
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(reports if len(reports) > 1 else reports[0], indent=1, default=float))
    sys.exit(0 if all(r["valid"] for r in reports) else 2)


if __name__ == "__main__":
    main()
