#!/usr/bin/env python3
"""Fixed-density quadrature sweeps for the M2 controls (A1, B1, B2, C1 grid rotations, C6 electron count).

For each exact PBEh(40)-rVV10 W64 record (scripts/generate_periodic_pbeh40_rvv10_record.py; self-consistent exact
density) and each quadrature spec, evaluate one component at the record density and compare with the record's exact
component (or with a reference spec):

* ``--component semilocal``: E_sl, the AO operator (OV block over all virtual MOs of the record) and the fixed-P
  force (grid response included for atom-centred grids) of the integrand (default 0.6 PBE-x + PBE-c; ``--integrand``
  any of scripts.controls_m2_grids.point_functional, e.g. libxc:BLYP).  Reference: the record's
  energy_semilocal_xc_ha / v_semilocal_ao / force_semilocal_fixed_p_ha_per_bohr (GPU4PySCF multigrid), or
  ``--reference NAME`` (a spec of the same run, e.g. a dense standard grid for other integrands).
* ``--component exchange``: the total weighted truncated exchange -(a/4)(2P-P0):K[P0] + E_points[P-P0] with the
  spec's quadrature for the point part (scripts.controls_m2_grids.exchange_fixed_density); reference: the record's
  energy_exact_exchange_weighted_ha / v_exact_exchange_weighted_ao / force_exchange_weighted_fixed_p_ha_per_bohr
  (FFT exchange, 150 Ha mesh).  Spec ``{"family": "none"}`` gives the K0 part alone (no deformation exchange).

Specs (JSON list, ``--specs FILE``), one dict each:
  {"name": ..., "family": "standard", "radi": "treutler", "prune": "none"|"nwchem"|"sg1"|"treutler",
   "rules": {"8": [n_rad, n_ang, drop], "1": [n_rad, n_ang, drop]}}
  {"name": ..., "family": "learned", "checkpoint": PATH|null, "rule": [12, 5, 146], "drops": [3, 1],
   "per_element": null|"mean"|"zero", "per_element_checkpoint": PATH (a trained per-element controller)}
  {"name": ..., "family": "mesh", "n": 161}
Optional keys of every spec: "rotation": "cubic:<k>" | "random:<seed>:<k>" | 3x3 list (angular directions rotated;
standard and learned families).  Records may also be transformed (``--transform cubic:<k>`` applies a cubic-group
operation to the positions, i.e. the physical system; forces are rotated back before comparison).

Output: one JSON line per (record, spec) with errors and the per-atom forces (``--save-forces``) for later analysis.

Usage: controls_m2_fixed_density.py RECORD [RECORD ...] --specs specs.json --component semilocal --output out.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

BOHR_ANG = 0.529177210903
MEV = 27211.386245988 / BOHR_ANG


def rotation_of(value):
    from scripts.controls_m2_grids import cubic_group, random_rotations
    if value is None:
        return None
    if isinstance(value, str):
        kind, *rest = value.split(":")
        if kind == "cubic":
            return cubic_group()[int(rest[0])]
        if kind == "random":
            return random_rotations(int(rest[1]) + 1, seed=int(rest[0]))[int(rest[1])]
        raise ValueError(value)
    return np.asarray(value, dtype=np.float64)


def load_specs(path):
    """Spec list with environment variables expanded in string values (e.g. ${M2_XC}, set in the shell)."""
    import os
    def expand(v):
        return os.path.expandvars(v) if isinstance(v, str) else v
    return [{k: expand(v) for k, v in s.items()} for s in json.loads(Path(path).read_text())]


def build_provider(spec, rec, cell_obj, basis, args, work_dir):
    from scripts.controls_m2_grids import StandardPeriodicGrid, UniformMesh, build_learned
    fam = spec["family"]
    rot = rotation_of(spec.get("rotation"))
    integrand = spec.get("integrand", args.integrand)
    if fam == "standard":
        rules = {int(k): tuple(v) for k, v in spec["rules"].items()}
        return StandardPeriodicGrid(rec["atomic_numbers"], basis, rules=rules, radi=spec.get("radi", "treutler"),
                                    prune=spec.get("prune"), ao_threshold=args.ao_threshold, integrand=integrand,
                                    rotation=rot, becke_dtype=torch.float64 if args.fp64_becke else torch.float32)
    if fam == "learned":
        tiled = build_learned(rec, checkpoint=spec.get("checkpoint"), rule=tuple(spec.get("rule", (12, 5, 146))),
                              drops=tuple(spec.get("drops", (3, 1))), integrand=integrand,
                              architecture_config=args.architecture_config, pseudo=args.pseudo,
                              equiformer_root=args.equiformer_root, work_dir=work_dir, ao_threshold=args.ao_threshold,
                              per_element=spec.get("per_element"), rotation=rot,
                              becke_dtype=torch.float64 if args.fp64_becke else torch.float32)
        if spec.get("per_element_checkpoint"):
            state = torch.load(spec["per_element_checkpoint"], map_location="cuda", weights_only=False)
            state = state.get("controller_state", state)
            ctrl = tiled.functional.controller
            own = ctrl.state_dict()
            ctrl.load_state_dict({k: v for k, v in state.items() if k in own and v.shape == own[k].shape},
                                 strict=False)
        return tiled
    if fam == "mesh":
        shift = spec.get("shift", (0.0, 0.0, 0.0))
        return UniformMesh(rec["atomic_numbers"], basis, rec["cell_bohr"], spec["n"], ao_threshold=args.ao_threshold,
                           integrand=integrand, shift=shift)
    if fam == "none":
        return None
    raise ValueError(fam)


def transform_record(rec, value):
    """Apply a cubic-group operation (signed permutation about the cell origin) to the positions and to every AO
    quantity that changes: none for P in the AO basis (AOs move with their atoms; p functions rotate, so the p blocks
    of P transform with the operation).  Returns the transformed record and the 3x3 operation."""
    from scripts.controls_m2_grids import cubic_group
    if value is None:
        return rec, None
    kind, k = value.split(":")
    assert kind == "cubic"
    q = cubic_group()[int(k)]
    out = dict(rec)
    lengths = np.diag(np.asarray(rec["cell_angstrom"]))
    pos = np.asarray(rec["positions_angstrom"]) @ q.T
    out["positions_angstrom"] = pos - np.floor(pos / lengths) * lengths
    out["_ao_rotation"] = q
    return out, q


def ao_rotation_matrix(cell, q):
    from scripts.controls_m2_grids import ao_rotation_matrix as impl
    return impl(cell, q)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("records", type=Path, nargs="*")
    p.add_argument("--record-list", type=Path, default=None,
                   help="text file of record paths relative to $RECORDS (one per line); with --task K: line K only")
    p.add_argument("--task", type=int, default=None)
    p.add_argument("--specs", type=Path, required=True)
    p.add_argument("--only", nargs="*", default=None, help="run only these spec names")
    p.add_argument("--component", choices=["semilocal", "exchange"], default="semilocal")
    p.add_argument("--integrand", default="pbeh40-semilocal")
    p.add_argument("--integrand-list", type=Path, default=None, help="with --integrand-index K: integrand of line K")
    p.add_argument("--integrand-index", type=int, default=None)
    p.add_argument("--reference", default=None, help="spec name used as reference instead of the record label")
    p.add_argument("--transform", default=None, help="cubic:<k>: rotate the system (positions and P)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--save-forces", action="store_true")
    p.add_argument("--architecture-config", type=Path, required=True)
    p.add_argument("--pseudo", type=Path, default=Path("data/pseudopotentials/GTH_PBE0_UZH_H_O"))
    p.add_argument("--equiformer-root", type=Path, default=Path("third_party/equiformer_v3"))
    p.add_argument("--k0-tables", default="${K0_TABLES}")
    p.add_argument("--ao-threshold", type=float, default=1e-8)
    p.add_argument("--chunk", type=int, default=65536,
                   help="points per tile-plan chunk (semilocal; 600000 held ~140 GB at 227k radial-rule points)")
    p.add_argument("--fp64-gemm", action="store_true")
    p.add_argument("--fp64-becke", action="store_true")
    p.add_argument("--work-dir", type=Path, default=Path("/tmp/controls_m2_build"))
    a = p.parse_args()
    if a.integrand_list is not None:
        a.integrand = [l.strip() for l in a.integrand_list.read_text().splitlines() if l.strip()][a.integrand_index]
    if a.record_list is not None:
        import os
        lines = [l.split()[0] for l in a.record_list.read_text().splitlines() if l.strip() and not l.startswith("#")]
        if a.task is not None:
            lines = [lines[a.task]]
        a.records = [Path(os.environ.get("RECORDS", ".")) / l for l in lines]
    import gpu4pyscf  # noqa: F401  (before the grid loader disables it; unused here but keeps the import order)
    from model.periodic.periodic_cell import build_periodic_cell
    from model.grids.ao import extract_basis
    from scripts.check_periodic_point_exchange import reference_factor
    from scripts.controls_m2_grids import exchange_fixed_density, semilocal_fixed_density
    from scripts.w64_records import load_record
    specs = load_specs(a.specs)
    if a.only:
        specs = [s for s in specs if s["name"] in a.only]
    if a.reference:
        specs = sorted(specs, key=lambda s: s["name"] != a.reference)
    dev = torch.device("cuda")
    dtype = torch.float64 if a.fp64_gemm else torch.float32
    T = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float64, device=dev)  # noqa: E731
    a.output.parent.mkdir(parents=True, exist_ok=True)
    log = a.output.open("a")
    for path in a.records:
        rec = dict(load_record(str(path)))
        rec.setdefault("cell_bohr", np.asarray(rec["cell_angstrom"]) / BOHR_ANG)
        rec["basis_id"] = np.asarray("gth-dzvp")
        rec_t, q = transform_record(rec, a.transform)
        cell_obj = build_periodic_cell(rec_t, a.pseudo, precision=1e-10)
        basis = extract_basis(cell_obj, device="cuda")
        numbers = [int(z) for z in rec["atomic_numbers"]]
        nw = numbers.count(8)
        r = T(rec_t["positions_angstrom"]) / BOHR_ANG
        lattice = T(rec["cell_bohr"])
        mo = T(rec["mo_coeff"])
        occ = np.asarray(rec["mo_occ"]) > 0
        nocc = int(occ.sum())
        u = None
        if q is not None:
            u = T(ao_rotation_matrix(cell_obj, q))
            mo = u @ mo
        pmat = 2.0 * mo[:, :nocc] @ mo[:, :nocc].mT
        c_occ, c_vir = mo[:, :nocc], mo[:, nocc:]
        if a.component == "semilocal":
            ref_e = float(np.asarray(rec["energy_semilocal_xc_ha"]))
            ref_v = T(rec["v_semilocal_ao"])
            ref_f = T(rec["force_semilocal_fixed_p_ha_per_bohr"])
        else:
            ref_e = float(np.asarray(rec["energy_exact_exchange_weighted_ha"]))
            ref_v = T(rec["v_exact_exchange_weighted_ao"])
            ref_f = T(rec["force_exchange_weighted_fixed_p_ha_per_bohr"])
            p0, l0 = reference_factor(rec_t, a.pseudo, dev)
            from scripts.periodic_pair_ri_k0 import PeriodicPairRIK0
            import os
            k0 = PeriodicPairRIK0(os.path.expandvars(a.k0_tables), numbers, fit_cutoff=10.0, dtype=torch.float32,
                                  gemm_dtype=torch.float32, block_atoms=64, block_aux=16000, batch_bytes=2 ** 30,
                                  pool_bytes=2 ** 30, chunk_pairs=2048)
        if u is not None:
            ref_v = u @ ref_v @ u.mT
            ref_f = ref_f @ T(q).mT
        ref_occ = ref_v @ c_occ
        ref_source = "record"
        for spec in specs:
            tick = time.perf_counter()
            torch.cuda.empty_cache()
            prov = build_provider(spec, rec_t, cell_obj, basis, a, a.work_dir / spec["name"])
            setup = time.perf_counter() - tick
            tick = time.perf_counter()
            if a.component == "semilocal":
                from scripts.controls_m2_grids import LibxcMGGA, mgga_fixed_density
                extra = {}
                if isinstance(prov.points, LibxcMGGA):
                    res = mgga_fixed_density(prov, r, lattice, numbers, pmat, dtype=dtype, chunk=a.chunk)
                    extra["electrons"] = res["electrons"]
                else:
                    res = semilocal_fixed_density(prov, r, lattice, numbers, pmat, dtype=dtype, chunk=a.chunk)
                    if spec.get("electrons", True) and spec["family"] != "mesh":
                        from scripts.qm9_b97_tiled import build_plan, features_pass
                        from scripts.w64_tiled_xc import extend_table
                        with torch.no_grad():
                            cc, ww, ext, top = prov.grid(r, lattice, numbers)
                            plan = build_plan(cc.detach(), ext.detach(), extend_table(prov.base_table, top[1]))
                            rho, _ = features_pass(plan, pmat[None], cc.detach(), ext.detach(), gradient=False,
                                                   dtype=dtype)
                            extra["electrons"] = float((rho[0] * ww.detach()).sum())
                            del plan, rho
                v_occ = res["operator"] @ c_occ
            else:
                res = exchange_fixed_density(prov, r, lattice, numbers, c_occ, p0, l0, k0, pmat,
                                             points_on=prov is not None)
                v_occ = res["v_occ"]
                extra = dict(energy_k0=res["energy_k0"], energy_points=res["energy_points"])
            torch.cuda.synchronize()
            seconds = time.perf_counter() - tick
            force = res["force"]
            if a.reference and spec["name"] == a.reference:
                ref_e, ref_occ, ref_source = res["energy"], v_occ.clone(), a.reference
                ref_f = None if force is None else force.clone()
            err_occ = mo.mT @ (v_occ - ref_occ) * 1000.0
            row = dict(record=str(path), spec=spec["name"], family=spec["family"], component=a.component,
                       integrand=spec.get("integrand", a.integrand), reference=ref_source, transform=a.transform,
                       rotation=spec.get("rotation"), points=res["points"],
                       points_per_atom=res["points"] / len(numbers),
                       energy=res["energy"], energy_error_mha=1000.0 * (res["energy"] - ref_e),
                       energy_error_mha_per_water=1000.0 * (res["energy"] - ref_e) / nw,
                       ov_rmse_mha=float(err_occ[nocc:].square().mean().sqrt()),
                       oo_rmse_mha=float(err_occ[:nocc].square().mean().sqrt()),
                       setup_s=round(setup, 2), seconds=round(seconds, 2), **extra)
            if force is not None and ref_f is not None:
                df = (force - ref_f) * MEV
                zt = torch.as_tensor(numbers, device=dev)
                row.update(force_rmse_mev_per_ang=float(df.square().mean().sqrt()),
                           force_max_mev_per_ang=float(df.abs().max()),
                           force_o_rmse=float(df[zt == 8].square().mean().sqrt()),
                           force_h_rmse=float(df[zt == 1].square().mean().sqrt()),
                           net_force_mev_per_ang=float((force.sum(0) * MEV).norm()),
                           ref_net_force_mev_per_ang=float((ref_f.sum(0) * MEV).norm()),
                           target_force_rms=float((ref_f * MEV).square().mean().sqrt()))
            if hasattr(prov, "points_per_atom") and isinstance(prov.points_per_atom, dict):
                row["points_per_element"] = {str(k): v for k, v in prov.points_per_atom.items()}
            if a.save_forces and force is not None:
                row["forces_ha_per_bohr"] = (force if q is None else force @ T(q)).cpu().numpy().round(9).tolist()
            log.write(json.dumps(row) + "\n"); log.flush()
            print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()
                              if k != "forces_ha_per_bohr"}), flush=True)
            del prov, res
    log.close()


if __name__ == "__main__":
    main()
