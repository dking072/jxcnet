#!/usr/bin/env python3
"""Deformation exchange of a PBEh(40)-rVV10 record with the scalable point exchange: accuracy and cost.

E_x = -(alpha/4)(2P - P0):K[P0] (periodic pair-RI tables) + E_points[P - P0] (scripts/periodic_point_exchange.py on
the learned XC points).  Compared with the record's exact truncated exchange: energy, Fock blocks in the record MO
basis (OV / OO from the operator action on the occupied orbitals) and fixed-P forces (autograd through the learned
grid, the AO tables and K0).  Timings per piece (GPU synchronized).

Usage: check_periodic_point_exchange.py <record.npz> [--width 0.23 --pair-cutoff 12 --dtype fp32]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

BOHR_ANG = 0.529177210903
MEV = 27211.386245988 / BOHR_ANG


def reference_factor(rec, pseudo, device):
    """P0 and its block-diagonal natural-orbital factor L0 (P0 = L0 L0^T)."""
    from model.periodic.periodic_cell import build_periodic_cell
    from scripts.periodic_atomic_reference import reference_density
    cell = build_periodic_cell(rec, pseudo, precision=1e-10)
    p0 = reference_density(cell, pseudo)
    columns = []
    for _, _, a0, a1 in cell.aoslice_by_atom():
        lam, u = np.linalg.eigh(p0[a0:a1, a0:a1])
        keep = lam > 1e-10
        block = np.zeros((p0.shape[0], int(keep.sum())))
        block[a0:a1] = u[:, keep] * np.sqrt(lam[keep])
        columns.append(block)
    l0 = np.concatenate(columns, 1)
    assert np.abs(l0 @ l0.T - p0).max() < 1e-10
    as_t = lambda v: torch.as_tensor(v, dtype=torch.float64, device=device)  # noqa: E731
    return as_t(p0), as_t(l0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("record", type=Path)
    p.add_argument("--checkpoint", type=Path, default=Path("runs/m2_joint/c2oo_s4000/best_xc.pt"))
    p.add_argument("--tables", type=Path, default=Path("runs/pbeh40_k0/pair_ri_k0_gth_dzvp_b17.pt"))
    p.add_argument("--fit-cutoff", type=float, default=10.0)
    p.add_argument("--width", type=float, nargs="+", default=[0.23])
    p.add_argument("--pair-cutoff", type=float, nargs="+", default=[12.0], help="bohr")
    p.add_argument("--taper", type=float, default=1.0)
    p.add_argument("--block", type=int, default=1024)
    p.add_argument("--repeat", type=int, default=1, help="timed repetitions of the energy / action sweeps")
    p.add_argument("--dtype", choices=["fp32", "fp64"], default="fp32")
    p.add_argument("--rule", type=int, nargs=3, default=None, metavar=("O_SHELLS", "H_SHELLS", "ANGULAR"),
                   help="separate cold exchange grid (no checkpoint): shells and angular order of the rule")
    p.add_argument("--oxygen-inner-drop", type=int, default=3)
    p.add_argument("--hydrogen-inner-drop", type=int, default=1)
    p.add_argument("--architecture-config", type=Path,
                   default=Path("runs/w64_spherical_transport_pilot_20261006/parent/w64-qualify-o16-h8-a110.json"))
    p.add_argument("--pseudo", type=Path, default=Path("data/pseudopotentials/GTH_PBE0_UZH_H_O"))
    p.add_argument("--equiformer-root", type=Path, default=Path("third_party/equiformer_v3"))
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--debug-split", action="store_true")
    p.add_argument("--k0-gemm", choices=["fp32", "fp64"], default="fp64")
    p.add_argument("--reference-threshold", type=float, default=0.0)
    p.add_argument("--tf32-action", action="store_true")
    p.add_argument("--exact-split", type=Path, default=None,
                   help="npz with the exact f_dP and e = [E_P, E_P0, E_dP] of this record: report the point part alone")
    a = p.parse_args()
    import scripts.m2_grid_model as recipe
    from scripts.periodic_pair_ri_k0 import PeriodicPairRIK0
    from scripts.periodic_point_exchange import (build_pair_plan, exchange_options, point_exchange_action,
                                                 point_exchange_energy, point_table_adjoint, point_tables)
    from scripts.qm9_b97_tiled import build_plan
    from scripts.w64_records import load_record
    from scripts.w64_tiled_xc import PeriodicTiledXC, TiledPeriodicOptions, extend_table
    rec = dict(load_record(str(a.record)))
    ns = argparse.Namespace(output=(Path(os.environ.get("TMPDIR", "/tmp")) / "ppx_build"),
                            architecture_config=a.architecture_config, pseudo=a.pseudo, equiformer_root=a.equiformer_root,
                            lab_frame=1, trunk_cutoff_angstrom=None, oxygen_shells=12, hydrogen_shells=5, angular=146,
                            saturation_margin=2.2, local_training_tile=256, becke_inner_bohr=10.0,
                            becke_outer_bohr=6.0 / BOHR_ANG, oxygen_inner_drop=a.oxygen_inner_drop,
                            hydrogen_inner_drop=a.hydrogen_inner_drop)
    if a.rule is not None:
        ns.oxygen_shells, ns.hydrogen_shells, ns.angular = a.rule
        ns.oxygen_inner_drop = ns.hydrogen_inner_drop = 0
    _, controller, functional, _ = recipe.build(rec, ns)
    if a.rule is None:
        state = torch.load(a.checkpoint, map_location="cuda", weights_only=False)
        state = state.get("controller_state", state)
        own = controller.state_dict()
        controller.load_state_dict({k: v for k, v in state.items() if k in own and v.shape == own[k].shape},
                                   strict=False)
    for q in controller.parameters():
        q.requires_grad_(False)
    tiled = PeriodicTiledXC(functional, TiledPeriodicOptions(ao_threshold=1e-8))
    dev = functional.cell.device
    T = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float64, device=dev)  # noqa: E731
    r0 = T(rec["positions_angstrom"]) / BOHR_ANG
    cell = T(rec["cell_bohr"])
    numbers = [int(z) for z in rec["atomic_numbers"]]
    pmat, mo = T(rec["density_matrix"]), T(rec["mo_coeff"])
    nocc = int((np.asarray(rec["mo_occ"]) > 0).sum())
    nao = pmat.shape[0]
    c_occ = mo[:, :nocc]
    assert float((2.0 * c_occ @ c_occ.mT - pmat).abs().max()) < 1e-8
    target_e = float(np.asarray(rec["energy_exact_exchange_weighted_ha"]))
    target_v = mo.mT @ T(rec["v_exact_exchange_weighted_ao"]) @ mo
    target_f = T(rec["force_exchange_weighted_fixed_p_ha_per_bohr"])
    p0, l0 = reference_factor(rec, a.pseudo, dev)
    k0_engine = PeriodicPairRIK0(a.tables, numbers, fit_cutoff=a.fit_cutoff,
                                 gemm_dtype=torch.float32 if a.k0_gemm == "fp32" else None)
    dtype = torch.float32 if a.dtype == "fp32" else torch.float64
    sync = torch.cuda.synchronize
    log = a.output.open("a") if a.output else None
    for width in a.width:
        for cutoff in a.pair_cutoff:
            options = exchange_options(width=width, pair_cutoff=cutoff, taper=a.taper, dtype=dtype,
                                       reference_threshold=a.reference_threshold, tf32_action=a.tf32_action)
            times = {}
            for _ in range(a.repeat):
                x = r0.clone().requires_grad_(True)
                sync(); t = time.perf_counter()
                k0 = k0_engine.operator(x, cell)
                e_k0 = -0.25 * 0.4 * (k0 * (2.0 * pmat - p0)).sum()
                sync(); times["k0_operator"] = time.perf_counter() - t
            t = time.perf_counter()
            coords, weights, extended, topology = tiled.grid(x, cell, numbers)
            plan = build_plan(coords.detach(), extended.detach(), extend_table(tiled.base_table, topology[1]))
            pair = build_pair_plan(coords, cell, block=a.block, pair_cutoff=cutoff)
            sync(); times["grid_and_plans"] = time.perf_counter() - t
            t = time.perf_counter()
            y_plus = point_tables(coords, extended, plan, math.sqrt(2.0) * c_occ, dtype)
            y_minus = point_tables(coords, extended, plan, l0, dtype)
            sync(); times["point_tables"] = time.perf_counter() - t
            for _ in range(a.repeat):
                t = time.perf_counter()
                e_pts = point_exchange_energy(coords, weights, y_plus, y_minus, pair, options)
                sync(); times["points_energy"] = time.perf_counter() - t
            for _ in range(a.repeat):
              t = time.perf_counter()
              with torch.no_grad():
                _, act = point_exchange_action(coords.detach(), weights.detach(), y_plus.detach(), y_minus.detach(),
                                               pair, options)
                xi = -0.5 * 0.4 * point_table_adjoint(plan, act, coords, extended, nao) / math.sqrt(2.0)
              sync(); times["points_action"] = time.perf_counter() - t
            t = time.perf_counter()
            gk0 = torch.autograd.grad(e_k0, x)[0]
            sync(); times["backward_k0"] = time.perf_counter() - t
            leaves = [v.detach().requires_grad_() for v in (coords, weights, y_plus, y_minus)]
            for _ in range(a.repeat):
                e_l = point_exchange_energy(*leaves, pair, options)
                sync(); t = time.perf_counter()
                bars = torch.autograd.grad(e_l, leaves)
                sync(); times["backward_points_kernel"] = time.perf_counter() - t
            t = time.perf_counter()
            gy = torch.autograd.grad((y_plus, y_minus), (coords, extended), (bars[2], bars[3]), retain_graph=True)
            sync(); times["backward_tables"] = time.perf_counter() - t
            t = time.perf_counter()
            gg = torch.autograd.grad((coords, weights, extended), x, (bars[0] + gy[0], bars[1], gy[1]))[0]
            sync(); times["backward_grid"] = time.perf_counter() - t
            energy = e_k0 + e_pts
            force = -(gk0 + gg)
            if a.exact_split is not None:
                split = np.load(a.exact_split)
                e_dp, f_dp = float(split["e"][2]), T(split["f_dP"])
                f_pts = -(bars[0].new_zeros(0).sum() + 0) if False else None
                # point part alone: -(d E_points / dR) = force - K0 force
                f_points_only = force - (-gk0)
                res_split = dict(points_energy_error_mha=1000 * (float(e_pts) - e_dp),
                                 points_force_rmse_mev_per_ang=float(((f_points_only - f_dp) * MEV).square().mean().sqrt()),
                                 points_target_force_rms=float((f_dp * MEV).square().mean().sqrt()))
            else:
                res_split = {}
            v_occ = mo.mT @ (-0.5 * 0.4 * k0.detach() @ c_occ + xi)      # [nmo, nocc] Fock columns of occupied
            err = (v_occ - target_v[:, :nocc]) * 1000
            res = dict(width=width, dtype=a.dtype, **pair.stats,
                       energy_error_mha=1000 * (float(energy) - target_e),
                       energy_error_mha_per_atom=1000 * (float(energy) - target_e) / len(numbers),
                       ov_rmse_mha=float(err[nocc:].square().mean().sqrt()),
                       oo_rmse_mha=float(err[:nocc].square().mean().sqrt()),
                       ov_target_rms_mha=float((target_v[nocc:, :nocc] * 1000).square().mean().sqrt()),
                       force_rmse_mev_per_ang=float(((force - target_f) * MEV).square().mean().sqrt()),
                       force_max_mev_per_ang=float(((force - target_f) * MEV).abs().max()),
                       target_force_rms=float((target_f * MEV).square().mean().sqrt()),
                       seconds={k: round(v, 3) for k, v in times.items()}, **res_split)
            print(json.dumps(res), flush=True)
            if log:
                log.write(json.dumps(dict(res, record=str(a.record))) + "\n"); log.flush()
            del coords, weights, extended, plan, pair, y_plus, y_minus, act, xi
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
