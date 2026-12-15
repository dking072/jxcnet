#!/usr/bin/env python3
"""Self-consistent ground state of a TM model checkpoint against closed-shell teacher records (wave-1 test or
validation complexes): SCF from the free-atom P0, total energy (with D3(BJ)), forces, HOMO-LUMO gap and density.

Runtime: the shared production runtime (scripts/runtime_model.py; learned B97 and THC K on their tiled / linear
executions, pair-RI K0 = 0.2 K[P0], local one-electron + J0 terms, D3(BJ); ``--k0 exact`` / ``--one-electron dense``
are comparison modes); J exact (``--j exact``) or the checkpoint's learned J grid (``--j learned``).  The energy is read out through the open-shell path at P_a = P_b = P/2
(scripts/qm9_cs_open_shell.UnrestrictedFock, the Delta-SCF readout of scripts/tm_eval_dscf.py), with its components
at the teacher density against the teacher's (B97 vs semilocal, K0 + dK vs 0.2 x exact exchange, J, one-electron).
Forces: with pair-RI K0 the force Lagrangian of the MD / excited-state path (scripts/qm9_cs_excited_force, S0
only), else (or with ``--runtime-forces``) scripts/qm9_cs_runtime.forces (fused tiled B97 + THC K backward, exact or
learned J, exact K0); against -(grad_total + grad_dispersion) of the record.

Usage: tm_eval_groundstate.py <checkpoint> --free-atoms F.pt --teacher DIR [--teacher DIR] --output out.json
       (--selection data/manifests/tm_test_groundstate_selection_20261014.json | --codes A,B | --set validation)
       [--j exact|learned] [--no-forces] [--max-atoms N] [--shard i/n]
"""
from __future__ import annotations

import os

os.environ.setdefault("MLES_FUNCTIONAL", "b3lyp5")
# The model's runtime settings (scripts/runtime_model.py: free atoms, J grid, pair-RI tables, the TM near-null tau
# 1e-3, no ML-J) are applied by the shared loader; explicit environment variables and the options below win.

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HA_EV = 27.211386245988
MEV_ANG = 27211.386245988 / 0.529177210903


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--free-atoms", type=Path, default=None, help="default: the model's bank (runtime settings)")
    p.add_argument("--teacher", type=Path, action="append", required=True)
    p.add_argument("--selection", type=Path, default=None)
    p.add_argument("--codes", default="")
    p.add_argument("--split", type=Path, default=Path("data/manifests/tm_wave1_split_labelled_20261014.json"))
    p.add_argument("--set", default="")
    p.add_argument("--j", choices=("exact", "learned"), default="exact")
    p.add_argument("--lindep-mode", choices=("hard", "smooth"), default=None,
                   help="MLES_LINDEP_MODE (smooth: scripts/smooth_metric.py with lindep auto)")
    p.add_argument("--lagrangian-forces", action="store_true",
                   help="forces from the excited-state force Lagrangian (needs --k0 pair_ri; the default with pair-RI K0 "
                        "and learned J) instead of the runtime forces()")
    p.add_argument("--runtime-forces", action="store_true",
                   help="forces from the runtime forces() even with pair-RI K0 and learned J (comparison)")
    p.add_argument("--smooth-taus", default=None, help="MLES_SMOOTH_TAUS (TM default 1e-3; the runtime ladder 1e-4,1e-3 is M1's)")
    p.add_argument("--smooth-profile", choices=("gauss", "step"), default=None,
                   help="MLES_SMOOTH_PROFILE (scripts/smooth_metric.py; default gauss)")
    p.add_argument("--smooth-width", default=None, help="MLES_SMOOTH_WIDTH (step profile, relative)")
    p.add_argument("--lindep", default="", help="MLES_LINDEP_THRESHOLD: SCF canonical-orthogonalization threshold "
                   "(default auto: full basis below 30 atoms, 1e-4 then 1e-3 above)")
    p.add_argument("--one-electron", choices=("local", "dense"), default="local",
                   help="one-electron + J0 terms: linear-scaling local (the production runtime, default) or dense PySCF "
                        "(comparison mode)")
    p.add_argument("--k0", choices=("exact", "pair_ri"), default="pair_ri",
                   help="K0 = 0.2 K[P0]: integral-free pair-RI tables (default: the model's, or --pair-ri-tables) or exact "
                        "(GPU4PySCF, comparison mode)")
    p.add_argument("--pair-ri-tables", default=os.environ.get("MLES_PAIR_RI_TABLES", ""))
    p.add_argument("--max-atoms", type=int, default=0)
    p.add_argument("--min-atoms", type=int, default=0)
    p.add_argument("--shard", default="")
    p.add_argument("--scf-tolerance", type=float, default=1e-6)
    p.add_argument("--no-forces", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.free_atoms:
        os.environ["MLES_FREE_ATOMS"] = str(a.free_atoms)
    if a.lindep_mode:
        os.environ["MLES_LINDEP_MODE"] = a.lindep_mode
    if a.smooth_taus:
        os.environ["MLES_SMOOTH_TAUS"] = a.smooth_taus
    if a.smooth_profile:
        os.environ["MLES_SMOOTH_PROFILE"] = a.smooth_profile
    if a.smooth_width:
        os.environ["MLES_SMOOTH_WIDTH"] = a.smooth_width
    if a.lindep:
        os.environ["MLES_LINDEP_THRESHOLD"] = a.lindep
    if a.k0 == "pair_ri" and a.pair_ri_tables:     # else the model's tables (runtime settings; fit cutoff 14 bohr)
        os.environ["MLES_PAIR_RI_TABLES"] = a.pair_ri_tables
    try:
        from gpu4pyscf import dft as _gpu  # noqa: F401  (before torch: shared cuSOLVER)
    except ImportError:
        pass
    import torch
    from scripts.qm9_cs_open_shell import UnrestrictedFock
    from scripts.qm9_cs_runtime import GeometryContext, bare_one_electron, forces, lindep_mode, lindep_telemetry
    from scripts.tm_eval_dscf import errors_mha, model_parts, teacher_parts
    from scripts.tm_eval_tda import load_model
    # exact-J force on the GPU (GPU4PySCF J gradient) instead of the CPU authority's get_j derivative (minutes at
    # def2-TZVP sizes); the one-electron, Pulay and nuclear terms stay the CPU authority's
    import scripts.qm9_cold_scf_authority as cpu_authority
    from scripts.qm9_gpu_reference_authority import get_gpu
    cpu_known = cpu_authority.stationary_known_forces

    def known_forces(authority, density, fock, *, include_hartree=True, **options):
        result = cpu_known(authority, density, fock, include_hartree=False, **options)   # (smooth= metric)
        if include_hartree:
            result["hartree"] = get_gpu(authority).quadratic_force(density)
        return result
    cpu_authority.stationary_known_forces = known_forces
    device = torch.device("cuda")
    state, model, options = load_model(a.checkpoint, a.j, device)
    if a.codes:
        codes = a.codes.split(",")
    elif a.selection is not None:
        codes = list(json.loads(a.selection.read_text())["complexes"])
    else:
        split = json.loads(a.split.read_text())["complexes"]
        codes = [c for c, r in split.items() if r["split"] == a.set]
    sized = []
    for code in codes:
        path = next((d / f"{code}.npz" for d in a.teacher if (d / f"{code}.npz").exists()), None)
        if path is None:
            continue
        natoms = int(json.loads(str(np.load(path)["meta"]))["natoms"])
        if (a.max_atoms and natoms > a.max_atoms) or natoms < a.min_atoms:
            continue
        sized.append((natoms, code, path))
    sized.sort()
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        sized = sized[i::n]
    rows = json.loads(a.output.read_text())["rows"] if a.output.exists() else []
    rows = [r for r in rows if "error" not in r]       # failed complexes are retried on resume
    done = {r["code"] for r in rows}
    header = dict(checkpoint=str(a.checkpoint), step=state.get("step"), j=a.j, k0=a.k0, one_electron=a.one_electron,
                  lindep=os.environ.get("MLES_LINDEP_THRESHOLD", "auto"),
                  lindep_mode=lindep_mode(),
                  smooth_taus=os.environ.get("MLES_SMOOTH_TAUS"), smooth_profile=os.environ.get("MLES_SMOOTH_PROFILE", "gauss"),
                  j_grid=os.environ.get("MLES_J_GRID") if a.j == "learned" else None)
    for natoms, code, path in sized:
        if code in done:
            continue
        t = np.load(path)
        meta = json.loads(str(t["meta"]))
        tick = time.perf_counter()
        row = dict(code=code, metal=meta.get("metal"), natoms=natoms, nao=int(meta["nao"]),
                   charge=int(meta["charge"]), j=a.j)
        ctx = st = fock_ro = None
        try:
            ctx = GeometryContext(model, t["numbers"], np.asarray(t["positions_ang"]), charge=int(meta["charge"]),
                                  one_electron=a.one_electron, k0_mode=a.k0, j_mode=a.j,
                                  keep_force_graph=not a.no_forces)
            row["context_s"] = round(time.perf_counter() - tick, 1)
            peaks = row["peak_stage_gib"] = dict(context=round(torch.cuda.max_memory_allocated() / 2**30, 2))
            torch.cuda.reset_peak_memory_stats()
            st = ctx.scf(tolerance=a.scf_tolerance, solver=options["solver"], lindep_threshold=options.get("lindep"))
            row.update(scf_s=round(time.perf_counter() - tick - row["context_s"], 1),
                       scf_builds=int(ctx.timings.get("fock_builds", 0)),
                       lindep_removed=int(ctx.timings.get("lindep_removed", 0)), lindep=lindep_telemetry(ctx),
                       scf_residual=float(st.steps[-1].residual_rms) if getattr(st, "steps", None) else None)
            density = st.density.double()
            fock_ro = UnrestrictedFock(ctx)
            scf_parts = model_parts(fock_ro, ctx, 0.5 * density, 0.5 * density)
            if getattr(ctx, "smooth", None) is not None:      # penalty Tr[P lambda] inside the SCF energy
                row["smooth_penalty_mha"] = 1000 * float((density * ctx.smooth.penalty.to(density)).sum())
            teacher_energy = meta["energy_total_ha"] + (meta.get("energy_dispersion_ha") or 0.0)
            c = torch.as_tensor(np.asarray(t["mo_coeff_occ"]), device=device, dtype=torch.float64)
            pt = c @ c.mT
            with bare_one_electron(ctx):         # the functional at the teacher density (no SCF-frame penalty)
                fixed = model_parts(fock_ro, ctx, pt, pt)
            nocc = ctx.mol.nelectron // 2
            eps = st.energies.double().cpu().numpy()
            te = np.sort(np.asarray(t["mo_energy"], dtype=np.float64).ravel())
            chol = torch.linalg.cholesky(0.5 * (ctx.overlap.double() + ctx.overlap.double().mT))
            dd = chol.mT @ (density - 2 * pt) @ chol
            row.update(energy_error_mha=1000 * (scf_parts["total"] - teacher_energy),
                       fixed_density_energy_error_mha=1000 * (fixed["total"] - teacher_energy),
                       fixed_density_errors_mha=errors_mha(fixed, teacher_parts(meta)),
                       gap_ev=float(eps[nocc] - eps[nocc - 1]) * HA_EV, teacher_gap_ev=meta["homo_lumo_gap_ev"],
                       homo_error_ev=float(eps[nocc - 1] - te[nocc - 1]) * HA_EV,
                       lumo_error_ev=float(eps[nocc] - te[nocc]) * HA_EV,
                       density_orth_max=float(dd.abs().max()),
                       density_orth_fro=float(torch.linalg.matrix_norm(dd)))
            row["gap_error_ev"] = row["gap_ev"] - row["teacher_gap_ev"]
            if not a.no_forces:
                peaks["scf"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                peaks["held_before_force"] = round(torch.cuda.memory_allocated() / 2**30, 2)
                torch.cuda.reset_peak_memory_stats()
                tock = time.perf_counter()
                lagrangian = a.lagrangian_forces or (a.k0 == "pair_ri" and a.j == "learned" and not a.runtime_forces)
                row["force_path"] = "lagrangian" if lagrangian else "runtime"
                if lagrangian:
                    # the excited-state force Lagrangian (S0 only; its K0 force needs --k0 pair_ri): the MD / F4 force
                    # path of the production runtime.  The runtime forces() below carries the smooth metric's Pulay /
                    # penalty terms too since c646b84 (agreement 0.08-0.10 meV/A) and handles exact K0 and exact J
                    from scripts.qm9_cs_excited_force import ground_and_excited_forces
                    from scripts.qm9_cs_tda import QM9TDA
                    out_f, _ = ground_and_excited_forces(ctx, st, QM9TDA(ctx, st),
                                                         torch.zeros(0, 1, 1, device=ctx.device), release_caches=True)
                    force = np.asarray(out_f[0]["force"], dtype=np.float64)
                    if getattr(ctx, "smooth", None) is not None:
                        row["smooth"] = dict(tau=ctx.timings.get("smooth_tau"),
                                             softened=ctx.timings.get("smooth_softened"))
                else:
                    force = forces(ctx, st.density, st.fock, retained_occupied=getattr(st, "retained_occupied", None))[0]
                    force = force.detach().double().cpu().numpy()
                    if getattr(ctx, "smooth", None) is not None:
                        row["smooth"] = dict(tau=ctx.timings.get("smooth_tau"),
                                             softened=ctx.timings.get("smooth_softened"))
                teacher_force = -(np.asarray(t["grad_total_ha_per_bohr"]) + np.asarray(t["grad_dispersion_ha_per_bohr"]))
                df = (force - teacher_force) * MEV_ANG
                row.update(force_rmse_mev_per_ang=float(np.sqrt(np.mean(df ** 2))),
                           force_mae_mev_per_ang=float(np.abs(df).mean()),
                           force_max_mev_per_ang=float(np.abs(df).max()),
                           force_net_mev_per_ang=float(np.linalg.norm(force.sum(0)) * MEV_ANG),
                           force_s=round(time.perf_counter() - tock, 1))
                peaks["force"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        except Exception as error:   # noqa: BLE001
            row["error"] = f"{type(error).__name__}: {str(error)[:300]}"
        # a failed complex (e.g. out of memory) must not keep its context alive into the next one
        ctx = st = fock_ro = None
        import gc
        gc.collect()
        row["seconds"] = round(time.perf_counter() - tick, 1)
        stage = [v for k, v in (row.get("peak_stage_gib") or {}).items() if k != "held_before_force"]
        row["gpu_peak_gib"] = round(max([torch.cuda.max_memory_allocated() / 2**30] + stage), 2)
        rows.append(row)
        print(json.dumps(row), flush=True)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(dict(**header, rows=rows), indent=1))
        from scripts.tm_eval_tda import release_pair_ri_compositions
        release_pair_ri_compositions()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    summary = summarize(rows)
    print(json.dumps(summary), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(**header, rows=rows, summary=summary), indent=1))


def summarize(rows):
    from scripts.tm_eval_dscf import stats
    ok = [r for r in rows if "error" not in r]
    out = dict(complexes=len(ok), failures=len(rows) - len(ok))
    for key in ("energy_error_mha", "fixed_density_energy_error_mha", "gap_error_ev", "homo_error_ev",
                "lumo_error_ev", "force_rmse_mev_per_ang", "density_orth_max"):
        out[key] = stats([r.get(key) for r in ok])
    sq = [r["force_rmse_mev_per_ang"] ** 2 * r["natoms"] for r in ok if "force_rmse_mev_per_ang" in r]
    if sq:
        out["force_rmse_pooled_mev_per_ang"] = float(np.sqrt(sum(sq) / sum(r["natoms"] for r in ok
                                                                           if "force_rmse_mev_per_ang" in r)))
    for comp in ("b97", "k", "j", "one_electron"):
        out[f"fixed_{comp}_mha"] = stats([r["fixed_density_errors_mha"][comp] for r in ok
                                          if "fixed_density_errors_mha" in r])
    out["by_metal"] = {}
    for metal in sorted({r.get("metal") for r in ok if r.get("metal")}):
        sub = [r for r in ok if r.get("metal") == metal]
        out["by_metal"][metal] = dict(n=len(sub), force_rmse=stats([r.get("force_rmse_mev_per_ang") for r in sub]),
                                      gap=stats([r.get("gap_error_ev") for r in sub]))
    return out


if __name__ == "__main__":
    main()
