#!/usr/bin/env python3
"""Model vs GPU4PySCF singlet TDA excited-state forces on held-out QM9 molecules.

References: scripts/generate_qm9_tda_force_reference.py (wB97X-D/def2-SVPD, grid 4).
Model: the integral-free runtime -- cold SCF, TDA, and the fused analytic ground +
excited forces (scripts/qm9_cs_excited_force.py).  Roots are matched by energy
order; a state is flagged when its model/teacher gap to a neighbouring root is
below ``--degeneracy-ev`` (ordering may then differ between methods).
Excitation force = -d omega/dR; total = ground force (teacher bank, incl. CHG
dispersion) + excitation force.

Near-degenerate pairs: for consecutive requested states (s, s+1) the summed excitation force of the pair is compared
too (``pairs`` in each row and the summary, binned by the teacher's gap). Near an avoided crossing each adiabatic
state's force depends on the mixing of the two states, which a small gap error changes strongly, while the sum, the
trace of the two-state block, does not. ``--save-forces DIR`` writes the per-state model and teacher forces.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import time
from pathlib import Path

import numpy as np

HA_EV = 27.211386245988
BOHR_ANG = 0.529177210903
HA_TO_MEV_PER_ANG = 1000 * HA_EV / BOHR_ANG


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("references", type=Path)
    p.add_argument("--states", type=int, nargs="+", default=[1, 2])
    p.add_argument("--degeneracy-ev", type=float, default=0.1)
    p.add_argument("--molecules", type=int, default=0, help="limit (0 = all references)")
    p.add_argument("--start", type=int, default=0, help="skip the first references (resume)")
    p.add_argument("--cold-forces", action="store_true",
                   help="warm up without the force pass (the pre-2026-10-09 protocol: compile costs land in the timing)")
    p.add_argument("--scf-tolerance", type=float, default=1e-7,
                   help="first SCF residual tried (falls back to the production 5e-7 at the FP32 floor); "
                        "timing runs use 5e-7 directly")
    p.add_argument("--teacher-dir", type=Path, help="QM9-format teacher records for other sets (e.g. aspirin)")
    p.add_argument("--linear", action="store_true",
                   help="linear-scaling runtime (tiled B97, linear K/cell J, local one-electron, dense-SCF solver)")
    p.add_argument("--save-forces", type=Path, help="write <cid>.npz with the model and teacher forces per state")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    from gpu4pyscf import dft as _gpu  # noqa: F401  (GPU authority before the training-module shim)
    import torch
    from scripts.qm9_cs_boundary import ColdComponentBoundary
    from scripts.qm9_cs_grid_plans import grid_options_from_args
    from scripts.qm9_cs_runtime import GeometryContext
    from scripts.qm9_cs_tda import QM9TDA
    from scripts.qm9_cs_excited_force import ground_and_excited_forces
    from scripts.train_qm9_cs import FREE_ATOMS, MANIFEST, Records, parse_overrides
    dev = torch.device("cuda")
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    args = state["args"]
    os.environ["MLES_BECKE_ITERATIONS"] = str(args.get("becke_iterations", 3))
    model = ColdComponentBoundary(MANIFEST, device=dev, b97_angular=int(args["b97_angular"]),
                                  **grid_options_from_args(args),
                                  seed=int(args["seed"]), pair_adapter=bool(args.get("pair_adapter")),
                                  k_shells=int(args.get("k_shells", 6)), k_angular=int(args.get("k_angular", 50)),
                                  k_gram_iterations=int(args.get("k_gram_iterations", 4)),
                                  b97_mode=("full" if args.get("b97_full_integrand") else args.get("b97_mode", "remainder")),
                                  cell_saturation=float(args.get("cell_saturation", 0.0)))
    model.attach_j(FREE_ATOMS, overrides=parse_overrides(args.get("j_override") or []),
                   own_trunk=bool(args.get("j_own_trunk")))
    from scripts.qm9_gaussian_cell_j import attach_from_args
    attach_from_args(model, args)
    model.load_state_dict(state["model"])
    for m in model.modules().values():
        m.requires_grad_(False)
    model.trunk.eval()
    context_options, solver, scf_options, timed_options = {}, "cdiis", {}, {}
    if a.linear:
        from scripts.check_qm9_cs_linear_runtime import configure
        options = configure(model, "linear")
        context_options, solver = dict(one_electron=options["one_electron"]), options["solver"]
        scf_options = dict(lindep_threshold=options.get("lindep"))
        timed_options = dict(keep_force_graph=True)     # the S1 force Lagrangian reuses the context's graph
    records = None if a.teacher_dir else Records(use_extension=True)
    rows, failures = [], []
    paths = sorted(a.references.glob("*.npz"))
    paths = paths[a.start:]
    for ref_path in (paths[:a.molecules] if a.molecules else paths):
        cid = ref_path.stem
        ref = np.load(ref_path)
        meta = json.loads(ref_path.with_suffix(".meta.json").read_text())
        t = dict(np.load(a.teacher_dir / f"{cid}.npz")) if a.teacher_dir else records.load(cid)["teacher"]
        numbers, positions = t["numbers"], np.asarray(t["positions_ang"])
        if np.abs(positions - ref["positions_ang"]).max() > 1e-8:
            raise ValueError(f"{cid}: reference geometry differs from the teacher bank")
        # warm the per-composition caches and compiled kernels with the whole pipeline (incl. the excited-force
        # backward, whose torch.compile specializations are otherwise built inside the timed call) at a displaced
        # geometry, then time a cold-guess solve at the reference geometry: the MD-like per-step cost
        warm = GeometryContext(model, numbers, positions + 1e-3, k0_mode="pair_ri", **context_options, **timed_options)
        warm_scf = warm.scf(tolerance=5e-7, solver=solver, **scf_options)
        warm_tda = QM9TDA(warm, warm_scf)
        warm_roots = warm_tda.solve(roots=5, tolerance=1e-5, maximum_subspace=160)
        if not a.cold_forces:
            ground_and_excited_forces(warm, warm_scf, warm_tda, warm_roots.eigenvectors[[s - 1 for s in a.states]])
        del warm, warm_scf, warm_tda, warm_roots
        try:
            torch.cuda.synchronize(); tick = time.perf_counter()
            ctx = GeometryContext(model, numbers, positions, k0_mode="pair_ri", **context_options, **timed_options)
            scf_tolerance = a.scf_tolerance
            try:
                scf = ctx.scf(tolerance=scf_tolerance, solver=solver, **scf_options)
            except ValueError:   # FP32 K/J floor: fall back to the production residual and record it
                scf_tolerance = 5e-7
                scf = ctx.scf(tolerance=scf_tolerance, solver=solver, **scf_options)
            tda = QM9TDA(ctx, scf)
            roots = tda.solve(roots=5, tolerance=1e-5, maximum_subspace=160)
            amplitudes = roots.eigenvectors[[s - 1 for s in a.states]]
            out, timing = ground_and_excited_forces(ctx, scf, tda, amplitudes)
            torch.cuda.synchronize()
            model_seconds = time.perf_counter() - tick
            teacher_roots = np.asarray(ref["roots_ha"]) * HA_EV
            model_roots = roots.eigenvalues.double().cpu().numpy() * HA_EV
            bank_ground = np.asarray(t["forces_ha_per_ang"]) * BOHR_ANG          # Ha/bohr, incl. dispersion
            teacher_ground_electronic = -np.asarray(ref["ground_gradient_ha_per_bohr"])
            row = dict(config_id=cid, atoms=len(numbers), scf_tolerance=scf_tolerance, model_roots_ev=model_roots.tolist(),
                       teacher_roots_ev=teacher_roots.tolist(), model_seconds=model_seconds,
                       teacher_seconds=sum(v for k, v in meta.items() if k.endswith("_seconds")),
                       teacher_device=meta["device"], model_timing_ms=timing, states={},
                       ground_vs_bank_check_mev_per_ang=float(np.sqrt(np.mean(
                           (teacher_ground_electronic - (np.asarray(t["forces_electronic_ha_per_ang"]) * BOHR_ANG)) ** 2))
                           * HA_TO_MEV_PER_ANG))
            model_ground = None
            exc = {}
            for s, entry in zip(a.states, out):
                teacher_excitation = -(np.asarray(ref[f"excited_gradient_s{s}_ha_per_bohr"])
                                       - np.asarray(ref["ground_gradient_ha_per_bohr"]))
                model_total = entry["force"]
                if model_ground is None:
                    # the shared ground part: total minus excitation is not separable from one
                    # combined backward, so recover it from the ground-only call once
                    ground_only, _ = ground_and_excited_forces(
                        ctx, scf, tda, amplitudes[:0])
                    model_ground = ground_only[0]["force"]
                model_excitation = model_total - model_ground
                exc[s] = (model_excitation, teacher_excitation)
                idx = s - 1
                neighbours = [abs(teacher_roots[idx] - teacher_roots[j]) for j in (idx - 1, idx + 1)
                              if 0 <= j < len(teacher_roots)]
                e_exc = (model_excitation - teacher_excitation) * HA_TO_MEV_PER_ANG
                e_tot = (model_total - (bank_ground + teacher_excitation)) * HA_TO_MEV_PER_ANG
                row["states"][str(s)] = dict(
                    root_error_ev=float(model_roots[idx] - teacher_roots[idx]),
                    near_degenerate=bool(min(neighbours) < a.degeneracy_ev),
                    excitation_force_rmse_mev_per_ang=float(np.sqrt(np.mean(e_exc ** 2))),
                    excitation_force_scale_mev_per_ang=float(np.sqrt(np.mean(teacher_excitation ** 2)) * HA_TO_MEV_PER_ANG),
                    total_force_rmse_mev_per_ang=float(np.sqrt(np.mean(e_tot ** 2))),
                    sq_exc=float(np.sum(e_exc ** 2)), sq_tot=float(np.sum(e_tot ** 2)), count=int(e_exc.size),
                    model_state_timing_ms=entry["timing_ms"])
            ground_err = (model_ground - bank_ground) * HA_TO_MEV_PER_ANG
            row["ground_force_rmse_mev_per_ang"] = float(np.sqrt(np.mean(ground_err ** 2)))
            row["pairs"] = {}
            for s in a.states:
                if s + 1 in exc:
                    e_sum = ((exc[s][0] + exc[s + 1][0]) - (exc[s][1] + exc[s + 1][1])) * HA_TO_MEV_PER_ANG
                    e_half_diff = 0.5 * ((exc[s + 1][0] - exc[s][0]) - (exc[s + 1][1] - exc[s][1])) * HA_TO_MEV_PER_ANG
                    row["pairs"][f"{s}{s + 1}"] = dict(
                        teacher_gap_ev=float(teacher_roots[s] - teacher_roots[s - 1]),
                        model_gap_ev=float(model_roots[s] - model_roots[s - 1]),
                        sum_force_rmse_mev_per_ang=float(np.sqrt(np.mean(e_sum ** 2))),
                        half_difference_force_rmse_mev_per_ang=float(np.sqrt(np.mean(e_half_diff ** 2))),
                        teacher_half_difference_scale_mev_per_ang=float(np.sqrt(np.mean(
                            (0.5 * (exc[s + 1][1] - exc[s][1])) ** 2)) * HA_TO_MEV_PER_ANG),
                        sq_sum=float(np.sum(e_sum ** 2)), sq_half_diff=float(np.sum(e_half_diff ** 2)),
                        count=int(e_sum.size))
            if a.save_forces is not None:
                a.save_forces.mkdir(parents=True, exist_ok=True)
                np.savez(a.save_forces / f"{cid}.npz", model_ground=model_ground, teacher_ground=bank_ground,
                         teacher_roots_ev=teacher_roots, model_roots_ev=model_roots, states=np.array(a.states),
                         **{f"model_excitation_s{s}": v[0] for s, v in exc.items()},
                         **{f"teacher_excitation_s{s}": v[1] for s, v in exc.items()})
        except (ValueError, torch.OutOfMemoryError) as error:   # e.g. a CPHF residual check: record, continue
            torch.cuda.empty_cache()
            failures.append(dict(config_id=cid, error=str(error)))
            print(json.dumps(dict(config_id=cid, failed=str(error))), flush=True)
            continue
        rows.append(row)
        print(json.dumps(row), flush=True)
        del ctx, scf, tda
        torch.cuda.empty_cache()   # one molecule's cell kernel and live tapes must not fragment the next
    summary = dict(checkpoint=a.checkpoint, molecules=len(rows), failures=failures)
    for s in a.states:
        entries = [r["states"][str(s)] for r in rows]
        clean = [e for e in entries if not e["near_degenerate"]]
        for label, subset in (("all", entries), ("nondegenerate", clean)):
            if not subset:
                continue
            n = sum(e["count"] for e in subset)
            summary[f"S{s}_{label}"] = dict(
                molecules=len(subset),
                root_rms_ev=float(np.sqrt(np.mean([e["root_error_ev"] ** 2 for e in subset]))),
                excitation_force_rmse_mev_per_ang=float(np.sqrt(sum(e["sq_exc"] for e in subset) / n)),
                total_force_rmse_mev_per_ang=float(np.sqrt(sum(e["sq_tot"] for e in subset) / n)))
    # near-degenerate pairs: the pair sum against the individual states, binned by the teacher's gap (eV)
    for key in sorted({k for r in rows for k in r.get("pairs", {})}):
        for lo, hi in ((0.0, 0.1), (0.1, 0.2), (0.2, 1e9)):
            sub = [r["pairs"][key] for r in rows if key in r.get("pairs", {}) and lo <= r["pairs"][key]["teacher_gap_ev"] < hi]
            if not sub:
                continue
            n = sum(e["count"] for e in sub)
            summary[f"pair{key}_gap_{lo:g}_{hi:g}"] = dict(
                molecules=len(sub),
                sum_force_rmse_mev_per_ang=float(np.sqrt(sum(e["sq_sum"] for e in sub) / n)),
                half_difference_force_rmse_mev_per_ang=float(np.sqrt(sum(e["sq_half_diff"] for e in sub) / n)))
    summary["model_seconds_median"] = float(np.median([r["model_seconds"] for r in rows]))
    summary["teacher_seconds_median"] = float(np.median([r["teacher_seconds"] for r in rows]))
    summary["speedup_median"] = float(np.median([r["teacher_seconds"] / r["model_seconds"] for r in rows]))
    print(json.dumps(dict(summary=summary), indent=1), flush=True)
    a.output.write_text(json.dumps(dict(summary=summary, rows=rows), indent=1))


if __name__ == "__main__":
    main()
