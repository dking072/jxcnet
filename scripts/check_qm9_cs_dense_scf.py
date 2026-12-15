#!/usr/bin/env python3
"""Equivalence of scripts/qm9_cs_dense_scf.py with the reference runtime SCF (model.pbe_operator.SCFSolver) on QM9 molecules.

For each molecule: the accepted ctx.scf() and the dense solver in FP64 mode and in forced large
mode (FP32 eigh + FP64 Newton refinement) from the same guess and Fock builder.  Reports density,
Fock, orbital-energy and force differences, Fock-build counts and walls.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import time
from pathlib import Path

import numpy as np


def load_model(checkpoint):
    import torch
    from scripts.qm9_cs_boundary import ColdComponentBoundary
    from scripts.qm9_cs_grid_plans import grid_options_from_args
    from scripts.qm9_gaussian_cell_j import attach_from_args
    from scripts.train_qm9_cs import FREE_ATOMS, MANIFEST, parse_overrides
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    args = state["args"]
    os.environ["MLES_BECKE_ITERATIONS"] = str(args.get("becke_iterations", 3))
    model = ColdComponentBoundary(MANIFEST, device=torch.device("cuda"), b97_angular=int(args["b97_angular"]),
                                  **grid_options_from_args(args), seed=int(args["seed"]),
                                  pair_adapter=bool(args.get("pair_adapter")),
                                  k_shells=int(args.get("k_shells", 6)), k_angular=int(args.get("k_angular", 50)),
                                  k_gram_iterations=int(args.get("k_gram_iterations", 4)),
                                  b97_mode=("full" if args.get("b97_full_integrand") else args.get("b97_mode", "remainder")),
                                  cell_saturation=float(args.get("cell_saturation", 0.0)))
    if "j" in state["model"]:        # an ML-J readout (absent from runs that train the J grid instead)
        model.attach_j(FREE_ATOMS, overrides=parse_overrides(args.get("j_override") or []),
                       own_trunk=bool(args.get("j_own_trunk")))
    attach_from_args(model, args)
    model.load_state_dict(state["model"])
    for m in model.modules().values():
        m.requires_grad_(False)
    model.trunk.eval()
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--split", default="validation")
    p.add_argument("--molecules", type=int, default=10)
    p.add_argument("--memory-fraction", type=float, default=0.25)
    p.add_argument("--forces", action="store_true", help="also compare total forces (needs ~15 GB on QM9)")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    from gpu4pyscf import dft as _gpu  # noqa: F401
    import torch
    from scripts.qm9_cs_dense_scf import DenseRestrictedSCF
    from scripts.qm9_cs_runtime import GeometryContext, forces
    from scripts.train_qm9_cs import Records
    torch.cuda.set_per_process_memory_fraction(a.memory_fraction)
    model = load_model(a.checkpoint)
    records = Records(use_extension=True)
    rows = []
    to_mev = 27.211386245988 * 1000 / 0.529177210903
    for cid in records.available(a.split)[:a.molecules]:
        t = records.load(cid)["teacher"]
        ctx = GeometryContext(model, t["numbers"], np.asarray(t["positions_ang"]), k0_mode="pair_ri")
        torch.cuda.synchronize(); tick = time.perf_counter()
        ref = ctx.scf(tolerance=5e-7)
        torch.cuda.synchronize(); ref_s = time.perf_counter() - tick
        f_ref = forces(ctx, ref.density, ref.fock)[0] if a.forces else None
        row = dict(config_id=cid, nao=int(ref.density.shape[0]), ref_builds=int(ref.total_fock_builds),
                   ref_scf_s=round(ref_s, 3))
        nocc = ctx.mol.nelectron // 2
        # Tight fixed point (FP64 mode, 1e-9) as the common truth; distances in the orthonormal frame.
        for tight in (2.5e-7, 3.5e-7):         # the FP32 learned operators set a ~1.5e-7 residual floor
            try:
                truth = DenseRestrictedSCF(ctx.overlap, nocc, tolerance=tight, maximum_iterations=60).converge(
                    ctx.guess, lambda d: ctx.fock(d))
                break
            except ValueError as error:
                print("truth", tight, str(error)[-200:], flush=True)
                continue
        row["truth_tolerance"] = tight
        chol = torch.linalg.cholesky(0.5 * (ctx.overlap + ctx.overlap.mT))

        def distance(state):
            dd = chol.mT @ (state.density - truth.density) @ chol
            occ = (state.energies[:nocc + 5] - truth.energies[:nocc + 5].to(state.energies)).abs().max()
            return dict(density_orth_max=float(dd.abs().max()), density_orth_fro=float(dd.norm()),
                        occ_plus5_energies_max_ha=float(occ), fock_max=float((state.fock - truth.fock).abs().max()))
        row["ref_vs_truth"] = distance(ref)
        for mode, refine_above in (("fp64", 10**9), ("fp32_refined", 0)):
            torch.cuda.synchronize(); tick = time.perf_counter()
            solver = DenseRestrictedSCF(ctx.overlap, nocc, refine_above=refine_above)
            st = solver.converge(ctx.guess, lambda d: ctx.fock(d))
            torch.cuda.synchronize(); wall = time.perf_counter() - tick
            f_new = forces(ctx, st.density, st.fock)[0] if a.forces else None
            row[mode] = dict(
                builds=int(st.total_fock_builds), scf_s=round(wall, 3), vs_truth=distance(st),
                force_max_vs_ref_mev_per_ang=float((f_new - f_ref).abs().max()) * to_mev if a.forces else None,
                final_residual=st.steps[-1].residual_rms,
                residuals=[f"{s.residual_rms:.2e}" for s in st.steps])
        row["ref_residuals"] = [f"{float(s.residual_rms):.2e}" for s in ref.trajectory.steps]
        rows.append(row)
        print(json.dumps(row), flush=True)
        del ctx
        torch.cuda.empty_cache()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
