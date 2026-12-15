#!/usr/bin/env python3
"""End-to-end check of the integrated linear-scaling runtime against the accepted dense runtime.

Accepted ("dense") configuration: dense B97 AO collocation, dense THC K, dense Gaussian-cell J (below
40k points), CPU PySCF one-electron + GPU4PySCF J0, reference SCF solver.  Linear configuration:

  * tiled B97 grid               scripts/qm9_b97_tiled.py            (model.set_b97_execution("tiled"))
  * linear THC K                 scripts/qm9_k_thc_linear.py         (model.set_k_execution("linear"))
  * linear Gaussian-cell J       scripts/qm9_cell_j_linear.py        (j_cell.linear_min_points = 0)
  * local one-electron + J0      scripts/qm9_local_one_electron.py   (GeometryContext(one_electron="local"))
  * pair-RI K0 without size limit model/hybrid/pair_ri_exchange.py
  * dense SCF linear algebra     scripts/qm9_cs_dense_scf.py         (ctx.scf(solver="dense"))

Per molecule and configuration: SCF builds, per-stage timing and peak memory, force / Fock-in-teacher-MO /
HOMO-LUMO / dipole errors against the teacher, and the dense-vs-linear differences.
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
AU_DEBYE = 2.541746473


def configure(model, mode):
    import torch
    if mode == "dense":
        model.set_b97_execution("dense")
        model.set_k_execution("dense")
        if model.j_cell is not None:
            model.j_cell.linear_min_points = 40000
        if getattr(model.j, "trunk", None) is not None:
            model.j.trunk.sparse_edge_scalars = False
        return dict(one_electron="dense", solver="cdiis")
    from scripts.qm9_b97_tiled import TiledOptions
    gemm = os.environ.get("MLES_TILED_GEMM_DTYPE", "float32")
    model.set_b97_execution("tiled", TiledOptions(gemm_dtype=None if gemm == "float64" else getattr(torch, gemm)))
    model.set_k_execution("linear")
    if model.j_cell is not None:
        model.j_cell.linear_min_points = int(os.environ.get("MLES_CELL_J_LINEAR_MIN_POINTS", "0"))
    # MLES_J_GRID=<train_qm9_j_grid.py checkpoint>: the cell J on its learned J grid, with the charge mode it was
    # trained for; MLES_ML_J=0 drops the ML-J readout (cell J alone).
    j_grid = os.environ.get("MLES_J_GRID", "")
    if j_grid and model.j_cell is not None and getattr(model, "j_grid_master", None) is None:
        charge = torch.load(j_grid, map_location="cpu", weights_only=False).get("args", {}).get("charge", "ao")
        model.attach_j_grid(j_grid)
        model.j_cell.charge, model.j_cell.neutralize = charge, charge != "raw"
    if getattr(model, "j_grid_master", None) is not None:
        # value-only J passes tolerate looser AO screening than B97: 1e-5 cuts them ~35% (c24 11.9 -> 7.7 ms) for
        # <= 0.03 meV/A in the cell-J force (MLES_J_AO_THRESHOLD)
        from dataclasses import replace
        model.j_execution = replace(model.b97_execution,
                                    ao_threshold=float(os.environ.get("MLES_J_AO_THRESHOLD", "1e-5")))
    if os.environ.get("MLES_ML_J", "1") == "0":
        model.j = None
    # MLES_B97_GRID=<file with a "b97_heads" entry>: these B97 CDF heads replace the model's (trunk unchanged)
    b97_grid = os.environ.get("MLES_B97_GRID", "")
    if b97_grid and not getattr(model, "_b97_grid_loaded", False):
        heads = {n: v for n, v in model.master.named_parameters() if not n.startswith("backbone.")}
        with torch.no_grad():
            for n, v in torch.load(b97_grid, map_location="cpu", weights_only=False)["b97_heads"].items():
                heads[n].copy_(v.to(heads[n]))
        model._b97_grid_loaded = True
    # MLES_THC_PAIR_CUTOFF_ANG: THC K pair range of the ground-state functional (analytic pair couplings; the
    # checkpoint was trained at 6 A).  Organic default 12 A: the 6 A range drops the
    # long-range (100% HF) exchange of pi systems longer than ~6 A and closes their HOMO-LUMO gap (octatetraene
    # -0.18, indacene -0.26 eV; 3-hydroxyflavone S1 -0.2 eV, S1 forces ~110 meV/A); 12 A restores the gaps to
    # <= 0.035 eV and QUEST singlets 0.059 -> 0.040 eV RMS for <= 3% cost at <= 30 atoms (16 A changes nothing
    # further).  Set 6 for the accepted (training) range; W64 costs ~+15% at 10 A.
    model.config["thc_pair_cutoff_angstrom"] = float(os.environ.get("MLES_THC_PAIR_CUTOFF_ANG", "12"))
    # MLES_TDA_PAIR_CUTOFF_ANG (default 10): the excitation kernel's THC pair range when it exceeds the ground-state
    # range (TDA action and the excited-state Lagrangian's omega terms, a context derived from the ground one with a
    # longer pair list); with the 12 A ground default the kernel uses the ground range.  W16 S1 roots 0.127 -> 0.040
    # eV RMS at 6 A ground / 10 A kernel.
    model.tda_pair_cutoff_ang = float(os.environ.get("MLES_TDA_PAIR_CUTOFF_ANG", "10"))
    model.tda_pair_cutoff_exact = os.environ.get("MLES_TDA_PAIR_CUTOFF_EXACT", "0") == "1"
    # MLES_TDA_LINDEP (experimental, default off): a TDA virtual space without near-null diffuse combinations
    # (removes the spurious W16 rare-contact_0078 root at a 10 A TDA range), but its excited-state forces fail FD
    # (510 / 137 meV/A): the restricted subspace moves with the geometry and omega is no longer invariant to
    # virtual-virtual rotations, so the co-rotating Lagrangian misses that term.  Roots only.
    tda_lindep = os.environ.get("MLES_TDA_LINDEP", "none")
    model.tda_lindep_threshold = None if tda_lindep in ("", "none") else float(tda_lindep)
    if getattr(model.j, "trunk", None) is not None:
        model.j.trunk.sparse_edge_scalars = True       # O(edges) native edge features for the ML-J readout
    # "auto" (GeometryContext.scf): the full basis below 30 atoms (QM9 sizes: the training and reference
    # conditions; truncation degrades diffuse excited states), 1e-4 from 30 atoms on, where near-null diffuse
    # combinations absent from QM9 carry K0 / learned-operator errors amplified by 1/s (cholesterol forces
    # 237 -> 41 meV/A).  A number or "none" overrides.
    lindep = os.environ.get("MLES_LINDEP_THRESHOLD", "auto")
    return dict(one_electron="local", solver="dense",
                lindep=None if lindep in ("", "none") else ("auto" if lindep == "auto" else float(lindep)))


def evaluate(model, mode, numbers, positions, teacher, *, with_forces=True, compare=False):
    import torch
    from scripts.qm9_cs_runtime import GeometryContext, force_graph_max_atoms, forces
    options = configure(model, mode)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    out, memory = dict(mode=mode), {}
    stage = "context"
    try:
        torch.cuda.synchronize(); tick = time.perf_counter()
        # linear runtime: keep the geometry graph of the context for the force backward (MLES_FORCE_GRAPH=0: rebuild).
        # Above MLES_FORCE_GRAPH_MAX_ATOMS (default 600) memory, not time, limits: the graph is rebuilt in forces().
        keep = (mode == "linear" and with_forces and os.environ.get("MLES_FORCE_GRAPH", "1") == "1"
                and len(numbers) <= force_graph_max_atoms())
        ctx = GeometryContext(model, numbers, positions, k0_mode=os.environ.get("MLES_K0_MODE", "pair_ri"),
                              one_electron=options["one_electron"], keep_force_graph=keep)
        torch.cuda.synchronize(); out["context_s"] = time.perf_counter() - tick
        memory["context"] = torch.cuda.max_memory_allocated() / 2**30
        memory["context_held"] = torch.cuda.memory_allocated() / 2**30
        stage = "scf"
        tick = time.perf_counter()
        scf = ctx.scf(solver=options["solver"], lindep_threshold=options.get("lindep"))
        out["lindep_removed"] = int(ctx.timings.get("lindep_removed", 0))
        out["lindep_threshold"] = ctx.timings.get("lindep_threshold")
        for key in ("smooth_tau", "smooth_softened", "smooth_smin", "smooth_restarts", "near_null_virtual_weight"):
            if key in ctx.timings:
                out[key] = ctx.timings[key]
        torch.cuda.synchronize(); out["scf_s"] = time.perf_counter() - tick
        memory["scf"] = torch.cuda.max_memory_allocated() / 2**30
        out["fock_builds"] = int(ctx.timings["fock_builds"])
        f, ftime = None, {}
        if with_forces:
            stage = "forces"
            if mode == "linear" and os.environ.get("MLES_RELEASE_SCF_CACHES", "1") == "1":
                ctx.release_scf_caches()      # ground state only: the force pass builds its own live graph
                if teacher is None and not compare and hasattr(scf, "release_eigensystem"):
                    scf.release_eigensystem()     # timing runs: no orbital energies needed
            memory["forces_start_held"] = torch.cuda.memory_allocated() / 2**30
            torch.cuda.reset_peak_memory_stats()
            tick = time.perf_counter()
            f, ftime, _ = forces(ctx, scf.density, scf.fock,
                                 retained_occupied=getattr(scf, "retained_occupied", None))
            torch.cuda.synchronize(); out["forces_s"] = time.perf_counter() - tick
            memory["forces"] = torch.cuda.max_memory_allocated() / 2**30
    except Exception as error:
        error.args = (f"[stage {stage}; peak so far {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB; "
                      f"held {torch.cuda.memory_allocated() / 2**30:.1f} GiB] " + str(error),) + error.args[1:]
        raise
    out["peak_gib"] = {k: round(v, 2) for k, v in memory.items()}
    out["timings_ms"] = {k: round(v, 1) for k, v in {**ctx.timings, **ftime}.items() if k.endswith("_ms")}
    out["held_gib"] = {k: round(v, 2) for k, v in ctx.timings.items() if k.endswith("_held_gib")}
    nocc = ctx.mol.nelectron // 2
    state = dict(density=scf.density.double(), fock=scf.fock.double(),
                 energies=scf.energies.double() if (teacher is not None or compare) else None,
                 force=None if f is None else f.double(), nocc=nocc, overlap=ctx.overlap.double())
    if teacher is not None:
        c = np.asarray(teacher["mo_coeff"])
        occ = np.asarray(teacher["mo_occ"]) > 1.5
        fmo = c.T @ scf.fock.double().cpu().numpy() @ c
        dev = (fmo - np.diag(np.asarray(teacher["mo_energy"]))) * 1000
        e, te = scf.energies.double().cpu().numpy(), np.asarray(teacher["mo_energy"])
        if getattr(ctx, "smooth", None) is not None:
            # the same blocks of the Fock without the smooth metric's penalty lambda(S) (part of the variational
            # functional, but no physical operator; it lifts the near-null directions)
            bare = c.T @ (scf.fock.double() - ctx.smooth.penalty.to(scf.fock.device)).cpu().numpy() @ c
            devb = (bare - np.diag(np.asarray(teacher["mo_energy"]))) * 1000
            out.update(ov_bare_mha=float(np.sqrt(np.mean(devb[np.ix_(occ, ~occ)] ** 2))),
                       oo_bare_mha=float(np.sqrt(np.mean(devb[np.ix_(occ, occ)] ** 2))),
                       low_vv_bare_mha=float(np.sqrt(np.mean(devb[np.ix_(~occ, ~occ)][:26, :26] ** 2))))
        out.update(oo_mha=float(np.sqrt(np.mean(dev[np.ix_(occ, occ)] ** 2))),
                   ov_mha=float(np.sqrt(np.mean(dev[np.ix_(occ, ~occ)] ** 2))),
                   low_vv_mha=float(np.sqrt(np.mean(dev[np.ix_(~occ, ~occ)][:26, :26] ** 2))),
                   homo_error_ev=float((e[nocc - 1] - te[nocc - 1]) * HA_EV),
                   lumo_error_ev=float((e[nocc] - te[nocc]) * HA_EV))
        if f is not None:
            err = (f.double().cpu().numpy() - np.asarray(teacher["forces_ha_per_ang"]) * BOHR_ANG) * HA_TO_MEV_PER_ANG
            out.update(force_rmse_mev_per_ang=float(np.sqrt(np.mean(err ** 2))),
                       force_max_mev_per_ang=float(np.abs(err).max()), force_sq_sum=float(np.sum(err ** 2)),
                       force_count=int(err.size))
        dip = ctx.mol.intor("int1e_r", comp=3)
        nuclear = (ctx.mol.atom_charges()[:, None] * ctx.mol.atom_coords()).sum(0)
        model_dip = nuclear - np.einsum("xij,ij->x", dip, scf.density.double().cpu().numpy())
        teacher_dip = nuclear - np.einsum("xij,ij->x", dip, np.asarray(teacher["p_alpha"]) + np.asarray(teacher["p_beta"]))
        out["dipole_error_debye"] = float(np.linalg.norm(model_dip - teacher_dip) * AU_DEBYE)
    del ctx, scf
    return out, state


def difference(a, b):
    import torch
    chol = torch.linalg.cholesky(0.5 * (a["overlap"] + a["overlap"].mT))
    dd = chol.mT @ (a["density"] - b["density"]) @ chol
    n = a["nocc"]
    out = dict(density_orth_max=float(dd.abs().max()),
               occ_plus5_energies_max_mha=1000 * float((a["energies"][:n + 5] - b["energies"][:n + 5]).abs().max()),
               homo_lumo_diff_mev=[1000 * HA_EV * float(a["energies"][n - 1 + k] - b["energies"][n - 1 + k]) for k in (0, 1)])
    if a["force"] is not None and b["force"] is not None:
        df = (a["force"] - b["force"]) * HA_TO_MEV_PER_ANG
        out.update(force_diff_max_mev_per_ang=float(df.abs().max()),
                   force_diff_rms_mev_per_ang=float(df.square().mean().sqrt()))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--split", default="validation")
    p.add_argument("--molecules", type=int, default=10)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--teacher-dir", type=Path, help="teacher records (*.npz) instead of a QM9 split")
    p.add_argument("--geometries", type=Path, help="geometry JSON without teachers (timing only)")
    p.add_argument("--modes", nargs="+", default=["dense", "linear"])
    p.add_argument("--no-forces", action="store_true")
    p.add_argument("--repeat", action="store_true",
                   help="also time a second, warm call at a 1e-3 A displaced geometry (MD-like per-step cost)")
    p.add_argument("--memory-fraction", type=float, default=0.0)
    p.add_argument("--emulate", action="store_true", help="cuBLAS FP64 fixed-point emulation (set before any handle)")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.emulate:
        os.environ.setdefault("CUBLAS_EMULATE_DOUBLE_PRECISION", "1")
        os.environ.setdefault("CUBLAS_EMULATION_STRATEGY", "eager")
    from gpu4pyscf import dft as _gpu  # noqa: F401  (GPU authority before torch)
    import torch
    from scripts.check_qm9_cs_dense_scf import load_model
    if a.memory_fraction:
        torch.cuda.set_per_process_memory_fraction(a.memory_fraction)
    model = load_model(a.checkpoint)
    if (os.environ.get("MLES_LOCALJ_ZERO_GLOBAL") == "1" and hasattr(model.j, "readout")
            and getattr(model.j.readout, "global_terms", True)):
        with torch.no_grad():                  # diagnostic: drop the non-size-extensive global charge-excess terms
            model.j.readout.global_xx.zero_()
            model.j.readout.global_xq.zero_()
    if a.geometries:
        rows = json.loads(a.geometries.read_text())
        items = [(cid, rows[cid], None) for cid in list(rows)[a.start:a.start + a.molecules]]
    elif a.teacher_dir:
        ids = sorted(path.stem for path in a.teacher_dir.glob("*.npz"))[a.start:a.start + a.molecules]
        items = [(cid, None, dict(np.load(a.teacher_dir / f"{cid}.npz"))) for cid in ids]
    else:
        from scripts.train_qm9_cs import Records
        records = Records(use_extension=True)
        ids = records.available(a.split)[a.start:a.start + a.molecules]
        items = [(cid, None, records.load(cid)["teacher"]) for cid in ids]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    rows_out = []
    for cid, geometry, teacher in items:
        source = teacher if teacher is not None else geometry
        numbers, positions = np.asarray(source["numbers"]), np.asarray(source["positions_ang"])
        row = dict(config_id=cid, atoms=int(len(numbers)))
        states = {}
        for mode in a.modes:
            try:
                row[mode], states[mode] = evaluate(model, mode, numbers, positions, teacher,
                                                   with_forces=not a.no_forces, compare=len(a.modes) > 1)
            except (torch.OutOfMemoryError, ValueError, RuntimeError, NotImplementedError) as error:
                row[mode] = dict(error=f"{type(error).__name__}: {str(error).splitlines()[0][:240]}")
                torch.cuda.empty_cache()
        if a.repeat:
            for mode in a.modes:
                if "error" in row.get(mode, {}):
                    continue
                try:
                    warm, _ = evaluate(model, mode, numbers, positions + 1e-3, None, with_forces=not a.no_forces)
                    row[mode]["repeat"] = {k: warm[k] for k in ("context_s", "scf_s", "forces_s", "fock_builds", "peak_gib")
                                           if k in warm}
                except (torch.OutOfMemoryError, ValueError, RuntimeError) as error:
                    row[mode]["repeat"] = dict(error=str(error)[:200])
                torch.cuda.empty_cache()
        if "dense" in states and "linear" in states:
            row["linear_vs_dense"] = difference(states["linear"], states["dense"])
        rows_out.append(row)
        print(json.dumps(row), flush=True)
        del states
        torch.cuda.empty_cache()
        a.output.write_text(json.dumps(rows_out, indent=1))


if __name__ == "__main__":
    main()
