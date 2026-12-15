#!/usr/bin/env python3
"""QUEST transfer: the linear runtime's singlet TDA against its teacher (GPU4PySCF wB97X-D/def2-SVPD TDA, grid 4)
at the QUEST geometries (scripts/build_quest_manifest.py).

Roots are matched by the S-metric overlap of AO transition densities (Hungarian assignment), which needs no
symmetry labels; teacher roots, amplitudes and orbitals are saved so that QUEST state assignment (and the
teacher-vs-TBE comparison) can be done afterwards.  Usage:
  benchmark_quest_fidelity.py <checkpoint> <manifest.json> --output <dir> [--roots 10] [--molecules N]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

HA_EV = 27.211386245988


def teacher_tda(numbers, positions_ang, roots, grid_level=4, triplet=False):
    import cupy as cp
    from gpu4pyscf import dft
    from model.integrals.one_electron import build_mol
    mol = build_mol(tuple(int(z) for z in numbers), np.asarray(positions_ang) / 0.529177210903, "def2-svpd")
    mf = dft.RKS(mol, xc="wb97xd")
    mf.grids.level = grid_level
    mf.conv_tol = 1e-10
    tick = time.perf_counter()
    mf.kernel()
    scf_s = time.perf_counter() - tick
    td = mf.TDA()
    td.singlet = not triplet
    td.nstates = roots
    tick = time.perf_counter()
    td.kernel()
    tda_s = time.perf_counter() - tick
    occ = cp.asnumpy(mf.mo_occ) > 1.5
    c = cp.asnumpy(mf.mo_coeff)
    e = cp.asnumpy(mf.mo_energy)
    amplitudes = np.stack([cp.asnumpy(xy[0]).reshape(int(occ.sum()), -1) for xy in td.xy])
    out = dict(roots_ev=(cp.asnumpy(td.e) * HA_EV).tolist(), converged=bool(np.all(cp.asnumpy(td.converged))),
               scf_converged=bool(mf.converged), occupied=c[:, occ], virtual=c[:, ~occ], amplitudes=amplitudes,
               overlap=mol.intor("int1e_ovlp"), seconds=dict(scf=scf_s, tda=tda_s),
               homo_ev=float(e[occ].max() * HA_EV), lumo_ev=float(e[~occ].min() * HA_EV))
    cp.get_default_memory_pool().free_all_blocks()
    return out


def transition_densities(occupied, virtual, amplitudes):
    x = amplitudes.reshape(len(amplitudes), occupied.shape[1], virtual.shape[1])
    return np.einsum("po,kov,qv->kpq", occupied, x, virtual)


def match(model, teacher, overlap):
    """Hungarian assignment of model to teacher roots by |<T_m, T_t>_S| / (|T_m| |T_t|)."""
    from scipy.optimize import linear_sum_assignment
    tm = transition_densities(*model)
    tt = transition_densities(*teacher)

    def inner(a, b):        # <a_k, b_l>_S = tr(a_k S b_l^T S): batched GEMMs, O(l n^3 + k l n^2)
        sbs = overlap[None] @ b @ overlap[None]
        return a.reshape(len(a), -1) @ sbs.reshape(len(b), -1).T
    o = np.abs(inner(tm, tt)) / np.sqrt(np.outer(np.diag(inner(tm, tm)), np.diag(inner(tt, tt))))
    rows, cols = linear_sum_assignment(-o)
    return rows, cols, o[rows, cols]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("manifest", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--roots", type=int, default=10)
    p.add_argument("--molecules", type=int, default=0)
    p.add_argument("--only", default="", help="comma-separated molecule ids")
    p.add_argument("--task", type=int, default=0, help="round-robin share --task of --tasks (array jobs: own --output)")
    p.add_argument("--tasks", type=int, default=1)
    p.add_argument("--triplet", action="store_true", help="triplet TDA (teacher singlet=False; model spin-flip "
                   "B97 kernel, no Coulomb term)")
    a = p.parse_args()
    from gpu4pyscf import dft as _gpu  # noqa: F401
    import torch
    from scripts.check_qm9_cs_dense_scf import load_model
    from scripts.check_qm9_cs_linear_runtime import configure
    from scripts.qm9_cs_runtime import GeometryContext
    from scripts.qm9_cs_tda import QM9TDA
    model = load_model(a.checkpoint)
    options = configure(model, "linear")
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "teacher").mkdir(exist_ok=True)
    (a.output / "rows.jsonl").touch()
    log = (a.output / "rows.jsonl").open("a")
    done = {json.loads(line)["id"] for line in open(a.output / "rows.jsonl")} if (a.output / "rows.jsonl").stat().st_size else set()
    manifest = json.loads(a.manifest.read_text())
    if a.only:
        manifest = [m for m in manifest if m["id"] in a.only.split(",")]
    manifest = manifest[a.task::a.tasks]
    warm = True
    for entry in manifest[:a.molecules or None]:
        if entry["id"] in done:
            continue
        numbers, positions = entry["numbers"], np.asarray(entry["positions_ang"])
        nroots = min(a.roots, max(1, (sum(numbers) // 2) * 4))
        row = dict(id=entry["id"], atoms=len(numbers), quest_states=len(entry["states"]))
        try:
            cache = a.output / "teacher" / f"{entry['id']}.npz"
            if cache.exists():
                teacher = dict(np.load(cache))
                teacher["roots_ev"] = teacher["roots_ev"].tolist()
            else:
                if warm:                  # CuPy kernel caches, untimed
                    teacher_tda(numbers, positions, nroots, triplet=a.triplet)
                teacher = teacher_tda(numbers, positions, nroots, triplet=a.triplet)
                np.savez(cache, **{k: (np.asarray(v) if k != "seconds" else np.asarray(json.dumps(v))) for k, v in teacher.items()})
            orbital = {}

            def model_tda():
                ctx = GeometryContext(model, numbers, positions, k0_mode="pair_ri",
                                      one_electron=options["one_electron"])
                scf = ctx.scf(tolerance=5e-7, solver=options["solver"], lindep_threshold=options.get("lindep"))
                tda = QM9TDA(ctx, scf, triplet=a.triplet)
                nocc = ctx.mol.nelectron // 2
                e = scf.energies.double().cpu().numpy()
                orbital.update(homo_ev=float(e[nocc - 1] * HA_EV), lumo_ev=float(e[nocc] * HA_EV),
                               lindep=ctx.timings.get("lindep_threshold"),
                               lindep_removed=int(ctx.timings.get("lindep_removed", 0)),
                               smooth_tau=ctx.timings.get("smooth_tau"),
                               smooth_softened=ctx.timings.get("smooth_softened"),
                               spurious_virtual_restart=ctx.timings.get("spurious_virtual_restart"),
                               near_null_virtual_weight=ctx.timings.get("near_null_virtual_weight"))
                return tda, tda.solve(roots=nroots, tolerance=1e-5, maximum_subspace=max(200, 8 * nroots))
            if warm:                          # compilation, untimed
                model_tda()
                warm = False
            torch.cuda.synchronize(); tick = time.perf_counter()
            tda, roots = model_tda()
            torch.cuda.synchronize(); model_s = time.perf_counter() - tick
            model_roots = (roots.eigenvalues.double().cpu().numpy() * HA_EV)
            model_states = (tda.occupied.double().cpu().numpy(), tda.virtual.double().cpu().numpy(),
                            roots.eigenvectors.double().cpu().numpy())
            rows, cols, overlaps = match(model_states, (teacher["occupied"], teacher["virtual"], teacher["amplitudes"]),
                                         np.asarray(teacher["overlap"]))
            teacher_roots = np.asarray(teacher["roots_ev"])
            row.update(model_roots_ev=model_roots.tolist(), teacher_roots_ev=teacher_roots.tolist(),
                       matched=[dict(model=int(r), teacher=int(c), overlap=float(o),
                                     error_ev=float(model_roots[r] - teacher_roots[c]))
                                for r, c, o in zip(rows, cols, overlaps)],
                       ordered_error_ev=(model_roots - teacher_roots[:len(model_roots)]).tolist(), model_seconds=model_s,
                       teacher_seconds=(json.loads(str(teacher["seconds"])) if not isinstance(teacher["seconds"], dict)
                                        else teacher["seconds"]), gpu=torch.cuda.get_device_name(0),
                       triplet=a.triplet, model_orbitals=orbital,
                       teacher_orbitals={k: float(teacher[k]) for k in ("homo_ev", "lumo_ev") if k in teacher})
        except Exception as error:   # noqa: BLE001  (record and continue)
            row["error"] = repr(error)[:300]
        log.write(json.dumps(row) + "\n"); log.flush()
        print(json.dumps({k: v for k, v in row.items() if k not in ("matched",)})[:300], flush=True)


if __name__ == "__main__":
    main()
