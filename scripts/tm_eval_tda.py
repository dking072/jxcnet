#!/usr/bin/env python3
"""Singlet and triplet TDA of a TM model checkpoint against teacher roots (wave-1 records or transfer labels).

For each complex: the shared production runtime (scripts/runtime_model.py: the TM model's learned B97 and THC K,
integral-free pair-RI K0 = 0.2 K[P0], linear-scaling local one-electron + J0 terms; ``--k0 exact`` /
``--one-electron dense`` are comparison modes), SCF from the free-atom P0, then the lowest singlet
and triplet TDA roots against the teacher's.  Also the HOMO-LUMO gap and the frontier orbital energies.

J (``--j``):
  exact    exact two-electron J in the SCF and, for singlets, the exact Coulomb response (qm9_cs_tda.ExactJResponse);
  learned  the Gaussian-cell J on the learned J grid of the checkpoint itself (MLES_J_GRID=<checkpoint> unless set;
           the checkpoints carry j_master / j_grid), J0 Gaussian reference; MLES_ML_J=0.
Triplets use the spin-flip kernel (B97 f_aa - f_ab and THC exchange, no Coulomb), so they see J only through the
ground state.

Teacher sources:
  records   wave-1 teacher records (``--teacher DIR``; codes from ``--split``/``--set`` or ``--codes``): the lowest
            1-3 triplet roots ``tda_triplet_ev`` (wave 1 has no singlets);
  transfer  transfer labels ``<CODE><suffix>.npz`` in ``--transfer DIR`` (default suffix ``:tda``: 10 singlet + 5
            triplet roots of test complexes; ``:rks`` for the special set): ``tda_singlet_ev`` / ``tda_triplet_ev``.
Complexes whose lowest teacher triplet is negative (RKS -> UKS instability) are flagged ``teacher_unstable`` and
summarized separately.

Usage: tm_eval_tda.py <checkpoint> --free-atoms F.pt --output out.json [--j exact|learned]
       (--teacher DIR [--teacher DIR] (--codes A,B | --split S --set validation) | --transfer DIR [--suffix :tda])
       [--singlets N] [--triplets N] [--min-atoms N] [--max-atoms N] [--shard i/n]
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
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

HA_EV = 27.211386245988


def load_model(checkpoint, j_mode, device):
    """(state, model, options) of a TM checkpoint on the shared production runtime (scripts/runtime_model.py: the
    model's runtime settings, learned J from the checkpoint's own J grid when ``j_mode == "learned"``); ``state``
    carries the step only.  Kept for the evaluation scripts' interface."""
    from scripts.runtime_model import load_runtime_model
    model, settings, options = load_runtime_model(checkpoint, device=device, j_mode=j_mode)
    if settings["family"] != "tm":
        raise ValueError(f"{checkpoint} is not a transition-metal checkpoint")
    return dict(step=settings.get("step"), runtime_settings=settings), model, options


def release_pair_ri_compositions():
    """Drop the runtime's per-composition caches (pair-RI K0 evaluators and the local one-electron element tables; every
    TM complex is a new composition, so GPU memory would grow without bound).  The memory-mapped tables stay."""
    from scripts.runtime_model import release_compositions
    release_compositions()


def metal_of(numbers):
    from pyscf.data.elements import ELEMENTS
    metals = [ELEMENTS[int(z)] for z in numbers if 21 <= int(z) <= 30]
    return ",".join(sorted(set(metals))) or None


def frontier(mo_energy, nocc):
    e = np.sort(np.asarray(mo_energy, dtype=np.float64).ravel())
    return float(e[nocc - 1]) * HA_EV, float(e[nocc]) * HA_EV


def teacher_entries(a):
    """[(code, path)] in size order."""
    if a.transfer is not None:
        found = sorted(a.transfer.glob(f"*{a.suffix}.npz"))
        entries = [(p.name[: -len(f"{a.suffix}.npz")], p) for p in found]
        if a.codes:
            keep = set(a.codes.split(","))
            entries = [e for e in entries if e[0] in keep]
        sized = []
        for code, path in entries:
            meta = json.loads(str(np.load(path)["meta"]))
            if not meta.get("converged", True):
                continue
            sized.append((int(meta["natoms"]), code, path))
    else:
        if a.codes:
            codes = a.codes.split(",")
        else:
            split = json.loads(a.split.read_text())["complexes"]
            codes = [c for c, r in split.items() if r["split"] == a.set]
        sized = []
        for code in codes:
            path = next((d / f"{code}.npz" for d in a.teacher if (d / f"{code}.npz").exists()), None)
            if path is not None:
                sized.append((int(json.loads(str(np.load(path)["meta"]))["natoms"]), code, path))
    sized = [s for s in sorted(sized) if (not a.max_atoms or s[0] <= a.max_atoms) and s[0] >= a.min_atoms]
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        sized = sized[i::n]
    return [(code, path) for _, code, path in sized]


def root_stats(rows, key, stable_only=True):
    """Root-wise MAE / RMSE / max / mean signed error (eV) of sorted model against sorted teacher roots."""
    out = {}
    use = [r for r in rows if f"model_{key}_ev" in r and (not stable_only or not r.get("teacher_unstable"))]
    if not use:
        return out
    depth = max(min(len(r[f"model_{key}_ev"]), len(r[f"teacher_{key}_ev"])) for r in use)
    for k in range(depth):
        err = np.array([r[f"model_{key}_ev"][k] - r[f"teacher_{key}_ev"][k] for r in use
                        if min(len(r[f"model_{key}_ev"]), len(r[f"teacher_{key}_ev"])) > k])
        out[f"root{k + 1}"] = dict(n=int(len(err)), mae=float(np.abs(err).mean()),
                                   rmse=float(np.sqrt((err ** 2).mean())), max=float(np.abs(err).max()),
                                   mse=float(err.mean()))
    err = np.concatenate([np.array(r[f"model_{key}_ev"][:len(r[f"teacher_{key}_ev"])])
                          - np.array(r[f"teacher_{key}_ev"][:len(r[f"model_{key}_ev"])]) for r in use])
    out["all"] = dict(n=int(len(err)), mae=float(np.abs(err).mean()), rmse=float(np.sqrt((err ** 2).mean())),
                      max=float(np.abs(err).max()), mse=float(err.mean()))
    return out


def summarize(rows):
    ok = [r for r in rows if "error" not in r]
    stable = [r for r in ok if not r.get("teacher_unstable")]
    unstable = [r for r in ok if r.get("teacher_unstable")]
    out = dict(complexes=len(ok), stable=len(stable), unstable=len(unstable),
               failures=sum(1 for r in rows if "error" in r))
    for key in ("singlets", "triplets"):
        stats = root_stats(ok, key)
        if stats:
            out[key] = stats
        stats = root_stats(unstable, key, stable_only=False)
        if stats:
            out[f"{key}_teacher_unstable"] = stats
    for key in ("gap", "homo", "lumo"):
        err = np.array([r[f"{key}_error_ev"] for r in stable if r.get(f"{key}_error_ev") is not None])
        if len(err):
            out[f"{key}_ev"] = dict(n=int(len(err)), mae=float(np.abs(err).mean()),
                                    rmse=float(np.sqrt((err ** 2).mean())), max=float(np.abs(err).max()),
                                    mse=float(err.mean()))
    if stable and "t1_error_ev" in stable[0]:     # backward-compatible keys of the step-250 summary
        err = np.array([r["t1_error_ev"] for r in stable if "t1_error_ev" in r])
        out.update(t1_mae_ev=float(np.abs(err).mean()), t1_rmse_ev=float(np.sqrt((err ** 2).mean())),
                   t1_mse_ev=float(err.mean()))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--teacher", type=Path, action="append", default=[])
    p.add_argument("--transfer", type=Path, default=None)
    p.add_argument("--suffix", default=":tda")
    p.add_argument("--free-atoms", type=Path, default=None, help="default: the model's bank (runtime settings)")
    p.add_argument("--codes", default="")
    p.add_argument("--split", type=Path, default=Path("data/manifests/tm_wave1_split_labelled_20261014.json"))
    p.add_argument("--set", default="validation")
    p.add_argument("--min-atoms", type=int, default=0)
    p.add_argument("--max-atoms", type=int, default=0)
    p.add_argument("--shard", default="", help="i/n: every n-th complex from i (size order)")
    p.add_argument("--roots", type=int, default=None, help="alias of --triplets (old interface)")
    p.add_argument("--singlets", type=int, default=None, help="default: the teacher's singlet root count")
    p.add_argument("--triplets", type=int, default=None, help="default: the teacher's triplet root count (max 5)")
    p.add_argument("--j", choices=("exact", "learned"), default="exact")
    p.add_argument("--lindep-mode", choices=("hard", "smooth"), default=None,
                   help="MLES_LINDEP_MODE (smooth: scripts/smooth_metric.py with lindep auto)")
    p.add_argument("--smooth-taus", default=None, help="MLES_SMOOTH_TAUS (TM default 1e-3; the runtime ladder 1e-4,1e-3 is M1's)")
    p.add_argument("--smooth-profile", choices=("gauss", "step"), default=None,
                   help="MLES_SMOOTH_PROFILE (scripts/smooth_metric.py; default gauss)")
    p.add_argument("--smooth-width", default=None, help="MLES_SMOOTH_WIDTH (step profile, relative)")
    p.add_argument("--guess", choices=("p0", "teacher"), default="p0",
                   help="SCF start: the free-atom P0 (default) or the teacher record's density (mo_coeff_occ; "
                        "wave-1 / :rks records): does the model keep the teacher's RKS solution")
    p.add_argument("--lindep", default="", help="MLES_LINDEP_THRESHOLD: SCF canonical-orthogonalization threshold "
                   "(default auto: full basis below 30 atoms, 1e-4 then 1e-3 above)")
    p.add_argument("--one-electron", choices=("local", "dense"), default="local",
                   help="one-electron + J0 terms: linear-scaling local (the production runtime, default) or dense PySCF "
                        "(comparison mode)")
    p.add_argument("--k0", choices=("exact", "pair_ri"), default="pair_ri",
                   help="K0 = 0.2 K[P0]: integral-free pair-RI tables (default: the model's, or --pair-ri-tables) or exact "
                        "(GPU4PySCF, comparison mode)")
    p.add_argument("--pair-ri-tables", default=os.environ.get("MLES_PAIR_RI_TABLES", ""))
    p.add_argument("--scf-tolerance", type=float, default=1e-6)
    p.add_argument("--tda-lindep", default="",
                   help="MLES_TDA_LINDEP: TDA virtual space without overlap eigenvalues below this (from 30 atoms on; "
                        "the THC exchange cannot represent transitions into near-null diffuse combinations)")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.tda_lindep:
        os.environ["MLES_TDA_LINDEP"] = a.tda_lindep
    if a.roots is not None and a.triplets is None:
        a.triplets = a.roots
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
    from scripts.qm9_cs_runtime import GeometryContext, lindep_mode, lindep_telemetry
    from scripts.qm9_cs_tda import QM9TDA
    device = torch.device("cuda")
    state, model, options = load_model(a.checkpoint, a.j, device)
    entries = teacher_entries(a)
    rows = json.loads(a.output.read_text())["rows"] if a.output.exists() else []
    rows = [r for r in rows if "error" not in r]       # failed complexes are retried on resume
    done = {r["code"] for r in rows}
    header = dict(checkpoint=str(a.checkpoint), step=state.get("step"), j=a.j, k0=a.k0, one_electron=a.one_electron,
                  lindep=os.environ.get("MLES_LINDEP_THRESHOLD", "auto"),
                  lindep_mode=lindep_mode(),
                  smooth_taus=os.environ.get("MLES_SMOOTH_TAUS"), smooth_profile=os.environ.get("MLES_SMOOTH_PROFILE", "gauss"), guess=a.guess,
                  j_grid=os.environ.get("MLES_J_GRID") if a.j == "learned" else None,
                  source=str(a.transfer) if a.transfer else "records", suffix=a.suffix if a.transfer else None,
                  tda_lindep=os.environ.get("MLES_TDA_LINDEP"))
    for code, path in entries:
        if code in done:
            continue
        t = np.load(path)
        meta = json.loads(str(t["meta"]))
        teacher_s = [float(x) for x in (meta.get("tda_singlet_ev") or [])]
        teacher_t = [float(x) for x in (meta.get("tda_triplet_ev") or [])]
        n_s = len(teacher_s) if a.singlets is None else min(a.singlets, len(teacher_s))
        n_t = min(len(teacher_t), 5) if a.triplets is None else min(a.triplets, len(teacher_t))
        if not (n_s or n_t):
            continue
        tick = time.perf_counter()
        ctx = st = tda_solver = sol = None
        try:
            ctx = GeometryContext(model, t["numbers"], np.asarray(t["positions_ang"]), charge=int(meta["charge"]),
                                  one_electron=a.one_electron, k0_mode=a.k0, j_mode=a.j)
            start = None
            if a.guess == "teacher" and "mo_coeff_occ" in t.files:
                c0 = torch.as_tensor(np.asarray(t["mo_coeff_occ"]), device=device, dtype=torch.float64)
                start = 2.0 * c0 @ c0.mT
            st = ctx.scf(tolerance=a.scf_tolerance, solver=options["solver"], lindep_threshold=options.get("lindep"),
                         guess=start)
            scf_s = time.perf_counter() - tick
            nocc = ctx.mol.nelectron // 2
            eps = st.energies.double().cpu().numpy()
            homo, lumo = float(eps[nocc - 1]) * HA_EV, float(eps[nocc]) * HA_EV
            row = dict(code=code, metal=meta.get("metal") or metal_of(t["numbers"]), natoms=int(meta["natoms"]),
                       nao=int(ctx.mol.nao), charge=int(meta["charge"]), j=a.j,
                       scf_builds=int(ctx.timings.get("fock_builds", 0)), scf_s=round(scf_s, 1),
                       scf_residual=float(st.steps[-1].residual_rms) if getattr(st, "steps", None) else None,
                       lindep_removed=int(ctx.timings.get("lindep_removed", 0)), lindep=lindep_telemetry(ctx),
                       homo_ev=homo, lumo_ev=lumo, gap_ev=lumo - homo,
                       teacher_gap_ev=meta.get("homo_lumo_gap_ev"))
            if "mo_energy" in t.files:
                th, tl = frontier(t["mo_energy"], int(meta.get("nelectron", ctx.mol.nelectron)) // 2)
                row.update(teacher_homo_ev=th, teacher_lumo_ev=tl, homo_error_ev=homo - th, lumo_error_ev=lumo - tl)
            if row["teacher_gap_ev"] is not None:
                row["gap_error_ev"] = row["gap_ev"] - row["teacher_gap_ev"]
            for key, n, teacher, triplet in (("singlets", n_s, teacher_s, False), ("triplets", n_t, teacher_t, True)):
                if not n:
                    continue
                tock = time.perf_counter()
                tda_solver = QM9TDA(ctx, st, triplet=triplet)
                sol = tda_solver.solve(roots=n, tolerance=1e-5, maximum_subspace=max(200, 24 * n))
                row[f"model_{key}_ev"] = [float(w) * HA_EV for w in sol.eigenvalues]
                row[f"teacher_{key}_ev"] = teacher[:n]
                row[f"{key}_s"] = round(time.perf_counter() - tock, 1)
                row["tda_lindep_threshold"] = getattr(tda_solver, "lindep_threshold", None)
                tda_solver = sol = None          # the solver holds the context and its kernel tables
            if n_t:
                row["teacher_unstable"] = bool(teacher_t[0] < 0)
                row["t1_error_ev"] = row["model_triplets_ev"][0] - teacher_t[0]
            if n_s:
                row["s1_error_ev"] = row["model_singlets_ev"][0] - teacher_s[0]
                if meta.get("tda_singlet_oscillator"):
                    row["teacher_singlet_oscillator"] = [float(f) for f in meta["tda_singlet_oscillator"][:n_s]]
            row["seconds"] = round(time.perf_counter() - tick, 1)
            row["gpu_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        except Exception as error:   # noqa: BLE001
            row = dict(code=code, natoms=int(meta["natoms"]), error=f"{type(error).__name__}: {str(error)[:300]}")
        # a failed complex (e.g. out of memory) must not keep its context alive into the next one
        ctx = st = tda_solver = sol = None
        import gc
        gc.collect()
        rows.append(row)
        print(json.dumps(row), flush=True)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(dict(**header, rows=rows), indent=1))
        release_pair_ri_compositions()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    summary = summarize(rows)
    print(json.dumps(summary), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(**header, rows=rows, summary=summary), indent=1))


if __name__ == "__main__":
    main()
