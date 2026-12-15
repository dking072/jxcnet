#!/usr/bin/env python3
"""Singlet TDA roots and length-gauge oscillator strengths of the model (production runtime) or of its teacher
(GPU4PySCF), for the UV/Vis spectra and oscillator-strength statistics of the paper (Fig. 2).

Engines
  model    any ML-B97K+J checkpoint on the shared production runtime (scripts/runtime_model.py: M1 or M3 settings,
           learned J, pair-RI K0, local one-electron terms); SCF from P0, Davidson TDA (QM9TDA, residual 1e-5), and
           transition dipoles <0|r|X> = sqrt2 sum_ia X_ia (i|r|a) with the exact dipole integrals, X normalized
  teacher  GPU4PySCF RKS + TDA with the model family's functional and basis (m1: wb97xd/def2-svpd; tm:
           b3lyp5/def2-tzvp, all-electron 3d metals), grid level 4, conv_tol 1e-10 (the teacher's SCF escalation of
           scripts/generate_tm_transfer_labels.py), td.oscillator_strength(gauge="length").  Dispersion does not enter
           vertical excitations and is omitted.
Both report f = 2/3 * omega * |mu|^2 (a.u.).

Geometries: a JSON {id: {numbers, positions_ang[, charge]}} (test-suite/00_qm9_test100/inputs), an
extended XYZ with id= and charge= in the comment line (07_tmqm/inputs/tm_tda80.extxyz), or a plain XYZ (--id,
--charge).  One JSON line per structure is appended to --output; structures already there are skipped (resume).

Usage (repository root; the runtime finds its data files in CKPT_DIR, test-suite/common/env.sh):
  python -m scripts.uvvis_oscillators model   GEOMS --checkpoint $CKPT_DIR/m1_joint_6k.pt --roots 5 --output O.jsonl
  python -m scripts.uvvis_oscillators teacher GEOMS --family m1 --roots 5 --output O.jsonl
  ... [--ids A,B] [--roots-for ID=N,...]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np

HA_EV = 27.211386245988
FAMILY = {"m1": dict(xc="wb97xd", basis="def2-svpd"), "tm": dict(xc="b3lyp5", basis="def2-tzvp")}
SYMBOLS = ["X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
           "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br"]


def read_geometries(path, ident=None, charge=0):
    """[(id, numbers, positions_ang, charge)] from a JSON bank, an extended XYZ or a plain XYZ."""
    path = Path(path)
    if path.suffix == ".json":
        d = json.loads(path.read_text())
        return [(k, list(map(int, v["numbers"])), np.asarray(v["positions_ang"], float), int(v.get("charge", 0)))
                for k, v in d.items()]
    lines, out, i = path.read_text().splitlines(), [], 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i])
        head = lines[i + 1]
        rows = [ln.split() for ln in lines[i + 2:i + 2 + n]]
        sym = [r[0] for r in rows]
        num = [int(s) if s.isdigit() else SYMBOLS.index(s.capitalize()) for s in sym]
        pos = np.array([[float(v) for v in r[1:4]] for r in rows])
        m_id, m_q = re.search(r"\bid=(\S+)", head), re.search(r"\bcharge=(-?\d+)", head)
        name = m_id.group(1) if m_id else (ident or f"{path.stem}_{len(out)}")
        out.append((name, num, pos, int(m_q.group(1)) if m_q else charge))
        i += n + 2
    return out


def model_engine(a):
    try:
        import gpu4pyscf.dft  # noqa: F401  (before torch: shared cuSOLVER)
    except ImportError:
        pass
    from scripts.runtime_model import prepare_runtime
    prepare_runtime(a.checkpoint)                    # MLES_FUNCTIONAL etc. before the runtime modules are imported
    import torch
    from scripts.qm9_cs_runtime import GeometryContext
    from scripts.qm9_cs_tda import QM9TDA
    from scripts.runtime_model import context_options, load_runtime_model, release_compositions
    model, settings, options = load_runtime_model(a.checkpoint)
    family = settings["family"]

    def run(name, numbers, pos, charge, roots):
        ctx = GeometryContext(model, numbers, pos, charge=charge, **context_options(settings, options))
        tick = time.perf_counter()
        st = ctx.scf(tolerance=a.scf_tolerance, solver=options["solver"], lindep_threshold=options.get("lindep"))
        scf_s = time.perf_counter() - tick
        nocc = ctx.mol.nelectron // 2
        eps = st.energies.double().cpu().numpy()
        if roots == 0:                                 # frontier orbitals only
            out = dict(nao=int(ctx.mol.nao), scf_s=round(scf_s, 2), e_ev=[], f=[],
                       homo_ev=float(eps[nocc - 1]) * HA_EV, lumo_ev=float(eps[nocc]) * HA_EV)
            del ctx, st
            if family == "tm":
                release_compositions()
            torch.cuda.empty_cache()
            return out
        tda = QM9TDA(ctx, st)
        res = tda.solve(roots=roots, tolerance=a.tda_tolerance, maximum_subspace=max(200, 24 * roots))
        e = res.eigenvalues.double().cpu().numpy()
        x = res.eigenvectors.double()
        with ctx.mol.with_common_orig(np.zeros(3)):
            r = torch.as_tensor(ctx.mol.intor_symmetric("int1e_r", comp=3), device=x.device, dtype=torch.float64)
        r_ov = torch.einsum("pi,xpq,qa->xia", tda.occupied.double(), r, tda.virtual.double())
        xn = x / x.flatten(1).norm(dim=1)[:, None, None]
        mu = np.sqrt(2.0) * torch.einsum("xia,bia->bx", r_ov, xn).cpu().numpy()
        f = 2.0 / 3.0 * e * (mu ** 2).sum(1)
        out = dict(nao=int(ctx.mol.nao), scf_s=round(scf_s, 2), tda_s=round(time.perf_counter() - tick - scf_s, 2),
                   e_ev=(e * HA_EV).tolist(), f=f.tolist(), mu_au=mu.tolist(),
                   homo_ev=float(eps[nocc - 1]) * HA_EV, lumo_ev=float(eps[nocc]) * HA_EV,
                   tda_lindep_threshold=getattr(tda, "lindep_threshold", None),
                   peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        del tda, res, x, ctx, st
        if family == "tm":
            release_compositions()
        torch.cuda.empty_cache()
        return out
    header = dict(engine="model", checkpoint=str(a.checkpoint), family=family, step=settings.get("step"),
                  lindep_mode=os.environ.get("MLES_LINDEP_MODE"), j_grid=os.environ.get("MLES_J_GRID"))
    return run, header


def teacher_engine(a):
    import cupy as cp
    from gpu4pyscf import dft
    from pyscf import gto

    from scripts.generate_tm_transfer_labels import run_scf
    fam = FAMILY[a.family]

    def run(name, numbers, pos, charge, roots):
        mol = gto.M(atom=[(SYMBOLS[z], tuple(p)) for z, p in zip(numbers, pos)], basis=fam["basis"],
                    ecp=fam["basis"] if a.family == "tm" else None, charge=charge, unit="Angstrom", verbose=0)
        mf = dft.RKS(mol, xc=fam["xc"])
        mf.grids.level = 4
        tick = time.perf_counter()
        attempts = run_scf(mf, 1e-10, 100)
        if not mf.converged:
            raise RuntimeError(f"SCF not converged: {attempts}")
        scf_s = time.perf_counter() - tick
        if roots == 0:                                 # frontier orbitals only
            nocc = mol.nelectron // 2
            eps = np.sort(np.asarray(cp.asnumpy(cp.asarray(mf.mo_energy)), float))
            out = dict(nao=int(mol.nao), scf_s=round(scf_s, 2), e_ev=[], f=[], homo_ev=float(eps[nocc - 1]) * HA_EV,
                       lumo_ev=float(eps[nocc]) * HA_EV, scf_attempts=attempts)
            del mf
            cp.get_default_memory_pool().free_all_blocks()
            return out
        td = mf.TDA()
        td.nstates = roots
        td.conv_tol = a.teacher_tda_tolerance
        td.kernel()
        e = np.asarray(cp.asnumpy(cp.asarray(td.e)), float)
        f = np.asarray(cp.asnumpy(cp.asarray(td.oscillator_strength(gauge="length"))), float)
        mu = np.asarray(cp.asnumpy(cp.asarray(td.transition_dipole())), float)
        nocc = mol.nelectron // 2
        eps = np.sort(np.asarray(cp.asnumpy(cp.asarray(mf.mo_energy)), float))
        out = dict(nao=int(mol.nao), scf_s=round(scf_s, 2), tda_s=round(time.perf_counter() - tick - scf_s, 2),
                   e_ev=(e * HA_EV).tolist(), f=f.tolist(), mu_au=mu.tolist(),
                   converged=[bool(c) for c in np.atleast_1d(cp.asnumpy(cp.asarray(td.converged)))],
                   homo_ev=float(eps[nocc - 1]) * HA_EV, lumo_ev=float(eps[nocc]) * HA_EV, scf_attempts=attempts)
        del td, mf
        cp.get_default_memory_pool().free_all_blocks()
        return out
    import gpu4pyscf
    header = dict(engine="teacher", family=a.family, gpu4pyscf=gpu4pyscf.__version__, **fam, grid_level=4)
    return run, header


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("engine", choices=("model", "teacher"))
    p.add_argument("geometries", type=Path)
    p.add_argument("--checkpoint", help="model checkpoint (engine model)")
    p.add_argument("--family", choices=tuple(FAMILY), default="m1", help="teacher functional and basis")
    p.add_argument("--roots", type=int, default=5, help="TDA roots (0: SCF and frontier orbitals only)")
    p.add_argument("--roots-for", default="", help="ID=N,... more roots for some structures (spectra)")
    p.add_argument("--ids", default="", help="comma-separated subset")
    p.add_argument("--id", default=None, help="id of a plain XYZ")
    p.add_argument("--charge", type=int, default=0, help="charge of a plain XYZ")
    p.add_argument("--scf-tolerance", type=float, default=1e-6)
    p.add_argument("--tda-tolerance", type=float, default=1e-5)
    p.add_argument("--teacher-tda-tolerance", type=float, default=1e-6)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    geoms = read_geometries(a.geometries, a.id, a.charge)
    if a.ids:
        keep = a.ids.split(",")
        geoms = [g for g in geoms if g[0] in keep]
    more = dict((k, int(v)) for k, v in (s.split("=") for s in a.roots_for.split(",") if s))
    done = set()
    if a.output.exists():
        done = {json.loads(ln)["id"] for ln in a.output.read_text().splitlines() if ln.strip()
                and "error" not in json.loads(ln) and "id" in json.loads(ln)}
    run, header = model_engine(a) if a.engine == "model" else teacher_engine(a)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("a") as fh:
        if not done:
            fh.write(json.dumps(dict(header=header)) + "\n")
        for name, numbers, pos, charge in geoms:
            if name in done:
                continue
            tick = time.perf_counter()
            roots = more.get(name, a.roots)
            try:
                row = dict(id=name, natoms=len(numbers), charge=charge, roots=roots,
                           **run(name, numbers, pos, charge, roots))
            except Exception as error:  # noqa: BLE001
                row = dict(id=name, natoms=len(numbers), error=f"{type(error).__name__}: {str(error)[:300]}")
            row["seconds"] = round(time.perf_counter() - tick, 1)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(json.dumps({k: row[k] for k in row if k not in ("mu_au", "scf_attempts")}), flush=True)


if __name__ == "__main__":
    main()
