#!/usr/bin/env python3
"""Transition-metal teacher labels: GPU4PySCF B3LYP5/def2-TZVP (+ D3(BJ) as an exact add-on) for tmQM complexes.

Teacher convention (fixed here, recorded in every file):
- xc "b3lyp5" (0.2 HF + 0.08 Slater + 0.72 B88, 0.81 LYP + 0.19 VWN5), spelled explicitly because PySCF's plain
  "b3lyp" alias depends on a config flag (VWN3 by default);
- basis and ECP def2-TZVP (all-electron for the 3d series), spherical AOs;
- RKS closed-shell singlet, as tmQM; grids level 4 with grid response in every gradient; no density fitting;
- D3(BJ) with the B3LYP parameters (simple-dftd3), computed separately: it does not change the density, and the
  model treats it as an exact term.

Per complex, at the converged density P (closed shell, P = 2 C_occ C_occ^T), the record holds
  energy_total_ha (no dispersion) and its pieces: energy_nuclear_ha, energy_one_electron_ha = Tr(hP),
  energy_coulomb_ha = Tr(P J[P])/2, energy_exact_exchange_unit_ha = -Tr(P K[P])/4 (full-range, unscaled; the teacher
  uses hf_fraction times it), energy_semilocal_ha;
  gradients (Ha/bohr, +dE/dR) of the total and, at fixed AO P, of each piece: grad_coulomb_fixed_p,
  grad_exact_exchange_unit_fixed_p, grad_semilocal_fixed_p (with grid response); grad_one_electron_pulay is the rest
  of the electronic gradient (Tr(dh P) - Tr(dS W)); the dispersion energy and gradient; the nuclear gradient;
  v_semilocal_ao = dE_sl/dP (float32); mo_coeff_occ (float64), mo_energy, mo_occ; HOMO-LUMO gap;
  the lowest triplet TDA roots (a negative root flags an RKS -> UKS instability) and optional singlet TDA roots.
The energy pieces are checked to sum to the SCF energy.  --fd-check adds a central-difference check of the three
fixed-P component gradients on the metal atom.

Backends: --backend gpu (GPU4PySCF, default) or cpu (PySCF). Both use the same grid definition (Treutler radial,
Bragg radii with Treutler adjustment, original Becke partition, NWChem pruning), so their labels agree to integral
screening; a complex labelled by both is the cross-check.

Usage: generate_tm_teacher_labels.py --tmqm DIR --manifest M.json --output DIR [--task I --num-tasks N]
       [--backend gpu|cpu] [--tda-singlets 0] [--fd-check] [--store-jk] [--only CODE,...]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

XC = "b3lyp5"
HF_FRACTION = 0.2
BOHR_ANG = 0.529177210903
HA_EV = 27.211386245988


def host(x):
    """NumPy copy of a CuPy or NumPy array (GPU4PySCF returns either, and CuPy refuses implicit conversion)."""
    return x.get() if hasattr(x, "get") and not isinstance(x, (dict, np.ndarray)) else np.asarray(x)


def backend(name):
    """(array module, dft module, TDA class) of the GPU (GPU4PySCF) or CPU (PySCF) backend."""
    if name == "gpu":
        import cupy as xp
        from gpu4pyscf import dft
        from gpu4pyscf.tdscf.rks import TDA
    else:
        xp = np
        from pyscf import dft
        from pyscf.tdscf.rks import TDA
    return xp, dft, TDA


MAX_MEMORY_MB = 60000


def build_mol(elements, positions_ang, charge, basis):
    from pyscf import gto
    return gto.M(atom=[(e, tuple(x)) for e, x in zip(elements, positions_ang)], basis=basis, ecp=basis,
                 charge=charge, spin=0, unit="Angstrom", cart=False, verbose=0, max_memory=MAX_MEMORY_MB)


def run_scf(mol, grid_level, conv_tol, max_cycle, dft):
    """RKS with escalating fallbacks; returns (mf, attempts)."""
    attempts = []
    mf = dft.RKS(mol, xc=XC)
    mf.grids.level = grid_level
    mf.conv_tol = conv_tol
    mf.conv_tol_grad = 3e-6
    mf.max_cycle = max_cycle
    mf.kernel()
    attempts.append(dict(kind="diis", converged=bool(mf.converged), energy=float(mf.e_tot)))
    if not mf.converged:
        dm = mf.make_rdm1()
        mf.level_shift, mf.damp, mf.max_cycle = 0.4, 0.5, 2 * max_cycle
        mf.kernel(dm0=dm)
        attempts.append(dict(kind="shift_damp", converged=bool(mf.converged), energy=float(mf.e_tot)))
        mf.level_shift, mf.damp = 0.0, 0.0
        if mf.converged:                 # polish without the shift so the orbitals are the unshifted solution
            mf.max_cycle = max_cycle
            mf.kernel(dm0=mf.make_rdm1())
            attempts.append(dict(kind="polish", converged=bool(mf.converged), energy=float(mf.e_tot)))
    if not mf.converged:
        try:
            newton = mf.newton()
            newton.max_cycle = 50
            newton.kernel(mf.mo_coeff, mf.mo_occ)
            attempts.append(dict(kind="newton", converged=bool(newton.converged), energy=float(newton.e_tot)))
            if newton.converged:
                mf.mo_coeff, mf.mo_occ, mf.mo_energy = newton.mo_coeff, newton.mo_occ, newton.mo_energy
                mf.e_tot, mf.converged = newton.e_tot, True
        except Exception as exc:          # noqa: BLE001 - keep going, the record says why
            attempts.append(dict(kind="newton", error=repr(exc)))
    return mf, attempts


def fixed_p_pieces_cpu(mf, mol, dm):
    """PySCF version of fixed_p_pieces.  E_2e = Tr(PJ)/2 - Tr(PK)/4 has the per-atom gradient
    2 sum_{mu in A} (vj1 - vk1/2)_{mu nu} P_{mu nu} (PySCF's grad_elec), so the Coulomb piece is 2 vj1.P and the unit
    exchange piece -vk1.P; the semilocal piece is the grid response plus 2 vxc1.P."""
    from pyscf.grad.rks import get_vxc_full_response
    vj, vk = mf.get_jk(mol, dm, hermi=1)
    _, exc, vxc = mf._numint.nr_rks(mol, mf.grids, XC, dm)
    grad = mf.nuc_grad_method()
    vj1, vk1 = grad.get_jk(mol, dm)
    excsum, vxc1 = get_vxc_full_response(mf._numint, mol, mf.grids, XC, dm, max_memory=MAX_MEMORY_MB)
    g_j, g_x, g_sl = (np.zeros((mol.natm, 3)) for _ in range(3))
    for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        g_j[atom] = 2.0 * np.einsum("xij,ij->x", vj1[:, p0:p1], dm[p0:p1])
        g_x[atom] = -np.einsum("xij,ij->x", vk1[:, p0:p1], dm[p0:p1])
        g_sl[atom] = excsum[atom] + 2.0 * np.einsum("xij,ij->x", vxc1[:, p0:p1], dm[p0:p1])
    return dict(energy_coulomb_ha=float(0.5 * np.sum(dm * vj)), energy_exact_exchange_unit_ha=float(-0.25 * np.sum(dm * vk)),
                energy_semilocal_ha=float(exc), v_semilocal_ao=np.asarray(vxc).astype(np.float32),
                grad_coulomb_fixed_p=g_j, grad_exact_exchange_unit_fixed_p=g_x, grad_semilocal_fixed_p=g_sl,
                _vj=vj, _vk=vk)


def fixed_p_pieces(mf, mol, dm):
    """Energies, operators and fixed-AO-P gradients of the Coulomb, unit exact-exchange and semilocal pieces."""
    import cupy as cp
    from gpu4pyscf.grad.rks import get_exc_full_response
    dm = cp.asarray(dm)
    vj, vk = mf.get_jk(mol, dm, hermi=1)
    _, exc, vxc = mf._numint.nr_rks(mol, mf.grids, XC, dm)
    grad = mf.nuc_grad_method()
    grad.grid_response = True
    g_j = cp.asnumpy(cp.asarray(grad.jk_energy_per_atom(dm, j_factor=1.0, k_factor=0.0)))
    g_x = cp.asnumpy(cp.asarray(grad.jk_energy_per_atom(dm, j_factor=0.0, k_factor=1.0)))
    grid = mf.grids.copy() if hasattr(mf.grids, "copy") else mf.grids
    g_sl, extra = get_exc_full_response(mf._numint, mol, grid, XC, dm)
    g_sl = np.asarray(cp.asnumpy(cp.asarray(g_sl))) + 2.0 * np.asarray(cp.asnumpy(cp.asarray(extra)))
    return dict(energy_coulomb_ha=float(0.5 * cp.sum(dm * vj)),
                energy_exact_exchange_unit_ha=float(-0.25 * cp.sum(dm * vk)),
                energy_semilocal_ha=float(exc), v_semilocal_ao=cp.asnumpy(vxc).astype(np.float32),
                grad_coulomb_fixed_p=g_j, grad_exact_exchange_unit_fixed_p=g_x, grad_semilocal_fixed_p=g_sl,
                _vj=vj, _vk=vk)


def fd_check(elements, positions_ang, charge, basis, grid_level, dm, atom, analytic, backend_name, step=1e-3):
    """Central differences of E_J, E_xx(unit), E_sl at fixed AO P along x, y, z of one atom (grids rebuilt)."""
    xp, dft, _ = backend(backend_name)
    out = {k: np.zeros(3) for k in ("coulomb", "exact_exchange_unit", "semilocal")}
    for axis in range(3):
        values = {k: [] for k in out}
        for sign in (1, -1):
            x = np.asarray(positions_ang, float).copy()
            x[atom, axis] += sign * step * BOHR_ANG
            mol = build_mol(elements, x, charge, basis)
            mf = dft.RKS(mol, xc=XC)
            mf.grids.level = grid_level
            mf.grids.build()
            d = xp.asarray(dm)
            vj, vk = mf.get_jk(mol, d, hermi=1)
            values["coulomb"].append(float(0.5 * xp.sum(d * vj)))
            values["exact_exchange_unit"].append(float(-0.25 * xp.sum(d * vk)))
            values["semilocal"].append(float(mf._numint.nr_rks(mol, mf.grids, XC, d)[1]))
        for k in out:
            out[k][axis] = (values[k][0] - values[k][1]) / (2 * step)
    return {k: dict(fd=out[k].tolist(), analytic=np.asarray(analytic[k][atom]).tolist(),
                    max_abs_diff=float(np.max(np.abs(out[k] - np.asarray(analytic[k][atom])))))
            for k in out}


def dispersion(numbers, positions_ang):
    from dftd3.interface import DispersionModel, RationalDampingParam
    model = DispersionModel(np.asarray(numbers), np.asarray(positions_ang) / BOHR_ANG)
    res = model.get_dispersion(RationalDampingParam(method="b3lyp"), grad=True)
    return float(res["energy"]), np.asarray(res["gradient"])


def tda_roots(mf, nstates, singlet, tda_class):
    """Lowest TDA roots (Ha) and whether they converged.  Negative roots are kept: PySCF and GPU4PySCF drop roots
    below positive_eig_threshold (1e-3 Ha) by default, which hides a triplet instability (and with one root raises
    'Not enough eigenvalues')."""
    td = tda_class(mf)
    td.singlet = singlet
    td.nstates = nstates
    td.positive_eig_threshold = -np.inf
    td.kernel()
    return [float(e) for e in host(td.e).ravel()], bool(np.all(host(td.converged)))


CLAIM_BEAT_S = 60       # a working pool worker touches its claim this often
CLAIM_STALE_S = 900     # a claim not touched for this long belongs to a worker that died (preempted, timed out)


def try_claim(path, owner):
    """Atomically create the lock file `path`; take over a stale one.  False if another worker holds it."""
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                if time.time() - path.stat().st_mtime < CLAIM_STALE_S:
                    return False
                path.unlink()
            except FileNotFoundError:
                pass
            continue
        os.write(fd, owner.encode())
        os.close(fd)
        return True
    return False


def heartbeat(path, stop):
    while not stop.wait(CLAIM_BEAT_S):
        try:
            os.utime(path)
        except FileNotFoundError:
            return


def pool_order(entries, geometries, basis, largest_first):
    """Manifest entries sorted by def2-TZVP AO count (from per-element counts), for work-pool workers."""
    from pyscf import gto
    from pyscf.data.elements import charge as z_of
    per_element = {}
    for elements, _ in geometries.values():
        for el in set(elements):
            if el not in per_element:
                per_element[el] = gto.M(atom=f"{el} 0 0 0", basis=basis, spin=z_of(el) % 2, verbose=0).nao
    nao = {code: sum(per_element[el] for el in elements) for code, (elements, _) in geometries.items()}
    return sorted(entries, key=lambda e: nao[e["code"]], reverse=largest_first)


def label(entry, geometry, a):
    from pyscf.data.elements import charge as z_of
    xp, dft, tda_class = backend(a.backend)
    elements, positions = geometry
    t = {}
    tick = time.perf_counter()
    mol = build_mol(elements, positions, entry["charge"], a.basis)
    mf, attempts = run_scf(mol, a.grid_level, a.conv_tol, a.max_cycle, dft)
    t["scf_s"] = time.perf_counter() - tick
    rec: dict[str, Any] = dict(code=entry["code"], metal=entry["metal"], charge=entry["charge"], spin=0, xc=XC,
               hf_fraction=HF_FRACTION, basis=a.basis, grid_level=a.grid_level, nao=int(mol.nao),
               natoms=len(elements), nelectron=int(mol.nelectron), scf_attempts=attempts,
               converged=bool(mf.converged), scf_cycles=int(getattr(mf, "cycles", -1)))
    arrays = dict(numbers=np.array([z_of(e) for e in elements]), positions_ang=np.asarray(positions, float))
    if not mf.converged:
        rec["timings_s"] = t
        return rec, arrays
    mo_occ, mo_energy, mo_coeff = host(mf.mo_occ), host(mf.mo_energy), host(mf.mo_coeff)
    occ = mo_occ > 0
    homo, lumo = mo_energy[occ].max(), mo_energy[~occ].min()
    dm = mf.make_rdm1()

    tick = time.perf_counter()
    grad = mf.nuc_grad_method()
    grad.grid_response = True
    g_total = host(grad.kernel())
    g_nuc = host(grad.grad_nuc())
    t["grad_s"] = time.perf_counter() - tick

    tick = time.perf_counter()
    pieces = (fixed_p_pieces if a.backend == "gpu" else fixed_p_pieces_cpu)(mf, mol, dm)
    vj, vk = pieces.pop("_vj"), pieces.pop("_vk")
    hcore = mf.get_hcore()
    e_one = float(xp.sum(xp.asarray(dm) * xp.asarray(hcore)))
    e_nuc = float(mol.energy_nuc())
    e_sum = (e_nuc + e_one + pieces["energy_coulomb_ha"] + HF_FRACTION * pieces["energy_exact_exchange_unit_ha"]
             + pieces["energy_semilocal_ha"])
    g_rest = (g_total - g_nuc - pieces["grad_coulomb_fixed_p"]
              - HF_FRACTION * pieces["grad_exact_exchange_unit_fixed_p"] - pieces["grad_semilocal_fixed_p"])
    t["components_s"] = time.perf_counter() - tick

    e_disp, g_disp = dispersion(arrays["numbers"], positions)
    tick = time.perf_counter()
    tda_errors = {}

    def roots(nstates, singlet):
        """A failed TDA diagnostic must not discard the labels: the record keeps the error instead."""
        if not nstates:
            return [], True
        try:
            return tda_roots(mf, nstates, singlet, tda_class)
        except Exception as exc:          # noqa: BLE001
            tda_errors["singlet" if singlet else "triplet"] = repr(exc)
            return [], False

    triplets, trip_ok = roots(a.tda_triplets, False)
    singlets, sing_ok = roots(a.tda_singlets, True)
    t["tda_s"] = time.perf_counter() - tick

    rec.update(energy_total_ha=float(mf.e_tot), energy_nuclear_ha=e_nuc, energy_one_electron_ha=e_one,
               energy_coulomb_ha=pieces["energy_coulomb_ha"],
               energy_exact_exchange_unit_ha=pieces["energy_exact_exchange_unit_ha"],
               energy_semilocal_ha=pieces["energy_semilocal_ha"], energy_dispersion_ha=e_disp,
               energy_pieces_residual_ha=float(e_sum - mf.e_tot), homo_lumo_gap_ev=float((lumo - homo) * HA_EV),
               tda_triplet_ev=[x * HA_EV for x in triplets], tda_triplet_converged=trip_ok,
               tda_singlet_ev=[x * HA_EV for x in singlets], tda_singlet_converged=sing_ok,
               triplet_unstable=bool(triplets and min(triplets) < 0.0), tda_errors=tda_errors,
               max_force_ha_per_bohr=float(np.abs(g_total + g_disp).max()))
    arrays.update(mo_coeff_occ=mo_coeff[:, occ], mo_energy=mo_energy, mo_occ=mo_occ,
                  v_semilocal_ao=pieces["v_semilocal_ao"], grad_total_ha_per_bohr=g_total,
                  grad_nuclear_ha_per_bohr=g_nuc, grad_dispersion_ha_per_bohr=g_disp,
                  grad_coulomb_fixed_p_ha_per_bohr=pieces["grad_coulomb_fixed_p"],
                  grad_exact_exchange_unit_fixed_p_ha_per_bohr=pieces["grad_exact_exchange_unit_fixed_p"],
                  grad_semilocal_fixed_p_ha_per_bohr=pieces["grad_semilocal_fixed_p"],
                  grad_one_electron_pulay_ha_per_bohr=g_rest)
    if a.store_jk:
        arrays.update(vj_ao=host(vj).astype(np.float32), vk_ao=host(vk).astype(np.float32))
    if a.fd_check:
        tick = time.perf_counter()
        metal = next(i for i, e in enumerate(elements) if e == entry["metal"])
        analytic = dict(coulomb=pieces["grad_coulomb_fixed_p"],
                        exact_exchange_unit=pieces["grad_exact_exchange_unit_fixed_p"],
                        semilocal=pieces["grad_semilocal_fixed_p"])
        rec["fd_check"] = fd_check(elements, positions, entry["charge"], a.basis, a.grid_level,
                                   host(dm), metal, analytic, a.backend)
        t["fd_s"] = time.perf_counter() - tick
    rec["timings_s"] = {k: round(v, 2) for k, v in t.items()}
    return rec, arrays


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tmqm", type=Path, required=True, help="directory with tmQM_X{1,2,3}.xyz.gz")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--num-tasks", type=int, default=1)
    p.add_argument("--basis", default="def2-tzvp")
    p.add_argument("--grid-level", type=int, default=4)
    p.add_argument("--conv-tol", type=float, default=1e-10)
    p.add_argument("--max-cycle", type=int, default=100)
    p.add_argument("--tda-triplets", type=int, default=3)
    p.add_argument("--tda-singlets", type=int, default=0)
    p.add_argument("--fd-check", action="store_true",
                   help="central-difference check on the first converged complex of task --fd-task")
    p.add_argument("--fd-task", type=int, default=0)
    p.add_argument("--store-jk", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    p.add_argument("--max-memory-mb", type=int, default=60000, help="PySCF max_memory per complex")
    p.add_argument("--only", default="", help="comma-separated CSD codes: label only these (validation runs)")
    p.add_argument("--pool", choices=("small-first", "large-first"), default=None,
                   help="work-pool mode: label every manifest complex that is not finished, failed or claimed in "
                        "--output (lock files <code>.claim with a heartbeat), so any number of GPU and CPU workers "
                        "can share one manifest; --task then only names the log and selects the FD-check worker")
    p.add_argument("--log-tag", default="task", help="log file name: log_<tag><task:03d>.jsonl")
    p.add_argument("--max-consecutive-errors", type=int, default=3,
                   help="abort the task (exit 3) after this many exceptions in a row: a code bug, not chemistry")
    a = p.parse_args()

    import pyscf
    from scripts.build_tmqm_manifest import read_tmqm
    global MAX_MEMORY_MB
    MAX_MEMORY_MB = a.max_memory_mb
    if a.backend == "gpu":
        import cupy as cp
        import gpu4pyscf
        versions = dict(backend="gpu", gpu4pyscf=gpu4pyscf.__version__, pyscf=pyscf.__version__, cupy=cp.__version__,
                        device=cp.cuda.runtime.getDeviceProperties(0)["name"].decode())
    else:
        from pyscf import lib
        versions = dict(backend="cpu", pyscf=pyscf.__version__, threads=lib.num_threads(),
                        device=f"cpu:{platform.node()}:{os.cpu_count()}")
    print(json.dumps(dict(event="start", task=a.task, **versions)), flush=True)
    entries = json.loads(a.manifest.read_text())["complexes"]
    if not a.pool:
        entries = entries[a.task::a.num_tasks]
    if a.only:
        entries = [e for e in json.loads(a.manifest.read_text())["complexes"] if e["code"] in a.only.split(",")]
    if a.limit:
        entries = entries[:a.limit]
    wanted = {e["code"] for e in entries}
    geometries = {code: (elements, x) for code, _, _, elements, x in read_tmqm(a.tmqm) if code in wanted}
    if a.pool:
        entries = pool_order(entries, geometries, a.basis, a.pool == "large-first")
    a.output.mkdir(parents=True, exist_ok=True)
    owner = f"{os.environ.get('SLURM_JOB_ID', '-')} {platform.node()} {os.getpid()}\n"
    fd_pending = a.fd_check and a.task == a.fd_task
    errors_in_row = 0
    labelled = True
    while labelled:                       # pool: another pass picks up claims that went stale meanwhile
        labelled = False
        for entry in entries:
            done = run_one(entry, geometries, a, versions, owner, fd_pending)
            if done is None:
                continue
            labelled = True
            rec, ok = done
            fd_pending = fd_pending and "fd_check" not in rec
            errors_in_row = 0 if ok else errors_in_row + 1
            if errors_in_row >= a.max_consecutive_errors:
                print(json.dumps(dict(event="abort", reason=f"{errors_in_row} exceptions in a row")), flush=True)
                raise SystemExit(3)
        labelled = labelled and bool(a.pool)


def run_one(entry, geometries, a, versions, owner, fd_pending):
    """Label one complex unless it is finished (or, in pool mode, failed or claimed).  Returns None if skipped,
    else (record, whether it ran without an exception)."""
    code = entry["code"]
    out = a.output / f"{code}.npz"
    unconverged = a.output / f"{code}.unconverged.json"
    failed = a.output / f"{code}.failed.json"
    if out.exists() or unconverged.exists() or (a.pool and failed.exists()):
        return None
    claim, stop = a.output / f"{code}.claim", threading.Event()
    if a.pool:
        if not try_claim(claim, owner):
            return None
        if out.exists() or unconverged.exists():     # finished between the check and the claim
            claim.unlink(missing_ok=True)
            return None
        threading.Thread(target=heartbeat, args=(claim, stop), daemon=True).start()
    try:
        a.fd_check = fd_pending
        tick = time.perf_counter()
        ok = True
        try:
            rec, arrays = label(entry, geometries[code], a)
        except Exception as exc:          # noqa: BLE001 - one bad complex must not end the shard
            rec, arrays, ok = dict(code=code, error=repr(exc), traceback=traceback.format_exc()[-2000:]), None, False
        rec["wall_s"] = round(time.perf_counter() - tick, 2)
        rec["software"] = versions
        print(json.dumps(rec), flush=True)
        with open(a.output / f"log_{a.log_tag}{a.task:03d}.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if arrays is not None and rec.get("converged"):
            tmp = a.output / f"{code}.{os.getpid()}.tmp.npz"
            np.savez(tmp, meta=json.dumps(rec), **arrays)
            tmp.rename(out)
        elif arrays is not None:          # SCF failed after all fallbacks: record it, do not retry on requeue
            unconverged.write_text(json.dumps(rec))
        elif a.pool:                      # exception: other pool workers skip it until the marker is removed
            failed.write_text(json.dumps(rec))
        if a.backend == "gpu":
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
        return rec, ok
    finally:
        stop.set()
        if a.pool:
            claim.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
