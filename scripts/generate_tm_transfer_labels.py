#!/usr/bin/env python3
"""Transfer-test and overlap teacher labels for the transition-metal model.

The teacher conventions are those of scripts/generate_tm_teacher_labels.py:
- the functional spelled ``b3lyp5`` (never ``b3lyp``);
- def2-TZVP with the def2 ECP keyword (none for 3d), spherical AOs, grid level 4 with grid response;
- conv_tol 1e-10 and conv_tol_grad 3e-6, with DIIS -> level shift + damping -> Newton fallbacks;
- D3(BJ) from simple-dftd3 (B3LYP parameters) as an exact add-on.

The overlap set at wB97X-D/def2-SVPD uses ``wb97xd`` with its range-separated exact exchange; dispersion is left
out, because CHG has no transition-metal tables yet and it does not change the density.

Kinds of manifest entry (``kind``):
  rks  closed shell with the teacher's component labels: energies, fixed-AO-P gradients of the Coulomb, unit exact
       exchange (plus unit long-range exchange for range-separated functionals) and semilocal pieces, v_semilocal,
       occupied MOs; optional singlet and triplet TDA roots with oscillator strengths.
  uks  any charge and spin multiplicity (Delta-SCF IP / EA / triplet).  Energies and their pieces, the total
       gradient, <S^2>, MO energies and occupations, and the occupied MOs of both spins.
  bs   broken-symmetry spin-0 UKS from the RKS solution with the HOMO/LUMO pair mixed by +-45 degrees in the two
       spins.  The RKS energy is kept for the gap; the result records whether the solution stayed broken.
  tda  RKS (started from a supplied teacher density when available), then singlet and triplet TDA roots with
       singlet oscillator strengths.

Entries: {"id", "elements", "positions_ang", "charge", "spin" (2S), "kind", optional "xc", "basis",
"tda_singlets", "tda_triplets", "teacher_record" (npz with mo_coeff_occ for the start density), "group"}.

Usage: generate_tm_transfer_labels.py --manifest M.json --output DIR [--backend gpu|cpu] [--pool] [--only ID,...]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HA_EV = 27.211386245988
MAX_MEMORY_MB = 60000


def host(x):
    return x.get() if hasattr(x, "get") and not isinstance(x, (dict, np.ndarray)) else np.asarray(x)


def backend(name):
    if name == "gpu":
        import cupy as xp
        from gpu4pyscf import dft
    else:
        xp = np
        from pyscf import dft
    return xp, dft


def build_mol(elements, positions_ang, charge, spin, basis):
    from pyscf import gto
    return gto.M(atom=[(e, tuple(x)) for e, x in zip(elements, positions_ang)], basis=basis, ecp=basis,
                 charge=int(charge), spin=int(spin), unit="Angstrom", cart=False, verbose=0, max_memory=MAX_MEMORY_MB)


def run_scf(mf, conv_tol, max_cycle, dm0=None, unrestricted=False):
    """The teacher's escalation: DIIS, then level shift + damping (and an unshifted polish), then Newton.  Open-shell
    (UKS) states go from DIIS straight to Newton: on transition-metal radicals the damped stage rarely rescues a
    stalled DIIS and costs twice its cycles (Ni(CO)4+ test: DIIS and shift/damp failed, Newton converged)."""
    attempts = []
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = conv_tol, 3e-6, max_cycle
    mf.kernel(dm0=dm0)
    attempts.append(dict(kind="diis", converged=bool(mf.converged), energy=float(mf.e_tot)))
    if not mf.converged and not unrestricted:
        dm = mf.make_rdm1()
        mf.level_shift, mf.damp, mf.max_cycle = 0.4, 0.5, 2 * max_cycle
        mf.kernel(dm0=dm)
        attempts.append(dict(kind="shift_damp", converged=bool(mf.converged), energy=float(mf.e_tot)))
        mf.level_shift, mf.damp = 0.0, 0.0
        if mf.converged:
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
        except Exception as exc:          # noqa: BLE001
            attempts.append(dict(kind="newton", error=repr(exc)))
    return attempts


def rsh(mf, xc):
    """(omega, alpha, hyb): PySCF's K = hyb K_full + (alpha - hyb) K_lr(omega)."""
    omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff(xc, spin=0)
    return float(omega), float(alpha), float(hyb)


def dispersion(xc, numbers, positions_ang):
    if xc != "b3lyp5":
        return None, None
    from dftd3.interface import DispersionModel, RationalDampingParam
    model = DispersionModel(np.asarray(numbers), np.asarray(positions_ang) / 0.529177210903)
    res = model.get_dispersion(RationalDampingParam(method="b3lyp"), grad=True)
    return float(res["energy"]), np.asarray(res["gradient"])


def rks_pieces(mf, mol, dm, xc, backend_name):
    """The teacher's fixed_p_pieces, plus the unit long-range exchange for range-separated functionals."""
    omega, alpha, hyb = rsh(mf, xc)
    out = {}
    if backend_name == "gpu":
        import cupy as cp
        from gpu4pyscf.grad.rks import get_exc_full_response
        d = cp.asarray(dm)
        vj, vk = mf.get_jk(mol, d, hermi=1)
        _, exc, vxc = mf._numint.nr_rks(mol, mf.grids, xc, d)
        grad = mf.nuc_grad_method()
        grad.grid_response = True
        g_j = cp.asnumpy(cp.asarray(grad.jk_energy_per_atom(d, j_factor=1.0, k_factor=0.0)))
        g_x = cp.asnumpy(cp.asarray(grad.jk_energy_per_atom(d, j_factor=0.0, k_factor=1.0)))
        grid = mf.grids.copy() if hasattr(mf.grids, "copy") else mf.grids
        g_sl, extra = get_exc_full_response(mf._numint, mol, grid, xc, d)
        g_sl = np.asarray(cp.asnumpy(cp.asarray(g_sl))) + 2.0 * np.asarray(cp.asnumpy(cp.asarray(extra)))
        e_j, e_x, vxc = float(0.5 * cp.sum(d * vj)), float(-0.25 * cp.sum(d * vk)), cp.asnumpy(vxc)
        if omega:
            vk_lr = mf.get_k(mol, d, hermi=1, omega=omega)
            out["energy_exact_exchange_lr_unit_ha"] = float(-0.25 * cp.sum(d * vk_lr))
            out["grad_exact_exchange_lr_unit_fixed_p"] = cp.asnumpy(cp.asarray(
                grad.jk_energy_per_atom(d, j_factor=0.0, k_factor=1.0, omega=omega)))
    else:
        from pyscf.grad.rks import get_vxc_full_response
        vj, vk = mf.get_jk(mol, dm, hermi=1)
        _, exc, vxc = mf._numint.nr_rks(mol, mf.grids, xc, dm)
        grad = mf.nuc_grad_method()
        vj1, vk1 = grad.get_jk(mol, dm)
        excsum, vxc1 = get_vxc_full_response(mf._numint, mol, mf.grids, xc, dm, max_memory=MAX_MEMORY_MB)
        g_j, g_x, g_sl = (np.zeros((mol.natm, 3)) for _ in range(3))
        for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
            g_j[atom] = 2.0 * np.einsum("xij,ij->x", vj1[:, p0:p1], dm[p0:p1])
            g_x[atom] = -np.einsum("xij,ij->x", vk1[:, p0:p1], dm[p0:p1])
            g_sl[atom] = excsum[atom] + 2.0 * np.einsum("xij,ij->x", vxc1[:, p0:p1], dm[p0:p1])
        e_j, e_x = float(0.5 * np.sum(dm * vj)), float(-0.25 * np.sum(dm * vk))
        if omega:
            # explicit omega: the direct-SCF engine cached for the full-range K ignores a with_range_coulomb context
            vk_lr = mf.get_k(mol, dm, hermi=1, omega=omega)
            _, vk1_lr = grad.get_jk(mol, dm, omega=omega)
            out["energy_exact_exchange_lr_unit_ha"] = float(-0.25 * np.sum(dm * vk_lr))
            g_lr = np.zeros((mol.natm, 3))
            for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
                g_lr[atom] = -np.einsum("xij,ij->x", vk1_lr[:, p0:p1], dm[p0:p1])
            out["grad_exact_exchange_lr_unit_fixed_p"] = g_lr
    out.update(energy_coulomb_ha=e_j, energy_exact_exchange_unit_ha=e_x, energy_semilocal_ha=float(exc),
               v_semilocal_ao=np.asarray(vxc).astype(np.float32), grad_coulomb_fixed_p=np.asarray(g_j),
               grad_exact_exchange_unit_fixed_p=np.asarray(g_x), grad_semilocal_fixed_p=np.asarray(g_sl),
               rsh=dict(omega=omega, alpha=alpha, hyb=hyb))
    return out


def exchange_energy(pieces):
    o, a, h = pieces["rsh"]["omega"], pieces["rsh"]["alpha"], pieces["rsh"]["hyb"]
    e = h * pieces["energy_exact_exchange_unit_ha"]
    if o:
        e += (a - h) * pieces["energy_exact_exchange_lr_unit_ha"]
    return e


def tda(mf, nstates, singlet, backend_name):
    if not nstates:
        return [], [], True
    if backend_name == "gpu":
        from gpu4pyscf.tdscf.rks import TDA
    else:
        from pyscf.tdscf.rks import TDA
    td = TDA(mf)
    td.singlet, td.nstates = singlet, int(nstates)
    td.positive_eig_threshold = -np.inf
    td.kernel()
    energies = [float(e) * HA_EV for e in host(td.e).ravel()]
    strengths = []
    if singlet:
        try:
            strengths = [float(f) for f in host(td.oscillator_strength()).ravel()]
        except Exception:                 # noqa: BLE001 - the roots are the label; strengths are optional
            strengths = []
    return energies, strengths, bool(np.all(host(td.converged)))


def start_density(entry, mol):
    path = entry.get("teacher_record")
    if not path or not Path(path).exists():
        return None
    record = np.load(path)
    c = np.asarray(record["mo_coeff_occ"], dtype=np.float64)
    if c.shape[0] != mol.nao:
        return None
    return 2.0 * c @ c.T


def label(entry, a):
    xp, dft = backend(a.backend)
    xc = entry.get("xc", "b3lyp5")
    if xc == "b3lyp":
        raise ValueError("spell b3lyp5 explicitly")
    basis = entry.get("basis", "def2-tzvp")
    kind = entry["kind"]
    tick = time.perf_counter()
    mol = build_mol(entry["elements"], entry["positions_ang"], entry["charge"], entry.get("spin", 0), basis)
    numbers = np.array([int(z) for z in mol.atom_charges()])
    rec = dict(id=entry["id"], kind=kind, group=entry.get("group"), source=entry.get("source"), xc=xc, basis=basis,
               charge=int(entry["charge"]), spin=int(entry.get("spin", 0)), natoms=int(mol.natm), nao=int(mol.nao),
               nelectron=int(mol.nelectron), grid_level=a.grid_level)
    arrays = dict(numbers=numbers, positions_ang=np.asarray(entry["positions_ang"], dtype=np.float64))
    dm0 = start_density(entry, mol) if kind in ("rks", "tda", "bs", "uks") else None
    unrestricted = kind in ("uks", "bs")
    if kind in ("rks", "tda", "bs"):
        mf = dft.RKS(mol, xc=xc)
        mf.grids.level = a.grid_level
        attempts = run_scf(mf, a.conv_tol, a.max_cycle, None if dm0 is None else xp.asarray(dm0))
    if kind == "bs":
        rks_energy, rks_converged = float(mf.e_tot), bool(mf.converged)
        mo = host(mf.mo_coeff)
        nocc = mol.nelectron // 2
        ca, cb = mo.copy(), mo.copy()
        h, l = mo[:, nocc - 1].copy(), mo[:, nocc].copy()
        ca[:, nocc - 1], ca[:, nocc] = (h + l) / np.sqrt(2), (h - l) / np.sqrt(2)
        cb[:, nocc - 1], cb[:, nocc] = (h - l) / np.sqrt(2), (h + l) / np.sqrt(2)
        dm_ab = np.stack([ca[:, :nocc] @ ca[:, :nocc].T, cb[:, :nocc] @ cb[:, :nocc].T])
        mf = dft.UKS(mol, xc=xc)
        mf.grids.level = a.grid_level
        attempts = attempts + run_scf(mf, a.conv_tol, a.max_cycle, xp.asarray(dm_ab), unrestricted=True)
        rec.update(rks_energy_ha=rks_energy, rks_converged=rks_converged)
    elif kind == "uks":
        mf = dft.UKS(mol, xc=xc)
        mf.grids.level = a.grid_level
        guess = None if dm0 is None else xp.asarray(np.stack([0.5 * dm0, 0.5 * dm0]))
        attempts = run_scf(mf, a.conv_tol, a.max_cycle, guess, unrestricted=True)
    rec.update(scf_attempts=attempts, converged=bool(mf.converged), scf_s=round(time.perf_counter() - tick, 1))
    if not mf.converged:
        return rec, arrays
    e_disp, g_disp = dispersion(xc, numbers, entry["positions_ang"])
    rec.update(energy_total_ha=float(mf.e_tot), energy_nuclear_ha=float(mol.energy_nuc()),
               energy_dispersion_ha=e_disp)
    if g_disp is not None:
        arrays["grad_dispersion_ha_per_bohr"] = g_disp
    if kind != "tda":
        tick = time.perf_counter()
        grad = mf.nuc_grad_method()
        grad.grid_response = True
        arrays["grad_total_ha_per_bohr"] = host(grad.kernel())
        rec["grad_s"] = round(time.perf_counter() - tick, 1)
    mo_occ, mo_energy, mo_coeff = host(mf.mo_occ), host(mf.mo_energy), host(mf.mo_coeff)
    arrays.update(mo_energy=mo_energy, mo_occ=mo_occ)
    if unrestricted:
        ss, multiplicity = mf.spin_square()
        rec.update(s2=float(ss), multiplicity=float(multiplicity))
        arrays["mo_coeff_occ_alpha"] = mo_coeff[0][:, mo_occ[0] > 0]
        arrays["mo_coeff_occ_beta"] = mo_coeff[1][:, mo_occ[1] > 0]
        dm = mf.make_rdm1()
        dm_h = host(dm)
        vj, vk = mf.get_jk(mol, dm, hermi=1)
        vj, vk = host(vj), host(vk)
        total = dm_h[0] + dm_h[1]
        _, exc, _ = mf._numint.nr_uks(mol, mf.grids, xc, dm)
        omega, alpha, hyb = rsh(mf, xc)
        e_x = float(-0.5 * (np.sum(dm_h[0] * vk[0]) + np.sum(dm_h[1] * vk[1])))
        rec.update(energy_one_electron_ha=float(np.sum(total * host(mf.get_hcore()))),
                   energy_coulomb_ha=float(0.5 * np.sum(total * (vj[0] + vj[1]))),
                   energy_exact_exchange_unit_ha=e_x, energy_semilocal_ha=float(exc),
                   rsh=dict(omega=omega, alpha=alpha, hyb=hyb))
        if not omega:
            rec["energy_pieces_residual_ha"] = float(
                rec["energy_nuclear_ha"] + rec["energy_one_electron_ha"] + rec["energy_coulomb_ha"]
                + hyb * e_x + rec["energy_semilocal_ha"] - mf.e_tot)
        if kind == "bs":
            rec["broken"] = bool(np.abs(dm_h[0] - dm_h[1]).max() > 1e-3)
            rec["bs_minus_rks_ev"] = (float(mf.e_tot) - rec["rks_energy_ha"]) * HA_EV
    else:
        occ = mo_occ > 0
        homo, lumo = mo_energy[occ].max(), mo_energy[~occ].min()
        dm = mf.make_rdm1()
        tick = time.perf_counter()
        if kind == "rks":
            pieces = rks_pieces(mf, mol, host(dm), xc, a.backend)
            e_one = float(np.sum(host(dm) * host(mf.get_hcore())))
            rec.update(energy_one_electron_ha=e_one, energy_coulomb_ha=pieces["energy_coulomb_ha"],
                       energy_exact_exchange_unit_ha=pieces["energy_exact_exchange_unit_ha"],
                       energy_semilocal_ha=pieces["energy_semilocal_ha"], rsh=pieces["rsh"])
            if "energy_exact_exchange_lr_unit_ha" in pieces:
                rec["energy_exact_exchange_lr_unit_ha"] = pieces["energy_exact_exchange_lr_unit_ha"]
                arrays["grad_exact_exchange_lr_unit_fixed_p_ha_per_bohr"] = pieces["grad_exact_exchange_lr_unit_fixed_p"]
            rec["energy_pieces_residual_ha"] = float(rec["energy_nuclear_ha"] + e_one + pieces["energy_coulomb_ha"]
                                                     + exchange_energy(pieces) + pieces["energy_semilocal_ha"]
                                                     - mf.e_tot)
            arrays.update(v_semilocal_ao=pieces["v_semilocal_ao"], mo_coeff_occ=mo_coeff[:, occ],
                          grad_coulomb_fixed_p_ha_per_bohr=pieces["grad_coulomb_fixed_p"],
                          grad_exact_exchange_unit_fixed_p_ha_per_bohr=pieces["grad_exact_exchange_unit_fixed_p"],
                          grad_semilocal_fixed_p_ha_per_bohr=pieces["grad_semilocal_fixed_p"])
        rec["components_s"] = round(time.perf_counter() - tick, 1)
        rec["homo_lumo_gap_ev"] = float((lumo - homo) * HA_EV)
        tick = time.perf_counter()
        errors = {}
        for name, singlet, n in (("singlet", True, entry.get("tda_singlets", 0)),
                                 ("triplet", False, entry.get("tda_triplets", 0))):
            try:
                e, f, ok = tda(mf, n, singlet, a.backend)
            except Exception as exc:      # noqa: BLE001
                errors[name], e, f, ok = repr(exc), [], [], False
            rec[f"tda_{name}_ev"], rec[f"tda_{name}_converged"] = e, ok
            if singlet:
                rec["tda_singlet_oscillator"] = f
        rec["tda_errors"] = errors
        rec["tda_s"] = round(time.perf_counter() - tick, 1)
        if rec.get("tda_triplet_ev"):
            rec["triplet_unstable"] = bool(min(rec["tda_triplet_ev"]) < 0)
    return rec, arrays


def try_claim(path, owner, stale_s=3 * 3600):
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                if time.time() - path.stat().st_mtime < stale_s:
                    return False
                path.unlink()
            except FileNotFoundError:
                pass
            continue
        os.write(fd, owner.encode())
        os.close(fd)
        return True
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, action="append", required=True, help="repeatable: entries concatenated")
    p.add_argument("--teacher-dir", type=Path, action="append", default=[],
                   help="where to look for a teacher_record by file name when its stored path does not exist")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    p.add_argument("--pool", action="store_true")
    p.add_argument("--order", choices=("manifest", "small-first", "large-first"), default="manifest")
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--num-tasks", type=int, default=1)
    p.add_argument("--only", default="")
    p.add_argument("--grid-level", type=int, default=4)
    p.add_argument("--conv-tol", type=float, default=1e-10)
    p.add_argument("--max-cycle", type=int, default=100)
    p.add_argument("--max-memory-mb", type=int, default=60000)
    a = p.parse_args()
    global MAX_MEMORY_MB
    MAX_MEMORY_MB = a.max_memory_mb
    import pyscf
    if a.backend == "gpu":
        import cupy as cp
        import gpu4pyscf
        versions = dict(backend="gpu", gpu4pyscf=gpu4pyscf.__version__, pyscf=pyscf.__version__,
                        device=cp.cuda.runtime.getDeviceProperties(0)["name"].decode())
    else:
        versions = dict(backend="cpu", pyscf=pyscf.__version__, device=f"cpu:{platform.node()}:{os.cpu_count()}")
    entries = [e for m in a.manifest for e in json.loads(m.read_text())["entries"]]
    for e in entries:
        path = e.get("teacher_record")
        if path and not Path(path).exists():
            found = next((d / Path(path).name for d in a.teacher_dir if (d / Path(path).name).exists()), None)
            e["teacher_record"] = str(found) if found else None
    if a.only:
        entries = [e for e in entries if e["id"] in set(a.only.split(","))]
    if a.order != "manifest":
        entries = sorted(entries, key=lambda e: len(e["elements"]), reverse=a.order == "large-first")
    if not a.pool:
        entries = entries[a.task::a.num_tasks]
    a.output.mkdir(parents=True, exist_ok=True)
    owner = f"{os.environ.get('SLURM_JOB_ID', '-')} {platform.node()} {os.getpid()}\n"
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    log = (a.output / f"log_{os.environ.get('SLURM_JOB_ID', 'local')}_{a.task:03d}.jsonl").open("a")
    for entry in entries:
        stem = entry["id"].replace("/", "_")
        target = a.output / f"{stem}.npz"
        if target.exists() or (a.output / f"{stem}.failed.json").exists():
            continue
        claim = a.output / f"{stem}.claim"
        if a.pool and not try_claim(claim, owner):
            continue
        try:
            tick = time.perf_counter()
            rec, arrays = label(entry, a)
            rec["wall_s"] = round(time.perf_counter() - tick, 1)
            rec["software"] = versions
            np.savez(a.output / f"{stem}.tmp.npz", meta=json.dumps(rec), **arrays)
            (a.output / f"{stem}.tmp.npz").replace(target)
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(json.dumps({k: rec.get(k) for k in ("id", "kind", "converged", "energy_total_ha", "s2", "wall_s")}),
                  flush=True)
        except Exception as exc:          # noqa: BLE001
            (a.output / f"{stem}.failed.json").write_text(json.dumps(dict(error=repr(exc),
                                                                             traceback=traceback.format_exc())))
            print(f"{stem} failed: {exc!r}", flush=True)
        finally:
            if a.pool:
                claim.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
