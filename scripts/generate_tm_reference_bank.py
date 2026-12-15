#!/usr/bin/env python3
"""Component reference bank for the transition-metal model (B3LYP5/def2-TZVP teacher records).

The teacher records (scripts/generate_tm_teacher_labels.py) hold, at the converged
closed-shell density P, the semilocal operator v_sl = dE_sl/dP and the fixed-AO-P component gradients, but no J or K
matrices and only the occupied MOs.  The component trainer (scripts/train_tm_cs.py) needs, at the same P:

* the deformation Coulomb target   E_dJ = 1/2 dP:J[dP],            v_dJ = J[dP],          dP = P - P0;
* the deformation exchange target  E_dK = -(c/4) dP:K[dP],          v_dK = -(c/2) K[dP],   c = 0.2 (full range);
* the fixed-AO-(P, P0) forces of both (P0 = rigid free-atom blocks, as in the QM9 K0/J0 banks);
* the canonical MOs of the teacher Fock matrix F = h + J[P] - (c/2) K[P] + v_sl (virtuals for the OV/VV blocks).

Operators follow the QM9 bank convention dE/dP_total (= the "alpha operator" for a restricted density).  The forces
come from the same quadratic-form gradients as the teacher's own Coulomb and exchange pieces (GPU4PySCF
jk_energy_per_atom / PySCF grad.get_jk), applied to the fixed AO matrix dP, so

    force_delta_j = -dE_dJ/dR,  force_delta_k = -dE_dK/dR     (P and P0 fixed in the AO basis).

Checks written into every record's meta: the teacher's Coulomb and unit-exchange energies are reproduced from J[P],
K[P]; the reconstructed Fock matrix reproduces the teacher's occupied orbital energies and occupied space; its
occupied-virtual block (the SCF stationarity residual) is small.  The affine K0/J0 pieces are implied:
E_x[P] - E_dK etc.; they are not stored.

P0 is the B3LYP5/def2-TZVP spherical free-atom superposition (scripts/generate_fhi_aims_free_atoms.py with
--xc b3lyp5 --basis def2-tzvp; PySCF spherical-average fractional occupations), each block rescaled to Z_A electrons,
exactly as the QM9 banks.

Usage: generate_tm_reference_bank.py --teacher DIR [--teacher DIR2 ...] --free-atoms F.pt --output DIR
       [--backend cpu|gpu] [--task I --num-tasks N | --pool] [--only CODE,...] [--fd-check]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
import traceback
from pathlib import Path

import numpy as np

HF_FRACTION = 0.2
BASIS = "def2-tzvp"
SCHEMA = "tm-b3lyp5-def2tzvp-reference-v1"
BOHR_ANG = 0.529177210903


def build_mol(numbers, positions_ang, charge, basis=BASIS, max_memory=8000):
    """The teacher's molecule (generate_tm_teacher_labels.build_mol): spherical AOs, def2 ECP keyword (none for 3d)."""
    from pyscf import gto
    return gto.M(atom=[(int(z), tuple(x)) for z, x in zip(numbers, positions_ang)], basis=basis, ecp=basis,
                 charge=int(charge), spin=0, unit="Angstrom", cart=False, verbose=0, max_memory=max_memory)


def free_atom_density(mol, bank):
    import torch
    overlap = torch.from_numpy(mol.intor_symmetric("int1e_ovlp"))
    return bank.promolecular_density_matrix(torch.as_tensor(mol.atom_charges()), torch.from_numpy(mol.aoslice_by_atom()),
                                            torch.zeros_like(overlap), overlap=overlap).numpy()


def jk_and_gradients(mol, p, dp, backend):
    """J[P], K[P], J[dP], K[dP] and the fixed-AO gradients (+dE/dR, Ha/bohr) of 1/2 dP:J[dP] and -1/4 dP:K[dP]."""
    if backend == "gpu":
        import cupy as cp
        from gpu4pyscf import dft
        mf = dft.RKS(mol, xc="b3lyp5")
        vj, vk = mf.get_jk(mol, cp.asarray(np.stack([p, dp])), hermi=1)
        vj, vk = cp.asnumpy(vj), cp.asnumpy(vk)
        grad = mf.nuc_grad_method()
        d = cp.asarray(dp)
        g_j = cp.asnumpy(cp.asarray(grad.jk_energy_per_atom(d, j_factor=1.0, k_factor=0.0)))
        g_x = cp.asnumpy(cp.asarray(grad.jk_energy_per_atom(d, j_factor=0.0, k_factor=1.0)))
        return vj[0], vk[0], vj[1], vk[1], np.asarray(g_j), np.asarray(g_x)
    from pyscf import scf
    mf = scf.RHF(mol)
    vj, vk = mf.get_jk(mol, np.stack([p, dp]), hermi=1)
    vj1, vk1 = mf.nuc_grad_method().get_jk(mol, dp)
    g_j, g_x = np.zeros((mol.natm, 3)), np.zeros((mol.natm, 3))
    for atom, (_, _, a0, a1) in enumerate(mol.aoslice_by_atom()):
        g_j[atom] = 2.0 * np.einsum("xij,ij->x", vj1[:, a0:a1], dp[a0:a1])
        g_x[atom] = -np.einsum("xij,ij->x", vk1[:, a0:a1], dp[a0:a1])
    return vj[0], vk[0], vj[1], vk[1], g_j, g_x


def fd_check(numbers, positions_ang, charge, dp, atom, analytic_j, analytic_x, step=1e-3):
    """Central differences of 1/2 dP:J[dP] and -1/4 dP:K[dP] at fixed AO dP along the axes of one atom (CPU)."""
    from pyscf import scf
    out = np.zeros((2, 3))
    for axis in range(3):
        values = []
        for sign in (1, -1):
            x = np.asarray(positions_ang, float).copy()
            x[atom, axis] += sign * step * BOHR_ANG
            mol = build_mol(numbers, x, charge)
            vj, vk = scf.RHF(mol).get_jk(mol, dp, hermi=1)
            values.append((0.5 * np.sum(dp * vj), -0.25 * np.sum(dp * vk)))
        out[:, axis] = (np.asarray(values[0]) - np.asarray(values[1])) / (2 * step)
    return dict(fd_j=out[0].tolist(), analytic_j=analytic_j[atom].tolist(), fd_x=out[1].tolist(),
                analytic_x=analytic_x[atom].tolist(),
                max_abs_diff_j=float(np.abs(out[0] - analytic_j[atom]).max()),
                max_abs_diff_x=float(np.abs(out[1] - analytic_x[atom]).max()))


def reference(path: Path, bank, backend, *, fd=False, free_atoms_sha256=None):
    tick = time.perf_counter()
    teacher = np.load(path)
    meta = json.loads(str(teacher["meta"]))
    if meta.get("xc") != "b3lyp5" or meta.get("basis") != BASIS or abs(meta.get("hf_fraction", -1) - HF_FRACTION) > 0:
        raise ValueError(f"{path.name}: not a B3LYP5/def2-TZVP teacher record")
    numbers, positions = np.asarray(teacher["numbers"]), np.asarray(teacher["positions_ang"])
    mol = build_mol(numbers, positions, meta["charge"])
    c_occ = np.asarray(teacher["mo_coeff_occ"], dtype=np.float64)
    occ = np.asarray(teacher["mo_occ"])
    if not np.allclose(occ[occ > 0], 2.0):
        raise ValueError(f"{path.name}: not a closed-shell aufbau record")
    p = 2.0 * c_occ @ c_occ.T
    p0 = free_atom_density(mol, bank)
    dp = p - p0
    t_setup = time.perf_counter() - tick
    vj, vk, vj_d, vk_d, g_j, g_x = jk_and_gradients(mol, p, dp, backend)
    t_jk = time.perf_counter() - tick - t_setup

    # Reconstructed teacher Fock matrix and canonical orbitals.
    s = mol.intor_symmetric("int1e_ovlp")
    h = mol.intor_symmetric("int1e_kin") + mol.intor_symmetric("int1e_nuc")
    if mol.has_ecp():
        h = h + mol.intor_symmetric("ECPscalar")
    v_sl = np.asarray(teacher["v_semilocal_ao"], dtype=np.float64)
    fock = h + vj - 0.5 * HF_FRACTION * vk + v_sl
    fock = 0.5 * (fock + fock.T)
    from scipy.linalg import eigh
    mo_energy, mo_coeff = eigh(fock, s)
    nocc = int(round(mol.nelectron / 2))
    teacher_energy = np.asarray(teacher["mo_energy"])
    c_new = mo_coeff[:, :nocc]
    # occupied-space agreement: || P_new - P || (AO, max abs) and the stationarity residual C_occ^T F C_vir
    p_new = 2.0 * c_new @ c_new.T
    residual = c_occ.T @ fock @ mo_coeff[:, nocc:]
    checks = dict(
        coulomb_energy_diff_ha=float(0.5 * np.sum(p * vj) - meta["energy_coulomb_ha"]),
        exchange_unit_energy_diff_ha=float(-0.25 * np.sum(p * vk) - meta["energy_exact_exchange_unit_ha"]),
        occupied_energy_max_diff_ha=float(np.abs(mo_energy[:nocc] - np.sort(teacher_energy)[:nocc]).max()),
        lumo_energy_diff_ha=float(mo_energy[nocc] - np.sort(teacher_energy)[nocc]),
        occupied_projector_max_diff=float(np.abs(p_new - p).max()),
        # largest principal angle (rad) between the teacher's and the reconstructed occupied spaces (S metric)
        occupied_max_angle=float(np.arccos(np.clip(np.linalg.svd(c_new.T @ s @ c_occ, compute_uv=False).min(),
                                                   -1.0, 1.0))),
        stationarity_ov_max_ha=float(np.abs(residual).max()),
        electron_count_p0=float(np.sum(p0 * s)), electron_count_p=float(np.sum(p * s)),
    )
    e_dj = 0.5 * float(np.sum(dp * vj_d))
    e_dk_unit = -0.25 * float(np.sum(dp * vk_d))
    out = dict(
        numbers=numbers, positions_ang=positions,
        mo_coeff=mo_coeff, mo_energy=mo_energy, mo_occ=np.where(np.arange(mol.nao) < nocc, 2.0, 0.0),
        v_delta_j_ao=vj_d.astype(np.float32), force_delta_j_fixed_p_ha_per_bohr=-g_j,
        v_delta_k_alpha_ao=(-0.5 * HF_FRACTION * vk_d).astype(np.float32),
        force_delta_k_fixed_p_ha_per_bohr=-HF_FRACTION * g_x,
        force_delta_k_unit_fixed_p_ha_per_bohr=-g_x,
    )
    rec = dict(schema=SCHEMA, code=meta["code"], metal=meta["metal"], charge=meta["charge"], natoms=int(mol.natm),
               nao=int(mol.nao), nelectron=int(mol.nelectron), hf_fraction=HF_FRACTION, basis=BASIS,
               energy_delta_j_ha=e_dj, energy_delta_k_unit_ha=e_dk_unit, energy_delta_k_ha=HF_FRACTION * e_dk_unit,
               energy_j0_affine_ha=float(meta["energy_coulomb_ha"]) - e_dj,
               energy_k0_affine_unit_ha=float(meta["energy_exact_exchange_unit_ha"]) - e_dk_unit,
               checks=checks, backend=backend, teacher_meta_keys=sorted(meta), free_atoms_sha256=free_atoms_sha256,
               triplet_flag_informative="tda_errors" in meta,
               triplet_unstable=bool(meta.get("triplet_unstable")) if "tda_errors" in meta else None,
               timings_s=dict(setup=round(t_setup, 2), jk=round(t_jk, 2),
                              total=round(time.perf_counter() - tick, 2)))
    if fd:
        metal = next(i for i, z in enumerate(numbers) if 21 <= int(z) <= 30)
        rec["fd_check"] = fd_check(numbers, positions, meta["charge"], dp, metal, g_j, g_x)
    return rec, out


def try_claim(path: Path, owner: str, stale_s=4 * 3600):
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
    p.add_argument("--teacher", type=Path, action="append", required=True, help="teacher record directory (repeat)")
    p.add_argument("--free-atoms", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--num-tasks", type=int, default=1)
    p.add_argument("--pool", action="store_true", help="claim-file work pool over all records (any number of workers)")
    p.add_argument("--order", choices=("small-first", "large-first"), default="small-first")
    p.add_argument("--only", default="")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--fd-check", action="store_true", help="FD check on the metal atom of this task's first record")
    p.add_argument("--max-memory-mb", type=int, default=8000)
    p.add_argument("--split", type=Path, default=Path("data/manifests/tm_wave1_split_labelled_20261014.json"),
                   help="bank only this split's validation then train complexes (test is never trained on); "
                        "'none' banks every record")
    a = p.parse_args()
    from model.nao.aims_hartree import FreeAtomReferenceBank
    bank = FreeAtomReferenceBank.load(str(a.free_atoms))
    import hashlib
    atoms_sha = hashlib.sha256(a.free_atoms.read_bytes()).hexdigest()
    a.output.mkdir(parents=True, exist_ok=True)
    records = sorted((f for d in a.teacher for f in d.glob("*.npz")), key=lambda f: (f.stat().st_size, f.name),
                     reverse=a.order == "large-first")
    if str(a.split) != "none":
        # the training split decides what is worth banking: validation first, then train; test records are skipped
        split = json.loads(Path(a.split).read_text())["complexes"]
        rank = {"validation": 0, "train": 1}
        records = [f for f in records if split.get(f.stem, {}).get("split") in rank]
        records.sort(key=lambda f: rank[split[f.stem]["split"]])            # stable: size order within a split
    if a.only:
        records = [f for f in records if f.stem in set(a.only.split(","))]
    if not a.pool:
        records = records[a.task::a.num_tasks]
    if a.limit:
        records = records[:a.limit]
    owner = f"{os.environ.get('SLURM_JOB_ID', '-')} {platform.node()} {os.getpid()}\n"
    import signal
    import sys
    # preemption / scancel: unwind through the finally below so the claim of the record in progress is released
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    log = (a.output / f"log_{os.environ.get('SLURM_JOB_ID', 'local')}_{a.task:03d}.jsonl").open("a")
    fd_pending = a.fd_check
    for f in records:
        target = a.output / f"{f.stem}.npz"
        if target.exists() or (a.output / f"{f.stem}.failed.json").exists():
            continue
        claim = a.output / f"{f.stem}.claim"
        if a.pool and not try_claim(claim, owner):
            continue
        try:
            rec, arrays = reference(f, bank, a.backend, fd=fd_pending, free_atoms_sha256=atoms_sha)
            fd_pending = False
            tmp = a.output / f"{f.stem}.tmp.npz"
            np.savez(tmp, meta=json.dumps(rec), **arrays)
            tmp.replace(target)
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(json.dumps(dict(code=rec["code"], nao=rec["nao"], **rec["checks"], **rec["timings_s"])), flush=True)
        except Exception as exc:          # noqa: BLE001 - the failure record says why
            (a.output / f"{f.stem}.failed.json").write_text(json.dumps(dict(error=repr(exc),
                                                                             traceback=traceback.format_exc())))
            print(f"{f.stem} failed: {exc!r}", flush=True)
        finally:
            if a.pool:
                claim.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
