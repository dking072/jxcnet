#!/usr/bin/env python3
"""Exact neutral-reference semilocal (B97) labels for the QM9 hybrid teacher bank.

Offline teacher generator, the semilocal analogue of the K0 bank.  With the
spherical free-atom AO density P0 held at fixed AO coefficients, the affine
reference functional on the teacher quadrature (level 4, NWChem pruning) is

    E0(P) = E_sl[P0] + (P-P0):V0,      V0 = dE_sl/dP at P0.

A learned small-grid model then integrates only the second-order remainder
E_sl[P] - E0(P).  The fixed-P nuclear gradient of (P-P0):V0 equals the
derivative of the fixed-density semilocal gradient along P0 + e (P-P0); it is
taken by central differences on the identical teacher grid, so no exchange-
correlation kernel code is needed.  Records store the reference operator,
energy and force, plus the remainder targets v_delta_sl / force_delta_sl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from model.nao.aims_hartree import FreeAtomReferenceBank
from scripts.wb97xd_teacher_records import _atomic_npz, _molecule
from scripts.wb97xd_teacher_records import _atomic_json
from scripts.qm9_transfer_dataset import QM9TeacherBank


SCHEMA = "qm9-wb97xd-def2svpd-neutral-semilocal-v1"
XC = "wb97xd"
GRID_LEVEL = 4
EPSILON = 1e-3


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def teacher_grids(mol):
    """The teacher quadrature: level 4, NWChem pruning, no density cutoff."""
    from pyscf.dft import gen_grid
    grids = gen_grid.Grids(mol)
    grids.level = GRID_LEVEL
    grids.prune = gen_grid.nwchem_prune
    return grids.build(with_non0tab=False)


class SemilocalQuadrature:
    def __init__(self, mol, grids, max_memory_mb):
        from pyscf import dft
        self.mol, self.grids, self.max_memory = mol, grids, max_memory_mb
        self.ni = dft.numint.NumInt()

    def energy_operator(self, density):
        _, energy, operator = self.ni.nr_rks(self.mol, self.grids, XC, density,
                                             max_memory=self.max_memory)
        return float(energy), np.asarray(operator)

    def gradient(self, density):
        """Fixed-density nuclear gradient with full grid response."""
        from pyscf.grad import rks as rks_grad
        exc1, vxc1 = rks_grad.get_vxc_full_response(
            self.ni, self.mol, self.grids, XC, density, max_memory=self.max_memory)
        gradient = np.asarray(exc1, dtype=np.float64).copy()
        for atom, (_, _, start, stop) in enumerate(self.mol.aoslice_by_atom()):
            gradient[atom] += 2 * np.einsum("xij,ij->x", vxc1[:, start:stop], density[start:stop])
        return gradient


def reference_semilocal_labels(arrays, free_atoms, *, max_memory_mb=8000, finite_difference=False):
    numbers = np.asarray(arrays["numbers"], dtype=np.int64)
    mol = _molecule(numbers, np.asarray(arrays["positions_ang"]), "def2-svpd")
    mol.max_memory = int(max_memory_mb)
    p = np.asarray(arrays["p_alpha"] + arrays["p_beta"], dtype=np.float64)
    overlap = np.asarray(arrays["overlap"], dtype=np.float64)
    if not np.allclose(mol.intor_symmetric("int1e_ovlp"), overlap, atol=2e-8):
        raise ValueError("teacher and semilocal-reference AO overlap differ")
    p0 = free_atoms.promolecular_density_matrix(
        torch.from_numpy(numbers), torch.from_numpy(mol.aoslice_by_atom()),
        torch.from_numpy(p), overlap=torch.from_numpy(overlap),
    ).numpy()
    delta = p - p0
    quad = SemilocalQuadrature(mol, teacher_grids(mol), max_memory_mb)
    energy_p, operator_p = quad.energy_operator(p)
    energy0, operator0 = quad.energy_operator(p0)
    gradient_p = quad.gradient(p)
    gradient0 = quad.gradient(p0)
    linear = (quad.gradient(p0 + EPSILON * delta) - quad.gradient(p0 - EPSILON * delta)) / (2 * EPSILON)
    affine_energy = energy0 + float(np.vdot(delta, operator0))
    force = -(gradient0 + linear)

    teacher_operator = np.asarray(arrays["v_semilocal_alpha_ao"], dtype=np.float64)
    teacher_force = np.asarray(arrays["force_semilocal_fixed_p_ha_per_bohr"], dtype=np.float64)
    teacher_energy = float(arrays["energy_semilocal_xc_ha"])
    delta_operator = teacher_operator - operator0
    delta_force = teacher_force - force
    audit = {
        "grid_points": int(len(quad.grids.weights)),
        "teacher_energy_reproduction_ha": abs(energy_p - teacher_energy),
        "teacher_operator_reproduction_max_ha": float(np.max(np.abs(operator_p - teacher_operator))),
        "teacher_force_reproduction_max_ha_per_bohr": float(np.max(np.abs(-gradient_p - teacher_force))),
        "force_translation_max_ha_per_bohr": float(np.max(np.abs(force.sum(axis=0)))),
        "remainder_energy_ha": teacher_energy - affine_energy,
        "remainder_force_rms_ha_per_bohr": float(np.sqrt(np.mean(delta_force ** 2))),
        "reference_force_rms_ha_per_bohr": float(np.sqrt(np.mean(force ** 2))),
    }
    if (audit["teacher_energy_reproduction_ha"] > 1e-8
            or audit["teacher_operator_reproduction_max_ha"] > 1e-8
            or audit["teacher_force_reproduction_max_ha_per_bohr"] > 1e-7):
        raise ValueError(f"teacher semilocal quadrature not reproduced: {audit}")
    if (not np.all(np.isfinite(operator0)) or not np.all(np.isfinite(force))
            or np.max(np.abs(operator0 - operator0.T)) > 1e-9):
        raise ValueError("neutral-reference semilocal labels are not finite/symmetric")
    if audit["force_translation_max_ha_per_bohr"] > 2e-6:
        raise ValueError(f"neutral-reference semilocal translation closure failed: {audit}")
    if finite_difference:
        audit.update(_fd_audit(arrays, p, p0, max_memory_mb, force))
    output = {
        "p0_total_ao": p0,
        "v_sl0_alpha_ao": operator0,
        "force_sl0_affine_fixed_p_ha_per_bohr": force,
        "energy_sl0_ha": np.asarray(energy0),
        "energy_sl0_affine_ha": np.asarray(affine_energy),
        "v_delta_sl_alpha_ao": delta_operator,
        "force_delta_sl_fixed_p_ha_per_bohr": delta_force,
        "energy_delta_sl_ha": np.asarray(teacher_energy - affine_energy),
    }
    return output, audit


def _fd_audit(arrays, p, p0, max_memory_mb, force, step_bohr=1e-3):
    """Five-point geometry FD of E0 for atom 0, x, at fixed AO-basis P and P0."""
    from pyscf.data.nist import BOHR
    values = []
    for scale in (-2, -1, 1, 2):
        xyz = np.array(arrays["positions_ang"], copy=True)
        xyz[0, 0] += scale * step_bohr * BOHR
        mol = _molecule(arrays["numbers"], xyz, "def2-svpd")
        quad = SemilocalQuadrature(mol, teacher_grids(mol), max_memory_mb)
        e0, v0 = quad.energy_operator(p0)
        values.append(e0 + float(np.vdot(p - p0, v0)))
    fd = -(values[0] - 8 * values[1] + 8 * values[2] - values[3]) / (12 * step_bohr)
    error = float(fd - force[0, 0])
    if abs(error) > 2e-6:
        raise ValueError(f"semilocal reference fixed-P FD mismatch: analytic={force[0, 0]}, fd={fd}")
    return {"fixed_p_fd_error_ha_per_bohr": error, "fixed_p_fd_ha_per_bohr": float(fd)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--free-atoms", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--config-ids", nargs="+")
    parser.add_argument("--ids-file", type=Path, help="JSON list, or a JSON object with admitted_ids")
    parser.add_argument("--k0-bank", type=Path, help="optional: require P0 identical to the K0 bank")
    parser.add_argument("--fd-audit", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-memory-mb", type=int, default=8000)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard")
    from pyscf import lib
    # torch re-applies its own thread count to the shared OpenMP runtime at its
    # first tensor op (the P0 build); a count of 1 would serialize PySCF's BLAS.
    torch.set_num_threads(args.threads)
    lib.num_threads(args.threads)
    bank = QM9TeacherBank(args.manifest, args.bank)
    all_ids = [row["config_id"] for split in ("train", "validation", "test") for row in bank.rows[split]]
    requested = None
    if args.config_ids:
        requested = set(args.config_ids)
    if args.ids_file:
        payload = json.loads(args.ids_file.read_text())
        listed = payload["admitted_ids"] if isinstance(payload, dict) else payload
        requested = set(listed) if requested is None else requested & set(listed)
    if requested is not None:
        if not requested.issubset(all_ids):
            raise ValueError("requested config ID is absent from the manifest")
        all_ids = [name for name in all_ids if name in requested]
    names = all_ids[args.shard_index::args.num_shards]
    free_atoms = FreeAtomReferenceBank.load(str(args.free_atoms))
    free_atoms_hash = _sha256(args.free_atoms)
    failures = []
    for name in names:
        output = args.output / "records" / f"{name}.npz"
        meta_path = output.with_suffix(".meta.json")
        started = time.perf_counter()
        try:
            source = bank.load(name)
            if output.exists() and meta_path.exists():
                meta = json.loads(meta_path.read_text())
                if (meta.get("schema") == SCHEMA and meta.get("free_atoms_sha256") == free_atoms_hash
                        and meta.get("source_record_sha256") == source.metadata["record_sha256"]
                        and meta.get("record_sha256") == _sha256(output)):
                    print(json.dumps({"config_id": name, "status": "verified-existing"}), flush=True)
                    continue
                raise ValueError("incompatible existing semilocal reference record")
            arrays, audit = reference_semilocal_labels(
                source.arrays, free_atoms, max_memory_mb=args.max_memory_mb,
                finite_difference=args.fd_audit)
            if args.k0_bank is not None:
                k0 = np.load(args.k0_bank / "records" / f"{name}.npz")
                gap = float(np.max(np.abs(np.asarray(k0["p0_total_ao"]) - arrays["p0_total_ao"])))
                if gap > 1e-12:
                    raise ValueError(f"P0 differs from the K0 bank by {gap}")
                audit["k0_p0_max_gap"] = gap
            _atomic_npz(output, **arrays)
            meta = dict(schema=SCHEMA, config_id=name, split=source.split,
                        manifest_sha256=bank.manifest_sha256, free_atoms_sha256=free_atoms_hash,
                        source_record_sha256=source.metadata["record_sha256"],
                        record_sha256=_sha256(output), seconds=time.perf_counter() - started, **audit)
            _atomic_json(meta_path, meta)
            print(json.dumps({"config_id": name, "status": "complete", **audit,
                              "seconds": meta["seconds"]}), flush=True)
        except Exception as exc:
            failures.append({"config_id": name, "error": f"{type(exc).__name__}: {exc}"})
            print(json.dumps(failures[-1]), flush=True)
    _atomic_json(args.output / f"shard_{args.shard_index:04d}.json",
                 dict(schema=SCHEMA, names=names, failures=failures, complete=not failures))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
