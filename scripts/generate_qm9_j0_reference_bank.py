#!/usr/bin/env python3
"""Exact affine neutral-reference J labels for the QM9 hybrid teacher bank.

Offline authority only. The scalar E0(P,R)=(P-P0/2):J_R[P0] is differentiated
at fixed molecular AO density coefficients P, with rigid atom-owned P0 blocks.
Its remaining quadratic deformation is 1/2(P-P0):J_R[P-P0]. No SCF is run.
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
from scripts.affine_hartree_reference_authority import atom_source_reference_force
from scripts.wb97xd_teacher_records import _atomic_npz, _molecule
from scripts.wb97xd_teacher_records import _atomic_json
from scripts.qm9_transfer_dataset import QM9TeacherBank


SCHEMA = "qm9-wb97xd-def2svpd-neutral-hartree-v1"


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _affine_energy(arrays: dict[str, np.ndarray], p0: np.ndarray,
                   max_memory_mb: int) -> float:
    from pyscf import scf

    mol = _molecule(arrays["numbers"], arrays["positions_ang"], "def2-svpd")
    mol.max_memory = int(max_memory_mb)
    mf = scf.RHF(mol)
    mf.max_memory = int(max_memory_mb)
    j0 = np.asarray(mf.get_j(mol, p0), dtype=np.float64)
    p = np.asarray(arrays["p_alpha"] + arrays["p_beta"], dtype=np.float64)
    return float(np.einsum("ij,ij->", p - 0.5 * p0, j0))


def reference_hartree_labels(
    arrays: dict[str, np.ndarray],
    free_atoms: FreeAtomReferenceBank,
    *,
    max_memory_mb: int = 8000,
    finite_difference: bool = False,
) -> tuple[dict[str, np.ndarray], dict]:
    """Evaluate the same neutral P0 source and affine force used by ML-J."""
    from pyscf import scf

    numbers = np.asarray(arrays["numbers"], dtype=np.int64)
    mol = _molecule(numbers, np.asarray(arrays["positions_ang"]), "def2-svpd")
    mol.max_memory = int(max_memory_mb)
    p = np.asarray(arrays["p_alpha"] + arrays["p_beta"], dtype=np.float64)
    overlap = np.asarray(arrays["overlap"], dtype=np.float64)
    if not np.allclose(mol.intor_symmetric("int1e_ovlp"), overlap, atol=2e-8):
        raise ValueError("teacher and J0 molecular AO overlap differ")
    p0 = free_atoms.promolecular_density_matrix(
        torch.from_numpy(numbers), torch.from_numpy(mol.aoslice_by_atom()),
        torch.from_numpy(p), overlap=torch.from_numpy(overlap),
    ).numpy()
    mf = scf.RHF(mol)
    mf.max_memory = int(max_memory_mb)
    j0 = np.asarray(mf.get_j(mol, p0), dtype=np.float64)
    j_full = np.asarray(mf.get_j(mol, p), dtype=np.float64)
    teacher_j = np.asarray(arrays["coulomb"], dtype=np.float64)
    j_authority_error = float(np.max(np.abs(j_full - teacher_j)))
    if j_authority_error > 1e-8:
        raise ValueError(f"teacher J operator differs from exact build: {j_authority_error}")
    force0 = atom_source_reference_force(mol, p, p0)
    teacher_force = np.asarray(arrays["force_hartree_fixed_p_ha_per_bohr"], dtype=np.float64)
    e0 = float(np.einsum("ij,ij->", p - 0.5 * p0, j0))
    delta_p = p - p0
    delta_j = teacher_j - j0
    delta_force = teacher_force - force0
    delta_energy = float(0.5 * np.einsum("ij,ij->", delta_p, delta_j))
    full_energy = float(np.asarray(arrays["energy_hartree_ha"]))
    energy_closure = abs(e0 + delta_energy - full_energy)
    if (energy_closure > 1e-8
            or np.max(np.abs(delta_j + j0 - teacher_j)) > 1e-12
            or np.max(np.abs(delta_force + force0 - teacher_force)) > 1e-12
            or np.max(np.abs(j0 - j0.T)) > 1e-9
            or not np.isfinite(force0).all()):
        raise ValueError("neutral-reference Hartree closure failed")
    translation = float(np.max(np.abs(force0.sum(axis=0))))
    if translation > 2e-7:
        raise ValueError("neutral-reference Hartree translation closure failed")
    output = {
        "p0_total_ao": p0,
        "v_j0_ao": j0,
        "force_j0_fixed_p_ha_per_bohr": force0,
        "v_delta_j_ao": delta_j,
        "force_delta_j_fixed_p_ha_per_bohr": delta_force,
        "energy_j0_affine_ha": np.asarray(e0),
        "energy_delta_j_ha": np.asarray(delta_energy),
    }
    audit = {
        "j_authority_max_ha": j_authority_error,
        "energy_closure_ha": energy_closure,
        "operator_closure_max_ha": float(np.max(np.abs(delta_j + j0 - teacher_j))),
        "force_closure_max_ha_per_bohr": float(np.max(np.abs(delta_force + force0 - teacher_force))),
        "force_translation_max_ha_per_bohr": translation,
    }
    if finite_difference:
        from pyscf.data.nist import BOHR

        step_bohr = 1e-3
        values = []
        for scale in (-2, -1, 1, 2):
            xyz = np.array(arrays["positions_ang"], copy=True)
            xyz[0, 0] += scale * step_bohr * BOHR
            values.append(_affine_energy(dict(arrays, positions_ang=xyz), p0, max_memory_mb))
        fd_force = -(values[0] - 8 * values[1] + 8 * values[2] - values[3]) / (12 * step_bohr)
        audit["fixed_p_fd_error_ha_per_bohr"] = float(fd_force - force0[0, 0])
        if abs(audit["fixed_p_fd_error_ha_per_bohr"]) > 2e-6:
            raise ValueError("J0 fixed-P force does not differentiate its affine scalar")
    return output, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--free-atoms", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--config-ids", nargs="+")
    parser.add_argument("--fd-audit", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-memory-mb", type=int, default=8000)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard")
    from pyscf import lib
    lib.num_threads(args.threads)
    torch.set_num_threads(1)
    bank = QM9TeacherBank(args.manifest, args.bank)
    all_ids = [row["config_id"] for split in ("train", "validation", "test")
               for row in bank.rows[split]]
    if args.config_ids:
        requested = set(args.config_ids)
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
                raise ValueError("incompatible existing J0 reference record")
            labels, audit = reference_hartree_labels(
                source.arrays, free_atoms,
                max_memory_mb=args.max_memory_mb,
                finite_difference=args.fd_audit,
            )
            _atomic_npz(output, **labels)
            meta = dict(schema=SCHEMA, config_id=name, split=source.split,
                        manifest_sha256=bank.manifest_sha256,
                        free_atoms_sha256=free_atoms_hash,
                        source_record_sha256=source.metadata["record_sha256"],
                        record_sha256=_sha256(output),
                        seconds=time.perf_counter() - started, **audit)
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
