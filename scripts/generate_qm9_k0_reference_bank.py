#!/usr/bin/env python3
"""Exact neutral-reference exchange labels for the QM9 hybrid teacher bank.

This is an offline teacher generator.  It does not alter the original records,
run SCF, or make an integral-free inference claim.  The spherical free-atom AO
density P0 is held at fixed AO coefficients for the component nuclear force.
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


SCHEMA = "qm9-wb97xd-def2svpd-neutral-exchange-v1"
SR_FRACTION = 0.222036


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def reference_exchange_labels(
    arrays: dict[str, np.ndarray],
    free_atoms: FreeAtomReferenceBank,
    *,
    max_memory_mb: int = 8000,
    finite_difference: bool = False,
) -> tuple[dict[str, np.ndarray], dict]:
    """Return exact affine K[P0] operator, energy and fixed-P force.

    For the restricted total AO density P, let E_x(P)=-P:K(P)/4.  The
    spin-symmetric reference functional is

        E0(P)=E_x(P+P0)-E_x(P)-2 E_x(P0)
             =P:V0-P0:V0/2,       V0=-K(P0)/2.

    Polarizing the standard PySCF exchange-gradient contraction evaluates its
    nuclear derivative with only the P and P0 derivative builds per range.
    """
    from pyscf import scf

    numbers = np.asarray(arrays["numbers"], dtype=np.int64)
    mol = _molecule(numbers, np.asarray(arrays["positions_ang"]), "def2-svpd")
    mol.max_memory = int(max_memory_mb)
    p = np.asarray(arrays["p_alpha"] + arrays["p_beta"], dtype=np.float64)
    overlap = np.asarray(arrays["overlap"], dtype=np.float64)
    if not np.allclose(mol.intor_symmetric("int1e_ovlp"), overlap, atol=2e-8):
        raise ValueError("teacher and K0 molecular AO overlap differ")
    p0 = free_atoms.promolecular_density_matrix(
        torch.from_numpy(numbers), torch.from_numpy(mol.aoslice_by_atom()),
        torch.from_numpy(p), overlap=torch.from_numpy(overlap),
    ).numpy()
    mf = scf.RHF(mol)
    mf.max_memory = int(max_memory_mb)
    grad = mf.nuc_grad_method()
    slices = [(int(start), int(stop)) for _, _, start, stop in mol.aoslice_by_atom()]

    def contract(derivative: np.ndarray, target: np.ndarray) -> np.ndarray:
        return np.asarray([
            np.einsum("xij,ij->x", derivative[:, start:stop], target[start:stop])
            for start, stop in slices
        ])

    operator = np.zeros_like(p)
    force = np.zeros((len(numbers), 3), dtype=np.float64)
    range_energies = {}
    range_forces = {}
    p_self_force = np.zeros_like(force)
    p0_self_force = np.zeros_like(force)
    for name, omega, coefficient in (
        ("sr", -0.2, SR_FRACTION), ("lr", 0.2, 1.0)
    ):
        # Pass omega explicitly: SCF caches its VHF optimizer by that argument.
        # Merely wrapping mol.with_range_coulomb would reuse the wrong cached
        # optimizer when the SR and LR branches are evaluated successively.
        k0 = np.asarray(mf.get_k(mol, p0, omega=omega), dtype=np.float64)
        dk_p = np.asarray(grad.get_k(mol, p, omega=omega), dtype=np.float64)
        dk_p0 = np.asarray(grad.get_k(mol, p0, omega=omega), dtype=np.float64)
        v0 = -0.5 * k0
        energy0 = float(np.einsum("ij,ij->", p - 0.5 * p0, v0))
        force0 = (contract(dk_p, p0) + contract(dk_p0, p)
                  - contract(dk_p0, p0))
        p_self_force += coefficient * contract(dk_p, p)
        p0_self_force += coefficient * contract(dk_p0, p0)
        operator += coefficient * v0
        force += coefficient * force0
        range_energies[name] = energy0
        range_forces[name] = force0

    teacher_operator = (-SR_FRACTION * np.asarray(arrays["k_sr_alpha_ao"])
                        - np.asarray(arrays["k_lr_alpha_ao"]))
    teacher_force = np.asarray(arrays["force_exchange_weighted_fixed_p_ha_per_bohr"])
    delta_operator = teacher_operator - operator
    delta_force = teacher_force - force
    if (not np.all(np.isfinite(operator)) or not np.all(np.isfinite(force))
            or np.max(np.abs(operator - operator.T)) > 1e-9
            or np.max(np.abs(delta_operator + operator - teacher_operator)) > 1e-12
            or np.max(np.abs(delta_force + force - teacher_force)) > 1e-12):
        raise ValueError("neutral-reference exchange closure failed")
    if np.max(np.abs(force.sum(axis=0))) > 2e-7:
        raise ValueError("neutral-reference exchange translation closure failed")
    output = {
        "p0_total_ao": p0,
        "v_k0_alpha_ao": operator,
        "force_k0_fixed_p_ha_per_bohr": force,
        "v_delta_k_alpha_ao": delta_operator,
        "force_delta_k_fixed_p_ha_per_bohr": delta_force,
        "energy_k0_affine_ha": np.asarray(
            SR_FRACTION * range_energies["sr"] + range_energies["lr"]
        ),
    }
    audit = {
        "force_translation_max_ha_per_bohr": float(np.max(np.abs(force.sum(axis=0)))),
        "operator_closure_max_ha": float(np.max(np.abs(delta_operator + operator - teacher_operator))),
        "force_closure_max_ha_per_bohr": float(np.max(np.abs(delta_force + force - teacher_force))),
        "range_force_rms_ha_per_bohr": {
            key: float(np.sqrt(np.mean(value * value)))
            for key, value in range_forces.items()
        },
        "teacher_self_force_reconstruction_max_ha_per_bohr": float(
            np.max(np.abs(p_self_force - teacher_force))
        ),
    }
    if finite_difference:
        from pyscf.data.nist import BOHR
        displaced_energies = []
        step_bohr = 1e-3
        for scale in (-2, -1, 1, 2):
            xyz = np.array(arrays["positions_ang"], copy=True)
            xyz[0, 0] += scale * step_bohr * BOHR
            displaced = dict(arrays, positions_ang=xyz)
            # The same P and P0 AO coefficients are reused.  Neutral atomic
            # block normalization depends only on same-center overlaps.
            displaced_energies.append(_reference_energy_only(displaced, p0, max_memory_mb))
        values = np.asarray(displaced_energies)
        fd_force = -(values[0, 0] - 8 * values[1, 0]
                     + 8 * values[2, 0] - values[3, 0]) / (12 * step_bohr)
        fd_p0_force = -(values[0, 1] - 8 * values[1, 1]
                        + 8 * values[2, 1] - values[3, 1]) / (12 * step_bohr)
        audit["fixed_p_fd_error_ha_per_bohr"] = float(fd_force - force[0, 0])
        audit["p0_self_fd_error_ha_per_bohr"] = float(fd_p0_force - p0_self_force[0, 0])
        audit["p0_self_analytic_ha_per_bohr"] = float(p0_self_force[0, 0])
        audit["p0_self_fd_ha_per_bohr"] = float(fd_p0_force)
        if abs(audit["fixed_p_fd_error_ha_per_bohr"]) > 2e-6:
            raise ValueError(
                "K0 fixed-P FD mismatch: "
                f"analytic={force[0, 0]}, FD={fd_force}, "
                f"error={audit['fixed_p_fd_error_ha_per_bohr']}, "
                f"teacher_self_force_error={audit['teacher_self_force_reconstruction_max_ha_per_bohr']}, "
                f"p0_self_analytic={audit['p0_self_analytic_ha_per_bohr']}, "
                f"p0_self_fd={audit['p0_self_fd_ha_per_bohr']}"
            )
    return output, audit


def _reference_energy_only(arrays: dict[str, np.ndarray], p0: np.ndarray,
                           max_memory_mb: int) -> tuple[float, float]:
    from pyscf import scf
    mol = _molecule(arrays["numbers"], arrays["positions_ang"], "def2-svpd")
    mol.max_memory = int(max_memory_mb)
    mf = scf.RHF(mol)
    mf.max_memory = int(max_memory_mb)
    p = np.asarray(arrays["p_alpha"] + arrays["p_beta"])
    result = 0.0
    self_p0 = 0.0
    for omega, coefficient in ((-0.2, SR_FRACTION), (0.2, 1.0)):
        k0 = np.asarray(mf.get_k(mol, p0, omega=omega))
        result -= 0.5 * coefficient * float(np.einsum("ij,ij->", p - 0.5 * p0, k0))
        self_p0 -= 0.25 * coefficient * float(np.einsum("ij,ij->", p0, k0))
    return result, self_p0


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
                raise ValueError("incompatible existing K0 reference record")
            arrays, audit = reference_exchange_labels(
                source.arrays, free_atoms,
                max_memory_mb=args.max_memory_mb,
                finite_difference=args.fd_audit,
            )
            _atomic_npz(output, **arrays)
            meta = dict(schema=SCHEMA, config_id=name, split=source.split,
                        manifest_sha256=bank.manifest_sha256,
                        free_atoms_sha256=free_atoms_hash,
                        source_record_sha256=source.metadata["record_sha256"],
                        record_sha256=_sha256(output),
                        seconds=time.perf_counter()-started, **audit)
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
