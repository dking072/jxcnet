"""Variable-composition QM9 teacher bank; tight exact SCF and fixed-P component forces.

No student, response, or energy fitting is performed here. All density matrices
are converged teacher densities. Component forces hold AO coefficients fixed;
the separate stationary total force includes the occupied-space Pulay term.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from scripts.wb97xd_teacher_records import _atomic_npz, _molecule
from scripts.wb97xd_teacher_records import _atomic_json, _hybrid_record, _mean_field

SCHEMA = "qm9-wb97xd-def2svpd-teacher-v1"


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def component_forces(arrays, args):
    from pyscf.data.nist import BOHR
    mol = _molecule(arrays["numbers"], arrays["positions_ang"], args.basis)
    mol.max_memory = args.max_memory_mb
    mf = _mean_field(mol, args)
    grad = mf.nuc_grad_method()
    grad.grid_response = True
    density = arrays["p_alpha"] + arrays["p_beta"]
    effective = grad.get_veff(mol, density)
    dj = grad.get_j(mol, density)
    forces = {}

    def contract(derivative, factor):
        return np.asarray([factor*np.einsum("xij,ij->x", derivative[:,start:stop], density[start:stop])
                           for _,_,start,stop in mol.aoslice_by_atom()])

    forces["hartree"] = contract(dj, -2.)
    forces["xck"] = contract(np.asarray(effective) - dj, -2.) - effective.exc1_grid
    for name, omega in (("exchange_sr", -.2), ("exchange_lr", .2)):
        with mol.with_range_coulomb(omega):
            dk = grad.get_k(mol, density)
        forces[name] = contract(dk, 1.)
    forces["exchange_weighted"] = .222036*forces["exchange_sr"] + forces["exchange_lr"]
    forces["semilocal"] = forces["xck"] - forces["exchange_weighted"]
    # Independent reconstruction of the stationary force, including Pulay.
    c = arrays["mo_coeff"]
    w = (c * (arrays["mo_occ"] * arrays["mo_energy"])[None, :]) @ c.T
    hcore_deriv = grad.hcore_generator(mol)
    ds = grad.get_ovlp(mol)
    known = -grad.grad_nuc()
    for atom, (_,_,start,stop) in enumerate(mol.aoslice_by_atom()):
        known[atom] -= np.einsum("xij,ij->x", hcore_deriv(atom), density)
        known[atom] += 2*np.einsum("xij,ij->x", ds[:,start:stop], w[start:stop])
    assembled = (known + forces["hartree"] + forces["xck"]) / BOHR + arrays["forces_dispersion_chg_ha_per_ang"]
    closure = float(np.max(np.abs(assembled - arrays["forces_ha_per_ang"])))
    if closure > 2e-7:
        raise ValueError(f"total/component/Pulay force closure failed: {closure} Ha/A")
    translation = max(float(np.max(np.abs(f.sum(axis=0)))) for f in forces.values())
    if translation > 2e-7:
        raise ValueError(f"fixed-P force translation closure failed: {translation} Ha/bohr")
    return {f"force_{name}_fixed_p_ha_per_bohr": f for name,f in forces.items()}, dict(
        force_assembly_max_ha_per_ang=closure, component_translation_max_ha_per_bohr=translation,
        component_derivative_convention="partial nuclear derivative at fixed AO density coefficients; no SCF response or component Pulay allocation")


def fixed_p_fd(arrays, args):
    """Small independent five-point audit of J, SR/LR-K and B97; no displaced SCF."""
    from pyscf.data.nist import BOHR
    p = arrays["p_alpha"] + arrays["p_beta"]
    xyz = arrays["positions_ang"]
    atom, axis, h = 0, 0, .001
    samples = []
    for multiplier in (-2, -1, 1, 2):
        displaced = xyz.copy()
        displaced[atom,axis] += multiplier*h*BOHR
        mol = _molecule(arrays["numbers"], displaced, args.basis)
        mol.max_memory = args.max_memory_mb
        mf = _mean_field(mol, args)
        j = mf.get_j(mol, p)
        sr = mf.get_k(mol, p, omega=-.2)
        lr = mf.get_k(mol, p, omega=.2)
        esr, elr = -.25*np.einsum("ij,ij->", p, sr), -.25*np.einsum("ij,ij->", p, lr)
        exc = float(mf.get_veff(mol, p).exc)
        samples.append([.5*np.einsum("ij,ij->",p,j), esr, elr, exc-.222036*esr-elr])
    values = np.asarray(samples)
    fd = -(values[0]-8*values[1]+8*values[2]-values[3])/(12*h)
    names = ["hartree", "exchange_sr", "exchange_lr", "semilocal"]
    error = {name:float(fd[i]-arrays[f"force_{name}_fixed_p_ha_per_bohr"][atom,axis]) for i,name in enumerate(names)}
    if max(abs(v) for v in error.values()) > 2e-6:
        raise ValueError(f"fixed-P component FD mismatch: {error}")
    return dict(atom=atom, axis=axis, step_bohr=h, stencil="five-point", errors_ha_per_bohr=error)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num-shards", type=int, default=128)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--max-records", type=int)
    p.add_argument("--config-ids", nargs="+")
    p.add_argument("--fd-audit", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-memory-mb", type=int, default=8000)
    p.set_defaults(basis="def2-svpd", charge=0, spin=0, backend="cpu", grid_level=4,
        conv_tol=1e-11, conv_tol_grad=1e-7, direct_scf_tol=1e-13, max_cycle=150,
        minimum_overlap_eigenvalue=1e-8, operator_tolerance=2e-8, energy_tolerance=2e-8,
        audit_full_k=True, verbose=0)
    return p


def main():
    args = parser().parse_args()
    from pyscf import lib
    import torch
    torch.set_num_threads(1)
    lib.num_threads(args.threads)
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard")
    manifest_hash = sha256(args.manifest)
    manifest = json.loads(args.manifest.read_text())
    if manifest["schema"] != "qm9-wb97xd-def2svpd-selection-v1":
        raise ValueError("unexpected source roster")
    rows = manifest["records"]
    if args.config_ids:
        requested = set(args.config_ids)
        rows = [r for r in rows if r["config_id"] in requested]
        if {r["config_id"] for r in rows} != requested:
            raise ValueError("requested pilot molecule missing from roster")
    rows = rows[args.shard_index::args.num_shards]
    if args.max_records is not None:
        rows = rows[:args.max_records]
    failures = []
    for row in rows:
        name = row["config_id"]
        output = args.output / "records" / f"{name}.npz"
        meta_path = output.with_suffix(".meta.json")
        started = time.perf_counter()
        try:
            if output.exists() and meta_path.exists():
                previous = json.loads(meta_path.read_text())
                if (previous.get("manifest_sha256") != manifest_hash or
                    previous.get("schema") != SCHEMA or previous.get("record_sha256") != sha256(output)):
                    raise ValueError("incompatible existing record")
                if not args.fd_audit or previous.get("fixed_p_fd"):
                    print(json.dumps(dict(config_id=name, status="verified-existing")), flush=True)
                    continue
            arrays, metadata = _hybrid_record(np.asarray(row["numbers"]), np.asarray(row["positions_ang"]), args)
            fields, audit = component_forces(arrays, args)
            arrays.update(fields)
            if not all(np.isfinite(value).all() for value in arrays.values()):
                raise ValueError("nonfinite teacher data")
            fd = fixed_p_fd(arrays, args) if args.fd_audit else None
            metadata.update(audit, schema=SCHEMA, manifest_sha256=manifest_hash,
                config_id=name, split=row["split"], molecular_identity=row["molecular_identity"],
                source_xyz_sha256=row["source_xyz_sha256"], fixed_p_fd=fd,
                scalar_training_targets="operator blocks OO/OV/low-VV and forces; stored energy diagnostic only",
                generator_sha256=sha256(__file__), seconds=time.perf_counter()-started)
            _atomic_npz(output, **arrays)
            metadata["record_sha256"] = sha256(output)
            _atomic_json(meta_path, metadata)
            print(json.dumps(dict(config_id=name, status="complete", seconds=metadata["seconds"],
                nao=metadata["nao"], **audit, fixed_p_fd=fd)), flush=True)
        except Exception as exc:
            failure = dict(config_id=name, error=f"{type(exc).__name__}: {exc}")
            failures.append(failure)
            print(json.dumps(failure), flush=True)
    report = dict(schema=SCHEMA, manifest_sha256=manifest_hash, tasks=len(rows),
        failures=failures, complete=not failures, shard=args.shard_index,
        config_ids=[r["config_id"] for r in rows])
    _atomic_json(args.output / f"shard_{args.shard_index:04d}.json", report)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
