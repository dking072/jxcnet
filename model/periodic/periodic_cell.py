"""Production-owned periodic H/O cell and immutable basis construction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def periodic_record_basis_id(record) -> str:
    """Resolve the orbital basis from a W16 record without filename heuristics."""

    if "basis_id" in record:
        basis_id = str(np.asarray(record["basis_id"]).reshape(()))
    elif "metadata_json" in record:
        metadata = json.loads(str(np.asarray(record["metadata_json"]).reshape(())))
        basis_id = str(metadata.get("basis_id", "gth-tzv2p"))
    else:
        basis_id = "gth-tzv2p"
    if basis_id not in {"gth-tzv2p", "gth-dzvp-molopt-sr", "gth-dzvp"}:   # gth-dzvp: PBEh(40)-rVV10 records
        raise ValueError(f"unsupported periodic W16 basis_id {basis_id!r}")
    return basis_id


def build_periodic_cell(record, pseudo_path: Path, *, precision: float):
    """Construct the exact full-rank periodic cell selected by a teacher record."""

    from pyscf.pbc import gto

    numbers = np.asarray(record["atomic_numbers"])
    positions = np.asarray(record["positions_angstrom"])
    cell_angstrom = np.asarray(record["cell_angstrom"])
    if Path(pseudo_path).name == "GTH_PBE0_UZH_H_O" and not Path(pseudo_path).is_file():
        raise FileNotFoundError(
            f"{pseudo_path} is not in the repository: write it with scripts/write_gth_pbe0_potentials.py")
    pseudo = {
        "H": gto.pseudo.load(str(pseudo_path), "H"),
        "O": gto.pseudo.load(str(pseudo_path), "O"),
    }
    cell = gto.Cell()
    cell.unit = "Angstrom"
    cell.atom = [
        ("O" if int(z) == 8 else "H", xyz)
        for z, xyz in zip(numbers, positions, strict=True)
    ]
    cell.a = cell_angstrom
    basis_id = periodic_record_basis_id(record)
    cell.basis = {"H": basis_id, "O": basis_id}   # basis sets of PySCF
    cell.pseudo = pseudo
    cell.precision = float(precision)
    cell.verbose = 0
    cell.build()
    return cell
