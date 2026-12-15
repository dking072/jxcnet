"""Periodic water (W64) record loading for the M2 runtime, references and trainers.

load_record reads a record .npz (optionally only some fields) and wraps the positions into the cell.  The manifest /
target helpers (_target_path, _virtual_spaces, _arrays, _stack) read the frames of the earlier revPBE-trained
semilocal grid's data set (scripts/train_w64_xc_tiled.py --manifest / --targets).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_record(path, *, fields=None):
    with np.load(path, allow_pickle=False) as source:
        # Training needs only frozen electronic factors, not every archived
        # dense Fock/core/SCF diagnostic. NPZ members decompress on demand.
        keys = (source.files if fields is None else
                tuple(dict.fromkeys((*fields, 'positions_angstrom', 'cell_angstrom'))))
        a = {k: np.asarray(source[k]) for k in keys}
    # Gamma-periodic AO labels are unchanged by individual lattice shifts.
    fractional = a['positions_angstrom'] @ np.linalg.inv(a['cell_angstrom'])
    fractional -= np.floor(fractional)
    a['positions_angstrom'] = fractional @ a['cell_angstrom']
    a['fractional_positions'] = fractional
    return a



def _target_path(root: Path, row: dict) -> Path:
    if row.get("target_record"):
        return Path(row["target_record"])
    return root / str(row["split"]) / f"frame_{int(row['task']):06d}.npz"


def _virtual_spaces(arrays: dict[str, np.ndarray]) -> tuple[np.ndarray, int]:
    """Accepted W16 rule: all virtuals in OV; lowest 6*Nwater-Nocc in VV."""
    occupations = arrays["mo_occ"]
    numbers = arrays["atomic_numbers"]
    waters = int(np.count_nonzero(numbers == 8))
    if np.count_nonzero(numbers == 1) != 2 * waters or len(numbers) != 3 * waters:
        raise ValueError("the W16 virtual rule requires water-only configurations")
    nocc = int(np.count_nonzero(occupations > 0))
    if nocc != arrays["occupied_coeff"].shape[1]:
        raise ValueError("occupied coefficients and occupations disagree")
    virtual = arrays["mo_coeff"][:, occupations == 0]
    valence = max(1, 6 * waters - nocc)
    if virtual.shape[1] < valence:
        raise ValueError("reference orbitals do not span the requested valence virtual space")
    return virtual, valence


def _arrays(row: dict, target_root: Path) -> dict[str, np.ndarray]:
    fields = (
        "density_matrix",
        "positions_angstrom",
        "atomic_numbers",
        "cell_bohr",
        "occupied_coeff",
        "mo_coeff",
        "mo_occ",
    )
    result = load_record(row["local_record"], fields=fields)
    virtual, valence = _virtual_spaces(result)
    result["virtual_coeff"] = virtual
    result["valence_virtual_count"] = np.asarray(valence)
    del result["mo_coeff"]
    with np.load(_target_path(target_root, row), allow_pickle=False) as target:
        metadata = json.loads(str(np.asarray(target["metadata_json"]).reshape(())))
        if metadata["source_sha256"] != row["sha256"]:
            raise ValueError(f"XC target/source hash mismatch for task {row['task']}")
        result.update(
            target_energy_xc_ha=np.asarray(target["energy_xc_ha"]),
            target_force_xc_ha_per_bohr=np.asarray(
                target["force_xc_ha_per_bohr"]
            ),
            # The old saved 64-orbital blocks do not define the W16 policy.
            # Project the existing full AO target on device, once per branch.
            target_vxc_ao=np.asarray(target["vxc_ao"]),
        )
    return result


def _stack(rows: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = rows[0].keys()
    return {key: np.stack([row[key] for row in rows]) for key in keys}
