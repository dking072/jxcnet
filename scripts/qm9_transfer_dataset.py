"""Lazy, molecule-disjoint QM9 hybrid teacher loader for transfer experiments.

Records are never padded or preloaded.  Training callers decide how to batch
different AO/atom sizes; this module only enforces the physical target and
split contracts before a record enters an optimizer.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


MANIFEST_SCHEMA = "qm9-wb97xd-def2svpd-selection-v1"
RECORD_SCHEMA = "qm9-wb97xd-def2svpd-teacher-v1"
K0_REFERENCE_SCHEMA = "qm9-wb97xd-def2svpd-neutral-exchange-v1"
J0_REFERENCE_SCHEMA = "qm9-wb97xd-def2svpd-neutral-hartree-v1"
SPLITS = ("train", "validation", "test")
EXCHANGE_SR_FRACTION = 0.222036
FULL_SPLIT_COUNTS = {"train": 2400, "validation": 300, "test": 300}


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require_completed_bank(source: "QM9TeacherBank", *, supplement: Path | None = None,
                           kind: str | None = None) -> None:
    """Require full verifier certificates before production-size fitting."""
    source_completion = source.bank / "completion.json"
    record = json.loads(source_completion.read_text())
    if (record.get("schema") != "qm9-wb97xd-bank-completion-v1"
            or record.get("complete") is not True
            or record.get("manifest_sha256") != source.manifest_sha256
            or record.get("expected") != 3000
            or record.get("completed") != 3000
            or record.get("split_counts") != FULL_SPLIT_COUNTS):
        raise ValueError("full QM9 teacher bank has not passed its verifier")
    if supplement is None:
        if kind is not None:
            raise ValueError("supplement kind supplied without a supplement")
        return
    if kind not in ("k0", "j0"):
        raise ValueError("supplement kind must be k0 or j0")
    reference = json.loads((Path(supplement) / "completion.json").read_text())
    if (reference.get("schema") != "qm9-wb97xd-neutral-reference-completion-v1"
            or reference.get("kind") != kind
            or reference.get("complete") is not True
            or reference.get("manifest_sha256") != source.manifest_sha256
            or reference.get("source_completion_sha256") != _sha256(source_completion)
            or reference.get("expected") != 3000
            or reference.get("completed") != 3000
            or reference.get("split_counts") != FULL_SPLIT_COUNTS):
        raise ValueError(f"full QM9 {kind} supplement has not passed its verifier")


@dataclass(frozen=True)
class QM9TeacherSample:
    config_id: str
    split: str
    arrays: dict[str, np.ndarray]
    metadata: dict

    def target(self, component: str, *, low_virtual_count: int = 8) -> dict[str, np.ndarray]:
        """Return variational teacher-density operator/force blocks in Ha units.

        Force is the fixed-AO-coefficient partial nuclear derivative of the
        indicated component, in Ha/bohr.  It is *not* a component of the
        stationary total force with an arbitrarily assigned Pulay term.
        """
        data = self.arrays
        if component == "j":
            operator = data["coulomb"]
            force = data["force_hartree_fixed_p_ha_per_bohr"]
        elif component == "b97":
            operator = data["v_semilocal_alpha_ao"]
            force = data["force_semilocal_fixed_p_ha_per_bohr"]
        elif component == "k":
            operator = (
                -EXCHANGE_SR_FRACTION * data["k_sr_alpha_ao"]
                - data["k_lr_alpha_ao"]
            )
            force = data["force_exchange_weighted_fixed_p_ha_per_bohr"]
        elif component == "xck":
            operator = data["v_xck_alpha_ao"]
            force = data["force_xck_fixed_p_ha_per_bohr"]
        else:
            raise ValueError(f"unknown teacher component: {component}")
        coeff = data["mo_coeff"]
        occupied = int(np.count_nonzero(data["mo_occ"] > 1.5))
        virtual = coeff.shape[1] - occupied
        if not (0 < occupied < coeff.shape[1]):
            raise ValueError(f"{self.config_id}: invalid occupied-space size")
        low = min(int(low_virtual_count), virtual)
        if low < 1:
            raise ValueError("low_virtual_count must be positive")
        c_occ = coeff[:, :occupied]
        c_vir = coeff[:, occupied:]
        return {
            "operator_ao": operator,
            "oo": c_occ.T @ operator @ c_occ,
            "ov": c_occ.T @ operator @ c_vir,
            "low_vv": c_vir[:, :low].T @ operator @ c_vir[:, :low],
            "force_fixed_p_ha_per_bohr": force,
        }


class QM9TeacherBank:
    def __init__(self, manifest: Path, bank: Path, *, verify_hashes: bool = True):
        self.manifest_path = Path(manifest)
        self.bank = Path(bank)
        self.verify_hashes = bool(verify_hashes)
        self.manifest_sha256 = _sha256(self.manifest_path)
        payload = json.loads(self.manifest_path.read_text())
        if payload.get("schema") != MANIFEST_SCHEMA:
            raise ValueError("unexpected QM9 manifest schema")
        self.rows = {name: [] for name in SPLITS}
        identifiers = set()
        identities = set()
        for row in payload["records"]:
            name = row["config_id"]
            identity = row["molecular_identity"]
            split = row["split"]
            if split not in self.rows or name in identifiers or identity in identities:
                raise ValueError("manifest split, ID, or molecular identity is invalid")
            self.rows[split].append(row)
            identifiers.add(name)
            identities.add(identity)
        for split, expected in payload["split_counts"].items():
            if len(self.rows[split]) != expected:
                raise ValueError(f"{split} manifest count does not close")
        self.by_id = {row["config_id"]: row for rows in self.rows.values() for row in rows}

    def available(self, split: str) -> list[str]:
        if split not in self.rows:
            raise ValueError(f"unknown split: {split}")
        return [
            row["config_id"] for row in self.rows[split]
            if (self.bank / "records" / f"{row['config_id']}.npz").is_file()
            and (self.bank / "records" / f"{row['config_id']}.meta.json").is_file()
        ]

    def load(self, config_id: str) -> QM9TeacherSample:
        row = self.by_id[config_id]
        path = self.bank / "records" / f"{config_id}.npz"
        meta_path = path.with_suffix(".meta.json")
        metadata = json.loads(meta_path.read_text())
        if (
            metadata.get("schema") != RECORD_SCHEMA
            or metadata.get("manifest_sha256") != self.manifest_sha256
            or metadata.get("config_id") != config_id
            or metadata.get("split") != row["split"]
            or metadata.get("molecular_identity") != row["molecular_identity"]
        ):
            raise ValueError(f"{config_id}: record/manifest mismatch")
        if self.verify_hashes and metadata.get("record_sha256") != _sha256(path):
            raise ValueError(f"{config_id}: record checksum mismatch")
        with np.load(path, allow_pickle=False) as source:
            data = {name: np.asarray(source[name]) for name in source.files}
        self._validate_data(config_id, row, data)
        return QM9TeacherSample(config_id, row["split"], data, metadata)

    @staticmethod
    def _validate_data(config_id: str, row: dict, data: dict[str, np.ndarray]) -> None:
        numbers = np.asarray(row["numbers"])
        if not np.array_equal(data["numbers"], numbers):
            raise ValueError(f"{config_id}: atom inventory differs from manifest")
        if not np.allclose(data["positions_ang"], row["positions_ang"], atol=1e-10, rtol=0):
            raise ValueError(f"{config_id}: geometry differs from manifest")
        nao = len(data["mo_energy"])
        atoms = len(numbers)
        if data["overlap"].shape != (nao, nao) or data["forces_ha_per_ang"].shape != (atoms, 3):
            raise ValueError(f"{config_id}: matrix/force shapes are inconsistent")
        if not all(np.isfinite(value).all() for value in data.values()):
            raise ValueError(f"{config_id}: nonfinite teacher data")
        density = data["p_alpha"] + data["p_beta"]
        electrons = float(np.einsum("ij,ij->", density, data["overlap"]))
        if abs(electrons - sum(numbers)) > 1e-5:
            raise ValueError(f"{config_id}: electron count closure failed")
        fock = data["hcore"] + data["coulomb"] + data["v_xck_alpha_ao"]
        if np.max(np.abs(fock - data["fock_alpha_ao"])) > 2e-8:
            raise ValueError(f"{config_id}: Fock component closure failed")
        k = -EXCHANGE_SR_FRACTION * data["k_sr_alpha_ao"] - data["k_lr_alpha_ao"]
        if np.max(np.abs(data["v_semilocal_alpha_ao"] + k - data["v_xck_alpha_ao"])) > 2e-8:
            raise ValueError(f"{config_id}: B97/K operator closure failed")
        forces = (
            data["force_semilocal_fixed_p_ha_per_bohr"]
            + data["force_exchange_weighted_fixed_p_ha_per_bohr"]
        )
        if np.max(np.abs(forces - data["force_xck_fixed_p_ha_per_bohr"])) > 2e-7:
            raise ValueError(f"{config_id}: B97/K fixed-P force closure failed")


@dataclass(frozen=True)
class QM9K0ReferenceSample:
    """Exact K[P0] plus complementary K[Delta P] teacher-density targets."""

    source: QM9TeacherSample
    arrays: dict[str, np.ndarray]
    metadata: dict

    def target(self, component: str, *, low_virtual_count: int = 8) -> dict[str, np.ndarray]:
        if component == "k0":
            operator = self.arrays["v_k0_alpha_ao"]
            force = self.arrays["force_k0_fixed_p_ha_per_bohr"]
        elif component == "delta_k":
            operator = self.arrays["v_delta_k_alpha_ao"]
            force = self.arrays["force_delta_k_fixed_p_ha_per_bohr"]
        else:
            raise ValueError(f"unknown exchange-reference component: {component}")
        coefficients = self.source.arrays["mo_coeff"]
        occupied = int(np.count_nonzero(self.source.arrays["mo_occ"] > 1.5))
        if low_virtual_count < 1:
            raise ValueError("low_virtual_count must be positive")
        low_virtual = coefficients[:, occupied:occupied + low_virtual_count]
        c_occ = coefficients[:, :occupied]
        c_vir = coefficients[:, occupied:]
        return {
            "operator_ao": operator,
            "oo": c_occ.T @ operator @ c_occ,
            "ov": c_occ.T @ operator @ c_vir,
            "low_vv": low_virtual.T @ operator @ low_virtual,
            "force_fixed_p_ha_per_bohr": force,
        }


class QM9K0ReferenceBank:
    """Lazy validated supplement to, never a replacement for, the full bank."""

    def __init__(self, source: QM9TeacherBank, bank: Path, *, verify_hashes: bool = True):
        self.source = source
        self.bank = Path(bank)
        self.verify_hashes = bool(verify_hashes)

    def available(self, split: str) -> list[str]:
        return [name for name in self.source.available(split)
                if (self.bank / "records" / f"{name}.npz").is_file()
                and (self.bank / "records" / f"{name}.meta.json").is_file()]

    def load(self, config_id: str) -> QM9K0ReferenceSample:
        source = self.source.load(config_id)
        path = self.bank / "records" / f"{config_id}.npz"
        meta_path = path.with_suffix(".meta.json")
        metadata = json.loads(meta_path.read_text())
        if (metadata.get("schema") != K0_REFERENCE_SCHEMA
                or metadata.get("manifest_sha256") != self.source.manifest_sha256
                or metadata.get("source_record_sha256") != source.metadata["record_sha256"]
                or metadata.get("config_id") != config_id
                or metadata.get("split") != source.split):
            raise ValueError(f"{config_id}: K0 reference/source identity mismatch")
        if self.verify_hashes and metadata.get("record_sha256") != _sha256(path):
            raise ValueError(f"{config_id}: K0 reference checksum mismatch")
        with np.load(path, allow_pickle=False) as handle:
            arrays = {name: np.asarray(handle[name]) for name in handle.files}
        self._validate(source, arrays)
        return QM9K0ReferenceSample(source, arrays, metadata)

    @staticmethod
    def _validate(source: QM9TeacherSample, arrays: dict[str, np.ndarray]) -> None:
        name = source.config_id
        data = source.arrays
        required = ("p0_total_ao", "v_k0_alpha_ao", "v_delta_k_alpha_ao",
                    "force_k0_fixed_p_ha_per_bohr",
                    "force_delta_k_fixed_p_ha_per_bohr", "energy_k0_affine_ha")
        if any(key not in arrays for key in required):
            raise ValueError(f"{name}: K0 reference fields are incomplete")
        nao = data["overlap"].shape[0]
        atoms = len(data["numbers"])
        if (any(arrays[key].shape != (nao, nao) for key in required[:3])
                or any(arrays[key].shape != (atoms, 3) for key in required[3:5])
                or any(not np.all(np.isfinite(arrays[key])) for key in required)):
            raise ValueError(f"{name}: K0 reference field shape or finiteness failed")
        electrons = np.einsum("ij,ij->", arrays["p0_total_ao"], data["overlap"])
        if abs(electrons - np.sum(data["numbers"])) > 1e-5:
            raise ValueError(f"{name}: K0 neutral electron count failed")
        full_operator = (-EXCHANGE_SR_FRACTION * data["k_sr_alpha_ao"]
                         - data["k_lr_alpha_ao"])
        if np.max(np.abs(arrays["v_k0_alpha_ao"]
                         + arrays["v_delta_k_alpha_ao"] - full_operator)) > 2e-8:
            raise ValueError(f"{name}: K0/deformation operator closure failed")
        if np.max(np.abs(arrays["force_k0_fixed_p_ha_per_bohr"]
                         + arrays["force_delta_k_fixed_p_ha_per_bohr"]
                         - data["force_exchange_weighted_fixed_p_ha_per_bohr"])) > 2e-7:
            raise ValueError(f"{name}: K0/deformation force closure failed")


@dataclass(frozen=True)
class QM9J0ReferenceSample:
    """Exact neutral-reference Hartree and complementary deformation labels."""

    source: QM9TeacherSample
    arrays: dict[str, np.ndarray]
    metadata: dict

    def target(self, component: str, *, low_virtual_count: int = 8) -> dict[str, np.ndarray]:
        if component == "j0":
            operator = self.arrays["v_j0_ao"]
            force = self.arrays["force_j0_fixed_p_ha_per_bohr"]
        elif component == "delta_j":
            operator = self.arrays["v_delta_j_ao"]
            force = self.arrays["force_delta_j_fixed_p_ha_per_bohr"]
        else:
            raise ValueError(f"unknown Hartree-reference component: {component}")
        coefficients = self.source.arrays["mo_coeff"]
        occupied = int(np.count_nonzero(self.source.arrays["mo_occ"] > 1.5))
        if low_virtual_count < 1:
            raise ValueError("low_virtual_count must be positive")
        c_occ = coefficients[:, :occupied]
        c_vir = coefficients[:, occupied:]
        low_virtual = c_vir[:, :low_virtual_count]
        return {
            "operator_ao": operator,
            "oo": c_occ.T @ operator @ c_occ,
            "ov": c_occ.T @ operator @ c_vir,
            "low_vv": low_virtual.T @ operator @ low_virtual,
            "force_fixed_p_ha_per_bohr": force,
        }


class QM9J0ReferenceBank:
    """Lazy, checksum- and closure-validated supplement to the full J bank."""

    def __init__(self, source: QM9TeacherBank, bank: Path, *, verify_hashes: bool = True,
                 free_atoms_sha256: str | None = None):
        self.source = source
        self.bank = Path(bank)
        self.verify_hashes = bool(verify_hashes)
        self.free_atoms_sha256 = free_atoms_sha256

    def available(self, split: str) -> list[str]:
        return [name for name in self.source.available(split)
                if (self.bank / "records" / f"{name}.npz").is_file()
                and (self.bank / "records" / f"{name}.meta.json").is_file()]

    def load(self, config_id: str) -> QM9J0ReferenceSample:
        source = self.source.load(config_id)
        path = self.bank / "records" / f"{config_id}.npz"
        metadata = json.loads(path.with_suffix(".meta.json").read_text())
        if (metadata.get("schema") != J0_REFERENCE_SCHEMA
                or metadata.get("manifest_sha256") != self.source.manifest_sha256
                or metadata.get("source_record_sha256") != source.metadata["record_sha256"]
                or metadata.get("config_id") != config_id
                or metadata.get("split") != source.split
                or not metadata.get("free_atoms_sha256")
                or (self.free_atoms_sha256 is not None
                    and metadata["free_atoms_sha256"] != self.free_atoms_sha256)):
            raise ValueError(f"{config_id}: J0 reference/source identity mismatch")
        if self.verify_hashes and metadata.get("record_sha256") != _sha256(path):
            raise ValueError(f"{config_id}: J0 reference checksum mismatch")
        with np.load(path, allow_pickle=False) as handle:
            arrays = {name: np.asarray(handle[name]) for name in handle.files}
        self._validate(source, arrays)
        return QM9J0ReferenceSample(source, arrays, metadata)

    @staticmethod
    def _validate(source: QM9TeacherSample, arrays: dict[str, np.ndarray]) -> None:
        name = source.config_id
        data = source.arrays
        matrix_keys = ("p0_total_ao", "v_j0_ao", "v_delta_j_ao")
        force_keys = ("force_j0_fixed_p_ha_per_bohr",
                      "force_delta_j_fixed_p_ha_per_bohr")
        scalar_keys = ("energy_j0_affine_ha", "energy_delta_j_ha")
        required = matrix_keys + force_keys + scalar_keys
        if any(key not in arrays for key in required):
            raise ValueError(f"{name}: J0 reference fields are incomplete")
        nao = data["overlap"].shape[0]
        atoms = len(data["numbers"])
        if (any(arrays[key].shape != (nao, nao) for key in matrix_keys)
                or any(arrays[key].shape != (atoms, 3) for key in force_keys)
                or any(arrays[key].shape != () for key in scalar_keys)
                or any(not np.all(np.isfinite(arrays[key])) for key in required)):
            raise ValueError(f"{name}: J0 reference field shape or finiteness failed")
        electrons = np.einsum("ij,ij->", arrays["p0_total_ao"], data["overlap"])
        if abs(electrons - np.sum(data["numbers"])) > 1e-5:
            raise ValueError(f"{name}: J0 neutral electron count failed")
        if np.max(np.abs(arrays["v_j0_ao"] + arrays["v_delta_j_ao"]
                         - data["coulomb"])) > 2e-8:
            raise ValueError(f"{name}: J0/deformation operator closure failed")
        if np.max(np.abs(arrays[force_keys[0]] + arrays[force_keys[1]]
                         - data["force_hartree_fixed_p_ha_per_bohr"])) > 2e-7:
            raise ValueError(f"{name}: J0/deformation force closure failed")
        if abs(float(arrays[scalar_keys[0]] + arrays[scalar_keys[1]])
               - float(data["energy_hartree_ha"])) > 2e-8:
            raise ValueError(f"{name}: J0/deformation energy closure failed")
