"""Reproducible manifests for Gaussian-to-NAO basis compilation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any

import numpy as np


@dataclass(frozen=True)
class NAOBasisManifest:
    basis_name: str
    spherical: bool
    units: str
    nao: int
    shell_count: int
    elements: tuple[int, ...]
    payload_sha256: str
    interpolation: str = "uniform-r quintic Hermite"
    convention: str = "PySCF/libcint normalized contractions and cart2sph"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _basis_payload(molecule) -> bytes:
    arrays = (
        np.asarray(molecule._atm, dtype=np.int64),
        np.asarray(molecule._bas, dtype=np.int64),
        np.asarray(molecule._env, dtype=np.float64),
        np.asarray(molecule.ao_loc_nr(), dtype=np.int64),
    )
    digest = hashlib.sha256()
    for value in arrays:
        digest.update(str(value.dtype).encode())
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.tobytes())
    digest.update(json.dumps(molecule.basis, sort_keys=True, default=str).encode())
    return digest.digest()


def basis_manifest(molecule, *, basis_name: str | None = None) -> NAOBasisManifest:
    """Describe the exact PySCF basis payload used by the compiler."""

    payload = _basis_payload(molecule)
    name = basis_name or (
        molecule.basis if isinstance(molecule.basis, str) else "custom"
    )
    return NAOBasisManifest(
        basis_name=str(name),
        spherical=not bool(molecule.cart),
        units="bohr",
        nao=int(molecule.nao_nr()),
        shell_count=int(molecule.nbas),
        elements=tuple(sorted({int(molecule.atom_charge(i)) for i in range(molecule.natm)})),
        payload_sha256=hashlib.sha256(payload).hexdigest(),
    )
