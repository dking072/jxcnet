"""D3(BJ) dispersion of the B3LYP5 transition-metal teacher (simple-dftd3, B3LYP parameters, two-body).

The teacher (scripts/generate_tm_teacher_labels.py) adds
``DispersionModel(numbers, positions_bohr).get_dispersion(RationalDampingParam(method="b3lyp"), grad=True)``
as an exact term that does not change the density.  This module is that call with the
:class:`model.hybrid.chg_dispersion.CHGDispersionResult` interface, so the runtime can select it by the
functional spec (``model.functional_spec.current().dispersion == "d3bj"``).
"""

from __future__ import annotations

import numpy as np

from model.hybrid.chg_dispersion import CHGDispersionResult, chg_dispersion

__all__ = ["d3bj_dispersion", "dispersion"]


def d3bj_dispersion(numbers: np.ndarray, positions_bohr: np.ndarray, method: str = "b3lyp") -> CHGDispersionResult:
    """D3(BJ) energy (Ha) and Cartesian gradient dE/dR (Ha/bohr)."""
    from dftd3.interface import DispersionModel, RationalDampingParam
    z = np.asarray(numbers, dtype=np.int64)
    x = np.asarray(positions_bohr, dtype=np.float64)
    if x.shape != (len(z), 3):
        raise ValueError("positions_bohr must have shape [natom,3]")
    result = DispersionModel(z, x).get_dispersion(RationalDampingParam(method=method), grad=True)
    return CHGDispersionResult(float(result["energy"]), np.asarray(result["gradient"], dtype=np.float64))


def dispersion(numbers: np.ndarray, positions_bohr: np.ndarray) -> CHGDispersionResult:
    """The selected functional's dispersion (CHG for wB97X-D, D3(BJ) for B3LYP5)."""
    from model.functional_spec import current
    kind = current().dispersion
    if kind == "d3bj":
        return d3bj_dispersion(numbers, positions_bohr)
    if kind == "chg":
        return chg_dispersion(numbers, positions_bohr)
    raise ValueError(f"unknown dispersion {kind!r}")
