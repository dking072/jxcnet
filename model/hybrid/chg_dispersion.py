"""Original Chai--Head-Gordon dispersion used by omegaB97X-D.

PySCF/LibXC provides the electronic omegaB97X-D functional but deliberately
does not add its original empirical dispersion correction.  This module ports
the H/C/N/O/F subset needed for aspirin and QM9 from Psi4's ``libdisp`` authority:

    E_disp = -sum_{A>B} C6_AB / R_AB**6 * f_AB(R_AB)

    f_AB(R) = 1 / (1 + 6 * (R / (RvdW_A + RvdW_B))**-12).

All internal quantities are in atomic units.  The returned gradient is
``dE_disp/dR`` in Hartree/bohr and is therefore directly additive to a PySCF
nuclear gradient before conversion to forces.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# Psi4 1.11, psi4/src/psi4/libdisp/dispersion_defines.h.  These are the
# Grimme-D2 atomic quantities used by the CHG damping model.  Restricting the
# table deliberately makes an unsupported element a loud failure rather than
# silently assigning an invented value.
_RVDW_BOHR = {
    1: 1.891615714989,
    6: 2.743882136028,
    7: 2.639947206633,
    8: 2.536012277238,
    9: 2.432077347843,
}

_C6_HA_BOHR6 = {
    1: 2.42833537784226,
    6: 30.3541922230282,
    7: 21.3346608196141,
    8: 12.1416768892113,
    9: 13.0089395241550,
}

_DAMPING = 6.0


@dataclass(frozen=True)
class CHGDispersionResult:
    """Original-CHG energy and Cartesian gradient in atomic units."""

    energy_ha: float
    gradient_ha_per_bohr: np.ndarray


def chg_dispersion(
    numbers: np.ndarray,
    positions_bohr: np.ndarray,
) -> CHGDispersionResult:
    """Evaluate original omegaB97X-D dispersion and its analytic gradient.

    Parameters
    ----------
    numbers
        Atomic numbers, shape ``[natom]``.
    positions_bohr
        Cartesian coordinates in bohr, shape ``[natom, 3]``.
    """

    z = np.asarray(numbers, dtype=np.int64)
    positions = np.asarray(positions_bohr, dtype=np.float64)
    if positions.shape != (len(z), 3):
        raise ValueError("positions_bohr must have shape [natom,3]")
    unsupported = sorted(set(int(value) for value in z) - set(_RVDW_BOHR))
    if unsupported:
        raise NotImplementedError(
            "CHG dispersion constants are not installed for atomic numbers "
            + ", ".join(str(value) for value in unsupported)
        )

    gradient = np.zeros_like(positions)
    energy = 0.0
    for atom_i in range(len(z)):
        c6_i = _C6_HA_BOHR6[int(z[atom_i])]
        rvdw_i = _RVDW_BOHR[int(z[atom_i])]
        for atom_j in range(atom_i):
            displacement = positions[atom_j] - positions[atom_i]
            distance = float(np.linalg.norm(displacement))
            if not np.isfinite(distance) or distance <= 0.0:
                raise ValueError("CHG dispersion encountered a zero/nonfinite distance")

            c6 = np.sqrt(c6_i * _C6_HA_BOHR6[int(z[atom_j])])
            rvdw = rvdw_i + _RVDW_BOHR[int(z[atom_j])]
            inverse_six = distance**-6
            scaled = distance / rvdw
            damping_argument = _DAMPING * scaled**-12
            damping = 1.0 / (1.0 + damping_argument)
            pair_energy = -c6 * inverse_six * damping
            energy += pair_energy

            damping_derivative = (
                12.0
                * _DAMPING
                * scaled**-13
                * damping**2
                / rvdw
            )
            radial_derivative = -c6 * (
                -6.0 * inverse_six * damping / distance
                + inverse_six * damping_derivative
            )
            direction_i = -displacement / distance
            pair_gradient_i = radial_derivative * direction_i
            gradient[atom_i] += pair_gradient_i
            gradient[atom_j] -= pair_gradient_i

    return CHGDispersionResult(
        energy_ha=float(energy),
        gradient_ha_per_bohr=gradient,
    )
