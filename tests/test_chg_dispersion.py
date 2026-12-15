from __future__ import annotations

import numpy as np

from model.hybrid.chg_dispersion import chg_dispersion


_ANGSTROM_PER_BOHR = 0.529177210903


def test_chg_ethene_matches_psi4_libdisp_reference() -> None:
    # Psi4 tests/dftd3/energy/input.dat, ethene fragment mA.  Psi4's accepted
    # original-CHG dispersion energy is -0.000834247063 Ha.
    numbers = np.asarray([6, 6, 1, 1, 1, 1])
    positions_ang = np.asarray(
        [
            [0.0, -0.667578, -2.124659],
            [0.0, 0.667578, -2.124659],
            [0.923621, -1.232253, -2.126185],
            [-0.923621, -1.232253, -2.126185],
            [-0.923621, 1.232253, -2.126185],
            [0.923621, 1.232253, -2.126185],
        ]
    )
    result = chg_dispersion(numbers, positions_ang / _ANGSTROM_PER_BOHR)
    np.testing.assert_allclose(result.energy_ha, -0.000834247063, atol=5.0e-13)


def test_chg_gradient_matches_finite_difference() -> None:
    numbers = np.asarray([8, 1, 1])
    positions = np.asarray(
        [[0.0, 0.0, 0.0], [0.0, -1.4, 1.1], [0.0, 1.4, 1.1]],
        dtype=np.float64,
    )
    analytic = chg_dispersion(numbers, positions).gradient_ha_per_bohr
    finite = np.zeros_like(positions)
    step = 1.0e-5
    for atom in range(len(numbers)):
        for xyz in range(3):
            plus = positions.copy()
            minus = positions.copy()
            plus[atom, xyz] += step
            minus[atom, xyz] -= step
            finite[atom, xyz] = (
                chg_dispersion(numbers, plus).energy_ha
                - chg_dispersion(numbers, minus).energy_ha
            ) / (2.0 * step)
    np.testing.assert_allclose(analytic, finite, atol=2.0e-11, rtol=2.0e-8)
    np.testing.assert_allclose(analytic.sum(axis=0), 0.0, atol=1.0e-15)
