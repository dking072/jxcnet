from __future__ import annotations

import numpy as np

from model.nao.free_atom_reference import (
    sphericalize_one_center_density_matrix,
)


class _SPAtom:
    nbas = 2

    @staticmethod
    def ao_loc_nr():
        # Two contracted s functions, followed by one contracted p shell.
        return np.asarray((0, 2, 5), dtype=np.int64)

    @staticmethod
    def bas_angular(shell: int) -> int:
        return (0, 1)[shell]

    @staticmethod
    def bas_nctr(shell: int) -> int:
        return (2, 1)[shell]


def test_sphericalize_one_center_density_preserves_radial_blocks() -> None:
    density = np.asarray(
        [
            [1.0, 0.2, 1.0, 2.0, 3.0],
            [0.2, 0.8, 4.0, 5.0, 6.0],
            [7.0, 8.0, 2.0, 0.4, 0.5],
            [9.0, 10.0, 0.6, 3.0, 0.7],
            [11.0, 12.0, 0.8, 0.9, 4.0],
        ]
    )
    result = sphericalize_one_center_density_matrix(_SPAtom(), density)

    np.testing.assert_allclose(result[:2, :2], density[:2, :2])
    np.testing.assert_allclose(result[:2, 2:], 0.0)
    np.testing.assert_allclose(result[2:, :2], 0.0)
    np.testing.assert_allclose(result[2:, 2:], 3.0 * np.eye(3))
    np.testing.assert_allclose(result, result.T)


def test_sphericalize_one_center_density_rejects_wrong_dimension() -> None:
    try:
        sphericalize_one_center_density_matrix(_SPAtom(), np.eye(4))
    except ValueError as error:
        assert "expected (5, 5)" in str(error)
    else:
        raise AssertionError("wrong-sized density matrix was accepted")
