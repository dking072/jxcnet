"""CanonicalGridRule.inner_shell_drop_counts: the kept radial nodes are the outer nodes of the (n + drop)-node rule, for
H / C / O and (the QM9 K chart) N with C's count and F with O's."""
import numpy as np

from model.pbe_operator.classical_grid_rules import inner_shell_dropped


def _rule(n, charge, *args, **kwargs):
    radii = np.linspace(0.01, 5.0, n) * (1.0 + 0.01 * charge)
    return radii, np.full(n, 1.0 / n)


def test_drop_keeps_outer_nodes_per_element():
    method = inner_shell_dropped(_rule, (1, 2, 3))
    for charge, drop in ((1, 1), (6, 2), (7, 2), (8, 3), (9, 3), (16, 0)):
        radii, weights = method(5, charge)
        full_r, full_w = _rule(5 + drop, charge)
        assert radii.shape == (5,)
        np.testing.assert_array_equal(radii, full_r[drop:])
        np.testing.assert_array_equal(weights, full_w[drop:])
