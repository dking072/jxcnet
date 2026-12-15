"""The learned grids' spherical harmonics have the training-time (e3nn >= 0.5, component) normalization under any
installed e3nn: e3nn 0.4 (pinned by MACE) returns norm-normalized values from the private function, which shrank
every degree-l spoke feature by sqrt(2l+1) and moved M1's grid points by up to 1.5 bohr."""
import math

import pytest
import torch

pytest.importorskip("e3nn")


def test_component_normalization_on_the_unit_sphere():
    from model.pbe_operator.e3nn_compat import _spherical_harmonics

    torch.manual_seed(0)
    x = torch.nn.functional.normalize(torch.randn(64, 3, dtype=torch.float64), dim=-1)
    values = _spherical_harmonics(6, x[:, 0], x[:, 1], x[:, 2])
    for degree in range(7):
        block = values[:, degree**2 : (degree + 1) ** 2]
        assert torch.allclose(block.norm(dim=-1), torch.full((64,), math.sqrt(2 * degree + 1), dtype=torch.float64))


def test_grid_modules_use_the_shim():
    import model.pbe_operator.e3nn_compat as compat
    import model.pbe_operator.hub_spoke_grid as hub

    assert hub._spherical_harmonics is compat._spherical_harmonics
