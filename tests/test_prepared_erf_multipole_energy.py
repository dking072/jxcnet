from unittest.mock import patch

import pytest
import torch

from model.learned_hartree.erf_multipole_energy import ErfMultipoleEnergy, ErfMultipoleEnergyConfig
from model.learned_hartree.multipole_heads import AtomicMultipoles


@pytest.mark.parametrize('degree', [0, 1, 2, 3, 4])
@pytest.mark.parametrize('self_energy', [False, True])
def test_prepared_energy_and_electronic_derivative_match_live_authority(degree, self_energy):
    torch.manual_seed(31)
    pos = torch.randn(2, 3, 3, dtype=torch.float64)*2
    numbers = torch.tensor([1, 6, 8])
    authority = ErfMultipoleEnergy(ErfMultipoleEnergyConfig(maximum_degree=degree,
        include_monopole_self_energy=self_energy)).double()
    values = [torch.randn(2, 3, *([3]*l), dtype=torch.float64, requires_grad=True) for l in range(5)]
    moments = AtomicMultipoles(*values[:3], values[0], values[0], values[0], tuple(values[3:]))
    weights = torch.rand(2, 3, dtype=torch.float64)
    expected = authority(moments, pos, numbers, pair_weights=weights)
    prepared = authority.prepare_fixed_geometry(pos, numbers)
    with patch.object(authority, '_cartesian_derivatives', side_effect=AssertionError('geometry in response')):
        actual = prepared(moments, pos, numbers, pair_weights=weights)
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)
    expected_grad = torch.autograd.grad(expected.sum(), values[:degree+1], retain_graph=True)
    actual_grad = torch.autograd.grad(actual.sum(), values[:degree+1])
    for a, b in zip(actual_grad, expected_grad):
        torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-11)
    with pytest.raises(ValueError, match='geometry'):
        prepared(moments, pos.clone(), numbers)
    pos.add_(.01)
    with pytest.raises(ValueError, match='geometry'):
        prepared(moments, pos, numbers)


def test_force_geometry_cannot_be_silently_detached():
    authority = ErfMultipoleEnergy()
    with pytest.raises(ValueError, match='non-gradient'):
        authority.prepare_fixed_geometry(torch.ones(1, 2, 3, requires_grad=True), torch.tensor([1, 1]))
