"""Static ECP one-electron operator and nuclear derivative gates."""

from __future__ import annotations

import numpy as np
import torch

from model.integrals.one_electron import OneElectronProvider


def _water_geometry(dtype=torch.float64):
    numbers = torch.tensor([8, 1, 1], dtype=torch.long)
    positions = torch.tensor(
        [[0.13, -0.09, 0.04], [1.53, 0.42, -0.11], [-0.47, 1.39, 0.18]],
        dtype=dtype,
    )
    return numbers, positions


def test_static_ecp_hcore_matches_pyscf_and_uses_effective_charge():
    from pyscf import scf

    numbers, positions = _water_geometry()
    result = OneElectronProvider(
        basis="def2-svp", ecp={"O": "ccecp"}, cache_size=0
    ).build(numbers, positions)
    reference = scf.RHF(result.mol).get_hcore()
    assert result.mol.atom_charge(0) == 6
    assert result.mol.nelectron == 8
    torch.testing.assert_close(
        result.hcore.detach(), torch.as_tensor(reference), atol=2.0e-12, rtol=0.0
    )


def test_static_ecp_hcore_derivative_matches_rebuilt_finite_difference():
    numbers, positions = _water_geometry()
    provider = OneElectronProvider(
        basis="def2-svp", ecp={"O": "ccecp"}, cache_size=0
    )
    result = provider.build(numbers, positions)
    epsilon = 2.0e-5
    for atom, axis in ((0, 0), (0, 2), (1, 1)):
        plus = positions.clone()
        minus = positions.clone()
        plus[atom, axis] += epsilon
        minus[atom, axis] -= epsilon
        finite_difference = (
            provider.build(numbers, plus).hcore.detach()
            - provider.build(numbers, minus).hcore.detach()
        ) / (2.0 * epsilon)
        torch.testing.assert_close(
            result.dhcore[atom, axis],
            finite_difference,
            atol=2.0e-8,
            rtol=2.0e-7,
        )


def test_static_ecp_custom_autograd_contracts_exact_derivative():
    numbers, positions = _water_geometry()
    positions.requires_grad_(True)
    result = OneElectronProvider(
        basis="def2-svp", ecp={"O": "ccecp"}, cache_size=0
    ).build(numbers, positions)
    generator = torch.Generator().manual_seed(41)
    probe = torch.randn(
        result.hcore.shape, generator=generator, dtype=result.hcore.dtype
    )
    probe = 0.5 * (probe + probe.mT)
    gradient = torch.autograd.grad((probe * result.hcore).sum(), positions)[0]
    expected = torch.einsum("mn,axmn->ax", probe, result.dhcore)
    torch.testing.assert_close(gradient, expected, atol=2.0e-11, rtol=2.0e-11)
