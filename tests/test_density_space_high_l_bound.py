"""Derivative and equivariance contracts for bounded learned J moments."""

import torch

from model.learned_hartree.density_space_operator import (
    DensitySpaceHartreeConfig,
    _soft_bound_irrep,
    _soft_bound_irrep_adjoint,
)


def test_soft_bound_adjoint_matches_autograd_and_preserves_irrep_rotation():
    generator = torch.Generator().manual_seed(260925)
    feature = torch.randn(2, 3, 8, 9, dtype=torch.float64,
                          generator=generator, requires_grad=True)
    adjoint = torch.randn(2, 3, 8, 9, dtype=torch.float64,
                          generator=generator)
    bounded = _soft_bound_irrep(feature, 4.0)
    automatic = torch.autograd.grad((bounded * adjoint).sum(), feature)[0]
    analytic = _soft_bound_irrep_adjoint(feature.detach(), adjoint, 4.0)
    assert torch.allclose(analytic, automatic, rtol=1e-12, atol=1e-12)

    rotation, _ = torch.linalg.qr(torch.randn(9, 9, dtype=torch.float64,
                                             generator=generator))
    rotated = _soft_bound_irrep(feature.detach() @ rotation, 4.0)
    assert torch.allclose(rotated, bounded.detach() @ rotation,
                          rtol=1e-12, atol=1e-12)
    assert torch.all(torch.linalg.vector_norm(
        bounded, dim=(-1, -2)) <= 4.0 + 1e-12)


def test_existing_hartree_configuration_remains_uncapped():
    assert DensitySpaceHartreeConfig().local_high_degree_soft_bound == 0.0
