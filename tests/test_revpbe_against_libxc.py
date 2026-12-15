from __future__ import annotations

import math

import numpy as np
import pytest
import torch

pytest.importorskip("pyscf")

from pyscf.dft import libxc

from model.xc.pbe_torch import (
    revpbe_derivatives,
    revpbe_energy_density,
    revpbe_energy_density_and_first_derivatives,
)


def test_revpbe_frozen_second_derivatives_match_live_hessian_action():
    generator = torch.Generator().manual_seed(432)
    rho = 10.0 ** torch.empty(53, dtype=torch.float64).uniform_(
        -4.0, 0.5, generator=generator
    )
    sigma = torch.rand(53, dtype=torch.float64, generator=generator) * 2.0
    delta_rho = torch.randn(53, dtype=torch.float64, generator=generator)
    delta_sigma = torch.randn(53, dtype=torch.float64, generator=generator)
    coefficients = revpbe_derivatives(rho, sigma, second=True)
    frozen_rho = (
        coefficients["v2rho2"] * delta_rho
        + coefficients["v2rhosigma"] * delta_sigma
    )
    frozen_sigma = (
        coefficients["v2rhosigma"] * delta_rho
        + coefficients["v2sigma2"] * delta_sigma
    )

    rho_live = rho.clone().requires_grad_(True)
    sigma_live = sigma.clone().requires_grad_(True)
    energy = revpbe_energy_density(rho_live, sigma_live)
    first = torch.autograd.grad(
        energy.sum(), (rho_live, sigma_live), create_graph=True
    )
    live = torch.autograd.grad(
        (first[0] * delta_rho + first[1] * delta_sigma).sum(),
        (rho_live, sigma_live),
    )
    torch.testing.assert_close(frozen_rho, live[0], rtol=2e-11, atol=2e-12)
    torch.testing.assert_close(frozen_sigma, live[1], rtol=2e-11, atol=2e-12)


def test_revpbe_energy_and_first_derivatives_match_libxc():
    rng = np.random.default_rng(420)
    rho_np = 10.0 ** rng.uniform(-3.0, math.log10(5.0), size=200)
    reduced = rng.uniform(0.0, 3.0, size=200)
    kf = (3.0 * math.pi**2 * rho_np) ** (1.0 / 3.0)
    gradient = reduced * 2.0 * kf * rho_np
    sigma_np = gradient**2
    libxc_input = np.stack(
        (rho_np, gradient, np.zeros_like(gradient), np.zeros_like(gradient))
    )
    exc, vxc, _fxc, _kxc = libxc.eval_xc(
        "GGA_X_PBE_R,GGA_C_PBE", libxc_input, spin=0, deriv=1
    )
    rho = torch.tensor(rho_np, dtype=torch.float64, requires_grad=True)
    sigma = torch.tensor(sigma_np, dtype=torch.float64, requires_grad=True)
    energy = revpbe_energy_density(rho, sigma)
    vrho, vsigma = torch.autograd.grad(energy.sum(), (rho, sigma))
    np.testing.assert_allclose(
        energy.detach().numpy(), rho_np * exc, atol=2.0e-11, rtol=2.0e-10
    )
    np.testing.assert_allclose(
        vrho.detach().numpy(), vxc[0], atol=3.0e-10, rtol=3.0e-9
    )
    np.testing.assert_allclose(
        vsigma.detach().numpy(), vxc[1], atol=3.0e-10, rtol=3.0e-8
    )


def test_revpbe_analytic_first_derivatives_match_reverse_and_second_jet():
    generator = torch.Generator().manual_seed(431)
    rho = (
        10.0
        ** torch.empty(97, dtype=torch.float64).uniform_(
            -5.0, 0.7, generator=generator
        )
    ).requires_grad_(True)
    sigma = (
        torch.rand(97, generator=generator, dtype=torch.float64) * 3.0
    ).requires_grad_(True)
    reference_energy = revpbe_energy_density(rho, sigma)
    reference_first = torch.autograd.grad(
        reference_energy.sum(), (rho, sigma), create_graph=True
    )
    energy, v_density, v_sigma = (
        revpbe_energy_density_and_first_derivatives(rho, sigma)
    )
    torch.testing.assert_close(energy, reference_energy, rtol=2e-13, atol=2e-14)
    torch.testing.assert_close(
        v_density, reference_first[0], rtol=3e-11, atol=3e-12
    )
    torch.testing.assert_close(
        v_sigma, reference_first[1], rtol=3e-10, atol=3e-12
    )

    rho_direction = torch.randn(97, generator=generator, dtype=torch.float64)
    sigma_direction = torch.randn(97, generator=generator, dtype=torch.float64)
    reference_second = torch.autograd.grad(
        (
            reference_first[0] * rho_direction
            + reference_first[1] * sigma_direction
        ).sum(),
        (rho, sigma),
    )
    analytic_second = torch.autograd.grad(
        (
            v_density * rho_direction
            + v_sigma * sigma_direction
        ).sum(),
        (rho, sigma),
    )
    torch.testing.assert_close(
        analytic_second[0], reference_second[0], rtol=2e-9, atol=2e-9
    )
    torch.testing.assert_close(
        analytic_second[1], reference_second[1], rtol=2e-9, atol=2e-9
    )
