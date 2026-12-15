from __future__ import annotations

import numpy as np
import pytest
import torch

from model.xc.wb97xd_torch import wb97xd_energy_density


@pytest.mark.parametrize("seed", [0, 17])
def test_wb97xd_restricted_energy_and_derivatives_match_libxc(seed: int) -> None:
    pytest.importorskip("pyscf")
    from pyscf.dft import libxc

    generator = np.random.default_rng(seed)
    rho_np = 10.0 ** generator.uniform(-7.0, 1.0, size=24)
    # Cover reduced gradients ranging from nearly uniform to molecular tails.
    sigma_np = rho_np ** (8.0 / 3.0) * 10.0 ** generator.uniform(-4.0, 4.0, size=24)

    rho = torch.tensor(rho_np, dtype=torch.float64, requires_grad=True)
    sigma = torch.tensor(sigma_np, dtype=torch.float64, requires_grad=True)
    energy = wb97xd_energy_density(rho, sigma)
    vrho, vsigma = torch.autograd.grad(
        energy.sum(), (rho, sigma), create_graph=True
    )
    v2rho2 = torch.autograd.grad(vrho.sum(), rho, retain_graph=True)[0]
    v2rhosigma = torch.autograd.grad(vrho.sum(), sigma, retain_graph=True)[0]
    v2sigma2 = torch.autograd.grad(vsigma.sum(), sigma)[0]

    rho_libxc = np.stack(
        (
            rho_np,
            np.sqrt(sigma_np),
            np.zeros_like(rho_np),
            np.zeros_like(rho_np),
        )
    )
    exc_ref, vxc_ref, fxc_ref, _ = libxc.eval_xc(
        "wb97xd", rho_libxc, spin=0, deriv=2
    )

    np.testing.assert_allclose(
        energy.detach().numpy(), rho_np * exc_ref, rtol=2e-11, atol=2e-13
    )
    np.testing.assert_allclose(
        vrho.detach().numpy(), np.asarray(vxc_ref[0]), rtol=2e-10, atol=2e-11
    )
    np.testing.assert_allclose(
        vsigma.detach().numpy(), np.asarray(vxc_ref[1]), rtol=2e-10, atol=2e-11
    )
    np.testing.assert_allclose(
        v2rho2.detach().numpy(), np.asarray(fxc_ref[0]), rtol=2e-8, atol=2e-9
    )
    np.testing.assert_allclose(
        v2rhosigma.detach().numpy(), np.asarray(fxc_ref[1]), rtol=2e-8, atol=2e-9
    )
    np.testing.assert_allclose(
        v2sigma2.detach().numpy(), np.asarray(fxc_ref[2]), rtol=2e-8, atol=2e-9
    )
