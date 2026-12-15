"""Pointwise spin energy and all first/second GGA invariants vs LibXC."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from model.xc.wb97xd_torch import (
    WB97XDLocalFunctional, WB97XDSpinLocalFunctional,
    wb97xd_energy_density, wb97xd_spin_energy_density,
)


@pytest.mark.parametrize("seed", [1, 19])
def test_spin_gga_all_derivatives_against_libxc(seed):
    pytest.importorskip("pyscf")
    from pyscf.dft import libxc
    rng = np.random.default_rng(seed)
    n = 10 ** rng.uniform(-7, 1, 32)
    z = rng.uniform(-.95, .95, n.size)
    rho_np = np.stack((.5*n*(1+z), .5*n*(1-z)))
    gradients = rng.normal(size=(2, 3, n.size))
    gradients *= rho_np[:, None]**(4/3) * 10**rng.uniform(-2, 2, (2, 1, n.size))
    sig_np = np.stack(((gradients[0]**2).sum(0),
        (gradients[0]*gradients[1]).sum(0), (gradients[1]**2).sum(0)))
    x = torch.tensor(np.concatenate((rho_np, sig_np)), dtype=torch.float64, requires_grad=True)
    energy = wb97xd_spin_energy_density(x[:2], x[2:])
    derivative, = torch.autograd.grad(energy.sum(), x, create_graph=True)
    hessian = torch.stack([torch.autograd.grad(d.sum(), x, retain_graph=True)[0] for d in derivative])
    inputs = np.concatenate((rho_np[:, None], gradients), axis=1)
    exc, vxc, fxc, _ = libxc.eval_xc("wb97xd", inputs, spin=1, deriv=2)
    np.testing.assert_allclose(energy.detach(), n*exc, rtol=3e-11, atol=3e-13)
    expected_v = np.concatenate((vxc[0].T, vxc[1].T))
    np.testing.assert_allclose(derivative.detach(), expected_v, rtol=3e-9, atol=3e-10)
    expected_h = np.zeros((5, 5, n.size))
    for idx, (a, b) in enumerate(((0, 0), (0, 1), (1, 1))):
        expected_h[a, b] = expected_h[b, a] = fxc[0][:, idx]
    for idx, (a, b) in enumerate(((0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4))):
        expected_h[a, b] = expected_h[b, a] = fxc[1][:, idx]
    for idx, (a, b) in enumerate(((2, 2), (2, 3), (2, 4), (3, 3), (3, 4), (4, 4))):
        expected_h[a, b] = expected_h[b, a] = fxc[2][:, idx]
    np.testing.assert_allclose(hessian.detach(), expected_h, rtol=3e-7, atol=3e-8)


def test_spin_extension_preserves_restricted_energy_and_derivatives():
    n = torch.logspace(-7, 1, 36, dtype=torch.float64, requires_grad=True)
    sig = (n.detach()**(8/3) * .25).requires_grad_()
    original = wb97xd_energy_density(n, sig)
    extension = wb97xd_spin_energy_density(torch.stack((n/2, n/2)), torch.stack((sig/4,)*3))
    torch.testing.assert_close(extension, original, rtol=2e-11, atol=2e-13)
    for scalar in (original, extension):
        gradients = torch.autograd.grad(scalar.sum(), (n, sig), create_graph=True)
        hess = torch.cat([torch.cat(torch.autograd.grad(g.sum(), (n, sig), retain_graph=True)) for g in gradients])
        if scalar is original:
            reference_v, reference_h = gradients, hess
        else:
            for a, b in zip(gradients, reference_v):
                torch.testing.assert_close(a, b, rtol=3e-9, atol=3e-10)
            torch.testing.assert_close(hess, reference_h, rtol=3e-7, atol=3e-8)


def test_spin_adapter_exchange_symmetry_and_zero_vacuum():
    torch.manual_seed(37)
    rho = torch.rand(2, 9, dtype=torch.float64, requires_grad=True)
    grad = torch.randn(2, 3, 9, dtype=torch.float64, requires_grad=True)
    functional = WB97XDSpinLocalFunctional()
    energy = functional.get_exc_density(dict(density=rho, grad=grad))
    swapped = functional.get_exc_density(dict(density=rho.flip(0), grad=grad.flip(0)))
    torch.testing.assert_close(energy, swapped)
    assert not WB97XDLocalFunctional.spin_polarization_supported
    assert functional.spin_polarization_supported
    empty_rho = torch.zeros(2, 4, dtype=torch.float64, requires_grad=True)
    empty_grad = torch.zeros(2, 3, 4, dtype=torch.float64, requires_grad=True)
    empty = functional.get_exc_density(dict(density=empty_rho, grad=empty_grad))
    assert torch.equal(empty, torch.zeros_like(empty))
    for derivative in torch.autograd.grad(empty.sum(), (empty_rho, empty_grad)):
        assert torch.isfinite(derivative).all()
        assert derivative.count_nonzero() == 0


def test_invalid_spin_shape_rejected():
    with pytest.raises(ValueError, match="expected rho"):
        wb97xd_spin_energy_density(torch.ones(2, 3), torch.ones(2, 3))
    with pytest.raises(ValueError, match="spin gradients"):
        WB97XDSpinLocalFunctional().get_exc_density(dict(density=torch.ones(2, 3), grad=torch.ones(3, 3)))


@pytest.mark.parametrize("zeta", [0., .5, -.9, 1.])
def test_cartesian_gradient_hessian_matches_libxc(zeta):
    pytest.importorskip("pyscf")
    from pyscf.dft import libxc
    n = torch.logspace(-5, 0, 16, dtype=torch.float64)
    rho = torch.stack((n*(1+zeta)/2, n*(1-zeta)/2))
    gradient = torch.tensor([.3, .1, -.2], dtype=torch.float64)[None,:,None] * rho[:,None]**(4/3)
    x = torch.cat((rho[:,None], gradient), dim=1).requires_grad_()
    energy = WB97XDSpinLocalFunctional().get_exc_density(dict(density=x[:,0], grad=x[:,1:]))
    v, = torch.autograd.grad(energy.sum(), x, create_graph=True)
    h = torch.stack([torch.autograd.grad(d.sum(), x, retain_graph=True)[0].reshape(8,-1) for d in v.reshape(8,-1)])
    inputs = x.detach().numpy()
    expected_h = libxc.eval_xc_eff("wb97xd", inputs, deriv=2, spin=1).reshape(8,8,-1)
    # At exactly absent spin the derivative is on a screening boundary, not
    # a smooth physical perturbation. Only the occupied-spin block is tested.
    keep = slice(0,4) if zeta == 1 else slice(None)
    np.testing.assert_allclose(h.detach().numpy()[keep,keep], expected_h[keep,keep], rtol=3e-7, atol=3e-8)
