"""B3LYP5 semilocal integrand: energy density and all first/second GGA derivatives vs LibXC ``b3lyp5``."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from model.xc.b3lyp5_torch import (
    B3LYP5LocalFunctional, B3LYP5SpinLocalFunctional, b3lyp5_energy_density, b3lyp5_spin_energy_density,
)


def _assert_scaled_close(actual, expected, tol):
    """Second derivatives at small densities carry cancellations in both implementations (LibXC's and ours differ
    by ~1e-6 relative on cross terms ~1e-9 of the point's largest entry); compare each point against the scale of
    its own derivative tensor (last axis = points)."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    scale = np.abs(expected).reshape(-1, expected.shape[-1]).max(0)
    error = np.abs(actual - expected).reshape(-1, expected.shape[-1]).max(0) / scale
    assert error.max() < tol, f"max scaled error {error.max():.2e}"


def _restricted_inputs(seed, count=48):
    rng = np.random.default_rng(seed)
    n = 10 ** rng.uniform(-6, 2, count)
    gradient = rng.normal(size=(3, count)) * n ** (4 / 3) * 10 ** rng.uniform(-2, 1.5, count)
    return n, gradient


@pytest.mark.parametrize("seed", [3, 29])
def test_restricted_energy_and_derivatives_against_libxc(seed):
    pytest.importorskip("pyscf")
    from pyscf.dft import libxc
    n, gradient = _restricted_inputs(seed)
    sigma = (gradient ** 2).sum(0)
    rho = torch.tensor(n, dtype=torch.float64, requires_grad=True)
    sig = torch.tensor(sigma, dtype=torch.float64, requires_grad=True)
    energy = b3lyp5_energy_density(rho, sig)
    v_rho, v_sigma = torch.autograd.grad(energy.sum(), (rho, sig), create_graph=True)
    h_rr, h_rs = torch.autograd.grad(v_rho.sum(), (rho, sig), retain_graph=True)
    _, h_ss = torch.autograd.grad(v_sigma.sum(), (rho, sig))
    exc, vxc, fxc, _ = libxc.eval_xc("b3lyp5", np.concatenate((n[None], gradient)), spin=0, deriv=2)
    np.testing.assert_allclose(energy.detach(), n * exc, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(v_rho.detach(), vxc[0], rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(v_sigma.detach(), vxc[1], rtol=1e-11, atol=1e-13)
    _assert_scaled_close(np.stack((h_rr.detach(), h_rs.detach(), h_ss.detach())), np.stack(fxc[:3]), 1e-10)


@pytest.mark.parametrize("seed", [5, 41])
def test_spin_energy_and_all_derivatives_against_libxc(seed):
    pytest.importorskip("pyscf")
    from pyscf.dft import libxc
    rng = np.random.default_rng(seed)
    n = 10 ** rng.uniform(-6, 1.5, 40)
    z = rng.uniform(-.95, .95, n.size)
    rho_np = np.stack((.5 * n * (1 + z), .5 * n * (1 - z)))
    gradients = rng.normal(size=(2, 3, n.size)) * rho_np[:, None] ** (4 / 3) * 10 ** rng.uniform(-2, 1.5, (2, 1, n.size))
    sig_np = np.stack(((gradients[0] ** 2).sum(0), (gradients[0] * gradients[1]).sum(0), (gradients[1] ** 2).sum(0)))
    x = torch.tensor(np.concatenate((rho_np, sig_np)), dtype=torch.float64, requires_grad=True)
    energy = b3lyp5_spin_energy_density(x[:2], x[2:])
    derivative, = torch.autograd.grad(energy.sum(), x, create_graph=True)
    hessian = torch.stack([torch.autograd.grad(d.sum(), x, retain_graph=True)[0] for d in derivative])
    exc, vxc, fxc, _ = libxc.eval_xc("b3lyp5", np.concatenate((rho_np[:, None], gradients), axis=1), spin=1, deriv=2)
    np.testing.assert_allclose(energy.detach(), n * exc, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(derivative.detach(), np.concatenate((vxc[0].T, vxc[1].T)), rtol=1e-10, atol=1e-12)
    expected = np.zeros((5, 5, n.size))
    for idx, (a, b) in enumerate(((0, 0), (0, 1), (1, 1))):
        expected[a, b] = expected[b, a] = fxc[0][:, idx]
    for idx, (a, b) in enumerate(((0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4))):
        expected[a, b] = expected[b, a] = fxc[1][:, idx]
    for idx, (a, b) in enumerate(((2, 2), (2, 3), (2, 4), (3, 3), (3, 4), (4, 4))):
        expected[a, b] = expected[b, a] = fxc[2][:, idx]
    _assert_scaled_close(hessian.detach(), expected, 1e-10)
    dense = n > 1e-3            # away from the tails every entry agrees elementwise
    np.testing.assert_allclose(hessian.detach()[..., dense], expected[..., dense], rtol=1e-9, atol=1e-12)


def test_spin_form_reduces_to_restricted():
    n = torch.logspace(-6, 1, 30, dtype=torch.float64, requires_grad=True)
    sig = (n.detach() ** (8 / 3) * .3).requires_grad_()
    restricted = b3lyp5_energy_density(n, sig)
    spin = b3lyp5_spin_energy_density(torch.stack((n / 2, n / 2)), torch.stack((sig / 4,) * 3))
    torch.testing.assert_close(spin, restricted, rtol=1e-14, atol=1e-16)


def test_zero_gradient_and_absent_spin_are_finite():
    """sigma = 0 (B88 sqrt branch) and one empty spin (H atom-like) keep finite second derivatives."""
    rho = torch.tensor([[.3, .2, 1e-3], [0., .2, 0.]], dtype=torch.float64, requires_grad=True)
    sigma = torch.tensor([[0., 0., 1e-8], [0., 0., 0.], [0., 0., 0.]], dtype=torch.float64, requires_grad=True)
    energy = b3lyp5_spin_energy_density(rho, sigma)
    g = torch.autograd.grad(energy.sum(), (rho, sigma), create_graph=True)
    for part in g:
        assert torch.isfinite(part).all()
        for second in torch.autograd.grad(part.sum(), (rho, sigma), retain_graph=True, allow_unused=True):
            assert second is None or torch.isfinite(second).all()


@pytest.mark.parametrize("zeta", [0., .5, -.9, 1.])
def test_cartesian_gradient_hessian_matches_libxc(zeta):
    pytest.importorskip("pyscf")
    from pyscf.dft import libxc
    n = torch.logspace(-5, 0, 16, dtype=torch.float64)
    rho = torch.stack((n * (1 + zeta) / 2, n * (1 - zeta) / 2))
    gradient = torch.tensor([.3, .1, -.2], dtype=torch.float64)[None, :, None] * rho[:, None] ** (4 / 3)
    x = torch.cat((rho[:, None], gradient), dim=1).requires_grad_()
    energy = B3LYP5SpinLocalFunctional().get_exc_density(dict(density=x[:, 0], grad=x[:, 1:]))
    v, = torch.autograd.grad(energy.sum(), x, create_graph=True)
    h = torch.stack([torch.autograd.grad(d.sum(), x, retain_graph=True)[0].reshape(8, -1) for d in v.reshape(8, -1)])
    expected = libxc.eval_xc_eff("b3lyp5", x.detach().numpy(), deriv=2, spin=1).reshape(8, 8, -1)
    # At exactly absent spin the derivative is on a screening boundary: test the occupied-spin block only.
    keep = slice(0, 4) if zeta == 1 else slice(None)
    _assert_scaled_close(h.detach().numpy()[keep, keep], expected[keep, keep], 1e-10)
    restricted = B3LYP5LocalFunctional().get_exc_density(dict(density=x[:, 0], grad=x[:, 1:]))
    if zeta == 0.:
        torch.testing.assert_close(restricted, energy, rtol=1e-13, atol=1e-15)
