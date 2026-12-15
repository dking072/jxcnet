"""Compiled wB97X-D point partials (scripts/xc_point_derivatives.py) against the eager integrand: the S1
point-Lagrangian derivative pattern (v with create_graph, H f(T) with create_graph, the final backward)."""
import pytest
import torch

pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="the compiled path is CUDA-only")]


def _pattern(compiled, data, floor=1e-10):
    from model.xc.wb97xd_torch import WB97XDLocalFunctional
    from scripts.xc_point_derivatives import exc_density
    functional = WB97XDLocalFunctional().cuda()
    rho0, g0, rt, gt, w0 = data
    a = torch.zeros(1, dtype=torch.float64, device="cuda", requires_grad=True)
    t = torch.zeros(1, dtype=torch.float64, device="cuda", requires_grad=True)
    rho, grad, w = rho0 * (1 + 0.1 * a), g0 * (1 + 0.2 * a), w0 * (1 + 0.3 * a)
    ft_r, ft_g = rt * (1 + t), gt * (1 + t)
    half_r, half_g = 0.5 * rho, 0.5 * grad
    density, gradient = torch.stack((half_r, half_r)).clamp_min(floor), torch.stack((half_g, half_g))
    e = (exc_density(functional, density, gradient) if compiled
         else functional.get_exc_density(dict(density=density, grad=gradient)))
    energy = (e * w).sum()
    v = torch.autograd.grad(energy, (rho, grad), create_graph=True)
    pv = (v[0] * ft_r).sum() + (v[1] * ft_g).sum()
    hv = torch.autograd.grad(pv, (rho, grad), create_graph=True)
    omega = 2 * ((hv[0] * ft_r).sum() + (hv[1] * ft_g).sum()) + pv + energy
    da, dt = torch.autograd.grad(omega, (a, t))
    return torch.cat([energy.detach()[None], pv.detach()[None], omega.detach()[None], da, dt])


def test_compiled_partials_match_eager_to_third_order(monkeypatch):
    monkeypatch.setenv("MLES_XC_COMPILED", "1")
    g = torch.Generator(device="cuda").manual_seed(0)
    n = 4096
    rho = 10 ** (torch.rand(n, dtype=torch.float64, device="cuda", generator=g) * 8 - 6)
    data = (rho, torch.randn(3, n, dtype=torch.float64, device="cuda", generator=g) * rho ** (4 / 3),
            torch.randn(n, dtype=torch.float64, device="cuda", generator=g) * rho * 0.1,
            torch.randn(3, n, dtype=torch.float64, device="cuda", generator=g) * rho ** (4 / 3) * 0.1,
            torch.rand(n, dtype=torch.float64, device="cuda", generator=g))
    new, old = _pattern(True, data), _pattern(False, data)
    assert torch.allclose(new, old, rtol=1e-12, atol=0.0)


def test_fourth_order_raises(monkeypatch):
    monkeypatch.setenv("MLES_XC_COMPILED", "1")
    from scripts.xc_point_derivatives import _Value
    rho = torch.linspace(0.1, 1.0, 16, dtype=torch.float64, device="cuda", requires_grad=True)
    sigma = (0.5 * rho).detach().requires_grad_(True)
    e = _Value.apply(rho, sigma).sum()
    er, = torch.autograd.grad(e, rho, create_graph=True)
    err, = torch.autograd.grad(er.sum(), rho, create_graph=True)
    errr, = torch.autograd.grad(err.sum(), rho, retain_graph=True)       # third order: fine
    assert torch.isfinite(errr).all()
    with pytest.raises(RuntimeError, match="fourth derivatives"):         # a differentiable third order: not
        torch.autograd.grad(err.sum(), rho, create_graph=True)
