"""Compiled point derivatives of the restricted wB97X-D integrand for the runtime's autograd (MLES_XC_COMPILED).

The S1 force differentiates the point functional to third order (v = dE/df with create_graph, H f(T) with
create_graph, then the geometry / orbital backward), and every eager autograd pass through the ~240-kernel
wB97X-D expression replays it as thousands of small elementwise kernels: ~4.6k launches per Lagrangian
evaluation, ~10k per S1 force (a launch-bound cost on the data-centre nodes: ~0.1 s per frame at any size).
Here the partials e, e_r, e_s, ..., e_sss of e(rho, sigma) are one inductor kernel each order (the eager
autograd graph traced once by make_fx, compiled with a dynamic point count), and a chain of autograd Functions
hands them to the tape: _Value (e) -> _First (e_r, e_s) -> _Second (e_rr, e_rs, e_ss), whose backward
contracts the third partials.  Every derivative is the same autograd expression evaluated by fused FP64
kernels: against eager autograd the partials agree to the 1-ulp input-perturbation response (1e-16 to 1e-10
relative over rho = 1e-11 .. 1e3).

Only the exact restricted adapter model.xc.wb97xd_torch.WB97XDLocalFunctional on CUDA takes this path (the M1
checkpoints); the first call per order compiles (~65 s cold on a workstation, then the inductor cache); fourth derivatives are not implemented (a create_graph pass through _Second raises).
MLES_XC_COMPILED=0 restores the eager integrand; the TM family keeps it off (scripts/runtime_model.py)."""
from __future__ import annotations

import os
import threading

import torch

_KERNELS: dict = {}
_LOCK = threading.Lock()


def enabled(functional) -> bool:
    if os.environ.get("MLES_XC_COMPILED", "1") == "0":
        return False
    from model.xc.wb97xd_torch import WB97XDLocalFunctional
    return type(functional) is WB97XDLocalFunctional


def _partials(order):
    from model.xc.wb97xd_torch import wb97xd_energy_density

    def partials(rho, sigma):
        with torch.enable_grad():
            r = rho.detach().requires_grad_(True)
            s = sigma.detach().requires_grad_(True)
            e = wb97xd_energy_density(r, s)
            if order == 1:
                er, es = torch.autograd.grad(e.sum(), (r, s))
                return e.detach(), er, es
            er, es = torch.autograd.grad(e.sum(), (r, s), create_graph=True)
            err, ers = torch.autograd.grad(er.sum(), (r, s), create_graph=True)
            _, ess = torch.autograd.grad(es.sum(), (r, s), create_graph=True)
            errr, errs = torch.autograd.grad(err.sum(), (r, s), retain_graph=True)
            _, erss = torch.autograd.grad(ers.sum(), (r, s), retain_graph=True)
            _, esss = torch.autograd.grad(ess.sum(), (r, s))
        return tuple(t.detach() for t in (er, es, err, ers, ess, errr, errs, erss, esss))
    return partials


def _kernel(order, dtype, device):
    """order 1: (e, e_r, e_s); order 3: (e_r, e_s, e_rr, e_rs, e_ss, e_rrr, e_rrs, e_rss, e_sss)."""
    key = (order, dtype, device)
    kernel = _KERNELS.get(key)
    if kernel is None:
        with _LOCK:
            kernel = _KERNELS.get(key)
            if kernel is None:
                from torch.fx.experimental.proxy_tensor import make_fx
                from model.grids.becke import persistent_compile_cache
                persistent_compile_cache()
                example = torch.linspace(0.1, 1.0, 64, dtype=dtype, device=device)
                graph = make_fx(_partials(order), tracing_mode="symbolic")(example, example * 0.5)
                kernel = torch.compile(graph, dynamic=True)
                _KERNELS[key] = kernel
    return kernel


def _third(rho, sigma):
    return _kernel(3, rho.dtype, rho.device)(rho.detach().contiguous(), sigma.detach().contiguous())


class _Value(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rho, sigma):
        e, er, es = _kernel(1, rho.dtype, rho.device)(rho.detach().contiguous(), sigma.detach().contiguous())
        ctx.save_for_backward(rho, sigma, er, es)
        return e

    @staticmethod
    def backward(ctx, g):
        rho, sigma, er, es = ctx.saved_tensors
        if torch.is_grad_enabled():                     # create_graph: the first partials stay differentiable
            er, es = _First.apply(rho, sigma, *_third(rho, sigma))
        return g * er, g * es


class _First(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rho, sigma, *partials):
        ctx.save_for_backward(rho, sigma, *partials)
        return partials[0].clone(), partials[1].clone()

    @staticmethod
    def backward(ctx, g_r, g_s):
        rho, sigma, *p = ctx.saved_tensors
        if torch.is_grad_enabled():
            err, ers, ess = _Second.apply(rho, sigma, *p)
        else:
            err, ers, ess = p[2], p[3], p[4]
        return (g_r * err + g_s * ers, g_r * ers + g_s * ess) + (None,) * len(p)


class _Second(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rho, sigma, *partials):
        ctx.save_for_backward(*partials)
        return partials[2].clone(), partials[3].clone(), partials[4].clone()

    @staticmethod
    def backward(ctx, g_rr, g_rs, g_ss):
        if torch.is_grad_enabled():
            raise RuntimeError("fourth derivatives of the compiled wB97X-D integrand are not implemented "
                               "(MLES_XC_COMPILED=0 restores the eager integrand)")
        p = ctx.saved_tensors
        errr, errs, erss, esss = p[5], p[6], p[7], p[8]
        return ((g_rr * errr + g_rs * errs + g_ss * erss, g_rr * errs + g_rs * erss + g_ss * esss)
                + (None,) * len(p))


def exc_density(functional, density, grad):
    """functional.get_exc_density(dict(density=density, grad=grad)): the restricted wB97X-D adapter's energy per
    volume of the spin-stacked descriptors ([2, P], [2, 3, P]) with the compiled point derivatives (same
    descriptor algebra as WB97XDLocalFunctional.get_exc_density); any other functional, or MLES_XC_COMPILED=0,
    calls the functional itself."""
    if not enabled(functional) or not density.is_cuda:
        return functional.get_exc_density(dict(density=density, grad=grad))
    dtype = functional.evaluation_dtype_marker.dtype
    rho = density.to(dtype).sum(dim=0)
    sigma = grad.to(dtype).sum(dim=0).square().sum(dim=0)
    return _Value.apply(rho, sigma)
