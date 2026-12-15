"""Fixed-geometry point-space executors of the molecular runtime (scripts/qm9_cs_runtime.py, scripts/qm9_tiled_fock.py,
scripts/qm9_b97_tiled.py): the closed-shell B97 operator with a point-sized autograd boundary, and the cached
quadratic point functional (exact scalar and first derivative from one zero-density Hessian tape) of the J terms.
"""
from __future__ import annotations

import torch

from model.xc.wb97xd_torch import WB97XDLocalFunctional


def point_energy_operator(ao, density, point_energy):
    """Exact density-only chain rule with a point-sized autograd boundary."""
    with torch.no_grad():
        rows = ((ao @ density.to(ao)) * ao).sum(-1)
    with torch.enable_grad():
        rows = rows.detach().requires_grad_(True)
        energy = point_energy(rows)
        potential, = torch.autograd.grad(energy.sum(), rows)
    with torch.no_grad():
        operator = ao.mT @ (potential.to(ao)[:, None] * ao)
    return energy.detach(), .5 * (operator + operator.mT)


class ClosedShellB97:
    """GGA-only descriptors; no unused kinetic-density contractions/tape."""
    def __init__(self, boundary):
        grid, prepared = boundary.b97_grid, boundary.b97_prepared
        from model.functional_spec import is_semilocal_functional
        if not (isinstance(grid.functional, WB97XDLocalFunctional) or is_semilocal_functional(grid.functional)):
            raise ValueError('closed-shell GGA executor requires analytic B97')
        if getattr(grid, '_reference_center_p_alpha', None) is not None:
            raise ValueError('centered B97 needs an explicit affine-cache contract')
        if prepared.positions.requires_grad or len(prepared.point_counts) != 1:
            raise ValueError('SCF cache requires one fixed geometry, not a force graph')
        self.ao = prepared.ao[0].detach()
        self.gradient = prepared.ao_gradient[0].detach()
        self.weights = prepared.grid_weights[0].detach()
        self.functional = grid.functional
        self.floor = grid.controller.config.density_derivative_floor
        self.offset = prepared.geometry_residual_energy

    def __call__(self, density):
        with torch.no_grad():
            product = self.ao @ (.5 * (density + density.mT)).to(self.ao)
            # Per-spin density and gradient when P_alpha=P_beta=P/2.
            rho = .5 * (product * self.ao).sum(-1)
            gradient = torch.einsum('gk,xgk->xg', product, self.gradient)
        with torch.enable_grad():
            rho = rho.detach().requires_grad_(True)
            gradient = gradient.detach().requires_grad_(True)
            value = self.functional.get_exc_density(dict(
                density=torch.stack((rho, rho)).clamp_min(self.floor),
                grad=torch.stack((gradient, gradient))))
            energy = (value.to(self.weights) * self.weights).sum()
            dr, dg = torch.autograd.grad(energy, (rho, gradient))
        with torch.no_grad():
            # rho=P:phi phi/2, grad=P:grad(phi phi)/2.
            weighted = .5 * dr[:, None] * self.ao
            weighted = weighted + torch.einsum('xg,xgk->gk', dg, self.gradient)
            operator = self.ao.mT @ weighted
            operator = .5 * (operator + operator.mT)
            if self.offset is not None:
                energy = energy + self.offset.sum().to(energy)
        return energy.detach(), operator



class CachedPointHessian:
    def __init__(self, energy, example, *, quadratic):
        if not quadratic:
            raise ValueError('cached zero-density Hessian requires a quadratic scalar')
        if example.ndim != 1:
            raise ValueError('one fixed geometry requires one-dimensional point rows')
        with torch.enable_grad():
            self.input = torch.zeros_like(example).detach().requires_grad_(True)
            value = energy(self.input)
            self.value = value.detach().sum()
            self.gradient, = torch.autograd.grad(value.sum(), self.input, create_graph=True)

    def action(self, direction):
        direction = direction.to(self.input)
        if direction.ndim not in (1, 2):
            raise ValueError('expected one point vector or a vector batch')
        batched = direction.ndim == self.input.ndim + 1
        if direction.shape[-self.input.ndim:] != self.input.shape:
            raise ValueError('point Hessian direction has an invalid shape')
        with torch.enable_grad():
            result, = torch.autograd.grad(self.gradient, self.input,
                grad_outputs=direction, retain_graph=True, is_grads_batched=batched)
        return result.detach()


class CachedQuadraticPointFunctional:
    """Exact scalar/first derivative using the same fixed quadratic tape.

    Expansion is around the neutral point density, not a fitted SCF density.
    All Taylor coefficients are exact derivatives of the accepted scalar.
    """
    def __init__(self, energy, reference_rows, *, quadratic):
        self.reference = reference_rows.detach()
        self.hessian = CachedPointHessian(lambda x: energy(self.reference+x),
                                         reference_rows, quadratic=quadratic)
        self.gradient = self.hessian.gradient.detach()

    def __call__(self, rows):
        delta = rows.to(self.reference)-self.reference
        action = self.hessian.action(delta)
        potential = self.gradient+action
        energy = self.hessian.value+(delta*(self.gradient+.5*action)).sum()
        return energy.detach(), potential.detach()
