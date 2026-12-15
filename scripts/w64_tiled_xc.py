#!/usr/bin/env python3
"""Periodic Gamma-point revPBE XC on a learned W64 grid through the tiled molecular machinery.

A periodic W64 XC trainer that differentiates twice through a smooth periodic Becke
partition and compact periodic AO tiles takes ~100 s per W64 update on a 5090.  The QM9 tiled path
(scripts/qm9_b97_tiled.py: k-d point tiles, screened local AOs, neighbour-list Becke, closed-form first-order
adjoints) evaluates the same kind of quadrature in about a second.  Periodicity enters only through the atom list:

* positions are wrapped into the cell; image atoms within ``skin`` bohr of the cell carry the shells of their
  parent cell atoms, mapped to the parents' AO indices.  A tile's local density block P[g(a), g(b)] over local image
  functions a, b is then exactly the Gamma-point lattice sum of the AO products, and the operator's index_add
  accumulates every image pair back onto the cell AOs;
* image positions are R[parent] + shift, so autograd folds every image force onto its cell atom;
* the Becke partition (neighbour_becke) runs over cell + image atoms; learned points belong to cell atoms only and
  come from the periodic controller (periodic Equiformer trunk, CDF heads, optional cell saturation).

Training (scripts/train_w64_xc_tiled.py) needs d/dtheta of loss(F, V) with F = -dE/dR and V = dE/dP.  With
c_F = dL/dF and c_V = dL/dV fixed, d/dtheta (c_F . F) = -|c_F| d/de grad_theta E(R + e u) and
d/dtheta (c_V . V) = |c_V| d/de grad_theta E(P + e u_V): central differences of first-order parameter gradients
(``mixed_parameter_gradient``), so no pass ever builds a second-order tape.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from scripts.qm9_b97_tiled import ShellGroup, ShellTable, TiledB97Energy, build_plan, build_shell_table, \
    neighbour_becke


class RevPBEPoints:
    """Closed-shell revPBE point terms in the scripts.qm9_b97_tiled.b97_point_terms convention: energy density
    e (per volume, total density), a = dE/drho, b = dE/dgrad rho (weights included)."""

    def point_terms(self, floor, rho, grad, weights, derivatives=True):
        from model.xc.pbe_torch import revpbe_energy_density, revpbe_energy_density_and_first_derivatives
        del floor
        sigma = grad.square().sum(0)
        if not derivatives:
            return revpbe_energy_density(rho, sigma).detach(), None, None
        e, v_rho, v_sigma = revpbe_energy_density_and_first_derivatives(rho, sigma)
        w = weights.to(rho)
        return e.detach(), (w * v_rho).detach(), (2.0 * w * v_sigma * grad).detach()


class PBEh40SemilocalPoints(RevPBEPoints):
    """The semilocal part of PBEh(40)-rVV10: 0.6 PBE exchange + PBE correlation (LibXC 0.6*GGA_X_PBE + GGA_C_PBE)."""

    def point_terms(self, floor, rho, grad, weights, derivatives=True):
        from model.xc.pbe_torch import (_KAPPA, _pbe_exchange_density, _pbe_exchange_density_and_first_derivatives,
                                             pbe_energy_density, pbe_energy_density_and_first_derivatives)
        del floor
        sigma = grad.square().sum(0)
        if not derivatives:
            return (pbe_energy_density(rho, sigma) - 0.4 * _pbe_exchange_density(rho, sigma, kappa=_KAPPA)).detach(), None, None
        e, v_rho, v_sigma = pbe_energy_density_and_first_derivatives(rho, sigma)
        ex, vx_rho, vx_sigma = _pbe_exchange_density_and_first_derivatives(rho, sigma, kappa=_KAPPA)
        w = weights.to(rho)
        return ((e - 0.4 * ex).detach(), (w * (v_rho - 0.4 * vx_rho)).detach(),
                (2.0 * w * (v_sigma - 0.4 * vx_sigma) * grad).detach())


class HSE06SemilocalPoints:
    """The semilocal part of HSE06 from LibXC (HYB_GGA_XC_HSE06 without its 0.25 short-range HF exchange: PBE-x -
    0.25 wPBE-x(SR, omega 0.11/bohr) + PBE-c).  Evaluated on the host; the tiled passes need only e, de/drho,
    de/dsigma."""

    def point_terms(self, floor, rho, grad, weights, derivatives=True):
        from pyscf.dft import libxc
        del floor
        rho4 = torch.cat([rho.detach()[None], grad.detach()]).to("cpu", torch.float64).numpy()
        exc, vxc = libxc.eval_xc("HSE06", rho4, spin=0, deriv=1 if derivatives else 0)[:2]
        e = torch.as_tensor(exc * rho4[0]).to(rho)
        if not derivatives:
            return e, None, None
        w = weights.detach().to(rho)
        v_rho, v_sigma = (torch.as_tensor(v).to(rho) for v in vxc[:2])
        return e, w * v_rho, 2.0 * w * v_sigma * grad.detach()


POINT_FUNCTIONALS = {"revpbe": RevPBEPoints, "pbeh40-semilocal": PBEh40SemilocalPoints,
                     "hse06-semilocal": HSE06SemilocalPoints}


def wrap(positions, cell):
    """Positions folded into the cell (fractional floor detached: translation-only, force-transparent)."""
    fractional = positions @ torch.linalg.inv(cell)
    return positions - torch.floor(fractional.detach()) @ cell


def periodic_extension(positions, cell, skin):
    """(parent [M], shift [M,3]) of the cell atoms (first, zero shift) and every image within ``skin`` bohr of the
    wrapped cell: the exact Euclidean distance to the cell parallelepiped (any lattice; orthorhombic: the box
    distance), model.periodic.periodic_lattice.periodic_images."""
    from model.periodic.periodic_lattice import periodic_images
    wrapped = positions.detach()
    parent, image = periodic_images(wrapped, cell, skin)
    return parent, image.to(wrapped.dtype) @ cell.detach().to(wrapped.dtype)


_EXTENDED = {}


def extend_table(table: ShellTable, parent) -> ShellTable:
    """The shell table of the cell atoms replicated onto every extended atom (images keep their parents' AOs).
    Memoized per base table: an image list equal to the previous call's (MD steps between image-list changes)
    returns the previous result (a function of the table and ``parent`` alone; one comparison instead of ~36 host
    synchronizations)."""
    import weakref
    key = id(table)
    hit = _EXTENDED.get(key)
    if hit is not None and hit[0]() is table and hit[1].shape == parent.shape and hit[1].device == parent.device \
            and torch.equal(hit[1], parent):
        return hit[2]
    out = _extend_table(table, parent)
    _EXTENDED[key] = (weakref.ref(table), parent.detach().clone(), out)
    return out


def _extend_table(table: ShellTable, parent) -> ShellTable:
    groups = []
    natm = int(table.natm)
    for g in table.groups:
        order = torch.argsort(g.atom, stable=True)
        counts = torch.bincount(g.atom, minlength=natm)
        starts = torch.cumsum(counts, 0) - counts
        per = counts[parent]                                              # entries of each extended atom
        ext_atom = torch.repeat_interleave(torch.arange(len(parent), device=parent.device), per)
        offset = torch.arange(int(per.sum()), device=parent.device) - torch.repeat_interleave(
            torch.cumsum(per, 0) - per, per)
        source = order[torch.repeat_interleave(starts[parent], per) + offset]
        groups.append(ShellGroup(angular=g.angular, primitives=g.primitives, atom=ext_atom, exps=g.exps[source],
                                 coeffs=g.coeffs[source], ao_start=g.ao_start[source], cutoff=g.cutoff[source],
                                 powers=g.powers, transform=g.transform))
    return ShellTable(groups=groups, nao=table.nao, natm=len(parent), ao_atom=table.ao_atom, threshold=table.threshold)


@dataclass
class TiledPeriodicOptions:
    ao_threshold: float = 1e-7          # AO value/gradient screening bound (tile spheres)
    skin_bohr: float = 0.0              # minimum image skin (bohr); the AO/Becke reach sets the actual one
    becke_cutoff_bohr: float = 10.0     # Becke candidates (C2 taper over the last taper_bohr)
    becke_taper_bohr: float = 2.0
    tile_points: int = 128
    batch_elements: int = 1 << 21
    max_batch_tiles: int = 64
    gemm_dtype: torch.dtype | None = None   # None: FP64 tile GEMMs
    becke_dtype: torch.dtype | None = None  # None: the coordinates' dtype; FP32 is 5x faster on consumer GPUs
                                            # (weights 4e-7, gradients 5e-6 relative to FP64 on W64)


class PeriodicTiledXC:
    """revPBE XC energy of one periodic configuration on the learned points of a periodic W64 functional."""

    def __init__(self, functional, options: TiledPeriodicOptions | None = None, *, integrand="revpbe"):
        self.functional = functional
        self.options = options or TiledPeriodicOptions()
        self.base_table = build_shell_table(functional.template.basis, self.options.ao_threshold,
                                            functional.cell.device)
        self.points = POINT_FUNCTIONALS[integrand]()
        self.point_mask = None
        self.last_parts = None
        self.ao_reach = max(float(g.cutoff.max()) for g in self.base_table.groups)
        self.numbers = None

    def grid(self, positions, cell, numbers, topology=None):
        """Learned points (coordinates [P,3], weights [P]), extended atom positions and the detached topology
        (wrap offset, image parents, image shifts) for one configuration.  Differentiable in ``positions`` and the
        controller parameters.  Passing ``topology`` freezes the wrap and the image list (finite-difference
        partners of one geometry)."""
        f = self.functional
        if topology is None:
            offset = torch.floor((positions.detach() @ torch.linalg.inv(cell)).detach()) @ cell
        else:
            offset = topology[0]
        wrapped = positions - offset
        coordinates, raw, _ = f.controller.forward_batch(wrapped[None], f.template, cell=cell)
        coordinates, raw = coordinates[0], raw[0]
        owner = f.template.parent_atoms.to(coordinates.device)
        if topology is None:
            # images must cover every AO tail and Becke candidate of every point, including points outside the cell
            # (distance to the cell parallelepiped: the clamped box distance of an orthorhombic cell)
            from model.periodic.periodic_lattice import distance_to_cell
            outside = float(distance_to_cell(coordinates.detach(), cell).max())
            reach = max(self.ao_reach, self.options.becke_cutoff_bohr)
            parent, shift = periodic_extension(wrapped, cell, max(self.options.skin_bohr, reach + outside + 1.0))
            topology = (offset, parent, shift)
        _, parent, shift = topology
        extended = wrapped[parent] + shift
        z = torch.as_tensor(numbers, device=parent.device)[parent]
        bd = self.options.becke_dtype or coordinates.dtype
        becke = neighbour_becke(coordinates.to(bd), extended.to(bd), owner, numbers=z.tolist(),
                                cutoff_bohr=self.options.becke_cutoff_bohr,
                                taper_bohr=self.options.becke_taper_bohr).to(coordinates.dtype)
        # audit hooks: detached per-point pieces of the last grid, and an optional point mask (zero-shot pruning)
        self.last_parts = dict(raw=raw.detach(), becke=becke.detach(), owner=owner, wrapped=wrapped.detach(),
                               coordinates=coordinates.detach())
        weights = raw * becke
        if self.point_mask is not None:
            weights = weights * self.point_mask.to(weights)
        return coordinates, weights, extended, topology

    def energy(self, positions, cell, numbers, density, *, topology=None, plan=None):
        """E_xc[P] on the learned grid; differentiable in P, positions and the controller parameters (first order).
        ``topology``/``plan``: reuse the wrap, image list and execution plan of a base evaluation."""
        coordinates, weights, extended, topology = self.grid(positions, cell, numbers, topology)
        if plan is None:
            table = extend_table(self.base_table, topology[1])
            plan = build_plan(coordinates, extended, table, tile_points=self.options.tile_points,
                              batch_elements=self.options.batch_elements,
                              max_batch_tiles=self.options.max_batch_tiles)
        energy = TiledB97Energy.apply(density, coordinates, weights, extended, plan, self.points, 0.0,
                                      self.options.gemm_dtype)
        return energy, (topology, plan), dict(plan.stats, extended_atoms=len(topology[1]))


def mixed_parameter_gradient(energy_of, parameters, step, direction):
    """d/de grad_theta E(e) at e = 0 by central differences; ``energy_of(e)`` builds E at the displaced input."""
    grads = []
    for sign in (1.0, -1.0):
        e = energy_of(sign * step * direction)
        grads.append(torch.autograd.grad(e, parameters, allow_unused=True))
    return [None if a is None else (a - b) / (2.0 * step) for a, b in zip(*grads)]


__all__ = ["PeriodicTiledXC", "TiledPeriodicOptions", "RevPBEPoints", "wrap", "periodic_extension", "extend_table",
           "mixed_parameter_gradient"]
