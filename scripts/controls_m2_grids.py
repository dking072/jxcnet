#!/usr/bin/env python3
"""Quadrature families for the M2 (periodic PBEh(40)-rVV10 water) controls.

Every family exposes the interface of scripts.w64_tiled_xc.PeriodicTiledXC that the fast runtime
(scripts/pbeh40_fast_scf.FastPBEh40, scripts/pbeh40_fast_roks.FastPBEh40ROKS) consumes:
``grid(positions, cell, numbers, topology=None) -> (coordinates, weights, extended, topology)`` (differentiable in
the positions), ``base_table`` (screened AO shell table) and ``points`` (the integrand), so a family can replace the
learned semilocal grid (``model.tiled``) or the learned exchange chart (``model.tiled_x``) without other changes.

Families
* ``StandardPeriodicGrid``: classical atom-centred quadrature as in molecular codes, built from PySCF's own
  generators (pyscf.dft.radi: Treutler-Ahlrichs M4 with Treutler's xi, Becke, Mura-Knowles, Gauss-Chebyshev;
  Lebedev angular rules; pyscf.dft.gen_grid pruning: none, NWChem, SG-1, Treutler), optional removal of the innermost
  radial shells (GTH valence densities have no core), the Becke partition with Treutler-Bragg size adjustment over
  periodic images (scripts.qm9_b97_tiled.neighbour_becke, the learned grid's partition: 10 bohr candidate cutoff,
  2 bohr C2 taper); points move with their atoms (grid response in the forces).  SG-1 = (50 Euler-Maclaurin radial,
  194 Lebedev, sg1_prune) is built with radi='gauss_chebyshev'-free Euler-Maclaurin nodes via pyscf when available.
* ``learned_grid``: the M2 controller (EquiformerV3 trunk + direct-CDF radial chart heads, lab-frame Lebedev
  directions, cell saturation) with a checkpoint (trained) or without (cold: the heads at initialization), any rule
  (radial shells, angular order, inner-shell drops), optionally
  - ``rotation`` Q: the angular directions of every atom rotated by Q (equivalent, for an equivariant trunk and
    heads, to rotating the system and the cell by Q^T with lab-fixed grids);
  - ``per_element``: the trunk replaced by a per-element constant feature (degree 0 only; higher degrees zero), so
    the grid is one isotropic, geometry-independent atomic grid per element (``PerElementBackbone``).
* ``UniformMesh``: the cell's n^3 uniform mesh with weight dV (the plane-wave / GPW-type real-space quadrature; the
  points do not move with the atoms, so the fixed-P force has no grid response and carries the egg-box error).

Integrands (``POINT_FUNCTIONALS`` of scripts.w64_tiled_xc plus LibXC through PySCF): ``libxc:<code>`` for any LDA /
GGA (e.g. ``libxc:PBE``, ``libxc:BLYP``, ``libxc:0.08*SLATER+0.72*B88,0.19*VWN+0.81*LYP`` = B3LYP's semilocal part);
meta-GGAs (SCAN, r2SCAN) are energy + operator only (``mgga_semilocal_energy``).
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch

BOHR_ANG = 0.529177210903
MEV = 27211.386245988 / BOHR_ANG


# ----------------------------------------------------------------------------------------------------------- integrands
class LibxcPoints:
    """Closed-shell LDA/GGA point terms from LibXC (PySCF ``dft.libxc.eval_xc``) in the
    scripts.qm9_b97_tiled.b97_point_terms convention: e per volume, a = w dE/drho, b = w dE/dgrad rho."""

    def __init__(self, code):
        from pyscf.dft import libxc
        self.code = code
        self.kind = libxc.xc_type(code)
        if self.kind not in ("LDA", "GGA"):
            raise ValueError(f"{code}: {self.kind} (use mgga_semilocal_energy for meta-GGAs)")
        if libxc.is_hybrid_xc(code):
            raise ValueError(f"{code}: hybrid code; give the semilocal part explicitly")

    def point_terms(self, floor, rho, grad, weights, derivatives=True):
        from pyscf.dft import libxc
        del floor
        r = rho.detach().double().cpu().numpy()
        g = grad.detach().double().cpu().numpy()
        arr = np.concatenate([r[None], g], 0) if self.kind == "GGA" else r
        exc, vxc = libxc.eval_xc(self.code, arr, spin=0, deriv=1)[:2]
        dev = rho.device
        e = torch.as_tensor(exc * r, device=dev)
        if not derivatives:
            return e, None, None
        w = weights.double()
        a = w * torch.as_tensor(vxc[0], device=dev)
        b = (2.0 * w * torch.as_tensor(vxc[1], device=dev)) * grad.double() if self.kind == "GGA" \
            else torch.zeros_like(grad, dtype=torch.float64)
        return e, a, b


class LibxcMGGA:
    """Marker integrand for closed-shell meta-GGAs (SCAN, r2SCAN, ...): evaluated by mgga_fixed_density."""

    def __init__(self, code):
        from pyscf.dft import libxc
        self.code = code
        self.kind = libxc.xc_type(code)
        if self.kind != "MGGA":
            raise ValueError(f"{code}: not a meta-GGA")


def point_functional(name):
    from scripts.w64_tiled_xc import POINT_FUNCTIONALS
    if name.startswith("libxc:"):
        from pyscf.dft import libxc
        code = name[len("libxc:"):]
        return LibxcMGGA(code) if libxc.xc_type(code) == "MGGA" else LibxcPoints(code)
    return POINT_FUNCTIONALS[name]()


@torch.no_grad()
def mgga_fixed_density(provider, positions, cell, numbers, density, *, dtype=torch.float32, chunk=None):
    """Closed-shell meta-GGA energy and AO operator (no forces) on one quadrature: rho, grad rho and
    tau = 1/2 sum_k grad_k phi^T P grad_k phi per point, LibXC through PySCF."""
    from pyscf.dft import libxc
    from scripts.qm9_b97_tiled import _batch_ao, _local_density, build_plan
    from scripts.w64_tiled_xc import extend_table
    code = provider.points.code
    coords, weights, extended, topology = provider.grid(positions.detach(), cell, numbers)
    coords, weights, extended = coords.detach(), weights.detach(), extended.detach()
    table = extend_table(provider.base_table, topology[1])
    nao = table.nao
    n = len(coords)
    chunk = chunk or n
    energy, electrons = 0.0, 0.0
    v_aug = torch.zeros(nao, nao, dtype=torch.float64, device=coords.device)
    dense = [density.reshape(nao, nao)]
    for s in range(0, n, chunk):
        c, w_all = coords[s:s + chunk], weights[s:s + chunk]
        plan = build_plan(c, extended, table)
        x64, r64 = c.double(), extended.double()
        for index, batch in enumerate(plan.batches):
            phi, dphi, _ = _batch_ao(index, batch, table, x64, r64, gradient=True)
            block = _local_density(dense, batch)[0].to(dtype)
            x = (phi.to(dtype) @ block).double()
            phi, dphi = phi.double(), dphi.double()
            rho = (x * phi).sum(-1)                                              # [B,T]
            grad = 2.0 * torch.einsum("btn,bxtn->bxt", x, dphi)                  # [B,3,T]
            y = (dphi.to(dtype) @ block[:, None]).double()                       # [B,3,T,n]
            tau = 0.5 * (y * dphi).sum(-1).sum(1)                                # [B,T]
            w = w_all[batch.points] * batch.weight
            arr = torch.cat([rho.reshape(1, -1), grad.permute(1, 0, 2).reshape(3, -1), tau.reshape(1, -1)])
            exc, vxc = libxc.eval_xc(code, arr.cpu().numpy(), spin=0, deriv=1)[:2]
            T_ = lambda v: torch.as_tensor(np.asarray(v), device=c.device).reshape(rho.shape)  # noqa: E731
            e = T_(exc) * rho
            energy += float((e * w).sum())
            electrons += float((rho * w).sum())
            a = T_(vxc[0]) * w
            b = 2.0 * T_(vxc[1])[:, None] * grad * w[:, None]
            t = T_(vxc[3]) * w
            wphi = a[..., None] * phi + 2.0 * torch.einsum("bxt,bxtn->btn", b, dphi)
            v = phi.mT @ wphi + 0.5 * torch.einsum("bxtn,bxtm->bnm", dphi * t[:, None, :, None], dphi)
            v = 0.5 * (v + v.mT)
            idx = batch.ao_index
            v_aug.view(-1).index_add_(0, (idx[:, :, None] * nao + idx[:, None, :]).reshape(-1), v.reshape(-1))
        del plan
    return dict(energy=energy, operator=v_aug, force=None, points=n, electrons=electrons)


# ----------------------------------------------------------------------------------------------------------- helpers
def topology_for(positions, cell, coordinates, reach):
    """(wrap offset, image parents, image shifts) covering ``reach`` bohr around every point (as PeriodicTiledXC)."""
    from scripts.w64_tiled_xc import periodic_extension
    offset = torch.floor((positions.detach() @ torch.linalg.inv(cell)).detach()) @ cell
    wrapped = (positions - offset).detach()
    lengths = cell.detach().diagonal()
    x = coordinates.detach() - offset[:1] * 0.0
    outside = float(torch.linalg.vector_norm(torch.clamp(torch.maximum(-x, x - lengths), min=0.0), dim=-1).max()) \
        if len(x) else 0.0
    parent, shift = periodic_extension(wrapped, cell, reach + outside + 1.0)
    return offset, parent, shift


def lebedev(n):
    """Lebedev rule with n points: unit directions [n,3] and weights summing to 1 (PySCF)."""
    from pyscf.dft import gen_grid
    g = gen_grid.MakeAngularGrid(n) if hasattr(gen_grid, "MakeAngularGrid") else gen_grid.LebedevGrid.MakeAngularGrid(n)
    return np.asarray(g[:, :3]), np.asarray(g[:, 3])


def atomic_grid(z, n_rad, n_ang, *, radi="treutler", prune=None, drop=0):
    """Atom-centred offsets [p,3] and weights [p] (4 pi r^2 dr w_ang) of one element; ``drop`` innermost shells removed
    (kept shells stay at their full-rule radii)."""
    from pyscf.dft import gen_grid, radi as radi_mod
    method = dict(treutler=radi_mod.treutler_ahlrichs, becke=radi_mod.becke, mura_knowles=radi_mod.mura_knowles,
                  gauss_chebyshev=radi_mod.gauss_chebyshev, delley=radi_mod.delley)[radi]
    r, dr = method(n_rad, z)
    r, dr = np.asarray(r), np.asarray(dr)
    order = np.argsort(r)
    r, dr = r[order], dr[order]
    rad_weight = 4.0 * np.pi * r * r * dr
    if prune is None or prune == "none":
        angs = np.full(n_rad, n_ang)
    else:
        fn = dict(nwchem=gen_grid.nwchem_prune, sg1=gen_grid.sg1_prune, treutler=gen_grid.treutler_prune)[prune]
        angs = np.asarray(fn(z, r, n_ang))
    offsets, weights = [], []
    for i in range(drop, n_rad):
        xyz, w = lebedev(int(angs[i]))
        offsets.append(r[i] * xyz)
        weights.append(rad_weight[i] * w)
    return np.concatenate(offsets), np.concatenate(weights), angs[drop:]


class StandardPeriodicGrid:
    """Classical atom-centred periodic quadrature (see module docstring)."""

    def __init__(self, numbers, basis, *, rules, radi="treutler", prune=None, ao_threshold=1e-8,
                 becke_cutoff_bohr=10.0, becke_taper_bohr=2.0, becke_dtype=torch.float32, integrand="pbeh40-semilocal",
                 rotation=None, device="cuda"):
        """``rules``: {Z: (n_rad, n_ang, drop)}; ``rotation``: 3x3 matrix applied to every atom's directions."""
        from scripts.qm9_b97_tiled import build_shell_table
        self.dev = torch.device(device)
        self.numbers = [int(z) for z in numbers]
        self.base_table = build_shell_table(basis, ao_threshold, self.dev)
        self.ao_reach = max(float(g.cutoff.max()) for g in self.base_table.groups)
        self.becke_cutoff, self.becke_taper, self.becke_dtype = becke_cutoff_bohr, becke_taper_bohr, becke_dtype
        self.points = point_functional(integrand)
        self.point_mask, self.last_parts = None, None
        per_element = {z: atomic_grid(z, rules[z][0], rules[z][1], radi=radi, prune=prune, drop=rules[z][2])
                       for z in sorted(set(self.numbers))}
        # Points far from their own atom have exactly zero Becke weight in the condensed periodic system (a nearer
        # image wins the partition): on W64, none beyond 11.8 bohr for Becke rules up to o50h35, whose outermost radial
        # points reach 630 bohr and would need 15 million periodic images.  Drop offsets beyond cutoff + taper + 2.
        reach = float(os.environ.get("CONTROLS_M2_DROP_RADIUS", str(becke_cutoff_bohr + becke_taper_bohr + 2.0)))
        self.dropped_points = 0
        offs, ws, own = [], [], []
        for a, z in enumerate(self.numbers):
            o, w, _ = per_element[z]
            keep = np.linalg.norm(o, axis=-1) <= reach
            self.dropped_points += int((~keep).sum())
            offs.append(o[keep]); ws.append(w[keep]); own.append(np.full(int(keep.sum()), a))
        self.base_offsets = torch.as_tensor(np.concatenate(offs), dtype=torch.float64, device=self.dev)
        self.rotation = rotation
        self.raw = torch.as_tensor(np.concatenate(ws), dtype=torch.float64, device=self.dev)
        self.owner = torch.as_tensor(np.concatenate(own), device=self.dev)
        self.points_per_atom = {z: len(per_element[z][1]) for z in per_element}
        self.angular_counts = {z: per_element[z][2].tolist() for z in per_element}

    @property
    def size(self):
        return int(self.raw.numel())

    @property
    def rotation(self):
        return self._rotation

    @rotation.setter
    def rotation(self, value):
        """3x3 rotation of every atom's angular directions (None: lab frame)."""
        self._rotation = None if value is None else torch.as_tensor(np.asarray(value), dtype=torch.float64,
                                                                   device=self.dev)
        self.offsets = self.base_offsets if self._rotation is None else self.base_offsets @ self._rotation.T

    def grid(self, positions, cell, numbers, topology=None):
        from scripts.qm9_b97_tiled import neighbour_becke
        if topology is None:
            offset = torch.floor((positions.detach() @ torch.linalg.inv(cell)).detach()) @ cell
        else:
            offset = topology[0]
        wrapped = positions - offset
        coordinates = wrapped[self.owner] + self.offsets
        if topology is None:
            topology = topology_for(positions, cell, coordinates, max(self.ao_reach, self.becke_cutoff))
            topology = (offset,) + topology[1:]
        _, parent, shift = topology
        extended = wrapped[parent] + shift
        z = torch.as_tensor(self.numbers, device=parent.device)[parent]
        bd = self.becke_dtype or coordinates.dtype
        becke = neighbour_becke(coordinates.to(bd), extended.to(bd), self.owner, numbers=z.tolist(),
                                cutoff_bohr=self.becke_cutoff, taper_bohr=self.becke_taper).to(coordinates.dtype)
        weights = self.raw * becke
        if self.point_mask is not None:
            weights = weights * self.point_mask.to(weights)
        self.last_parts = dict(becke=becke.detach(), owner=self.owner)
        return coordinates, weights, extended, topology


# ------------------------------------------------------------------------------------------------- learned family
class PerElementBackbone(torch.nn.Module):
    """Replaces the EquiformerV3 trunk: per-element constant degree-0 features, zero higher degrees.  The heads then
    see the same input for every atom of an element in every geometry, so the grid is one isotropic atomic grid per
    element (the cell saturation and the Becke partition remain geometry dependent, as in any atom-centred grid)."""

    def __init__(self, shapes, elements, init=None):
        super().__init__()
        self.shapes = [tuple(s) for s in shapes]            # per degree: (width, 2l+1)
        self.elements = [int(z) for z in elements]
        width = self.shapes[0][0]
        start = torch.zeros(len(self.elements), width) if init is None else torch.as_tensor(init).float()
        self.embedding = torch.nn.Parameter(start.clone())
        self.cutoff_angstrom = 0.0

    def hub_features_batch(self, positions_bohr, atomic_numbers, cell_bohr=None):
        b, n = positions_bohr.shape[:2]
        z = torch.as_tensor(atomic_numbers, device=positions_bohr.device).reshape(-1)
        index = torch.zeros_like(z)
        for i, e in enumerate(self.elements):
            index = torch.where(z == e, torch.full_like(z, i), index)
        out = [self.embedding.to(positions_bohr.device)[index][None, :, :, None].expand(b, n, -1, -1)
               .to(torch.float32)]
        for width, m in self.shapes[1:]:
            out.append(positions_bohr.new_zeros(b, n, width, m, dtype=torch.float32))
        return out


def build_learned(record, *, checkpoint=None, rule=(12, 5, 146), drops=(3, 1), integrand="pbeh40-semilocal",
                  architecture_config, pseudo, equiformer_root=Path("third_party/equiformer_v3"), work_dir,
                  ao_threshold=1e-8, gemm_dtype=torch.float32, becke_dtype=torch.float32, saturation_margin=2.2,
                  per_element=None, rotation=None):
    """The M2 learned grid (scripts.pbeh40_fast_scf.load_learned_grid) with the control options.  ``per_element``:
    None, "zero" (cold per-element features) or "mean" (initialized from the trunk's per-element mean degree-0
    features of ``record``)."""
    import scripts.m2_grid_model as recipe
    from scripts.w64_tiled_xc import TiledPeriodicOptions
    ns = argparse.Namespace(output=Path(work_dir), architecture_config=Path(architecture_config), pseudo=Path(pseudo),
                            equiformer_root=Path(equiformer_root), lab_frame=1, trunk_cutoff_angstrom=None,
                            oxygen_shells=rule[0], hydrogen_shells=rule[1], angular=rule[2],
                            saturation_margin=saturation_margin, local_training_tile=256, becke_inner_bohr=10.0,
                            becke_outer_bohr=6.0 / BOHR_ANG, oxygen_inner_drop=drops[0], hydrogen_inner_drop=drops[1])
    _, controller, functional, payload = recipe.build(record, ns)
    loaded = 0
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cuda", weights_only=False)
        state = state.get("controller_state", state)
        own = controller.state_dict()
        kept = {k: v for k, v in state.items() if k in own and v.shape == own[k].shape}
        controller.load_state_dict(kept, strict=False)
        loaded = len(kept)
    if per_element is not None and not isinstance(controller.backbone, PerElementBackbone):
        install_per_element(controller, functional, record, mode=per_element)
    controller.eval()
    for q in controller.parameters():
        q.requires_grad_(False)
    tiled = RotatedTiledXC(functional, TiledPeriodicOptions(ao_threshold=ao_threshold, gemm_dtype=gemm_dtype,
                                                              becke_dtype=becke_dtype), integrand="revpbe")
    tiled.points = point_functional(integrand)
    tiled.rotation = None if rotation is None else torch.as_tensor(np.asarray(rotation), dtype=torch.float64,
                                                                   device=functional.cell.device)
    tiled.loaded_tensors = loaded
    tiled.rule_payload = payload
    return tiled


def install_per_element(controller, functional, record, *, mode="mean"):
    """Swap the controller's trunk for a PerElementBackbone (in place); returns it."""
    template = functional.template
    positions = torch.as_tensor(np.asarray(record["positions_angstrom"]), dtype=torch.float64,
                                device=functional.cell.device) / BOHR_ANG
    cell = torch.as_tensor(np.asarray(record["cell_bohr"]), dtype=torch.float64, device=functional.cell.device)
    with torch.no_grad():
        feats = controller.backbone.hub_features_batch(positions[None], template.atomic_numbers, cell_bohr=cell)
    feats = feats[: controller.config.l_max + 1]
    shapes = [tuple(f.shape[2:]) for f in feats]
    z = torch.as_tensor(template.atomic_numbers).reshape(-1).cpu()
    elements = sorted(set(int(v) for v in z.tolist()))
    init = None
    if mode == "mean":
        f0 = feats[0][0, :, :, 0].float().cpu()
        init = torch.stack([f0[z == e].mean(0) for e in elements])
    backbone = PerElementBackbone(shapes, elements, init).to(functional.cell.device)
    controller.backbone = backbone
    return backbone


def _rotated_tiled_cls():
    from scripts.w64_tiled_xc import PeriodicTiledXC, periodic_extension
    from scripts.qm9_b97_tiled import neighbour_becke

    class RotatedTiledXC(PeriodicTiledXC):
        """PeriodicTiledXC whose lab-frame Lebedev directions are rotated by ``self.rotation`` (None: identity)."""
        rotation = None

        def grid(self, positions, cell, numbers, topology=None):
            f = self.functional
            if topology is None:
                offset = torch.floor((positions.detach() @ torch.linalg.inv(cell)).detach()) @ cell
            else:
                offset = topology[0]
            wrapped = positions - offset
            offsets = None if self.rotation is None else f.template.offsets @ self.rotation.to(f.template.offsets).T
            coordinates, raw, _ = f.controller.forward_batch(wrapped[None], f.template, cell=cell,
                                                             parent_offsets=offsets)
            coordinates, raw = coordinates[0], raw[0]
            owner = f.template.parent_atoms.to(coordinates.device)
            if topology is None:
                lengths = cell.detach().diagonal()
                x = coordinates.detach()
                outside = float(torch.linalg.vector_norm(torch.clamp(torch.maximum(-x, x - lengths), min=0.0),
                                                         dim=-1).max())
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
            self.last_parts = dict(raw=raw.detach(), becke=becke.detach(), owner=owner, wrapped=wrapped.detach(),
                                   coordinates=coordinates.detach())
            weights = raw * becke
            if self.point_mask is not None:
                weights = weights * self.point_mask.to(weights)
            return coordinates, weights, extended, topology

    return RotatedTiledXC


class _Lazy:
    cls = None


def RotatedTiledXC(*args, **kw):  # noqa: N802 (factory keeps the heavy imports lazy)
    if _Lazy.cls is None:
        _Lazy.cls = _rotated_tiled_cls()
    return _Lazy.cls(*args, **kw)


# ----------------------------------------------------------------------------------------------- uniform mesh
class UniformMesh:
    """n^3 uniform mesh of an orthorhombic cell, weight dV; ``shift`` (fractions of a spacing) moves the mesh origin."""

    def __init__(self, numbers, basis, cell_bohr, n, *, ao_threshold=1e-8, integrand="pbeh40-semilocal",
                 shift=(0.0, 0.0, 0.0), device="cuda"):
        from scripts.qm9_b97_tiled import build_shell_table
        self.dev = torch.device(device)
        self.numbers = [int(z) for z in numbers]
        self.cell = torch.as_tensor(np.asarray(cell_bohr), dtype=torch.float64, device=self.dev)
        lengths = self.cell.diagonal()
        self.n = int(n)
        axes = [(torch.arange(self.n, dtype=torch.float64, device=self.dev) + float(s)) * (float(l) / self.n)
                for s, l in zip(shift, lengths)]
        self.coords = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        self.dv = float(torch.prod(lengths)) / self.n ** 3
        self.base_table = build_shell_table(basis, ao_threshold, self.dev)
        self.ao_reach = max(float(g.cutoff.max()) for g in self.base_table.groups)
        self.points = point_functional(integrand)
        self.point_mask = None

    @property
    def size(self):
        return self.n ** 3

    def grid(self, positions, cell, numbers, topology=None, *, rows=None):
        if topology is None:
            offset = torch.floor((positions.detach() @ torch.linalg.inv(cell)).detach()) @ cell
            topology = (offset,) + topology_for(positions, cell, self.coords[:1], self.ao_reach)[1:]
        offset, parent, shift = topology
        wrapped = positions - offset
        extended = wrapped[parent] + shift
        c = self.coords if rows is None else self.coords[rows]
        anchor = 0.0 * positions.sum()          # keeps (coordinates, weights) on the tape (zero derivative)
        return c + anchor, torch.full((len(c),), self.dv, dtype=torch.float64, device=self.dev) + anchor, \
            extended, topology


# ----------------------------------------------------------------------------------------------- evaluators
def semilocal_fixed_density(provider, positions, cell, numbers, density, *, dtype=torch.float32, chunk=None,
                            want_force=True):
    """E_sl, the AO operator dE/dP and the fixed-P force -dE/dR (grid response included) of one quadrature."""
    from scripts.qm9_b97_tiled import b97_pass, build_plan
    from scripts.w64_tiled_xc import extend_table
    r = positions.detach().clone().requires_grad_(want_force)
    coords, weights, extended, topology = provider.grid(r, cell, numbers)
    table = extend_table(provider.base_table, topology[1])
    n = len(coords)
    chunk = chunk or n
    energy, operator = 0.0, None
    grad = torch.zeros_like(positions)
    for s in range(0, n, chunk):
        sl = slice(s, min(n, s + chunk))
        c, w = coords[sl], weights[sl]
        # tiles of at most 4 bohr: the outer shells of standard radial rules are sparse enough that 128-point k-d
        # tiles span the cell and screen in ~73k image AOs (a 40 GiB local density block at o20h10)
        plan = build_plan(c.detach(), extended.detach(), table,
                          max_tile_radius=float(os.environ.get("CONTROLS_M2_MAX_TILE_RADIUS", "4.0")))
        out = b97_pass(plan, density, c.detach(), w.detach(), extended.detach(), provider.points, 0.0,
                       operator=True, geometry=want_force, dtype=dtype)
        energy += float(out["energy"])
        op = 0.5 * (out["operator"] + out["operator"].mT)
        operator = op if operator is None else operator + op
        if want_force:
            outs, bars = [], []
            for t_, b_ in ((c, out["coordinate_bar"]), (w, out["weight_bar"]), (extended, out["nuclear_bar"])):
                if t_.requires_grad:
                    outs.append(t_); bars.append(b_.to(t_.dtype))
            g = torch.autograd.grad(outs, r, bars, retain_graph=True, allow_unused=True)[0]
            if g is not None:
                grad += g
        del plan, out
        torch.cuda.empty_cache()
    return dict(energy=energy, operator=operator, force=-grad if want_force else None, points=n)


def exchange_fixed_density(provider, positions, cell, numbers, c_occ, p0, l0, k0_engine, density, *,
                           width=0.25, pair_cutoff=8.0, alpha=0.4, points_on=True):
    """Total weighted truncated exchange E = -(a/4)(2P - P0):K[P0] + E_points[P - P0] at a fixed density with one
    quadrature for the point part: energy, -dE/dR (fixed P) and the occupied Fock columns (dE/dP) C_occ."""
    from scripts.periodic_point_exchange import (build_pair_plan, exchange_options, point_exchange_action,
                                                 point_exchange_energy, point_table_adjoint, point_tables)
    from scripts.qm9_b97_tiled import build_plan
    from scripts.w64_tiled_xc import extend_table
    x = positions.detach().clone().requires_grad_(True)
    k0 = k0_engine.operator(x, cell)
    e_k0 = -0.25 * alpha * (k0 * (2.0 * density - p0)).sum()
    g_k0 = torch.autograd.grad(e_k0, x)[0]
    v_occ = (-0.5 * alpha * k0.detach().double()) @ c_occ
    out = dict(energy_k0=float(e_k0), energy_points=0.0, force_k0=-g_k0)
    if not points_on:
        out.update(energy=float(e_k0), force=-g_k0, v_occ=v_occ, points=0)
        return out
    options = exchange_options(alpha=alpha, width=width, pair_cutoff=pair_cutoff, reference_threshold=0.0)
    r = positions.detach().clone().requires_grad_(True)
    coords, weights, extended, topology = provider.grid(r, cell, numbers)
    plan = build_plan(coords.detach(), extended.detach(), extend_table(provider.base_table, topology[1]))
    pair = build_pair_plan(coords, cell, pair_cutoff=pair_cutoff)
    y_plus = point_tables(coords, extended, plan, math.sqrt(2.0) * c_occ)
    y_minus = point_tables(coords, extended, plan, l0)
    leaves = [v.detach().requires_grad_() for v in (coords, weights, y_plus, y_minus)]
    e_pts = point_exchange_energy(*leaves, pair, options)
    bars = torch.autograd.grad(e_pts, leaves)
    gy = torch.autograd.grad((y_plus, y_minus), (coords, extended), (bars[2], bars[3]), retain_graph=True,
                             allow_unused=True)
    outs, gb = [], []
    for t_, b_ in ((coords, bars[0] + (gy[0] if gy[0] is not None else 0.0)), (weights, bars[1]),
                   (extended, gy[1])):
        if t_.requires_grad and b_ is not None:
            outs.append(t_); gb.append(b_)
    g_grid = torch.autograd.grad(outs, r, gb, allow_unused=True)[0]
    g_grid = torch.zeros_like(positions) if g_grid is None else g_grid
    with torch.no_grad():
        _, act = point_exchange_action(coords.detach(), weights.detach(), y_plus.detach(), y_minus.detach(), pair,
                                       options)
        xi = -0.5 * alpha * point_table_adjoint(plan, act, coords.detach(), extended.detach(), c_occ.shape[0]) \
            / math.sqrt(2.0)
    out.update(energy=float(e_k0) + float(e_pts), energy_points=float(e_pts), force=-(g_k0 + g_grid),
               force_points=-g_grid, v_occ=v_occ + xi.double(), points=len(coords))
    return out


# ----------------------------------------------------------------------------------------------- symmetry helpers
def set_rotation(provider, q):
    """Rotate the angular directions of a standard or learned provider in place (None: lab frame)."""
    if provider is None:
        return
    if isinstance(provider, StandardPeriodicGrid):
        provider.rotation = q
    else:
        dev = provider.functional.cell.device
        provider.rotation = None if q is None else torch.as_tensor(np.asarray(q), dtype=torch.float64, device=dev)


def ao_rotation_matrix(cell, q):
    """AO representation U of an orthogonal 3x3 operation q (real spherical AOs in PySCF order): orbitals of the
    transformed system (positions q R) are U C for orbitals C of the original one.  Per shell, f_m(q^T x) =
    sum_n f_n(x) D_nm, fitted on random directions (exact for the l <= 2 shells of DZVP)."""
    from pyscf.symm.sph import real_sph_vec
    nao = cell.nao_nr()
    u = np.zeros((nao, nao))
    pts = np.random.default_rng(0).standard_normal((400, 3))
    pts /= np.linalg.norm(pts, axis=1)[:, None]
    loc = cell.ao_loc_nr()
    for ib in range(cell.nbas):
        l = cell.bas_angular(ib)
        nf = 2 * l + 1
        y0 = np.asarray(real_sph_vec(pts, l, True)[l]).T                 # [n, 2l+1]
        y_back = np.asarray(real_sph_vec(pts @ q, l, True)[l]).T          # Y(q^T x) for x = rows of pts
        d, res, *_ = np.linalg.lstsq(y0, y_back, rcond=None)
        assert np.abs(y0 @ d - y_back).max() < 1e-10
        for c in range(cell.bas_nctr(ib)):
            s = loc[ib] + c * nf
            u[s:s + nf, s:s + nf] = d
    return u


def cubic_group():
    """The 48 signed permutation matrices (O_h: the operations that map a cube centred anywhere onto itself)."""
    import itertools
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            m = np.zeros((3, 3))
            for i, (j, s) in enumerate(zip(perm, signs)):
                m[i, j] = s
            mats.append(m)
    return mats


def random_rotations(n, seed=0):
    """n Haar-random proper rotations (QR of Gaussian matrices)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        q, r = np.linalg.qr(rng.standard_normal((3, 3)))
        q = q * np.sign(np.diag(r))
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        out.append(q)
    return out


__all__ = ["StandardPeriodicGrid", "UniformMesh", "PerElementBackbone", "build_learned", "install_per_element",
           "semilocal_fixed_density", "exchange_fixed_density", "LibxcPoints", "point_functional", "cubic_group",
           "random_rotations", "atomic_grid"]
