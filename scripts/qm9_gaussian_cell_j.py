"""Gaussian-cell Hartree on the learned K chart: a parameter-free, integral-free J term.

The K chart (ColdComponentBoundary.k_points: points p, normalised AO chart C and
overlap-metric product-Gram duals a) carries the deformation charge

    q_p = a_p (C dP C^T)_pp,                     dP = P - P0,

made exactly neutral, q <- q - (sum q - tr S dP) q0 / sum q0, with q0 the P0 charges
on the same cells (the Gram fit leaves a few hundredths of an electron, a uniform
potential error).  Cells are normalised Gaussians of width
sigma_p = scale * width_scale * w_p^(1/3) (w the raw cell volume, as for K) and
interact through erf(omega r)/r (omega None: full 1/r):

    E = 1/2 q^T V q.

There is no learned parameter: geometry enters only through the chart, duals and
widths.  Used as the long-range Hartree with the ML-J readout trained on the
remainder.

Evaluator size switch: point sets with at least linear_min_points points (default 40000,
env MLES_CELL_J_LINEAR_MIN_POINTS; QM9 molecules stay below it) use the linear-scaling
range-split evaluator of scripts/qm9_cell_j_linear.py (tiled near field + B-spline mesh far
field, O(P) memory) instead of the dense all-pairs kernels and the O(P^2) cached V.
"""
from __future__ import annotations

import math
import os
from types import SimpleNamespace

import torch
from torch.func import functional_call

from model.hybrid.analytic_grid_exchange import finite_cell_coulomb


DEFAULT_LINEAR_MIN_POINTS = 40000


class GaussianCellJ:
    def __init__(self, omega=None, width_scale=1.0, neutralize=True, chunk=1024, points="kchart",
                 linear_min_points=None, linear_config=None, charge=None):
        """``charge``: how the cell charges q = a o gamma(dP) are tied to the exact deformation charge tr(S dP)
        (the system's total charge relative to the free-atom reference, so charged species are covered):
          raw     the quadrature charges as they are (their sum misses tr(S dP) by the grid error, which grows
                  with system size: a spurious monopole and a size-growing orbital shift);
          global  the excess sum(q) - tr(S dP) removed along q(P0) over the whole molecule (``neutralize``);
          ao      per AO: the cell J sees dP - diag(c), c_m = [dP (S_grid - S)]_mm / S_grid_mm with
                  S_grid = C^T diag(a) C.  The grid error splits exactly over AO pairs, so this removes every
                  AO's share along its own grid density: exact total, local, linear in dP.
        Default: global if ``neutralize`` else raw."""
        if points not in ("kchart", "b97"):
            raise ValueError("points must be kchart or b97")
        charge = charge or ("global" if neutralize else "raw")
        if charge not in ("raw", "global", "ao"):
            raise ValueError("charge must be raw, global or ao")
        self.charge = charge
        self.omega = None if omega is None or float(omega) <= 0 else float(omega)
        self.width_scale, self.chunk = float(width_scale), int(chunk)
        self.neutralize = charge != "raw"          # every mode except raw reads the live overlap
        self.points = points
        if linear_min_points is None:
            linear_min_points = int(os.environ.get("MLES_CELL_J_LINEAR_MIN_POINTS", DEFAULT_LINEAR_MIN_POINTS))
        self.linear_min_points = int(linear_min_points)
        self.linear_config = linear_config      # scripts.qm9_cell_j_linear.LinearCellConfig (None: defaults)

    def contract(self):
        return dict(kernel="full" if self.omega is None else f"erf(omega r)/r, omega={self.omega} 1/bohr",
                    width_scale=self.width_scale, neutralize=self.neutralize, charge=self.charge,
                    points={"kchart": "K chart, product-Gram overlap duals",
                            "b97": "B97 (= ML-J) grid, Becke weights"}[self.points],
                    evaluator=f"dense below {self.linear_min_points} points, linear range split above")

    def use_linear(self, npoints):
        return int(npoints) >= self.linear_min_points

    def linear_plan(self, coordinates, sigma):
        """Geometry-only linear-scaling plan (tiles, tile pairs, far mesh) at detached coordinates.

        One plan is kept per geometry: repeated energies on the same live grid (the excited-state
        Lagrangian evaluates the cell energy several times per context) reuse it.  The key is the
        storage, layout and version counter of the coordinates (the cache holds a detached alias,
        so the storage cannot be freed and reused under the same key) plus the width values
        (cells() recomputes the widths on every call).
        """
        from scripts.qm9_cell_j_linear import LinearCellConfig, LinearCellPlan
        x, s = coordinates.detach(), sigma.detach()
        key = (x.data_ptr(), x.shape, x.stride(), x._version, x.dtype)
        # the widths by identity first (the same storage, layout and version as the cached alias: the excited-state
        # Lagrangian passes one sigma tensor to every evaluation), by value otherwise (torch.equal: a host
        # synchronization); MLES_CELL_PLAN_IDENTITY=0 compares by value only
        skey = (s.data_ptr(), s.shape, s.stride(), s._version, s.dtype)
        cached = getattr(self, "_linear_cache", None)
        if cached is not None and cached[0] == key:
            if len(cached) > 4 and cached[4] == skey and os.environ.get("MLES_CELL_PLAN_IDENTITY", "1") != "0":
                return cached[3]
            if cached[2].shape == s.shape and torch.equal(cached[2], s):
                return cached[3]
        plan = LinearCellPlan(x, s, self.omega, self.linear_config or LinearCellConfig())
        self._linear_cache = (key, x, s.clone(), plan, skey, s)
        return plan

    def cells(self, boundary, row, positions, overlap, ip_s, ao_owner, shared, *, detach_parameters=True,
              prepared=None, live_overlap=None):
        """Geometry-only cell set: chart rows c_p, weights a_p (q_p = a_p c_p.dP.c_p), coordinates,
        widths and the live overlap.  K chart: normalised AOs + Gram duals, width from the raw cell
        volume; B97 grid: raw AOs + Becke-partitioned weights, width from |w|."""
        base = float(boundary.config["width_scale"]) * self.width_scale
        if self.points == "kchart":
            k = boundary.k_points(row, positions, overlap, ip_s, ao_owner, shared,
                                  detach_parameters=detach_parameters)
            return SimpleNamespace(chart=k.chart, dual=k.dual, coordinates=k.coordinates,
                                   sigma=k.raw_weights.abs().clamp_min(1e-18).pow(1.0 / 3.0) * base,
                                   live_overlap=k.live_overlap)
        from model.integrals.one_electron import overlap_of_positions
        from scripts.qm9_cs_ml_j import _GridPreparation
        _t, z, (b97, _k) = boundary.topology(row)
        if prepared is None:
            params = {"grid.controller." + n: (v.detach() if detach_parameters else v)
                      for n, v in boundary.master.named_parameters() if not n.startswith("backbone.")}
            prepared = functional_call(_GridPreparation(b97.grid), params, (positions, shared[0]), strict=False)
        weights = prepared.grid_weights[0]
        live_s = live_overlap
        if live_s is None and self.neutralize:      # only the neutraliser reads tr(S dP)
            if hasattr(ip_s, "overlap_of_positions"):          # block-sparse LocalOverlap
                live_s = ip_s.overlap_of_positions(positions, overlap)
            else:
                owner = torch.as_tensor(ao_owner, device=positions.device, dtype=torch.long)
                live_s = overlap_of_positions(positions[None], overlap[None], ip_s[None], owner, len(z))[0]
        return SimpleNamespace(chart=prepared.ao[0], dual=weights, coordinates=prepared.coordinates[0],
                               sigma=weights.abs().clamp_min(1e-18).pow(1.0 / 3.0) * base,
                               live_overlap=live_s)

    def charge_map(self, points, reference):
        """(dual a, neutraliser u) with q = (I - u 1^T) (a o gamma) + u tr(S dP) (raw / global modes)."""
        if self.charge == "ao":
            raise ValueError("the ao charge mode is not a rank-one neutraliser; use ao_charge_terms")
        chart = points.chart
        u = None
        if self.neutralize:
            q0 = points.dual * ((chart @ reference.to(chart)) * chart).sum(-1)
            u = q0 / q0.sum()
        return points.dual, u

    @staticmethod
    def ao_charge_terms(points):
        """(E = S_grid - S, diag(S_grid)) of the ao charge mode, from the (live) chart, duals and overlap."""
        chart, dual = points.chart, points.dual
        s_grid = chart.mT @ (dual.to(chart)[:, None] * chart)
        return s_grid - points.live_overlap.to(s_grid), s_grid.diagonal()

    def charges(self, points, delta, reference):
        chart = points.chart
        if self.charge == "ao":
            error, s_diag = self.ao_charge_terms(points)
            delta = delta.to(error)
            c = (delta * error).sum(-1) / s_diag
            delta = delta - torch.diag_embed(c)
            return points.dual * ((chart @ delta.to(chart)) * chart).sum(-1)
        dual, u = self.charge_map(points, reference)
        q = dual * ((chart @ delta.to(chart)) * chart).sum(-1)
        if u is not None:
            excess = q.sum() - (points.live_overlap.to(delta) * delta).sum().to(q)
            q = q - excess * u
        return q

    def kernel(self, rows, columns, row_sigma, column_sigma):
        disp = rows[:, None, :] - columns[None, :, :]
        return finite_cell_coulomb(disp, row_sigma, column_sigma, omega_bohr_inverse=self.omega)

    def quadratic(self, q, coordinates, sigma):
        """1/2 q^T V q through the matrix-free kernel action (no N x N tensor is kept); the
        linear-scaling evaluator above the size switch (same derivative structure)."""
        if self.use_linear(q.shape[-1]):
            from scripts.qm9_cell_j_linear import linear_cell_apply
            plan = self.linear_plan(coordinates, sigma)
            return 0.5 * (q * linear_cell_apply(q, coordinates, sigma, plan)).sum()
        return 0.5 * (q * cell_apply(q, coordinates, sigma, self)).sum()

    def energy(self, boundary, row, positions, density, reference, overlap, ip_s, ao_owner, shared,
               *, detach_parameters=True, prepared=None, live_overlap=None):
        points = self.cells(boundary, row, positions, overlap, ip_s, ao_owner, shared,
                            detach_parameters=detach_parameters, prepared=prepared, live_overlap=live_overlap)
        q = self.charges(points, density - reference, reference)
        return self.quadratic(q, points.coordinates, points.sigma).double()


_TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)


def _pair_block(c_rows, c_all, s_rows, s_all, inverse_omega2: float):
    """(disp, V, (dV/dR)/R, dV/dkappa, kappa) for a row block of normalised Gaussian cells."""
    disp = c_rows[:, None, :] - c_all[None, :, :]
    r2 = (disp * disp).sum(-1)
    kappa = torch.rsqrt(2.0 * (s_rows[:, None] * s_rows[:, None] + s_all[None, :] * s_all[None, :])
                        + inverse_omega2)
    x2 = kappa * kappa * r2
    small = x2 < 1.0e-6
    r = torch.sqrt(torch.clamp(r2, min=1.0e-30))
    gauss = torch.exp(-x2)
    value = torch.where(small, _TWO_OVER_SQRT_PI * kappa * (1.0 - x2 / 3.0 + x2 * x2 / 10.0),
                        torch.special.erf(kappa * r) / r)
    # (dV/dR)/R; series at coincidence: (2k/sqrt(pi)) (-2k^2/3 + 2k^4 R^2/5)
    d_r = torch.where(small, _TWO_OVER_SQRT_PI * kappa * kappa * kappa * (-2.0 / 3.0 + 0.4 * x2),
                      (_TWO_OVER_SQRT_PI * kappa * gauss - value) / (r * r))
    return disp, value, d_r, _TWO_OVER_SQRT_PI * gauss, kappa


def _rows_value(c_rows, c_all, s_rows, s_all, inverse_omega2: float):
    return _pair_block(c_rows, c_all, s_rows, s_all, inverse_omega2)[1]


def _rows_apply(c_rows, c_all, s_rows, s_all, q, inverse_omega2: float):
    return (_pair_block(c_rows, c_all, s_rows, s_all, inverse_omega2)[1] * q[None, :]).sum(-1)


def _rows_geometry(c_rows, c_all, s_rows, s_all, g_rows, q_rows, g, q, inverse_omega2: float):
    disp, _, d_r, d_kappa, kappa = _pair_block(c_rows, c_all, s_rows, s_all, inverse_omega2)
    weight = g_rows[:, None] * q[None, :] + q_rows[:, None] * g[None, :]
    grad_c = ((weight * d_r)[..., None] * disp).sum(1)
    # d kappa_ij / d sigma_i = -2 sigma_i kappa^3
    grad_s = -2.0 * s_rows * (weight * d_kappa * kappa * kappa * kappa).sum(1)
    return grad_c, grad_s


_KERNELS = {}


def _kernel(name):
    """Row-block kernels fused by torch.compile (elementwise + row reduction in one pass, ~10x
    over eager on the 5090); MLES_CELL_J_COMPILE=0 keeps them eager."""
    if name not in _KERNELS:
        function = dict(value=_rows_value, apply=_rows_apply, geometry=_rows_geometry)[name]
        if os.environ.get("MLES_CELL_J_COMPILE", "1") != "0":
            function = torch.compile(function, dynamic=True)
        _KERNELS[name] = function
    return _KERNELS[name]


def _inverse_omega2(cell):
    return 0.0 if cell.omega is None else float(cell.omega) ** -2


def _cell_apply(cell, q, coordinates, sigma):
    """V q, rows of V recomputed in chunks (FP32 kernel, result in the dtype of q)."""
    c, s, q32 = coordinates.float(), sigma.float(), q.float()
    out = torch.empty_like(q32)
    apply, w = _kernel("apply"), _inverse_omega2(cell)
    for i in range(0, len(s), cell.chunk):
        rows = slice(i, i + cell.chunk)
        out[rows] = apply(c[rows], c, s[rows], s, q32, w)
    return out.to(q.dtype)


def _cell_geometry(cell, g, q, coordinates, sigma):
    """d/dx and d/dsigma of g^T V q, closed form, row-chunked (each row gathers its pairs)."""
    c, s, g32, q32 = coordinates.float(), sigma.float(), g.float(), q.float()
    grad_c, grad_s = torch.empty_like(c), torch.empty_like(s)
    geometry, w = _kernel("geometry"), _inverse_omega2(cell)
    for i in range(0, len(s), cell.chunk):
        rows = slice(i, i + cell.chunk)
        grad_c[rows], grad_s[rows] = geometry(c[rows], c, s[rows], s, g32[rows], q32[rows], g32, q32, w)
    return grad_c.to(coordinates.dtype), grad_s.to(sigma.dtype)


def cell_apply(q, coordinates, sigma, cell):
    """y = V(x, sigma) q, matrix-free and differentiable to any order in q.

    The density path (_ApplyQ) and the geometry path (_GeometryTangent: zero value,
    gradient sum_ij g_i q_j dV_ij) are separate graph nodes, so the autograd engine
    only runs the expensive geometry pass when a coordinate gradient is requested
    (density-only higher derivatives in the excited-state Lagrangian skip it).
    """
    return (_ApplyQ.apply(q, coordinates, sigma, cell)
            + _GeometryTangent.apply(q.detach(), coordinates, sigma, cell))


class _ApplyQ(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, coordinates, sigma, cell):
        ctx.cell = cell
        ctx.save_for_backward(coordinates, sigma)
        return _cell_apply(cell, q.detach(), coordinates.detach(), sigma.detach())

    @staticmethod
    def backward(ctx, grad):
        coordinates, sigma = ctx.saved_tensors
        # V symmetric; the coordinate dependence is carried by _GeometryTangent.
        return cell_apply(grad, coordinates, sigma, ctx.cell), None, None, None


class _GeometryTangent(torch.autograd.Function):
    """Zero output; backward gives (d/dx, d/dsigma) of g^T V q at the saved q. First order only."""

    @staticmethod
    def forward(ctx, q, coordinates, sigma, cell):
        ctx.cell = cell
        ctx.save_for_backward(q, coordinates, sigma)
        return torch.zeros_like(q)

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise NotImplementedError("second geometry derivatives of the Gaussian-cell J are not implemented")
        q, coordinates, sigma = ctx.saved_tensors
        grad_c, grad_s = _cell_geometry(ctx.cell, grad.detach(), q, coordinates.detach(), sigma.detach())
        return None, grad_c, grad_s, None


class CachedGaussianCellJ:
    """Fixed-geometry Gaussian-cell J for SCF / TDA: V built once, O(N^2) GEMV per build; above the
    size switch a linear-scaling plan (O(N) memory) applied per build instead."""

    def __init__(self, cell_j, points, reference):
        """points: GaussianCellJ.cells(...) at the fixed geometry."""
        with torch.no_grad():
            self.chart = points.chart.detach()
            self.error = self.s_diag = None
            if getattr(cell_j, "charge", None) == "ao":
                # the cell sees dP - diag(c(dP)), c = [dP (S_grid - S)]_mm / S_grid_mm (fixed geometry, FP64)
                self.dual, u = points.dual.detach(), None
                error, s_diag = cell_j.ao_charge_terms(SimpleNamespace(
                    chart=points.chart.detach().double(), dual=points.dual.detach().double(),
                    live_overlap=points.live_overlap.detach()))
                self.error, self.s_diag = error, s_diag
            else:
                self.dual, u = cell_j.charge_map(points, reference)
            self.dual = self.dual.detach()
            self.u = None if u is None else u.detach()
            self.overlap = None if points.live_overlap is None else points.live_overlap.detach()
            coordinates, sigma = points.coordinates.detach(), points.sigma.detach()
            self.n_points = len(sigma)
            self.v, self.plan = None, None
            if cell_j.use_linear(self.n_points):
                self.plan = cell_j.linear_plan(coordinates, sigma)
            else:
                # FP32 kernel, filled in place: N ~ 2.6e4 B97 points is ~2.7 GB.
                coordinates, sigma = coordinates.float(), sigma.float()
                self.v = coordinates.new_empty((len(sigma), len(sigma)))
                value, w = _kernel("value"), _inverse_omega2(cell_j)
                for i in range(0, len(sigma), cell_j.chunk):
                    rows = slice(i, i + cell_j.chunk)
                    self.v[rows] = value(coordinates[rows], coordinates, sigma[rows], sigma, w)
            self.chart, self.dual = self.chart.float(), self.dual.float()
            self.u = None if self.u is None else self.u.float()
        self.reference = reference

    def _apply(self, q):
        """V q for q [..., N] (V symmetric)."""
        if self.plan is not None:
            return self.plan.apply(q)
        return q @ self.v

    def _project(self, gamma, trace):
        q = self.dual * gamma
        if self.u is not None:
            q = q - (q.sum(-1, keepdim=True) - trace) * self.u
        return q

    def _adjoint(self, potential):
        """d E / d gamma for E = 1/2 q^T V q, and the coefficient of S in d E / d dP."""
        if self.u is None:
            return self.dual * potential, potential.new_zeros(potential.shape[:-1] + (1,))
        mean = (self.u * potential).sum(-1, keepdim=True)
        return self.dual * (potential - mean), mean

    def ao_rows(self, c):
        """Chart rows of diag(c) for c [..., nao] (ao charge mode)."""
        return c.to(self.chart) @ self.chart.square().mT

    def ao_chain(self, weights):
        """AO operator term through c(dP) for chart potentials ``weights`` [..., N] (ao charge mode)."""
        d = weights.to(self.chart) @ self.chart.square()
        g = (d.double() / self.s_diag)[..., :, None] * self.error
        return -0.5 * (g + g.mT)

    @torch.no_grad()
    def __call__(self, density):
        delta = (density - self.reference).to(self.chart)
        gamma = ((self.chart @ delta) * self.chart).sum(-1)
        if self.error is not None:
            gamma = gamma - self.ao_rows((delta.double() * self.error).sum(-1) / self.s_diag)
        trace = 0.0 if self.u is None else (self.overlap.to(delta) * delta).sum()
        q = self._project(gamma, trace)
        potential = self._apply(q)
        energy = 0.5 * (q * potential).sum().double()
        weights, s_coefficient = self._adjoint(potential)
        operator = self.chart.mT @ (weights[:, None] * self.chart)
        if self.u is not None:
            operator = operator + s_coefficient * self.overlap.to(delta)
        operator = 0.5 * (operator + operator.mT)
        if self.error is not None:
            operator = operator + self.ao_chain(weights).to(operator)
        return energy, operator

    def response_action(self, rows, c=None):
        """Hessian action on chart transition densities [..., N] (tr S dP = 0 for o-v transitions); ao charge mode:
        ``c`` [..., nao] = c(dP) of the transitions behind ``rows`` (the operator term is ao_chain(result))."""
        if self.error is not None:
            rows = rows - self.ao_rows(c)
        q = self._project(rows, 0.0)
        return self._adjoint(self._apply(q))[0]


class GaussianCellResponse:
    """TDA / CPHF J kernel of the Gaussian-cell Hartree (same form as JPointResponse on the chart)."""

    def __init__(self, cached, occupied, virtual):
        chart = cached.chart
        self.cached = cached
        self.phi_o = (chart @ occupied.to(chart)).detach()
        self.phi_v = (chart @ virtual.to(chart)).detach()
        self.occupied, self.virtual = occupied.detach().double(), virtual.detach().double()
        if cached.error is not None:
            self.error_v = cached.error @ self.virtual                   # E C_v

    def __call__(self, amplitude):
        rows = 2.0 * ((self.phi_o @ amplitude.to(self.phi_o)) * self.phi_v).sum(-1)
        cached = self.cached
        c = None
        if cached.error is not None:
            # transition dP = T + T^T, T = C_o X C_v^T: c_m = [dP E]_mm / s_m
            #   = [sum_a (C_o X)_ma (E C_v)_ma + sum_a (C_v)_ma (E C_o X)_ma] / s_m
            ox = self.occupied @ amplitude.double()
            c = ((ox * self.error_v).sum(-1) + (self.virtual * (cached.error @ ox)).sum(-1)) / cached.s_diag
        potential = cached.response_action(rows, c)
        out = self.phi_o.mT @ (potential[..., :, None] * self.phi_v)
        if cached.error is not None:
            out = out + (self.occupied.mT @ cached.ao_chain(potential) @ self.virtual).to(out)
        return out


class SumResponse:
    def __init__(self, *parts):
        self.parts = [x for x in parts if x is not None]

    def __call__(self, amplitude):
        out = self.parts[0](amplitude)
        for part in self.parts[1:]:
            out = out + part(amplitude).to(out)
        return out


def attach_from_args(model, args):
    """Rebuild the checkpoint's Gaussian-cell J (train_qm9_cs --j-cell-*) and, with --j-local, the
    GNN-free local correction in place of the ML-J readout."""
    if args.get("j_local") in (True, "True"):
        import json
        from scripts.qm9_local_j import LocalJ
        model.j = LocalJ(model, **json.loads(args.get("j_local_options") or "{}"))
    omega = args.get("j_cell_omega")
    if omega is None or omega == "None":
        # a joint run with component jgrid (train_qm9_cs.jgrid_energy) trains the learned J grid under the full-kernel
        # cell J on its own points with the AO charge correction; the runtime attaches that grid with MLES_J_GRID
        if "jgrid" in str(args.get("components", "")).split(","):
            model.j_cell = GaussianCellJ(0.0, 1.0, True, points="b97", charge="ao")
        return model
    no_neutralize = args.get("j_cell_no_neutralize", False) in (True, "True", "true", 1)
    model.j_cell = GaussianCellJ(float(omega), float(args.get("j_cell_width_scale", 1.0)), not no_neutralize,
                                 points=args.get("j_cell_points", "kchart"),
                                 linear_min_points=args.get("j_cell_linear_min_points"),
                                 charge=args.get("j_cell_charge") or None)
    return model
