#!/usr/bin/env python3
"""Scalable point-pair (Gaussian-cell) exchange of a deformation density on learned quadrature points.

  E[dP] = -(alpha / 4) sum_{p,q} w_p w_q G(x_p - x_q; s_p, s_q) rho_pq^2,
  rho_pq = Y+_p . Y+_q - Y-_p . Y-_q,

with low-rank point tables for dP = P - P0 = 2 C C^T - L0 L0^T: Y+ = sqrt(2) Phi C (occupied orbitals) and
Y- = Phi L0 (natural orbitals of the reference atoms), Phi the Gamma-point AO values.  G is the CP2K truncated Coulomb
between normalised Gaussian cells of widths s = width |w|^(1/3) (_g_truncated) at the
minimum-image separation (the kernel reach R_c + smearing stays below L/2: W64 and larger cells), times a C2 taper
that removes point pairs beyond ``pair_cutoff`` (rho^dP decays like the density matrix).  General cells: rounding in
the reduced basis (scripts/periodic_ao_exchange._min_image), exact while the pair cutoff is within the cell's
inscribed radius (checked); blocks and filters use the exact nearest image.

Execution (memory O(block x neighbourhood), time O(P x points within the cutoff x rank)):
* points are sorted once into k-d blocks of ``block`` points (contiguous slices);
* block pairs R <= C whose minimum-image sphere distance is below the cutoff; per row block one FP32 GEMM against the
  gathered column blocks gives rho, and one fused (torch.compile) elementwise kernel gives w_p w_q G;
* the backward recomputes each row block: dE/drho -> Y bars by GEMMs, geometry bars through the compiled kernel.

``point_exchange_action`` returns M Y+ (M = W (rho o G) W) from the same sweep; the SCF operator action is
(dE/dP) C = -(alpha/2) Phi^T (M Y+) / sqrt(2) (adaptively compressed exchange, ACE).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import torch

from scripts.periodic_ao_exchange import _min_image
from scripts.qm9_b97_tiled import _batch_ao, kd_tiles

__all__ = ["PairPlan", "build_pair_plan", "cholesky_orbitals", "LocalizedFactor", "occupied_operator", "exchange_options", "point_exchange_energy",
           "point_exchange_action", "point_exchange_action_multi", "point_exchange_roks",
           "PointExchangeROKS", "point_exchange_response", "point_table_adjoint", "point_tables"]


def _pivoted_cholesky(c_occ, tolerance):
    """(L, pivots, smallest pivot) of the host pivoted Cholesky of C C^T (LAPACK dpstrf)."""
    import scipy.linalg.lapack as lapack
    q = (c_occ @ c_occ.mT).double().cpu().numpy()
    factor, piv, rank, _ = lapack.dpstrf(q, tol=tolerance, lower=1)
    lower = torch.as_tensor(factor, device=c_occ.device).tril()[:, :rank]
    out = torch.zeros_like(lower)
    pivots = torch.as_tensor(piv - 1, device=c_occ.device)
    out[pivots] = lower
    return out.to(c_occ.dtype), pivots[:rank], float(lower.diagonal()[:rank].min())


def cholesky_orbitals(c_occ, tolerance=1e-10):
    """Localized occupied orbitals L with L L^T = C C^T (pivoted Cholesky of the projector, LAPACK dpstrf; Aquilante
    et al., J. Chem. Phys. 125, 174101 (2006)): 99% of each column sits on ~4-5 atoms in liquid water."""
    return _pivoted_cholesky(c_occ, tolerance)[0]


def _symmetric_orbitals(c_occ, pivots):
    """(L, smallest eigenvalue of Q[piv, piv]) with L = C M (M^T M)^-1/2, M = C[piv]^T: the pivot columns of the
    projector Q = C C^T, Q[:, piv] = C M, orthonormalized symmetrically (selected columns of the density matrix, SCDM;
    Damle, Lin & Ying, J. Chem. Theory Comput. 11, 1463 (2015)). Q[:, piv] chol(Q[piv, piv])^-T, the pivoted Cholesky
    factor of the same pivots, orthonormalizes them one after another in pivot order, which the greedy pivoting
    scatters over the cell: each column then carries small orthogonalization tails at the earlier pivots, far beyond
    its own density-matrix column. The symmetric form keeps every column next to its pivot."""
    m = c_occ[pivots].double().mT
    w, v = torch.linalg.eigh(m.mT @ m)
    if not bool(w[0] > 0):
        return None, float(w[0])
    return (c_occ.double() @ (m @ ((v * w.rsqrt()) @ v.mT))).to(c_occ.dtype), float(w[0])


class LocalizedFactor:
    """Localized occupied orbitals L with L L^T = C C^T, the pivots kept between calls (SCF cycles, MD steps).

    The first call, and any call whose pivoted block has lost conditioning, pivots C C^T on the host (LAPACK dpstrf,
    an O(nao^2 m) factorization after an nao^2 transfer). Every call then forms L on the GPU from those pivots at
    O(nao m^2) GEMM cost, Q[:, piv] = C C[piv]^T orthonormalized symmetrically (``symmetric``, _symmetric_orbitals) or
    in pivot order (Q[:, piv] chol(Q[piv, piv])^-T, cholesky_orbitals). For any pivots with a nonsingular Q[piv, piv],
    L L^T = C C^T, and L = C U with U orthogonal; the pivots and the orthonormalization set only how local the columns
    are, which the screening thresholds exploit. ``refresh``: re-pivot when the smallest pivot (Cholesky) or
    eigenvalue of Q[piv, piv] (symmetric) falls below this fraction of its value at the last host pivoting."""

    def __init__(self, tolerance=1e-10, refresh=0.25, symmetric=True):
        self.tolerance, self.refresh, self.symmetric = tolerance, refresh, symmetric
        self.pivots, self.floor, self.columns = None, None, None
        self.calls = self.factorizations = 0

    def _factor(self, c_occ):
        if self.symmetric:
            return _symmetric_orbitals(c_occ, self.pivots)
        cp = c_occ[self.pivots].double()
        low, info = torch.linalg.cholesky_ex(cp @ cp.mT)
        if int(info) != 0:
            return None, 0.0
        q_cols = c_occ.double() @ cp.mT
        return (torch.linalg.solve_triangular(low, q_cols.mT, upper=False).mT.to(c_occ.dtype),
                float(low.diagonal().min()))

    def __call__(self, c_occ):
        self.calls += 1
        if self.pivots is not None and c_occ.shape[1] == self.columns:
            out, floor = self._factor(c_occ)
            if out is not None and floor > self.refresh * self.floor:
                return out
        self.factorizations += 1
        out, self.pivots, self.floor = _pivoted_cholesky(c_occ, self.tolerance)
        self.columns = c_occ.shape[1]
        if self.symmetric:
            out, self.floor = _symmetric_orbitals(c_occ, self.pivots)
        return out

def occupied_operator(xi, c_occ, s):
    """Symmetric AO operator V with V C = xi on the occupied orbitals C (C^T S C = 1) and C_v^T V C_v = 0 on their
    S-orthogonal complement: V = xi (SC)^T + SC xi^T - SC (C^T xi) (SC)^T.

    Used for the deformation exchange K[P - P0] instead of ACE (xi (C^T xi)^-1 xi^T): K[dP] is indefinite on the
    occupied space, so C^T xi can be near singular and ACE then puts Hartree-sized garbage in the unoccupied block
    (orbital energies, preconditioners, aufbau); the occupied rows and columns, all that the energy gradient uses, are
    the same in both forms."""
    sc = s @ c_occ
    m = c_occ.mT @ xi
    m = 0.5 * (m + m.mT)
    v = xi @ sc.mT
    return v + v.mT - sc @ m @ sc.mT


_SQRT_PI = math.sqrt(math.pi)


@dataclass
class PairPlan:
    order: torch.Tensor        # [B * block] point index in block order (padding = P, a zero row)
    block: int
    blocks: int
    columns: list              # per row block R: column block ids C >= R (long, device)
    points: int
    lengths: torch.Tensor      # minimum-image metric (bohr): [3] box (orthorhombic) or [2, 3, 3] reduced lattice, inverse
    stats: dict
    point_columns: list = None  # per row block R: (sorted-point indices, pair factors, count of R's own points, which
                                # lead) of the column points within the pair cutoff of R's sphere (build_pair_plan
                                # point_filter); None: whole blocks


def build_pair_plan(coordinates, cell, *, block=1024, pair_cutoff=12.0, point_filter=True):
    """k-d blocks and block pairs within ``pair_cutoff`` (bohr) of a periodic cell (any lattice).

    ``point_filter``: of each near column block keep only the points within ``pair_cutoff`` + the row block's radius
    of its centre. Every dropped pair is farther apart than the cutoff (triangle inequality in the minimum-image
    metric), where the tapered kernel is exactly zero, so the result is unchanged; the pairs evaluated per row block
    then stop growing with the cell once it exceeds the cutoff sphere (and fall with smaller blocks), instead of
    covering whole block pairs out to the cutoff plus both block radii."""
    from model.periodic.periodic_lattice import (check_minimum_image, image_box, is_orthorhombic,
                                                           nearest_image)
    x = coordinates.detach().double()
    lattice = cell.detach().double()
    lengths = image_box(lattice, device=x.device)
    if not is_orthorhombic(lattice):
        check_minimum_image(lattice, pair_cutoff, "point-exchange pair cutoff")
    label, count = kd_tiles(x, block)
    order = torch.argsort(label, stable=True)
    sizes = torch.bincount(label, minlength=count)
    first = torch.cumsum(sizes, 0) - sizes
    rank = torch.arange(len(x), device=x.device) - first[label[order]]
    slots = torch.full((count, block), len(x), dtype=torch.long, device=x.device)
    slots[label[order], rank] = order
    # block spheres in a minimum-image frame around each block's first point (blocks may straddle the cell face)
    anchor = x[slots[:, 0]]
    rel = x - anchor[label]
    rel = nearest_image(rel, lattice)
    centre = anchor + torch.zeros(count, 3, dtype=x.dtype, device=x.device).index_add_(0, label, rel) / sizes[:, None]
    radius = torch.zeros(count, dtype=x.dtype, device=x.device).scatter_reduce(
        0, label, (rel - (centre - anchor)[label]).norm(dim=-1), "amax")
    d = nearest_image(centre[:, None] - centre[None], lattice)
    near = (d.norm(dim=-1) - radius[:, None] - radius[None]) < pair_cutoff
    near = torch.triu(near)
    columns = [torch.nonzero(near[r]).flatten() for r in range(count)]
    pairs = sum(int(c.numel()) for c in columns)
    stats = dict(points=len(x), blocks=count, block=block, block_pairs=pairs,
                 pair_fraction=pairs / (count * (count + 1) / 2), pair_cutoff_bohr=float(pair_cutoff),
                 block_radius_mean_bohr=float(radius.mean()))
    point_columns = None
    if point_filter:
        pad = torch.full((1, 3), float("nan"), dtype=x.dtype, device=x.device)        # padding rows: dropped
        xs = torch.cat([x, pad])[slots.reshape(-1)]
        offsets = torch.arange(block, device=x.device)
        reach = pair_cutoff + radius
        point_columns, kept = [], 0
        for r in range(count):
            cols = columns[r]
            idx = (cols[:, None] * block + offsets).reshape(-1)
            d = nearest_image(xs[idx] - centre[r], lattice)
            keep = d.norm(dim=-1) < reach[r]
            factor = torch.where(cols == r, 1.0, 2.0).repeat_interleave(block)
            # the row block itself is the first column block (cols ascend from r): its kept points lead
            point_columns.append((idx[keep], factor[keep], int(keep[:block].sum())))
            kept += int(keep.sum())
        stats.update(point_filter=True, column_points_mean=kept / count,
                     point_pair_fraction=kept * block / (len(x) * (len(x) + block) / 2))
    return PairPlan(slots.reshape(-1), block, count, columns, len(x), lengths, stats, point_columns)


def _g_truncated(r, k, rc):
    small = (k * r) < 1e-3
    rs = torch.where(small, torch.ones_like(r), r)
    value = (torch.special.erf(k * rs) + 0.5 * (torch.special.erf(k * (rc - rs)) - torch.special.erf(k * (rc + rs)))) / rs
    limit = (2.0 / _SQRT_PI) * k * (1.0 - torch.exp(-(k * rc).square()))
    return torch.where(small, limit, value)


def _wwg(x_r, x_c, w_r, w_c, lengths, width: float, rc: float, cutoff: float, taper: float):
    """w_p w_q G(|x_p - x_q|_min-image; s_p, s_q) taper(r): [n_r, n_c]."""
    d = x_r[:, None, :] - x_c[None, :, :]
    d = _min_image(d, lengths)
    r = d.square().sum(-1).clamp_min(1e-24).sqrt()
    s_r = width * w_r.abs().clamp_min(1e-18).pow(1.0 / 3.0)
    s_c = width * w_c.abs().clamp_min(1e-18).pow(1.0 / 3.0)
    k = (2.0 * (s_r[:, None].square() + s_c[None, :].square())).rsqrt()
    t = ((r - (cutoff - taper)) / taper).clamp(0.0, 1.0)
    cut = 1.0 - t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)
    return (w_r[:, None] * w_c[None, :]) * _g_truncated(r, k, rc) * cut


def _wwg_near(x_r, x_c, w_r, w_c, s2_r, s2_c, lengths, cutoff: float, taper: float):
    """_wwg from precomputed s^2 = (width |w|^(1/3))^2 with G = erf(k r) / r: the truncation terms of _g_truncated,
    0.5 (erf(k (rc - r)) - erf(k (rc + r))) and the exp(-(k rc)^2) of its r -> 0 limit, round to exactly zero in FP32
    when k (rc - cutoff) >= 4.5 for every pair (_near_field), and pairs beyond the cutoff carry a zero taper."""
    d = x_r[:, None, :] - x_c[None, :, :]
    d = _min_image(d, lengths)
    r = d.square().sum(-1).clamp_min(1e-24).sqrt()
    k = (2.0 * (s2_r[:, None] + s2_c[None, :])).rsqrt()
    small = (k * r) < 1e-3
    rs = torch.where(small, torch.ones_like(r), r)
    g = torch.where(small, (2.0 / _SQRT_PI) * k, torch.special.erf(k * rs) / rs)
    t = ((r - (cutoff - taper)) / taper).clamp(0.0, 1.0)
    cut = 1.0 - t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)
    return (w_r[:, None] * w_c[None, :]) * g * cut


def _wwg_m_near(x_r, x_c, w_r, w_c, s2_r, s2_c, rho, lengths, cutoff: float, taper: float):
    m = _wwg_near(x_r, x_c, w_r, w_c, s2_r, s2_c, lengths, cutoff, taper) * rho
    return m, (m * rho).sum(0)


def _roks_m_near(x_r, x_c, w_r, w_c, s2_r, s2_c, rho, yo_r, yo_c, lengths, cutoff: float, taper: float, oo: float):
    """_roks_m with the _wwg_near kernel."""
    g = _wwg_near(x_r, x_c, w_r, w_c, s2_r, s2_c, lengths, cutoff, taper)
    ea = yo_r[:, 0:1] * yo_c[None, :, 0]
    eb = yo_r[:, 1:2] * yo_c[None, :, 1]
    gc, ga, gb = g * rho, g * ea, g * eb
    cols = torch.stack([(gc * rho + 2.0 * gc * (ea + eb) + oo * (ga + gb) * (ea + eb)).sum(0), (gc * rho).sum(0),
                        (gc * rho + 2.0 * gc * ea + oo * ga * ea).sum(0), (gc * rho + 2.0 * gc * eb + oo * gb * eb).sum(0)])
    return 2.0 * gc + ga + gb, gc + oo * (ga - gb), gc + oo * (gb - ga), cols


def _wwg_vjp(x_r, x_c, w_r, w_c, h, lengths, width: float, rc: float, cutoff: float, taper: float):
    """Analytic VJP of _wwg for the cotangent h [n_r, n_c]: (bar x_r [n_r,3], bar x_c [n_c,3], bar w_r, bar w_c)."""
    d = x_r[:, None, :] - x_c[None, :, :]
    d = _min_image(d, lengths)
    r2 = d.square().sum(-1).clamp_min(1e-24)
    r = r2.sqrt()
    a_r, a_c = w_r.abs().clamp_min(1e-18), w_c.abs().clamp_min(1e-18)
    s_r, s_c = width * a_r.pow(1.0 / 3.0), width * a_c.pow(1.0 / 3.0)
    k = (2.0 * (s_r[:, None].square() + s_c[None, :].square())).rsqrt()
    c = 2.0 / _SQRT_PI
    small = (k * r) < 1e-3
    rs = torch.where(small, torch.ones_like(r), r)
    e0 = torch.exp(-(k * rs).square())
    em = torch.exp(-(k * (rc - rs)).square())
    ep = torch.exp(-(k * (rc + rs)).square())
    num = torch.special.erf(k * rs) + 0.5 * (torch.special.erf(k * (rc - rs)) - torch.special.erf(k * (rc + rs)))
    ec = torch.exp(-(k * rc).square())
    g = torch.where(small, c * k * (1.0 - ec), num / rs)
    dg_dr = torch.where(small, torch.zeros_like(r), (c * k * (e0 - 0.5 * em - 0.5 * ep)) / rs - num / (rs * rs))
    dg_dk = torch.where(small, c * (1.0 - ec) + c * k * 2.0 * k * rc * rc * ec,
                        c * (rs * e0 + 0.5 * (rc - rs) * em - 0.5 * (rc + rs) * ep) / rs)
    t = ((r - (cutoff - taper)) / taper).clamp(0.0, 1.0)
    inside = ((r - (cutoff - taper)) / taper > 0.0) & ((r - (cutoff - taper)) / taper < 1.0)
    cut = 1.0 - t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)
    dcut = torch.where(inside, -30.0 * t * t * (1.0 - t) * (1.0 - t) / taper, torch.zeros_like(t))
    ww = w_r[:, None] * w_c[None, :]
    hw = h * ww
    radial = hw * (dg_dr * cut + g * dcut) / r                     # dE/dr / r
    gx = radial[..., None] * d
    # k = (2 (s_r^2 + s_c^2))^-1/2: dk/ds = -2 k^3 s;  s = width |w|^(1/3): ds/dw = s / (3 w)
    dk = hw * cut * dg_dk * (-2.0 * k * k * k)
    safe_r = torch.where(w_r == 0, torch.ones_like(w_r), w_r)       # padding points (w = 0) carry hw = 0
    safe_c = torch.where(w_c == 0, torch.ones_like(w_c), w_c)
    gw_r = (h * w_c[None, :] * g * cut).sum(1) + (dk * s_r[:, None]).sum(1) * s_r / (3.0 * safe_r)
    gw_c = (h * w_r[:, None] * g * cut).sum(0) + (dk * s_c[None, :]).sum(0) * s_c / (3.0 * safe_c)
    return gx.sum(1), -gx.sum(0), gw_r, gw_c


def _wwg_m(x_r, x_c, w_r, w_c, rho, lengths, width: float, rc: float, cutoff: float, taper: float):
    """Fused M block m = w w G rho and its per-column energy partials sum_r m rho."""
    m = _wwg(x_r, x_c, w_r, w_c, lengths, width, rc, cutoff, taper) * rho
    return m, (m * rho).sum(0)


def _roks_m(x_r, x_c, w_r, w_c, rho, yo_r, yo_c, lengths, width: float, rc: float, cutoff: float, taper: float,
            oo: float):
    """Fused ROKS S1 blocks from the core deformation rho_c and the open orbitals yo = [y_a, y_b] (w_T = -1,
    w_M = 2): m_c = g (2 rho_c + e_a + e_b), m_a = g (rho_c + oo (e_a - e_b)), m_b = g (rho_c + oo (e_b - e_a)),
    e_x = y_x y_x^T, and the per-column energy partials sum_r g rho_s^2 of the channels [T alpha, T beta, M alpha,
    M beta].  oo = 0 drops the open-open products (e_x e_y; evaluated elsewhere at full range)."""
    g = _wwg(x_r, x_c, w_r, w_c, lengths, width, rc, cutoff, taper)
    ea = yo_r[:, 0:1] * yo_c[None, :, 0]
    eb = yo_r[:, 1:2] * yo_c[None, :, 1]
    gc, ga, gb = g * rho, g * ea, g * eb
    cols = torch.stack([(gc * rho + 2.0 * gc * (ea + eb) + oo * (ga + gb) * (ea + eb)).sum(0), (gc * rho).sum(0),
                        (gc * rho + 2.0 * gc * ea + oo * ga * ea).sum(0), (gc * rho + 2.0 * gc * eb + oo * gb * eb).sum(0)])
    return 2.0 * gc + ga + gb, gc + oo * (ga - gb), gc + oo * (gb - ga), cols


def _roks_vjp(x_r, x_c, w_r, w_c, rho, yo_r, yo_c, f, lengths, width: float, rc: float, cutoff: float,
              taper: float, oo: float):
    """Backward blocks of sum_(det,s) w sum f g rho_s^2: the kernel VJP for the cotangent
    f sum w rho_s^2 = f (2 rho_c^2 + 2 rho_c (e_a + e_b) + oo (e_a - e_b)^2) and f m_c, f m_a, f m_b (see _roks_m)."""
    ea = yo_r[:, 0:1] * yo_c[None, :, 0]
    eb = yo_r[:, 1:2] * yo_c[None, :, 1]
    h = f * (2.0 * rho * (rho + ea + eb) + oo * (ea - eb).square())
    gxr, gxc, gwr, gwc = _wwg_vjp(x_r, x_c, w_r, w_c, h, lengths, width, rc, cutoff, taper)
    fg = f * _wwg(x_r, x_c, w_r, w_c, lengths, width, rc, cutoff, taper)
    return (gxr, gxc, gwr, gwc, fg * (2.0 * rho + ea + eb), fg * (rho + oo * (ea - eb)),
            fg * (rho + oo * (eb - ea)))


_COMPILED = {}


def _kernel(name="wwg"):
    fn = {"wwg": _wwg, "vjp": _wwg_vjp, "m": _wwg_m, "roks": _roks_m, "roks_vjp": _roks_vjp, "m_near": _wwg_m_near,
          "roks_near": _roks_m_near}[name]
    if os.environ.get("MLES_PX_COMPILE", "1") == "0":
        return fn
    if name not in _COMPILED:
        _COMPILED[name] = torch.compile(fn, dynamic=True)
    return _COMPILED[name]


def exchange_options(*, alpha=0.4, rc_bohr=6.0 / 0.529177210903, width=0.25, pair_cutoff=12.0, taper=1.0,
                     dtype=torch.float32, reference_threshold=0.0, tf32_action=False, plus_threshold=0.0):
    """``reference_threshold`` / ``plus_threshold``: per row block keep only the Y- / Y+ columns exceeding it there
    (Y+ must then be built from localized occupied orbitals, scripts.periodic_point_exchange.cholesky_orbitals);
    ``tf32_action``: TF32 tensor cores for the operator action (M Y+), never for the cancelling rho GEMM."""
    return dict(alpha=float(alpha), rc=float(rc_bohr), width=float(width), cutoff=float(pair_cutoff),
                taper=float(taper), dtype=dtype, reference_threshold=float(reference_threshold),
                tf32_action=bool(tf32_action), plus_threshold=float(plus_threshold))


def _sorted(t, plan, dtype):
    pad = torch.cat([t.detach().to(dtype), t.new_zeros((1,) + t.shape[1:], dtype=dtype)])
    return pad[plan.order]


def _column_index(plan, r):
    """Sorted-point indices of row block r's column blocks, their pair factors (2 off the diagonal block), and the
    equivalent slice when the column blocks are consecutive (small cells: every block pair is near), so column
    operands are views instead of gathers."""
    if plan.point_columns is not None:
        idx, factor = plan.point_columns[r][:2]
        return idx, factor, None
    cols = plan.columns[r]
    idx = (cols[:, None] * plan.block + torch.arange(plan.block, device=cols.device)).reshape(-1)
    factor = torch.where(cols == r, 1.0, 2.0).repeat_interleave(plan.block)
    key = ("slice", r)
    cache = plan.__dict__.setdefault("_slices", {}) if hasattr(plan, "__dict__") else {}
    if key not in cache:
        c = cols.cpu()
        cache[key] = slice(int(c[0]) * plan.block, (int(c[-1]) + 1) * plan.block) \
            if len(c) and bool((c[1:] - c[:-1] == 1).all()) else None
    return idx, factor, cache[key]


def _take(t, idx, sl):
    return t[sl] if sl is not None else t[idx]


def _take_cols(t, idx, sl, cols):
    """t[idx][:, cols] as one gather of the selected columns (cols None: all of them)."""
    if cols is None:
        return _take(t, idx, sl)
    return t[sl].index_select(1, cols) if sl is not None else t[idx[:, None], cols]


def _add_cols(b, idx, cols, values):
    """b[idx, cols] += values (cols None: all columns), as one atomic add into the flattened table: no full-width
    zero-padded rows."""
    if cols is None:
        b.index_add_(0, idx, values)
    else:
        b.view(-1).index_add_(0, (idx[:, None] * b.shape[1] + cols).reshape(-1), values.reshape(-1))


def _rho(yp, ym, rows, idx, select=None, select_plus=None, sl=None):
    """rho block; ``select`` / ``select_plus`` restrict the reference / occupied (localized) columns to those
    significant on the row block."""
    if select_plus is None:
        rho = yp[rows] @ _take(yp, idx, sl).mT
    else:
        rho = yp[rows][:, select_plus] @ _take_cols(yp, idx, sl, select_plus).mT
    if ym is not None:
        if select is None:
            rho = rho - ym[rows] @ _take(ym, idx, sl).mT
        else:
            rho = rho - ym[rows][:, select] @ _take_cols(ym, idx, sl, select).mT
    return rho


def _reference_selection(ms, plan, threshold):
    """Per row block: indices of the reference (Y-) columns with |Y-| > threshold somewhere in the block."""
    if ms is None or threshold <= 0:
        return [None] * plan.blocks
    peak = ms.reshape(plan.blocks, plan.block, -1).abs().amax(1) > threshold        # [blocks, n-]
    return [torch.nonzero(row).flatten() for row in peak]


class _TF32:
    """Context: TF32 tensor-core GEMMs (operator actions only; never the cancelling rho GEMM)."""

    def __init__(self, enabled=True):
        self.enabled = enabled

    def __enter__(self):
        if self.enabled:
            self.saved = torch.backends.cuda.matmul.fp32_precision
            torch.backends.cuda.matmul.fp32_precision = "tf32"

    def __exit__(self, *exc):
        if self.enabled:
            torch.backends.cuda.matmul.fp32_precision = self.saved


def _diagonal_count(plan, r):
    """Leading column points of row block r that are its own (pair factor 1); the rest are off-diagonal (factor 2)."""
    return plan.point_columns[r][2] if plan.point_columns is not None else plan.block


def _near_field(w, o):
    """True when _wwg_near equals _wwg in FP32 for every pair within the cutoff: k (rc - cutoff) >= 4.5 at the
    smallest k = 1 / (2 width max|w|^(1/3))."""
    s_max = o["width"] * float(w.detach().abs().max()) ** (1.0 / 3.0)
    return s_max == 0.0 or (o["rc"] - o["cutoff"]) / (2.0 * s_max) >= 4.5


_SUB = 64                    # sub-block of the column-side significance test (divides the pair-plan block)


def _subblock_incidence(plan):
    """[blocks, points / _SUB] bool: the _SUB-point sub-blocks holding row block r's column points (cached on the
    plan, which is fixed per geometry)."""
    cache = plan.__dict__.setdefault("_incidence", {})
    if _SUB not in cache:
        rows = [torch.full_like(_column_index(plan, r)[0], r) for r in range(plan.blocks)]
        cols = [_column_index(plan, r)[0] // _SUB for r in range(plan.blocks)]
        inc = torch.zeros(plan.blocks, plan.order.numel() // _SUB, dtype=torch.bool, device=plan.order.device)
        inc[torch.cat(rows), torch.cat(cols)] = True
        cache[_SUB] = inc
    return cache[_SUB]


class _JointRows:
    """Screened row-block operands of one sweep. T = [Y+ | Y-] in block order; per row block R one gather of its
    column points' T columns [Y- ref | Y+ own | Y+ extra] (ref / own: the Y- / Y+ columns above their thresholds on
    R, extra: Y+ columns above it only on R's column blocks, which the action on R's rows needs), so that
    rho = [-Y-_R ref | Y+_R own] [Y-_C ref | Y+_C own]^T is one GEMM and M Y+ reuses the gather. The column lists of
    all row blocks come from one nonzero (no per-row host syncs)."""

    def __init__(self, yp, ym, plan, o):
        dt, dev = o["dtype"], yp.device
        self.n_plus = n_plus = yp.shape[1]
        n_minus = ym.shape[1]
        t = torch.empty(plan.order.numel(), n_plus + n_minus, dtype=dt, device=dev)
        t[:, :n_plus] = _sorted(yp, plan, dt)
        t[:, n_plus:] = _sorted(ym, plan, dt)
        self.t = t
        peak = t.reshape(plan.blocks, plan.block, -1).abs().amax(1)
        own = peak[:, :n_plus] > o["plus_threshold"]
        # Y+ columns above the threshold on the column points a row block actually pairs with, through 64-point
        # sub-blocks (an exact superset; whole column blocks reach 12 A, past the filtered points)
        sub = (t[:, :n_plus].reshape(-1, _SUB, n_plus).abs().amax(1) > o["plus_threshold"]).to(dt)
        extra = ((_subblock_incidence(plan).to(dt) @ sub) > 0) & ~own
        mask = torch.zeros(plan.blocks, 3, max(n_plus, n_minus), dtype=torch.bool, device=dev)
        mask[:, 0, :n_minus] = peak[:, n_plus:] > o["reference_threshold"]
        mask[:, 1, :n_plus] = own
        mask[:, 2, :n_plus] = extra
        nz = torch.nonzero(mask)                                         # (block, kind, column), lexicographic
        self.cols = nz[:, 2] + torch.where(nz[:, 1] == 0, n_plus, 0)
        flat = mask.sum(-1).reshape(-1).cpu()
        self.counts = flat.reshape(plan.blocks, 3).tolist()
        self.starts = (flat.cumsum(0) - flat).reshape(plan.blocks, 3)[:, 0].tolist()
        mean = flat.reshape(plan.blocks, 3).double().mean(0).tolist()
        plan.stats["joint_columns"] = dict(reference=mean[0], own=mean[1], extra=mean[2])

    def operands(self, r, rows, idx, sl):
        """(row operand [-Y-_R ref | Y+_R own], column gather [Y-_C ref | Y+_C own | Y+_C extra], (n_ref, n_own,
        n_extra), their T columns)."""
        n_ref, n_own, n_extra = self.counts[r]
        cols = self.cols[self.starts[r]:self.starts[r] + n_ref + n_own + n_extra]
        a = self.t[rows].index_select(1, cols[:n_ref + n_own])
        a[:, :n_ref].neg_()
        g = self.t[sl].index_select(1, cols) if sl is not None else self.t[idx[:, None], cols]
        return a, g, (n_ref, n_own, n_extra), cols


def _pair_inputs(x, w, plan, o):
    """Sorted points and weights, and the near-field kernel's s^2 when it applies (else None)."""
    dt = o["dtype"]
    xs, ws = _sorted(x, plan, dt), _sorted(w, plan, dt)
    s2 = (o["width"] * ws.abs().clamp_min(1e-18).pow(1.0 / 3.0)).square() if _near_field(w, o) else None
    return xs, ws, s2


def _sweep_screened(x, w, yp, ym, plan, o, want_action):
    """_sweep with both thresholds set (the runtime): _JointRows operands, the near-field kernel when exact."""
    dt = o["dtype"]
    jr = _JointRows(yp, ym, plan, o)
    xs, ws, s2 = _pair_inputs(x, w, plan, o)
    lengths = plan.lengths.to(dt)
    kernel = _kernel("m_near" if s2 is not None else "m")
    energy = torch.zeros((), dtype=torch.float64, device=x.device)
    action = torch.zeros(plan.order.numel(), jr.n_plus, dtype=dt, device=x.device) if want_action else None
    for r in range(plan.blocks):
        rows = slice(r * plan.block, (r + 1) * plan.block)
        idx, factor, sl = _column_index(plan, r)
        a, g, (n_ref, n_own, _), cols = jr.operands(r, rows, idx, sl)
        rho = a @ g[:, :n_ref + n_own].mT
        if s2 is not None:
            m, col = kernel(xs[rows], _take(xs, idx, sl), ws[rows], _take(ws, idx, sl), s2[rows], _take(s2, idx, sl),
                            rho, lengths, o["cutoff"], o["taper"])
        else:
            m, col = kernel(xs[rows], _take(xs, idx, sl), ws[rows], _take(ws, idx, sl), rho, lengths, o["width"],
                            o["rc"], o["cutoff"], o["taper"])
        energy = energy - 0.25 * o["alpha"] * (col * factor.to(dt)).double().sum()
        if want_action:
            # rows: own and extra columns of every column point; columns: off-diagonal points, own columns only
            with _TF32(o.get("tf32_action", False)):
                action[rows, cols[n_ref:]] += m @ g[:, n_ref:]
                nd = _diagonal_count(plan, r)
                if nd < len(factor):
                    _add_cols(action, idx[nd:], cols[n_ref:n_ref + n_own], m[:, nd:].mT @ a[:, n_ref:])
    if want_action:
        out = torch.zeros(plan.points + 1, jr.n_plus, dtype=dt, device=x.device)
        out.index_add_(0, plan.order, action)
        return energy, out[:plan.points]
    return energy, None


def _sweep(x, w, yp, ym, plan, o, want_action=False):
    dt = o["dtype"]
    if ym is not None and o.get("plus_threshold", 0.0) > 0 and o.get("reference_threshold", 0.0) > 0:
        return _sweep_screened(x, w, yp, ym, plan, o, want_action)
    xs, ws, ys = _sorted(x, plan, dt), _sorted(w, plan, dt), _sorted(yp, plan, dt)
    ms = _sorted(ym, plan, dt) if ym is not None else None
    lengths = plan.lengths.to(dt)
    kernel = _kernel("m")
    select = _reference_selection(ms, plan, o.get("reference_threshold", 0.0))
    select_plus = _reference_selection(ys, plan, o.get("plus_threshold", 0.0))
    # localized occupied columns significant on each block: the action of row block R needs those of its column
    # neighbourhood (union over C), the column side those of R
    peak_plus = (ys.reshape(plan.blocks, plan.block, -1).abs().amax(1) > o["plus_threshold"]) \
        if want_action and o.get("plus_threshold", 0.0) > 0 else None
    energy = torch.zeros((), dtype=torch.float64, device=x.device)
    action = torch.zeros_like(ys) if want_action else None
    for r in range(plan.blocks):
        rows = slice(r * plan.block, (r + 1) * plan.block)
        idx, factor, sl = _column_index(plan, r)
        rho = _rho(ys, ms, rows, idx, select[r], select_plus[r], sl=sl)
        m, col = kernel(xs[rows], _take(xs, idx, sl), ws[rows], _take(ws, idx, sl), rho, lengths, o["width"], o["rc"], o["cutoff"],
                        o["taper"])                                    # M block (one order)
        energy = energy - 0.25 * o["alpha"] * (col * factor.to(dt)).double().sum()
        if want_action:
            # rows: every column block (the diagonal block holds both orders); columns: off-diagonal blocks only
            with _TF32(o.get("tf32_action", False)):
                off = factor > 1.5
                if peak_plus is None:
                    action[rows] += m @ _take(ys, idx, sl)
                    if bool(off.any()):
                        action.index_add_(0, idx[off], m[:, off].mT @ ys[rows])
                else:
                    near = torch.nonzero(peak_plus[plan.columns[r]].any(0)).flatten()
                    action[rows, near] += m @ _take_cols(ys, idx, sl, near)
                    own = select_plus[r]
                    if bool(off.any()):
                        _add_cols(action, idx[off], own, m[:, off].mT @ ys[rows][:, own])
    if want_action:
        out = torch.zeros(plan.points + 1, ys.shape[1], dtype=dt, device=x.device)
        out.index_add_(0, plan.order, action)
        return energy, out[:plan.points]
    return energy, None


@torch.no_grad()
def point_exchange_action_multi(x, w, y_plus_list, y_minus, plan, o):
    """Energies and actions M_k Y+_k of several deformation densities rho_k = Y+_k Y+_k^T - Y- Y-^T sharing the
    points, weights and Y- (spin densities of ROKS determinants): the kernel w w G, the gathers and Y- Y-^T are
    computed once per block."""
    dt = o["dtype"]
    xs, ws = _sorted(x, plan, dt), _sorted(w, plan, dt)
    ms = _sorted(y_minus, plan, dt)
    ys_list = [_sorted(y, plan, dt) for y in y_plus_list]
    lengths = plan.lengths.to(dt)
    kernel = _kernel()
    select = _reference_selection(ms, plan, o.get("reference_threshold", 0.0))
    thr = o.get("plus_threshold", 0.0)
    selects = [_reference_selection(ys, plan, thr) for ys in ys_list]
    peaks = [(ys.reshape(plan.blocks, plan.block, -1).abs().amax(1) > thr) if thr > 0 else None for ys in ys_list]
    energies = [torch.zeros((), dtype=torch.float64, device=x.device) for _ in ys_list]
    actions = [torch.zeros_like(ys) for ys in ys_list]
    for r in range(plan.blocks):
        rows = slice(r * plan.block, (r + 1) * plan.block)
        idx, factor, sl = _column_index(plan, r)
        g = kernel(xs[rows], _take(xs, idx, sl), ws[rows], _take(ws, idx, sl), lengths, o["width"], o["rc"], o["cutoff"], o["taper"])
        sel = select[r]
        rho0 = ms[rows][:, sel] @ _take_cols(ms, idx, sl, sel).mT if sel is not None else ms[rows] @ _take(ms, idx, sl).mT
        off = factor > 1.5
        f = factor.to(dt)
        for k, ys in enumerate(ys_list):
            sp = selects[k][r]
            rho = (ys[rows][:, sp] @ _take_cols(ys, idx, sl, sp).mT if sp is not None else ys[rows] @ _take(ys, idx, sl).mT) - rho0
            m = g * rho
            energies[k] = energies[k] - 0.25 * o["alpha"] * ((m * rho).sum(0) * f).double().sum()
            with _TF32(o.get("tf32_action", False)):
                if peaks[k] is None:
                    actions[k][rows] += m @ _take(ys, idx, sl)
                    if bool(off.any()):
                        actions[k].index_add_(0, idx[off], m[:, off].mT @ ys[rows])
                else:
                    near = torch.nonzero(peaks[k][plan.columns[r]].any(0)).flatten()
                    actions[k][rows, near] += m @ _take_cols(ys, idx, sl, near)
                    if bool(off.any()):
                        _add_cols(actions[k], idx[off], sp, m[:, off].mT @ ys[rows][:, sp])
    outs = []
    for act, ys in zip(actions, ys_list):
        out = torch.zeros(plan.points + 1, ys.shape[1], dtype=dt, device=x.device)
        out.index_add_(0, plan.order, act)
        outs.append(out[:plan.points])
    return energies, outs


@torch.no_grad()
def point_exchange_roks(x, w, y_core, y_open, y_minus, plan, o):
    """ROKS S1 deformation exchange on shared points from one (localized) core Y_c [P, n_c] and the open orbitals
    Y_o = [y_a, y_b] [P, 2]; channel densities rho_Ta = rho_c + e_a + e_b, rho_Tb = rho_c, rho_Ma = rho_c + e_a,
    rho_Mb = rho_c + e_b with rho_c = Y_c Y_c^T - Y- Y-^T.  Returns the channel energies [Ta, Tb, Ma, Mb] and the
    weighted actions of the S1 gradient: sum_(det,s) w M_s Y_c [P, n_c] and [(w_T M_Ta + w_M M_Ma) y_a,
    (w_T M_Ta + w_M M_Mb) y_b] [P, 2] -- one core density GEMM and one action GEMM per block instead of four each
    (point_exchange_action_multi).  options["open_open"] = 0 leaves out the open-open products e_x e_y (energies and
    the open actions), which the 8-bohr point-pair cutoff truncates for a diffuse electron orbital."""
    dt = o["dtype"]
    if o.get("plus_threshold", 0.0) > 0 and o.get("reference_threshold", 0.0) > 0:
        return _roks_screened(x, w, y_core, y_open, y_minus, plan, o)
    xs, ws = _sorted(x, plan, dt), _sorted(w, plan, dt)
    ms, ys, yo = _sorted(y_minus, plan, dt), _sorted(y_core, plan, dt), _sorted(y_open, plan, dt)
    lengths = plan.lengths.to(dt)
    kernel = _kernel("roks")
    select = _reference_selection(ms, plan, o.get("reference_threshold", 0.0))
    thr = o.get("plus_threshold", 0.0)
    select_plus = _reference_selection(ys, plan, thr)
    peak = (ys.reshape(plan.blocks, plan.block, -1).abs().amax(1) > thr) if thr > 0 else None
    energy = torch.zeros(4, dtype=torch.float64, device=x.device)
    act_c, act_o = torch.zeros_like(ys), torch.zeros_like(yo)
    for r in range(plan.blocks):
        rows = slice(r * plan.block, (r + 1) * plan.block)
        idx, factor, sl = _column_index(plan, r)
        rho = _rho(ys, ms, rows, idx, select[r], select_plus[r], sl=sl)
        m_c, m_a, m_b, cols = kernel(xs[rows], _take(xs, idx, sl), ws[rows], _take(ws, idx, sl), rho, yo[rows], _take(yo, idx, sl), lengths,
                                     o["width"], o["rc"], o["cutoff"], o["taper"], float(o.get("open_open", 1.0)))
        energy = energy - 0.25 * o["alpha"] * (cols * factor.to(dt)).double().sum(1)
        off = factor > 1.5
        with _TF32(o.get("tf32_action", False)):
            if peak is None:
                act_c[rows] += m_c @ _take(ys, idx, sl)
            else:
                near = torch.nonzero(peak[plan.columns[r]].any(0)).flatten()
                act_c[rows, near] += m_c @ _take_cols(ys, idx, sl, near)
            act_o[rows, 0] += m_a @ yo[idx, 0]
            act_o[rows, 1] += m_b @ yo[idx, 1]
            if bool(off.any()):
                if peak is None:
                    act_c.index_add_(0, idx[off], m_c[:, off].mT @ ys[rows])
                else:
                    own = select_plus[r]
                    _add_cols(act_c, idx[off], own, m_c[:, off].mT @ ys[rows][:, own])
                act_o.index_add_(0, idx[off], torch.stack([m_a[:, off].mT @ yo[rows, 0],
                                                           m_b[:, off].mT @ yo[rows, 1]], 1))
    outs = []
    for act in (act_c, act_o):
        out = torch.zeros(plan.points + 1, act.shape[1], dtype=dt, device=x.device)
        out.index_add_(0, plan.order, act)
        outs.append(out[:plan.points])
    return energy, outs[0], outs[1]


def _roks_screened(x, w, y_core, y_open, y_minus, plan, o):
    """point_exchange_roks with both thresholds set (the runtime): _JointRows operands for the core density, the
    near-field kernel when exact."""
    dt = o["dtype"]
    jr = _JointRows(y_core, y_minus, plan, o)
    xs, ws, s2 = _pair_inputs(x, w, plan, o)
    yo = _sorted(y_open, plan, dt)
    lengths = plan.lengths.to(dt)
    kernel = _kernel("roks_near" if s2 is not None else "roks")
    oo = float(o.get("open_open", 1.0))
    energy = torch.zeros(4, dtype=torch.float64, device=x.device)
    act_c = torch.zeros(plan.order.numel(), jr.n_plus, dtype=dt, device=x.device)
    act_o = torch.zeros_like(yo)
    for r in range(plan.blocks):
        rows = slice(r * plan.block, (r + 1) * plan.block)
        idx, factor, sl = _column_index(plan, r)
        a, g, (n_ref, n_own, _), cols = jr.operands(r, rows, idx, sl)
        rho = a @ g[:, :n_ref + n_own].mT
        yo_c = _take(yo, idx, sl)
        if s2 is not None:
            m_c, m_a, m_b, ecols = kernel(xs[rows], _take(xs, idx, sl), ws[rows], _take(ws, idx, sl), s2[rows],
                                          _take(s2, idx, sl), rho, yo[rows], yo_c, lengths, o["cutoff"], o["taper"], oo)
        else:
            m_c, m_a, m_b, ecols = kernel(xs[rows], _take(xs, idx, sl), ws[rows], _take(ws, idx, sl), rho, yo[rows],
                                          yo_c, lengths, o["width"], o["rc"], o["cutoff"], o["taper"], oo)
        energy = energy - 0.25 * o["alpha"] * (ecols * factor.to(dt)).double().sum(1)
        nd = _diagonal_count(plan, r)
        with _TF32(o.get("tf32_action", False)):
            act_c[rows, cols[n_ref:]] += m_c @ g[:, n_ref:]
            act_o[rows, 0] += m_a @ yo_c[:, 0]
            act_o[rows, 1] += m_b @ yo_c[:, 1]
            if nd < len(factor):
                _add_cols(act_c, idx[nd:], cols[n_ref:n_ref + n_own], m_c[:, nd:].mT @ a[:, n_ref:])
                act_o.index_add_(0, idx[nd:], torch.stack([m_a[:, nd:].mT @ yo[rows, 0],
                                                           m_b[:, nd:].mT @ yo[rows, 1]], 1))
    outs = []
    for act in (act_c, act_o):
        out = torch.zeros(plan.points + 1, act.shape[1], dtype=dt, device=x.device)
        out.index_add_(0, plan.order, act)
        outs.append(out[:plan.points])
    return energy, outs[0], outs[1]


@torch.no_grad()
def point_exchange_response(x, w, y_plus, y_minus, y_occ, y_targets, plan, o):
    """Closed-shell linear-response sweep (CPKS Hessian-vector products) on shared points.

    Ground state rho = Y+ Y+^T - Y- Y-^T (the deformation density matrix on the points, as point_exchange_action);
    for every trial k with B_k = C_v kappa_k (point values Y_k = Phi B_k [P, n]):
      ground-state action on the trial orbitals      A_k = (g o rho) Y_k             -> K[dP] B_k,
      response action on the occupied orbitals       R_k = (g o drho_k) Y_occ,  drho_k = 2 (Y_k Y_occ^T + Y_occ Y_k^T)
                                                                                    -> K[delta P_k] C_occ,
    (g = w w G).  Returns ([A_k], [R_k]) [P, n] each; AO operators follow from point_table_adjoint."""
    dt = o["dtype"]
    xs, ws = _sorted(x, plan, dt), _sorted(w, plan, dt)
    ys, ms, yo = _sorted(y_plus, plan, dt), _sorted(y_minus, plan, dt), _sorted(y_occ, plan, dt)
    yk = [_sorted(t, plan, dt) for t in y_targets]
    lengths = plan.lengths.to(dt)
    kernel = _kernel()
    select = _reference_selection(ms, plan, o.get("reference_threshold", 0.0))
    select_plus = _reference_selection(ys, plan, o.get("plus_threshold", 0.0))
    act_a = [torch.zeros_like(t) for t in yk]
    act_r = [torch.zeros_like(yo) for _ in yk]
    for r in range(plan.blocks):
        rows = slice(r * plan.block, (r + 1) * plan.block)
        idx, factor, sl = _column_index(plan, r)
        off = factor > 1.5
        g = kernel(xs[rows], _take(xs, idx, sl), ws[rows], _take(ws, idx, sl), lengths, o["width"], o["rc"], o["cutoff"], o["taper"])
        m = g * _rho(ys, ms, rows, idx, select[r], select_plus[r], sl=sl)
        for k, t in enumerate(yk):
            act_a[k][rows] += m @ _take(t, idx, sl)
            drho = 2.0 * (t[rows] @ _take(yo, idx, sl).mT + yo[rows] @ _take(t, idx, sl).mT)
            mk = g * drho
            act_r[k][rows] += mk @ _take(yo, idx, sl)
            if bool(off.any()):
                act_a[k].index_add_(0, idx[off], m[:, off].mT @ t[rows])
                act_r[k].index_add_(0, idx[off], mk[:, off].mT @ yo[rows])
            del drho, mk
        del g, m
    def unsort(a):
        out = torch.zeros(plan.points + 1, a.shape[1], dtype=dt, device=x.device)
        out.index_add_(0, plan.order, a)
        return out[:plan.points]
    return [unsort(a) for a in act_a], [unsort(a) for a in act_r]


class PointExchangeROKS(torch.autograd.Function):
    """sum_(det,s) w E_s of the ROKS channels (point_exchange_roks) at known value, differentiable in coordinates,
    weights, Y_c, Y_o and Y- by one backward sweep (force pass)."""

    @staticmethod
    def forward(ctx, coordinates, weights, y_core, y_open, y_minus, plan, options, value):
        ctx.save_for_backward(coordinates, weights, y_core, y_open, y_minus)
        ctx.plan, ctx.options = plan, options
        return torch.as_tensor(float(value), dtype=torch.float64, device=coordinates.device)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, w, yc, yop, ym = ctx.saved_tensors
        plan, o = ctx.plan, ctx.options
        dt = o["dtype"]
        xs, ws, ys, yo, ms = (_sorted(t, plan, dt) for t in (x, w, yc, yop, ym))
        lengths = plan.lengths.to(dt)
        vjp = _kernel("roks_vjp")
        select = _reference_selection(ms, plan, o.get("reference_threshold", 0.0))
        select_plus = _reference_selection(ys, plan, o.get("plus_threshold", 0.0))
        bx, bw, byc, byo, bym = (torch.zeros_like(t) for t in (xs, ws, ys, yo, ms))
        scale = float(grad) * o["alpha"]
        for r in range(plan.blocks):
            rows = slice(r * plan.block, (r + 1) * plan.block)
            idx, factor, sl = _column_index(plan, r)
            rho = _rho(ys, ms, rows, idx, select[r], select_plus[r], sl=sl)
            gxr, gxc, gwr, gwc, d_c, d_a, d_b = vjp(xs[rows], _take(xs, idx, sl), ws[rows], _take(ws, idx, sl), rho, yo[rows], _take(yo, idx, sl),
                                                    factor.to(dt), lengths, o["width"], o["rc"], o["cutoff"],
                                                    o["taper"], float(o.get("open_open", 1.0)))
            bx[rows] += -0.25 * scale * gxr
            bx.index_add_(0, idx, -0.25 * scale * gxc)
            bw[rows] += -0.25 * scale * gwr
            bw.index_add_(0, idx, -0.25 * scale * gwc)
            d_c = (-0.5 * scale) * d_c                                    # dE/drho_c
            sp, sel = select_plus[r], select[r]
            for b, y, cols, sign in ((byc, ys, sp, 1.0), (bym, ms, sel, -1.0)):
                if cols is None:
                    b[rows] += sign * (d_c @ _take(y, idx, sl))
                    b.index_add_(0, idx, sign * (d_c.mT @ y[rows]))
                else:
                    b[rows, cols] += sign * (d_c @ _take_cols(y, idx, sl, cols))
                    _add_cols(b, idx, cols, sign * (d_c.mT @ y[rows][:, cols]))
            for k, d in ((0, d_a), (1, d_b)):                             # e_x = y_x y_x^T
                d = (-0.5 * scale) * d
                byo[rows, k] += d @ yo[idx, k]
                byo[:, k].index_add_(0, idx, d.mT @ yo[rows, k])
            del rho, d_c, d_a, d_b

        def unsort(b, like):
            out = torch.zeros((plan.points + 1,) + b.shape[1:], dtype=torch.float64, device=b.device)
            out.index_add_(0, plan.order, b.double())
            return out[:plan.points].to(like.dtype)
        return unsort(bx, x), unsort(bw, w), unsort(byc, yc), unsort(byo, yop), unsort(bym, ym), None, None, None


class PointExchange(torch.autograd.Function):
    """E[dP] differentiable in coordinates [P,3], weights [P], Y+ [P,r+] and Y- [P,r-] (row-block recomputation)."""

    @staticmethod
    def forward(ctx, coordinates, weights, y_plus, y_minus, plan, options, value=None):
        ctx.save_for_backward(coordinates, weights, y_plus, y_minus)
        ctx.plan, ctx.options = plan, options
        if value is not None:          # energy already known (force pass after the SCF): skip the forward sweep
            return torch.as_tensor(float(value), dtype=torch.float64, device=coordinates.device)
        with torch.no_grad():
            return _sweep(coordinates, weights, y_plus, y_minus, plan, options)[0]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, w, yp, ym = ctx.saved_tensors
        plan, o = ctx.plan, ctx.options
        dt = o["dtype"]
        xs, ws, ys = _sorted(x, plan, dt), _sorted(w, plan, dt), _sorted(yp, plan, dt)
        ms = _sorted(ym, plan, dt) if ym is not None else None
        lengths = plan.lengths.to(dt)
        kernel, vjp = _kernel(), _kernel("vjp")
        select = _reference_selection(ms, plan, o.get("reference_threshold", 0.0))
        select_plus = _reference_selection(ys, plan, o.get("plus_threshold", 0.0))
        bx, bw, byp = torch.zeros_like(xs), torch.zeros_like(ws), torch.zeros_like(ys)
        bym = torch.zeros_like(ms) if ms is not None else None
        scale = float(grad) * o["alpha"]
        for r in range(plan.blocks):
            rows = slice(r * plan.block, (r + 1) * plan.block)
            idx, factor, sl = _column_index(plan, r)
            factor = factor.to(dt)
            rho = _rho(ys, ms, rows, idx, select[r], select_plus[r], sl=sl)
            g = kernel(xs[rows], _take(xs, idx, sl), ws[rows], _take(ws, idx, sl), lengths, o["width"], o["rc"], o["cutoff"], o["taper"])
            h = (-0.25 * scale) * rho.square() * factor
            gxr, gxc, gwr, gwc = vjp(xs[rows], _take(xs, idx, sl), ws[rows], _take(ws, idx, sl), h, lengths, o["width"], o["rc"],
                                     o["cutoff"], o["taper"])
            bx[rows] += gxr
            bx.index_add_(0, idx, gxc)
            bw[rows] += gwr
            bw.index_add_(0, idx, gwc)
            drho = (-0.5 * scale) * g * rho * factor                     # dE/drho
            sp = select_plus[r]
            if sp is None:
                byp[rows] += drho @ _take(ys, idx, sl)
                byp.index_add_(0, idx, drho.mT @ ys[rows])
            else:
                byp[rows, sp] += drho @ _take_cols(ys, idx, sl, sp)
                _add_cols(byp, idx, sp, drho.mT @ ys[rows][:, sp])
            if ms is not None:
                sel = select[r]
                if sel is None:
                    bym[rows] -= drho @ _take(ms, idx, sl)
                    bym.index_add_(0, idx, -(drho.mT @ ms[rows]))
                else:
                    bym[rows, sel] -= drho @ _take_cols(ms, idx, sl, sel)
                    _add_cols(bym, idx, sel, -(drho.mT @ ms[rows][:, sel]))
            del rho, g, h, drho

        def unsort(b, like):
            out = torch.zeros((plan.points + 1,) + b.shape[1:], dtype=torch.float64, device=b.device)
            out.index_add_(0, plan.order, b.double())
            return out[:plan.points].to(like.dtype)
        return (unsort(bx, x), unsort(bw, w), unsort(byp, yp), unsort(bym, ym) if ym is not None else None,
                None, None, None)


def point_exchange_energy(coordinates, weights, y_plus, y_minus, plan, options, value=None):
    """E[dP]; ``value`` (the energy at these inputs, e.g. from the last SCF sweep) skips the forward sweep."""
    return PointExchange.apply(coordinates, weights, y_plus, y_minus, plan, options, value)


@torch.no_grad()
def point_exchange_action(coordinates, weights, y_plus, y_minus, plan, options):
    """(E, M Y+ [P, r+]) at fixed geometry: the SCF operator action is -(alpha/2) Phi^T (M Y+) / sqrt(2) per column
    of C (Y+ = sqrt(2) Phi C)."""
    return _sweep(coordinates, weights, y_plus, y_minus, plan, options, want_action=True)


def _tile_columns(bound, threshold, dense_fraction=0.75):
    """Per tile, the columns whose bound exceeds ``threshold`` ([B, J] long, J the batch maximum, padded with the
    next-largest bounds), or None when the batch would keep more than ``dense_fraction`` of them (dense is cheaper)."""
    keep = int((bound > threshold).sum(1).max())
    if keep > dense_fraction * bound.shape[1]:
        return None
    return torch.topk(bound, max(keep, 1), dim=1, sorted=False).indices


def _gather_columns(t, cols):
    """t [B, R, m] restricted to the per-tile columns cols [B, J] -> [B, R, J]."""
    return torch.gather(t, 2, cols[:, None, :].expand(-1, t.shape[1], -1))


class _PointTables(torch.autograd.Function):
    """Y = Phi C [P, m] on the tiled AO plan, differentiable in point coordinates and AO centres (fixed C).

    ``threshold`` > 0 (localized columns of C): per tile only the columns whose bound
    max_p |Y_pj| <= sum_mu max_p |Phi_p,mu| |C_mu,j| exceeds it are formed; the others are left at zero (they are below
    the threshold everywhere on the tile, where the exchange sweep drops them too). The GEMMs then grow with the
    number of points times the columns local to a tile instead of all columns. The backward uses the same columns."""

    @staticmethod
    def forward(ctx, coordinates, positions, plan, coefficients, dtype, cache=None, threshold=0.0):
        ctx.save_for_backward(coordinates, positions, coefficients)
        ctx.plan, ctx.dtype = plan, dtype
        m = coefficients.shape[1]
        out = coordinates.new_zeros(plan.points, m, dtype=dtype)
        c = coefficients.to(dtype)
        ctx.columns = []
        for index, batch in enumerate(plan.batches):
            phi, _, _ = _batch_ao(index, batch, plan.table, coordinates.detach().double(), positions.detach().double(),
                                  gradient=False, cache=cache)
            phi = phi.to(dtype)
            cb = c[batch.ao_index]                                                          # [B, n, m]
            cols = None
            if threshold > 0:
                bound = (phi.abs().amax(1)[:, None, :] @ cb.abs())[:, 0]                    # [B, m]
                cols = _tile_columns(bound, threshold)
            ctx.columns.append(cols)
            if cols is None:
                out[batch.points.reshape(-1)] = (phi @ cb).reshape(-1, m)
            else:
                y = phi @ _gather_columns(cb, cols)                                         # [B, T, J]
                rows = batch.points.reshape(-1)[:, None]
                out[rows, cols.repeat_interleave(batch.points.shape[1], 0)] = y.reshape(-1, cols.shape[1])
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        coordinates, positions, coefficients = ctx.saved_tensors
        plan = ctx.plan

        def local(index, batch, c, dt):
            """dE/dPhi [B, T, n] = (grad o w) C^T over the tile's columns."""
            g = grad[batch.points].to(dt) * batch.weight[..., None].to(dt)                 # [B, T, m]
            cb = c[batch.ao_index]                                                          # [B, n, m]
            cols = ctx.columns[index]
            if cols is not None:
                g, cb = _gather_columns(g, cols), _gather_columns(cb, cols)
            return g @ cb.mT

        if not ctx.needs_input_grad[0]:
            # fixed points (the uniform mesh): AO-centre gradient only, in the forward dtype
            dt = ctx.dtype
            c = coefficients.to(dt)
            a_bar = torch.zeros(plan.table.natm + 1, 3, dtype=torch.float64, device=coordinates.device)
            for index, batch in enumerate(plan.batches):
                _, dphi, _ = _batch_ao(index, batch, plan.table, coordinates.detach().to(dt),
                                       positions.detach().to(dt), gradient=True)
                z = local(index, batch, c, dt)                                              # [B,T,n]
                loc = torch.einsum("btn,bxtn->bnx", z, dphi.to(dt)).double()                # [B,n,3]
                a_bar.index_add_(0, batch.ao_atom.reshape(-1), -loc.reshape(-1, 3))
            return None, a_bar[:plan.table.natm].to(positions.dtype), None, None, None, None, None
        c = coefficients.double()
        c_bar = torch.zeros_like(coordinates, dtype=torch.float64)
        a_bar = torch.zeros(plan.table.natm + 1, 3, dtype=torch.float64, device=coordinates.device)
        for index, batch in enumerate(plan.batches):
            phi, dphi, _ = _batch_ao(index, batch, plan.table, coordinates.detach().double(),
                                     positions.detach().double(), gradient=True)
            z = local(index, batch, c, torch.float64)                                       # dE/dphi [B,T,n]
            loc = z[:, None] * dphi.double()                                                # [B,3,T,n]
            c_bar.index_add_(0, batch.points.reshape(-1), loc.sum(-1).permute(0, 2, 1).reshape(-1, 3))
            a_bar.index_add_(0, batch.ao_atom.reshape(-1), -loc.sum(2).permute(0, 2, 1).reshape(-1, 3))
        return c_bar.to(coordinates.dtype), a_bar[:plan.table.natm].to(positions.dtype), None, None, None, None, None


def point_tables(coordinates, positions, plan, coefficients, dtype=torch.float32, cache=None, threshold=0.0):
    """Phi C [P, m]; ``cache`` (scripts.qm9_b97_tiled.TiledAOCache of this plan) serves the forward AO values;
    ``threshold``: per-tile column screening of localized C (_PointTables)."""
    return _PointTables.apply(coordinates, positions, plan, coefficients, dtype, cache, threshold)


@torch.no_grad()
def point_table_adjoint(plan, values, coordinates, positions, nao, cache=None, dtype=torch.float32, threshold=0.0):
    """Phi^T Z [nao, m] for point values Z [P, m] (folded onto the cell AOs through the plan's AO indices); tile
    GEMMs in ``dtype``, FP64 accumulation. ``threshold`` > 0: per tile only the columns with max_p |Z_pj| above it
    (the action of localized columns is local to the pair cutoff around them)."""
    m = values.shape[1]
    out = torch.zeros(nao, m, dtype=torch.float64, device=values.device)
    for index, batch in enumerate(plan.batches):
        phi, _, _ = _batch_ao(index, batch, plan.table, coordinates.detach().double(), positions.detach().double(),
                              gradient=False, cache=cache)
        z = values[batch.points].to(dtype) * batch.weight[..., None].to(dtype)   # [B,T,m]
        cols = _tile_columns(z.abs().amax(1), threshold) if threshold > 0 else None
        if cols is None:
            local = (phi.to(dtype).mT @ z).double()                              # [B,n,m]
            out.index_add_(0, batch.ao_index.reshape(-1), local.reshape(-1, m))
        else:
            local = (phi.to(dtype).mT @ _gather_columns(z, cols)).double()       # [B,n,J]
            # atomic add into the flattened table (index_put_ with accumulate sorts its indices: 10x slower at W512)
            out.view(-1).index_add_(0, (batch.ao_index[:, :, None] * m + cols[:, None, :]).reshape(-1),
                                    local.reshape(-1))
    return out
