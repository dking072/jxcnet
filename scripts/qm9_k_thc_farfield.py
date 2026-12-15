"""Low-rank monopole far field of the linear THC exchange (scripts/qm9_k_thc_linear.py) for distant atom pairs.

The THC exchange of a density D is a sum over atom pairs,

  E = -sum_{A<=B} w_AB sum_pq H_AB,pq (C_A D_AB C_B^T)_pq^2,   H_AB = f(R_AB) diag(a_A) G_AB diag(a_B),

with the 300-point chart C_A on the atom's AO support, the duals a_A and the cell Coulomb kernel G_AB between the
two atoms' points.  For R_AB beyond ~8 A the kernel varies little across the two charts and G_AB,pq ~ g(R_AB), the
bare kernel at the atom-atom distance (X_full / r + X_lr erf(omega r) / r).  Then

  E_AB ~ -f g(R) sum_pq a_p a_q (c_p^T D c_q)^2 = -f g(R) tr(M_A D_AB M_B D_AB^T),   M_A = C_A^T diag(a_A) C_A,

the monopole metric of atom A on its THC support, stored as its eigen-factors M_A = U_A^T diag(lam_A) U_A truncated
at |lam| > tol max |lam| (rank ~80-100 of the ~300-1200 support columns at tol 1e-5).  A far pair then is a THC pair
with r "points" (the rows of U) and the rank-one coupling f g lam_A lam_B^T: ~(r / 300)^2 of the pair work and no
300 x 300 kernel (beyond 8 A within 4e-6 Ha (ground) and 0.27 meV (S1) on paclitaxel,
W64 and the 290-atom alkane).

The switch: s(R) = smoothstep((R - R_on) / (R_c - R_on)) (C2 quintic), R_on = R_c - width.  The near pairs (R < R_c)
keep the production kernel scaled by 1 - s(R), the far pairs (R > R_on) take the monopole scaled by s(R); energies
and forces stay smooth (the pairs inside the window are evaluated both ways).

Every THC use goes through the same far pairs: the ground energy and Fock operator (SCF, the precise ladder), the
one-sided TDA operator and its quadratic form, the CPHF symmetric operator (AO form through the context's operator,
MO chart through a second MOChartTDAExchange on the far pairs), and the geometry derivatives.  The derivatives are
exact for the untruncated monopole: the density cotangent through the (low-rank) operator of the far pairs, the
chart and dual cotangents through M_A = C_A^T diag(a_A) C_A in the mixed form (A's points against B's eigen-factors,
both orders: no derivative of the eigendecomposition), the pair scalars s f g through their per-pair values.  The
truncation is an O(tol) approximation of the evaluation on both sides.

Switches: MLES_K_FAR_FIELD = R_c in A or "off" (default "off" until validated, see far_field_settings),
MLES_K_FAR_FIELD_WIDTH (A, default 1), MLES_K_FAR_FIELD_TOL (default 1e-5), MLES_K_FAR_FIELD_MIN_ATOMS (default 64).
"""
from __future__ import annotations

import math
import os
from types import SimpleNamespace

import numpy as np
import torch

BOHR_ANG = 0.52917721092

__all__ = ["far_field_settings", "split_far_pairs", "FarField", "far_apply", "far_energy_operator",
           "far_ground_operator"]


def far_field_settings(natm, kind="ground"):
    """(r_c bohr, r_on bohr, tol) of the THC far field, or None (off / fewer than MLES_K_FAR_FIELD_MIN_ATOMS atoms).
    ``kind`` "ground": the ground-state functional (MLES_K_FAR_FIELD: SCF, CPHF orbital Hessian, ground forces);
    "tda": the TDA excitation kernel (MLES_K_FAR_FIELD_TDA, default "same" = the ground rule; the Davidson action and the
    excited-state Lagrangian's quadratic form), which may use a longer radius: the electron-hole exchange of
    delocalized excitations (water clusters) is the most sensitive to the monopole."""
    value = os.environ.get("MLES_K_FAR_FIELD", "off").strip().lower()
    if kind == "tda":
        tda = os.environ.get("MLES_K_FAR_FIELD_TDA", "same").strip().lower()
        value = value if tda == "same" else tda
    if value in ("", "off", "0", "none"):
        return None
    if int(natm) < int(os.environ.get("MLES_K_FAR_FIELD_MIN_ATOMS", "64")):
        return None
    r_c = float(value) / BOHR_ANG
    width = float(os.environ.get("MLES_K_FAR_FIELD_WIDTH", "1.0")) / BOHR_ANG
    return SimpleNamespace(r_c=r_c, r_on=max(r_c - width, 1e-6), tol=float(os.environ.get("MLES_K_FAR_FIELD_TOL", "1e-5")))


def _smoothstep(x):
    x = x.clamp(0.0, 1.0)
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def bare_kernel(r):
    """g(r) = X_full / r + X_lr erf(omega r) / r of the functional (the THC point kernel without cell widths)."""
    from scripts import qm9_k_thc_linear as thc
    g = thc._X_FULL / r
    if thc._X_LR:
        g = g + thc._X_LR * torch.special.erf(thc._X_OMEGA * r) / r
    return g


def split_far_pairs(topology, positions, pair_taper, settings):
    """(near pair index, near tapers (1 - s) f, far pair index, far scalars s f g) for the THC pair list of
    ``topology`` with the production tapers ``pair_taper`` (differentiable in ``positions``), or None when no pair
    reaches the far window."""
    r = (positions.index_select(0, topology.left) - positions.index_select(0, topology.right)).norm(dim=-1)
    rd = r.detach()
    far = torch.nonzero(rd > settings.r_on).flatten()
    if far.numel() == 0:
        return None
    near = torch.nonzero(rd < settings.r_c).flatten()
    s = _smoothstep((r - settings.r_on) / (settings.r_c - settings.r_on))
    near_taper = (pair_taper.index_select(0, near) * (1.0 - s.index_select(0, near)).to(pair_taper.dtype))
    rf = r.index_select(0, far)
    far_scale = pair_taper.index_select(0, far) * (s.index_select(0, far) * bare_kernel(rf)).to(pair_taper.dtype)
    return near, near_taper, far, far_scale


def _factor_mode(device):
    """MLES_K_FAR_FIELD_FACTORS: where the per-atom eigen-factors are formed: "gpu64" (FP64 on the GPU), "gpu32" (FP32 on
    the GPU), "cpu" (FP64 on the host), or "auto" (default: gpu64 on GPUs with full-rate FP64, compute capability
    8.0 / 9.0 / 10.0, gpu32 elsewhere).  The GPU paths run one small QR and one 300 x 300 eigh per atom
    (batched linear algebra of this size loops over the batch: ~12 ms per atom in FP64 on an RTX 3090)."""
    mode = os.environ.get("MLES_K_FAR_FIELD_FACTORS", "auto").strip().lower()
    if mode == "auto":
        device = torch.device(device)
        full = device.type == "cuda" and torch.cuda.get_device_capability(device) in ((8, 0), (9, 0), (10, 0))
        mode = "gpu64" if full or device.type != "cuda" else "gpu32"
    if mode not in ("gpu64", "gpu32", "cpu"):
        raise ValueError(f"MLES_K_FAR_FIELD_FACTORS={mode!r}")
    return mode


def _truncate(u, lam, tol):
    """Eigenpairs sorted by |lam| descending, |lam| > tol x the atom's largest kept (others zeroed): (u [b, L, k], lam,
    rank [b])."""
    order = torch.argsort(lam.abs(), dim=-1, descending=True)
    lam = torch.gather(lam, 1, order)
    u = torch.gather(u, 2, order[:, None, :].expand_as(u))
    keep = lam.abs() > tol * lam.abs()[:, :1]
    return u * keep[:, None, :], torch.where(keep, lam, torch.zeros_like(lam)), keep.sum(1)


_FACTOR_RETRIES = [0]          # factor blocks whose GPU eigh failed and were formed again in FP64 (monopole_factors)


def _factor_block(c, a, tol):
    """Factors of one atom block (c [b, 300, L], a [b, 300], any float dtype / device)."""
    b = c * a.abs().sqrt()[..., None]
    q, rr = torch.linalg.qr(b.mT)                                        # [b, L, k], [b, k, 300]
    k = rr @ (torch.sign(a)[:, :, None] * rr.mT)                         # [b, k, k]
    lam, v = torch.linalg.eigh(0.5 * (k + k.mT))
    return _truncate(q @ v, lam, tol)


def _factors_cpu(c, a, tol):
    """The same factors in FP64 on the host (batched LAPACK through torch: ~4 ms per atom on 8 cores, faster than a
    NumPy thread pool), moved back to the chart's device."""
    u, lam, rank = _factor_block(c.detach().double().cpu(), a.detach().double().cpu(), tol)
    return u.to(c.device), lam.to(c.device), rank.to(c.device)


@torch.no_grad()
def monopole_factors(chart, dual, tol, *, budget_bytes=None, mode=None):
    """Eigen-factors of M_A = C_A^T diag(a_A) C_A per atom: (U [natm, r, L] (rows = eigenvectors on the THC support),
    lam [natm, r], rank [natm]) in the chart's dtype, |lam| > tol max_A |lam| kept (padding rows zero), from the
    300 x 300 problem B^T = Q R (B = diag(|a|^1/2) C), R diag(sign a) R^T = V diag(lam) V^T, U^T = Q V
    (_factor_mode: FP64 or FP32 on the GPU, or FP64 on the host).  An approximation of the evaluation only: the
    derivatives use the untruncated metric (_mixed_backward)."""
    natm, points, width = chart.shape
    mode = _factor_mode(chart.device) if mode is None else mode
    if budget_bytes is None:
        budget_bytes = 512 * 2**20
    per_atom = 8 * (3 * points * width + 4 * points * points)
    step = max(1, int(budget_bytes // max(1, per_atom))) if mode != "cpu" else max(1, int(4 * budget_bytes // per_atom))
    blocks = []
    for a0 in range(0, natm, step):
        a1 = min(natm, a0 + step)
        if mode == "cpu":
            u, lam, rank = _factors_cpu(chart[a0:a1], dual[a0:a1], tol)
        else:
            dtype = torch.float64 if mode == "gpu64" else torch.float32
            try:
                u, lam, rank = _factor_block(chart[a0:a1].to(dtype), dual[a0:a1].to(dtype), tol)
            except torch.linalg.LinAlgError:
                # the batched GPU eigh can stop unconverged on the zero rows of padded / zero-dual points (FP32 on an
                # RTX 5090, 290-atom alkane: "too many repeated eigenvalues"): this block again in FP64 on the
                # device, then in FP64 on the host
                try:
                    if dtype == torch.float64:
                        raise torch.linalg.LinAlgError("retry on the host")
                    u, lam, rank = _factor_block(chart[a0:a1].double(), dual[a0:a1].double(), tol)
                except torch.linalg.LinAlgError:
                    u, lam, rank = _factors_cpu(chart[a0:a1], dual[a0:a1], tol)
                _FACTOR_RETRIES[0] += 1
        k = max(1, int(rank.max()))
        blocks.append((u[:, :, :k].mT.to(chart.dtype).contiguous(), lam[:, :k].to(chart.dtype), rank))
    rank = torch.cat([b[2] for b in blocks])
    r = max(1, int(rank.max()))
    out_u = chart.new_zeros(natm, r, width)
    out_l = chart.new_zeros(natm, r)
    a0 = 0
    for u, lam, _ in blocks:
        a1 = a0 + u.shape[0]
        out_u[a0:a1, :u.shape[1]] = u
        out_l[a0:a1, :lam.shape[1]] = lam
        a0 = a1
    return out_u, out_l, rank


class _FarView:
    """A LinearTHCContext look-alike over the far pairs: chart = the eigen-factor rows U, dual = lam, the rank-one
    coupling taper_p lam_A lam_B^T (taper = the pair scalars s f g).  What _half_contract and MOChartTDAExchange read."""

    def __init__(self, far, scale):
        self.topology, self.chart, self.dual = far.topology, far.u, far.lam
        self.coords = self.raw = None
        self.taper = scale
        self.width_scale = 1.0
        self._cache = None

    def coupling(self, start, stop, coords, raw, dual, taper):
        left, right = self.topology.left[start:stop], self.topology.right[start:stop]
        return (taper[start:stop, None, None] * dual.index_select(0, left)[:, :, None]
                * dual.index_select(0, right)[:, None, :])


class FarField:
    """The monopole far field of one THC context: far pair topology (points = rank r), eigen-factors, pair scalars."""

    def __init__(self, topology, chart, dual, scale, settings, *, factors=None):
        """``topology``: the THC topology restricted to the far pairs (with_pair_subset); ``chart`` / ``dual``: the
        context's THC chart and duals (values; the factors are formed detached); ``scale``: the far pair scalars
        s f g (may carry the geometry graph)."""
        self.settings = settings
        if factors is None:
            factors = monopole_factors(chart.detach(), dual.detach(), settings.tol)
        self.u, self.lam, self.rank = factors
        top = object.__new__(type(topology))
        top.__dict__.update(topology.__dict__)
        top.points = int(self.u.shape[1])
        top._plans = {}
        # a far pair is ~(r / 300)^2 of a near pair's GEMM work and memory: proportionally larger pair sub-chunks
        # (fewer, larger batched GEMMs; the near pairs' sub-chunks are budget- and launch-bound at 128-256 pairs)
        from dataclasses import replace
        factor = int(min(16, max(1, (300.0 / max(1, top.points)) ** 2)))
        self._options = topology.options
        top.options = replace(topology.options, maximum_pair_chunk=topology.options.maximum_pair_chunk * factor)
        self.topology = top
        self.scale = scale
        self._ordered = None

    @property
    def npairs(self):
        return self.topology.npairs

    def view(self, scale=None):
        return _FarView(self, (self.scale if scale is None else scale).detach())

    def detached(self):
        out = object.__new__(FarField)
        out.__dict__.update(self.__dict__)
        out.scale = self.scale.detach()
        return out

    def to_dtype(self, dtype):
        out = object.__new__(FarField)
        out.__dict__.update(self.__dict__)
        out.u, out.lam, out.scale = self.u.to(dtype), self.lam.to(dtype), self.scale.to(dtype)
        return out

    def ordered(self, points):
        """(topology with both orders of every far pair, sorted by left atom (right-atom width inside), ``points``
        chart points (the mixed backward's point buffers); the unordered index of each ordered pair)."""
        if self._ordered is None or self._ordered[0].points != points:
            top = self.topology
            n = top.npairs
            left = np.concatenate([top._left_np, top._right_np])
            right = np.concatenate([top._right_np, top._left_np])
            width = getattr(top, "thc_width", None)
            keys = (right, left) if width is None else (right, width[right], left)
            order = np.lexsort(keys)
            out = object.__new__(type(top))
            out.__dict__.update(top.__dict__)
            out._left_np, out._right_np = left[order], right[order]
            device = top.left.device
            out.left = torch.as_tensor(out._left_np, device=device)
            out.right = torch.as_tensor(out._right_np, device=device)
            out.npairs = 2 * n
            out.points = int(points)
            out.options = self._options                  # the near pairs' chunking (300-point buffers)
            out._plans = {}
            owner = torch.as_tensor(np.concatenate([np.arange(n), np.arange(n)])[order], device=device)
            self._ordered = (out, owner)
        return self._ordered


# ------------------------------------------------------------------------------------------------------------------
# Value passes (low-rank form on the unordered far pairs)
# ------------------------------------------------------------------------------------------------------------------
def _values(far, density, mode, scale=None, pair_values=None):
    from scripts.qm9_k_thc_linear import _half_contract
    return _half_contract(far.view(scale), density, mode, pair_energy=pair_values)


def _pair_unit_values(far, density, mode):
    """Per far pair: the value of ``mode`` ("energy" / "quadratic") of the one density with unit pair scalars."""
    out = torch.zeros(far.npairs, dtype=torch.float64, device=density.device)
    ones = torch.ones(far.npairs, dtype=far.u.dtype, device=far.u.device)
    _values(far, density[None] if density.ndim == 2 else density[:1], mode, scale=ones, pair_values=out)
    return out


# ------------------------------------------------------------------------------------------------------------------
# Geometry cotangents: chart and duals through M_A in the mixed form, pair scalars through their pair values
# ------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def _mixed_backward(far, chart, dual, items, needs):
    """Cotangents of L = sum_k s_k Bil(X_k, Y_k), Bil(X, Y) = -sum_{ordered far (A,B)} c_AB tr(M_A X_AB M_B Y_AB^T),
    with respect to the chart, the duals and the unordered pair scalars c (needs = (chart, dual, scale)).

    dBil/dM_A = G_A = -sum_B c [Y_AB M_B X_AB^T + X^T_AB M_B Y^T_AB^T] (A first in the ordered list), so with
    K(P, Q)_A = -sum_B c C_A P_AB M_B Q_AB^T and Ksum = C_A (G_A + G_A^T) = K(Y, X) + K(X^T, Y^T) + K(X, Y) + K(Y^T, X^T):
    dL/dC_A = diag(a_A) Ksum, dL/da_A = rowsum(Ksum o C_A) / 2.  K(P, Q) needs the point half transform of P^T on A
    (C_A on A's side, M_B = U_B^T diag(lam_B) U_B on B's), so no derivative of the eigen-factors is formed.
    ``items``: (X, Y, s, kind) with kind "symmetric" (X, Y symmetric; Y None = X) or "general"."""
    from scripts.qm9_k_thc_linear import (_HALF_TRASH, _gather_dense, _gemm_mode, _half_pair_rows, _half_rows,
                                          _left_width, _mm, _pair_width)
    need_chart = needs[0] or needs[1]
    points = chart.shape[1]
    top, owner = far.ordered(points)
    plan = top.half_plan()
    u, lam = far.u.to(chart.dtype), far.lam.to(chart.dtype)
    scale = far.scale.detach().to(chart.dtype).index_select(0, owner)               # ordered pair scalars
    chart_d, dual_d = chart.detach(), dual.detach()
    ksum = torch.zeros_like(chart_d) if need_chart else None
    values = torch.zeros(top.npairs, dtype=torch.float64, device=chart.device) if needs[2] else None
    gm = _gemm_mode(chart.device)
    for x, y, s, kind in items:
        sym = kind == "symmetric"
        same = y is None or y is x
        y = x if y is None else y
        # matrices by key: the P sources (their transposes are half-transformed) and Q sources (their transposes give
        # the blocks), with the combination weights
        mats = {"x": x, "y": y, "xt": x if sym else x.mT, "yt": y if sym else y.mT}
        if sym:
            combos = {("x", "x"): 4.0} if same else {("y", "x"): 2.0, ("x", "y"): 2.0}
        elif same:
            combos = {("x", "x"): 2.0, ("xt", "xt"): 2.0}
        else:
            combos = {("y", "x"): 1.0, ("xt", "yt"): 1.0, ("x", "y"): 1.0, ("yt", "xt"): 1.0}
        key_y = "x" if same else "y"
        ps = {p for p, _ in combos}
        if needs[2]:
            ps |= {"x", key_y}                       # Z_X and Z_Y for the pair values
        ps, qs = sorted(ps), sorted({q for _, q in combos})
        # P^T sources (half transforms) and Q^T sources (blocks); a symmetric matrix is its own transpose
        transposed = {key: (mats[key] if sym else mats[key].mT.contiguous()) for key in set(ps) | set(qs)}
        for a0, a1, subs in plan.chunks:
            if not subs:
                continue
            ys = {p: _half_rows(transposed[p], top, plan, chart_d, a0, a1)[1] for p in ps}     # [c, LU + T, 300]
            ws = {p: torch.zeros_like(ys[p]) for p in ps} if need_chart else None
            for p0, p1 in subs:
                width = _pair_width(plan, top, p0, p1)
                rows = _half_pair_rows(plan, top, a0, p0, p1, width)
                left, right = top.left[p0:p1], top.right[p0:p1]
                u_r = u[:, :, :width].index_select(0, right)                                # [np, r, w]
                lam_r = lam.index_select(0, right)                                          # [np, r]
                zs = {}
                for p in ps:
                    ypair = ys[p].view(-1, points).index_select(0, rows).view(p1 - p0, width, points)
                    z = _mm(u_r, ypair, gm)                                                 # [np, r, 300]
                    zs[p] = z
                    if need_chart:
                        coef = (-scale[p0:p1])[:, None, None] * lam_r[:, :, None]
                        update = _mm(u_r.mT, coef * z, gm)                                   # [np, w, 300]
                        ws[p].view(-1, points).index_add_(0, rows, update.reshape(-1, points))
                if values is not None:
                    a_l = dual_d.index_select(0, left)
                    prod = (lam_r[:, :, None] * a_l[:, None, :] * zs["x"] * zs[key_y]).to(torch.float64)
                    values[p0:p1] -= float(s) * prod.sum((-2, -1))
            if need_chart:
                wl = _left_width(plan, top, a0, a1)
                for q in qs:
                    block = _gather_dense(transposed[q][None], plan.uloc[a0:a1], top.loc6[a0:a1, :wl])[0]  # [c, LU, wl]
                    for (p, qq), weight in combos.items():
                        if qq != q:
                            continue
                        k = _mm(ws[p][:, :plan.LU].mT, block, gm)                            # [c, 300, wl]
                        ksum[a0:a1, :, :wl] += (float(s) * weight) * k
            del ys, ws
    g_chart = g_dual = g_scale = None
    if need_chart:
        if needs[0]:
            g_chart = dual_d[:, :, None] * ksum
        if needs[1]:
            g_dual = 0.5 * (ksum * chart_d).sum(-1)
    if needs[2]:
        g_scale = torch.zeros(far.npairs, dtype=torch.float64, device=chart.device).index_add_(0, owner, values)
        g_scale = g_scale.to(far.scale.dtype)
    return g_chart, g_dual, g_scale


def _needs(flags):
    from scripts.qm9_k_thc_linear import _scoped_needs
    return _scoped_needs(flags)


class _FarScalar(torch.autograd.Function):
    """'energy' (symmetric D [nb, n, n]: -sum_far c tr(M_A D M_B D)) and 'quadratic' (general T: <T, K1_far(T)>)."""

    @staticmethod
    def forward(ctx, mode, far, density, chart, dual, scale):
        value, _ = _values(far, density.detach(), mode, scale)
        ctx.save_for_backward(density, chart, dual)
        ctx.mode, ctx.far = mode, far
        return value

    @staticmethod
    def backward(ctx, cot):
        if torch.is_grad_enabled():
            raise NotImplementedError("the THC far field provides first derivatives only")
        density, chart, dual = ctx.saved_tensors
        far, mode = ctx.far, ctx.mode
        needs = _needs(ctx.needs_input_grad[2:])
        g_density = None
        if needs[0]:
            if mode == "energy":
                g_density = torch.stack([cot[b].to(density.dtype) * _values(far, density[b:b + 1], "energy_operator")[1][0]
                                         for b in range(density.shape[0])])
            else:
                g_density = torch.stack([2.0 * cot[b].to(density.dtype) * _values(far, density[b:b + 1], "oriented")[1][0]
                                         for b in range(density.shape[0])])
        grads = (None, None, None)
        if any(needs[1:]):
            if mode == "energy":
                items = [(density[b], None, 0.5 * float(cot[b]), "symmetric") for b in range(density.shape[0])]
            else:
                items = [(density[b], None, float(cot[b]), "general") for b in range(density.shape[0])]
            grads = _mixed_backward(far, chart, dual, items, needs[1:])
        return (None, None, g_density) + tuple(grads)


class _FarOperator(torch.autograd.Function):
    """'operator' (symmetric D: dE_far/dD) and 'oriented' (general T: K1_far(T), self-adjoint in T)."""

    @staticmethod
    def forward(ctx, mode, far, density, chart, dual, scale):
        _, out = _values(far, density.detach(), "energy_operator" if mode == "operator" else "oriented", scale)
        ctx.save_for_backward(density, chart, dual)
        ctx.mode, ctx.far = mode, far
        return out

    @staticmethod
    def backward(ctx, cot):
        if torch.is_grad_enabled():
            raise NotImplementedError("the THC far field provides first derivatives only")
        density, chart, dual = ctx.saved_tensors
        far, mode = ctx.far, ctx.mode
        needs = _needs(ctx.needs_input_grad[2:])
        g = 0.5 * (cot + cot.mT) if mode == "operator" else cot
        g = g.to(density.dtype)
        g_density = None
        if needs[0]:
            g_density = _values(far, g, "energy_operator" if mode == "operator" else "oriented")[1]
        grads = (None, None, None)
        if any(needs[1:]):
            kind = "symmetric" if mode == "operator" else "general"
            items = [(density[b], g[b], 1.0, kind) for b in range(density.shape[0])]
            grads = _mixed_backward(far, chart, dual, items, needs[1:])
        return (None, None, g_density) + tuple(grads)


class _FarGroundOperator(torch.autograd.Function):
    """(E_far(D), dE_far/dD) of symmetric D [nb, n, n]; the energy's cotangent reaches the geometry only (the
    frozen-density ground term), the operator's the density and the geometry (as _HalfTHCGroundOperator)."""

    @staticmethod
    def forward(ctx, far, density, chart, dual, scale):
        energy, operator = _values(far, density.detach(), "energy_operator", scale)
        ctx.save_for_backward(density, chart, dual)
        ctx.far = far
        ctx.set_materialize_grads(False)
        return energy, operator

    @staticmethod
    def backward(ctx, cot_energy, cot_operator):
        if torch.is_grad_enabled():
            raise NotImplementedError("the THC far field provides first derivatives only")
        density, chart, dual = ctx.saved_tensors
        far = ctx.far
        needs = _needs(ctx.needs_input_grad[1:])
        g = None if cot_operator is None else (0.5 * (cot_operator + cot_operator.mT)).to(density.dtype)
        g_density = None
        if needs[0] and g is not None:
            g_density = _values(far, g, "energy_operator")[1]
        grads = (None, None, None)
        if any(needs[1:]) and (g is not None or cot_energy is not None):
            items = []
            for b in range(density.shape[0]):
                second = 0.0 if g is None else g[b]
                if cot_energy is not None:
                    second = second + 0.5 * cot_energy[b].to(density.dtype) * density[b]
                items.append((density[b], second, 1.0, "symmetric"))
            grads = _mixed_backward(far, chart, dual, items, needs[1:])
        return (None, g_density) + tuple(grads)


def far_apply(far, mode, density, chart, dual):
    """The far-field term of LinearTHCContext._apply for densities [nb, n, n] (symmetrized for energy / operator)."""
    tensors = (density, chart, dual, far.scale)
    live = torch.is_grad_enabled() and any(t.requires_grad for t in tensors)
    if mode in ("energy", "quadratic"):
        if not live:
            return _values(far, density, mode)[0]
        return _FarScalar.apply(mode, far, density, chart, dual, far.scale)
    if not live:
        return _values(far, density, "energy_operator" if mode == "operator" else "oriented")[1]
    return _FarOperator.apply(mode, far, density, chart, dual, far.scale)


@torch.no_grad()
def far_energy_operator(far, density):
    """Value-only (energy [nb], symmetric operator [nb, n, n]) of the far pairs (the SCF Fock builds)."""
    return _values(far, density, "energy_operator")


def far_ground_operator(far, density, chart, dual):
    """(E_far, dE_far/dD) of symmetric D [nb, n, n] for k_ground_and_operator."""
    tensors = (density, chart, dual, far.scale)
    if not (torch.is_grad_enabled() and any(t.requires_grad for t in tensors)):
        return far_energy_operator(far, density)
    return _FarGroundOperator.apply(far, density, chart, dual, far.scale)


def same_settings(a, b):
    if a is None or b is None:
        return a is None and b is None
    return (abs(a.r_c - b.r_c) < 1e-12 and abs(a.r_on - b.r_on) < 1e-12 and a.tol == b.tol)


def attach_far_field(topology, positions, pair_taper, chart, dual, natm):
    """(topology, pair tapers, FarField or None) of a THC context: the near pairs with the switched tapers and the far
    field of the rest when far_field_settings applies (else the inputs unchanged and None)."""
    settings = far_field_settings(natm)
    if settings is None:
        return topology, pair_taper, None
    split = split_far_pairs(topology, positions, pair_taper, settings)
    if split is None:
        return topology, pair_taper, None
    near, near_taper, far, far_scale = split
    far_topology = topology.with_pair_subset(far)
    near_topology = topology.with_pair_subset(near)
    field = FarField(far_topology, chart, dual, far_scale, settings)
    return near_topology, near_taper, field
