"""Linear-scaling Gaussian-cell Hartree: exact range split, tiled near field, B-spline mesh far field.

The Gaussian-cell kernel of scripts/qm9_gaussian_cell_j.py,

    V_gh = erf(kappa_gh R_gh) / R_gh,   kappa_gh = [2 (sigma_g^2 + sigma_h^2) + omega^-2]^(-1/2),

is split exactly into a sigma-independent smooth far kernel and a short-ranged remainder,

    V = V_far + V_near,   V_far = erf(beta R) / R,   V_near = [erf(kappa R) - erf(beta R)] / R,

with beta <= omega.  |V_near| <= erfc(min(kappa, beta) R) / R decays like a Gaussian.

* Near field.  Points are grouped into sigma classes (sigma <= 1/(2 beta), where every pair has
  kappa >= beta, then geometric classes of ratio sqrt 2) and, within a class, into tiles of T
  points by recursive coordinate bisection (k-d leaves: compact, equal size).  A tile pair
  (A, B) is kept while its box distance is below cutoff / min(beta, kappa_min(A, B)), kappa_min
  from the tiles' largest widths; the pairs come from a level-synchronous dual traversal of the
  bisection tree (linear in the kept pairs).  Triton kernels evaluate each symmetric pair
  A <= B once (T x T block in registers, row and column sums, FP64 atomics; a batch of vectors
  reuses the block); a torch.compile path covers FP64 validation.  Displacements are
  tile-local FP32 plus an FP64 tile-centre offset, so precision does not degrade with the
  absolute coordinate range of large systems.
* Far field.  Charges are spread with order-p cardinal B-splines onto a lab-fixed mesh of
  spacing h, convolved aperiodically (Hockney zero padding to 2n per axis, staged FFTs) with
  the influence function W whose mesh DTFT is K(k) / (h^3 M(k)^2) [SPME deconvolution,
  K(k) = 4 pi / k^2 exp(-k^2 / 4 beta^2)], and gathered with the same splines (fused Triton
  spread / gather, value or gradient).  W is the sampled real-space kernel erf(beta r)/r in
  Hockney layout (exact aperiodic 1/r tail, no images) plus the smooth deconvolution correction
  K(k) (R(k) - 1) / h^3, regular at k = 0 and short-ranged on the mesh, added in Fourier space.
  Aliasing is controlled by beta * h and p.

Defaults (beta 0.8 / bohr, cutoff 3.5, beta h 0.3, p 8, T 32, FP32 kernels with FP64
accumulation): energy within ~1e-7 relative of the dense kernel on QM9 B97 point sets, limited
by the FP32 mesh (mesh_dtype=float64: ~1e-8); with all-FP64 arithmetic and tight parameters the
split reproduces the dense FP64 operator and gradients to 1e-12..1e-14 (it is exact).

Derivatives: the operator q -> V q is symmetric, so its q-derivative is the operator itself
(every density order).  The geometry tangent gives sum_ij g_i q_j dV_ij in closed form:
near-field pair terms (coordinates and sigma) and far-field B-spline-gradient gathers
(coordinates only; the far kernel does not depend on sigma).  First order in geometry.

Plan building (tiling, tile pairs, mesh, influence) is geometry-only, from detached values;
a plan is valid for one geometry.  Memory is O(P + mesh) and work O(P * neighbours + mesh
log mesh).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
import torch

_TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)


@dataclass
class LinearCellConfig:
    beta: float = 0.8               # far kernel erf(beta r)/r, 1/bohr
    cutoff: float = 3.5             # tile pair kept while min(kappa, beta) * box distance < cutoff
    tile: int = 32                  # points per tile
    order: int = 8                  # B-spline order (even)
    beta_h: float = 0.3             # mesh spacing h = beta_h / beta
    influence: str = "spme"         # spme | plain | optimal  (B-spline deconvolution variant)
    mesh_dtype: torch.dtype = torch.float32
    near_dtype: torch.dtype = torch.float32   # float64: exact-arithmetic validation path
    far_batch_bytes: int = 1 << 29            # far-field FFT workspace per vector group
    class_ratio: float = 2.0 ** 0.5
    pair_chunk: int = 8192          # tile pairs per near-field launch
    stencil_entries: int = 1 << 22  # (vectors x points x p^3) per spread / gather chunk
    near_backend: str = "triton"    # triton (symmetric pairs, FP32 only) | compile (torch.compile, any dtype)
    triton_warps: int = 8


# ----------------------------------------------------------------------------- near-field kernels


def _erf_r(k, r2):
    """(erf(k r)/r, (d/dr)/r of it, exp(-k^2 r^2)); even series for k^2 r^2 < 1e-2."""
    y = k * k * r2
    small = y < 1.0e-2
    r2c = torch.clamp(r2, min=1.0e-30)
    r = torch.sqrt(r2c)
    gauss = torch.exp(-y)
    regular = torch.special.erf(k * r) / r
    series = _TWO_OVER_SQRT_PI * k * (1.0 + y * (-1.0 / 3.0 + y * (0.1 + y * (-1.0 / 42.0 + y / 216.0))))
    value = torch.where(small, series, regular)
    d_reg = (_TWO_OVER_SQRT_PI * k * gauss - regular) / r2c
    d_ser = _TWO_OVER_SQRT_PI * k * k * k * (-2.0 / 3.0 + y * (0.4 + y * (-1.0 / 7.0 + y / 27.0)))
    return value, torch.where(small, d_ser, d_reg), gauss


def _pair_r2(tx, ty, tz, tc, pa, pb):
    """Squared tile-pair distances [K, T, T] and the displacement components (tile-local FP32 plus
    the FP64 tile-centre offset)."""
    dc = (tc[pa] - tc[pb]).to(tx.dtype)
    dx = tx[pa][:, :, None] - tx[pb][:, None, :] + dc[:, 0, None, None]
    dy = ty[pa][:, :, None] - ty[pb][:, None, :] + dc[:, 1, None, None]
    dz = tz[pa][:, :, None] - tz[pb][:, None, :] + dc[:, 2, None, None]
    return dx, dy, dz, dx * dx + dy * dy + dz * dz


def _pair_kappa(ts2, pa, pb, inverse_omega2: float):
    return torch.rsqrt(2.0 * (ts2[pa][:, :, None] + ts2[pb][:, None, :]) + inverse_omega2)


def _near_value(r2, kappa, beta: float):
    vk = _erf_r(kappa, r2)[0]
    vb = _erf_r(torch.full_like(r2, beta), r2)[0]
    return vk - vb


def _k_apply(tx, ty, tz, tc, ts2, tq, pa, pb, beta: float, inverse_omega2: float):
    """[K, T]: sum_j V_near(a_i, b_j) q_b_j for tile pairs (pa, pb)."""
    _, _, _, r2 = _pair_r2(tx, ty, tz, tc, pa, pb)
    return (_near_value(r2, _pair_kappa(ts2, pa, pb, inverse_omega2), beta) * tq[pb][:, None, :]).sum(-1)


def _k_block(tx, ty, tz, tc, ts2, pa, pb, beta: float, inverse_omega2: float):
    """[K, T, T] near-field blocks."""
    _, _, _, r2 = _pair_r2(tx, ty, tz, tc, pa, pb)
    return _near_value(r2, _pair_kappa(ts2, pa, pb, inverse_omega2), beta)


def _k_geometry(tx, ty, tz, tc, ts2, ts, tq, tg, pa, pb, beta: float, inverse_omega2: float):
    """Row-tile [K, T, 4]: (d/dx, d/dy, d/dz, d/dsigma) of sum_ij g_i q_j V_near_ij over the pairs."""
    dx, dy, dz, r2 = _pair_r2(tx, ty, tz, tc, pa, pb)
    kappa = _pair_kappa(ts2, pa, pb, inverse_omega2)
    _, dk, gauss = _erf_r(kappa, r2)
    _, db, _ = _erf_r(torch.full_like(r2, beta), r2)
    weight = tg[pa][:, :, None] * tq[pb][:, None, :] + tq[pa][:, :, None] * tg[pb][:, None, :]
    radial = weight * (dk - db)
    gs = -2.0 * ts[pa] * (weight * (_TWO_OVER_SQRT_PI * gauss * kappa * kappa * kappa)).sum(-1)
    return torch.stack([(radial * dx).sum(-1), (radial * dy).sum(-1), (radial * dz).sum(-1), gs], -1)


# ----------------------------------------------------------------------------- Triton near field
#
# One program per symmetric tile pair (A <= B): the T x T block is evaluated once in registers and
# reduced along both axes (row sums to A, column sums to B unless A == B), accumulated with FP64
# atomics.  The apply kernel reuses the block for every vector of a batch.

try:
    import triton
    import triton.language as tl
except ImportError:                                   # pragma: no cover
    triton = None

if triton is not None:
    @triton.jit
    def _tr_erf_r(k, r2):
        y = k * k * r2
        r = tl.sqrt(tl.maximum(r2, 1.0e-30))
        regular = tl.math.erf(k * r) / r
        series = 1.1283791670955126 * k * (1.0 + y * (-0.3333333333333333 + y * (0.1 + y * (
            -0.023809523809523808 + y * 0.004629629629629629))))
        return tl.where(y < 1.0e-2, series, regular)

    @triton.jit
    def _tr_erf_r_derivative(k, r2):
        """((d/dr)(erf(k r)/r))/r and exp(-k^2 r^2)."""
        y = k * k * r2
        r2c = tl.maximum(r2, 1.0e-30)
        r = tl.sqrt(r2c)
        gauss = tl.exp(-y)
        regular = (1.1283791670955126 * k * gauss - tl.math.erf(k * r) / r) / r2c
        series = 1.1283791670955126 * k * k * k * (-0.6666666666666666 + y * (0.4 + y * (
            -0.14285714285714285 + y * 0.037037037037037035)))
        return tl.where(y < 1.0e-2, series, regular), gauss

    @triton.jit
    def _tr_block(tx, ty, tz, ts2, tc, a, b, beta, inverse_omega2, T: tl.constexpr):
        i = tl.arange(0, T)
        ia, ib = a * T + i, b * T + i
        dcx = (tl.load(tc + 3 * a) - tl.load(tc + 3 * b)).to(tl.float32)
        dcy = (tl.load(tc + 3 * a + 1) - tl.load(tc + 3 * b + 1)).to(tl.float32)
        dcz = (tl.load(tc + 3 * a + 2) - tl.load(tc + 3 * b + 2)).to(tl.float32)
        dx = tl.load(tx + ia)[:, None] - tl.load(tx + ib)[None, :] + dcx
        dy = tl.load(ty + ia)[:, None] - tl.load(ty + ib)[None, :] + dcy
        dz = tl.load(tz + ia)[:, None] - tl.load(tz + ib)[None, :] + dcz
        r2 = dx * dx + dy * dy + dz * dz
        kappa = tl.math.rsqrt(2.0 * (tl.load(ts2 + ia)[:, None] + tl.load(ts2 + ib)[None, :]) + inverse_omega2)
        return ia, ib, dx, dy, dz, r2, kappa

    @triton.jit
    def _tr_apply_kernel(tx, ty, tz, ts2, tc, q, out, pa, pb, nvec, stride, beta, inverse_omega2,
                         T: tl.constexpr):
        k = tl.program_id(0)
        a = tl.load(pa + k)
        b = tl.load(pb + k)
        ia, ib, dx, dy, dz, r2, kappa = _tr_block(tx, ty, tz, ts2, tc, a, b, beta, inverse_omega2, T)
        v = _tr_erf_r(kappa, r2) - _tr_erf_r(beta + 0.0 * r2, r2)
        off = (a != b) & (ib >= 0)
        for vec in range(nvec):
            base = vec * stride
            qb = tl.load(q + base + ib)
            qa = tl.load(q + base + ia)
            tl.atomic_add(out + base + ia, tl.sum(v * qb[None, :], axis=1).to(tl.float64), sem="relaxed")
            tl.atomic_add(out + base + ib, tl.sum(v * qa[:, None], axis=0).to(tl.float64), mask=off,
                          sem="relaxed")

    @triton.jit
    def _tr_values_kernel(tx, ty, tz, ts2, tc, vout, pa, pb, beta, inverse_omega2, T: tl.constexpr):
        """vout [K, T, T] FP32: the near-field blocks of _tr_apply_kernel (the same arithmetic), once per geometry."""
        k = tl.program_id(0)
        a = tl.load(pa + k)
        b = tl.load(pb + k)
        ia, ib, dx, dy, dz, r2, kappa = _tr_block(tx, ty, tz, ts2, tc, a, b, beta, inverse_omega2, T)
        v = _tr_erf_r(kappa, r2) - _tr_erf_r(beta + 0.0 * r2, r2)
        i = tl.arange(0, T)
        tl.store(vout + k.to(tl.int64) * T * T + i[:, None] * T + i[None, :], v)

    @triton.jit
    def _tr_apply_cached_kernel(vblocks, q, out, pa, pb, nvec, stride, T: tl.constexpr):
        """_tr_apply_kernel on the stored blocks of _tr_values_kernel (bit-identical block values)."""
        k = tl.program_id(0)
        a = tl.load(pa + k)
        b = tl.load(pb + k)
        i = tl.arange(0, T)
        ia, ib = a * T + i, b * T + i
        v = tl.load(vblocks + k.to(tl.int64) * T * T + i[:, None] * T + i[None, :])
        off = (a != b) & (ib >= 0)
        for vec in range(nvec):
            base = vec * stride
            qb = tl.load(q + base + ib)
            qa = tl.load(q + base + ia)
            tl.atomic_add(out + base + ia, tl.sum(v * qb[None, :], axis=1).to(tl.float64), sem="relaxed")
            tl.atomic_add(out + base + ib, tl.sum(v * qa[:, None], axis=0).to(tl.float64), mask=off,
                          sem="relaxed")

    @triton.jit
    def _tr_geometry_kernel(tx, ty, tz, ts2, ts, tc, q, g, out, pa, pb, beta, inverse_omega2,
                            T: tl.constexpr):
        """out [P', 4] FP64: (d/dx, d/dy, d/dz, d/dsigma) of g^T V_near q."""
        k = tl.program_id(0)
        a = tl.load(pa + k)
        b = tl.load(pb + k)
        ia, ib, dx, dy, dz, r2, kappa = _tr_block(tx, ty, tz, ts2, tc, a, b, beta, inverse_omega2, T)
        dk, gauss = _tr_erf_r_derivative(kappa, r2)
        db, _ = _tr_erf_r_derivative(beta + 0.0 * r2, r2)
        qa, qb = tl.load(q + ia), tl.load(q + ib)
        ga, gb = tl.load(g + ia), tl.load(g + ib)
        weight = ga[:, None] * qb[None, :] + qa[:, None] * gb[None, :]
        radial = weight * (dk - db)
        rx, ry, rz = radial * dx, radial * dy, radial * dz
        width = weight * (1.1283791670955126 * gauss * kappa * kappa * kappa)
        tl.atomic_add(out + 4 * ia, tl.sum(rx, axis=1).to(tl.float64), sem="relaxed")
        tl.atomic_add(out + 4 * ia + 1, tl.sum(ry, axis=1).to(tl.float64), sem="relaxed")
        tl.atomic_add(out + 4 * ia + 2, tl.sum(rz, axis=1).to(tl.float64), sem="relaxed")
        tl.atomic_add(out + 4 * ia + 3, (-2.0 * tl.load(ts + ia) * tl.sum(width, axis=1)).to(tl.float64),
                      sem="relaxed")
        off = (a != b) & (ib >= 0)
        tl.atomic_add(out + 4 * ib, (-tl.sum(rx, axis=0)).to(tl.float64), mask=off, sem="relaxed")
        tl.atomic_add(out + 4 * ib + 1, (-tl.sum(ry, axis=0)).to(tl.float64), mask=off, sem="relaxed")
        tl.atomic_add(out + 4 * ib + 2, (-tl.sum(rz, axis=0)).to(tl.float64), mask=off, sem="relaxed")
        tl.atomic_add(out + 4 * ib + 3, (-2.0 * tl.load(ts + ib) * tl.sum(width, axis=0)).to(tl.float64),
                      mask=off, sem="relaxed")


    @triton.jit
    def _tr_spread_kernel(q, w, start, mesh, npts, nvec, qstride, mstride, ny, nz,
                          P: tl.constexpr, BLOCK: tl.constexpr):
        """mesh[v, (sx+a, sy+b, sz+c)] += q[v, i] wx[i, a] wy[i, b] wz[i, c] (FP32 atomics)."""
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < npts
        c = tl.arange(0, P)
        sx = tl.load(start + 3 * i, mask=m, other=0)
        sy = tl.load(start + 3 * i + 1, mask=m, other=0)
        sz = tl.load(start + 3 * i + 2, mask=m, other=0)
        wz = tl.load(w + i[:, None] * (3 * P) + 2 * P + c[None, :], mask=m[:, None], other=0.0)
        zcol = sz[:, None] + c[None, :]
        for vec in range(nvec):
            qv = tl.load(q + vec * qstride + i, mask=m, other=0.0)
            for a in tl.static_range(P):
                wxa = tl.load(w + i * (3 * P) + a, mask=m, other=0.0) * qv
                for b in tl.static_range(P):
                    coef = wxa * tl.load(w + i * (3 * P) + P + b, mask=m, other=0.0)
                    row = ((sx + a) * ny + (sy + b)) * nz
                    tl.atomic_add(mesh + vec * mstride + row[:, None] + zcol, coef[:, None] * wz,
                                  mask=m[:, None], sem="relaxed")

    @triton.jit
    def _tr_gather_kernel(psi, w, dw, start, out, npts, nvec, pstride, ny, nz,
                          P: tl.constexpr, BLOCK: tl.constexpr, GRAD: tl.constexpr):
        """out[v, i] = sum psi w w w (GRAD: out[v, i, 0:3] = gradient, B-spline derivative weights)."""
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < npts
        c = tl.arange(0, P)
        sx = tl.load(start + 3 * i, mask=m, other=0)
        sy = tl.load(start + 3 * i + 1, mask=m, other=0)
        sz = tl.load(start + 3 * i + 2, mask=m, other=0)
        wz = tl.load(w + i[:, None] * (3 * P) + 2 * P + c[None, :], mask=m[:, None], other=0.0)
        dwz = tl.load(dw + i[:, None] * (3 * P) + 2 * P + c[None, :], mask=m[:, None], other=0.0)
        zcol = sz[:, None] + c[None, :]
        for vec in range(nvec):
            gx = tl.zeros((BLOCK,), dtype=tl.float32)
            gy = tl.zeros((BLOCK,), dtype=tl.float32)
            gz = tl.zeros((BLOCK,), dtype=tl.float32)
            for a in tl.static_range(P):
                wxa = tl.load(w + i * (3 * P) + a, mask=m, other=0.0)
                dwxa = tl.load(dw + i * (3 * P) + a, mask=m, other=0.0)
                for b in tl.static_range(P):
                    wyb = tl.load(w + i * (3 * P) + P + b, mask=m, other=0.0)
                    row = ((sx + a) * ny + (sy + b)) * nz
                    v = tl.load(psi + vec * pstride + row[:, None] + zcol, mask=m[:, None], other=0.0)
                    vz = tl.sum(v * wz, axis=1)
                    if GRAD:
                        dwyb = tl.load(dw + i * (3 * P) + P + b, mask=m, other=0.0)
                        gx += dwxa * wyb * vz
                        gy += wxa * dwyb * vz
                        gz += wxa * wyb * tl.sum(v * dwz, axis=1)
                    else:
                        gx += wxa * wyb * vz
            if GRAD:
                tl.store(out + (vec * npts + i) * 3, gx, mask=m)
                tl.store(out + (vec * npts + i) * 3 + 1, gy, mask=m)
                tl.store(out + (vec * npts + i) * 3 + 2, gz, mask=m)
            else:
                tl.store(out + vec * npts + i, gx, mask=m)


_KERNELS: dict = {}


def _kernel(name):
    if name not in _KERNELS:
        function = dict(apply=_k_apply, block=_k_block, geometry=_k_geometry,
                        level_keep=_level_keep, level_expand=_level_expand)[name]
        if os.environ.get("MLES_CELL_J_COMPILE", "1") != "0":
            function = torch.compile(function, dynamic=True)
        _KERNELS[name] = function
    return _KERNELS[name]


# ----------------------------------------------------------------------------- tiling


def _sigma_classes(sigma, beta, ratio):
    """0 for sigma <= 1/(2 beta) (all pairs kappa >= beta); then geometric classes."""
    s0 = 0.5 / beta
    c = torch.floor(torch.log(torch.clamp(sigma / s0, min=1.0)) / math.log(ratio)).long() + 1
    return torch.where(sigma <= s0, torch.zeros_like(c), c)


def _bisection_layout(class_counts, tile):
    """Segment tree of the recursive bisection, computed on the host from the class sizes alone.

    A segment of n points (m = ceil(n / T) tiles) splits into ceil(m / 2) * T points on the
    left and the rest on the right, so leaves are full tiles except at most one per class.
    Returns per level (root = classes ... leaves = tiles): segment starts, counts, and for every
    non-leaf level each node's first child and child count (1 or 2) in the next level.
    """
    counts = np.asarray([c for c in class_counts if c > 0], dtype=np.int64)
    starts = np.cumsum(counts) - counts
    levels, children = [(starts, counts)], []
    while True:
        tiles = (counts + tile - 1) // tile
        if tiles.max() <= 1:
            break
        split = tiles > 1
        left = np.where(split, (tiles + 1) // 2 * tile, counts)
        nchild = 1 + split.astype(np.int64)
        first = np.cumsum(nchild) - nchild
        new_starts = np.empty(nchild.sum(), dtype=np.int64)
        new_counts = np.empty_like(new_starts)
        new_starts[first], new_counts[first] = starts, left
        second = first[split] + 1
        new_starts[second], new_counts[second] = starts[split] + left[split], counts[split] - left[split]
        children.append((first, nchild))
        starts, counts = new_starts, new_counts
        levels.append((starts, counts))
    return levels, children


def _kd_tiles(coordinates, classes, tile):
    """Recursive coordinate bisection within each sigma class into tiles of <= tile points.

    Returns (order, leaf, layout): the point permutation, each permuted point's tile id and the
    host-side segment tree (_bisection_layout).  Each level sorts the points of every segment
    along the segment's longest box axis; later levels only permute inside child segments, so
    every level's segments stay contiguous in the final order.  One host synchronisation.
    """
    device = coordinates.device
    n = coordinates.shape[0]
    nclass = int(classes.max()) + 1
    class_counts = torch.bincount(classes, minlength=nclass).cpu().numpy()
    layout = _bisection_layout(class_counts, tile)
    levels, _ = layout
    order = torch.argsort(classes, stable=True)
    for starts, counts in levels[:-1]:
        nseg = len(starts)
        seg = torch.repeat_interleave(torch.arange(nseg, device=device),
                                      torch.as_tensor(counts, device=device), output_size=n)
        x = coordinates[order]
        index = seg[:, None].expand(-1, 3)
        lo = torch.full((nseg, 3), float("inf"), device=device, dtype=x.dtype).scatter_reduce(0, index, x, "amin")
        hi = torch.full((nseg, 3), -float("inf"), device=device, dtype=x.dtype).scatter_reduce(0, index, x, "amax")
        axis = torch.argmax(hi - lo, dim=1)
        value = x.gather(1, axis[seg][:, None])[:, 0]
        low, extent = lo.gather(1, axis[:, None])[:, 0], (hi - lo).amax(1)
        key = seg.double() + 0.999 * (value - low[seg]) / torch.clamp(extent[seg], min=1e-300)
        order = order[torch.argsort(key)]
    starts, counts = levels[-1]
    leaf = torch.repeat_interleave(torch.arange(len(starts), device=device),
                                   torch.as_tensor(counts, device=device), output_size=n)
    return order, leaf, layout


def _level_keep(a, b, valid, nlo, nhi, ns, cutoff: float, beta: float, inverse_omega2: float):
    """Node pair kept while its box distance is below cutoff / min(beta, kappa_min)."""
    gap = torch.clamp(torch.maximum(nlo[b] - nhi[a], nlo[a] - nhi[b]), min=0.0)
    dist = torch.sqrt((gap * gap).sum(-1))
    sa, sb = ns[a], ns[b]
    kappa = torch.rsqrt(2.0 * (sa * sa + sb * sb) + inverse_omega2)
    return valid & (dist * torch.clamp(kappa, max=beta) < cutoff)


def _level_expand(a, b, first, nchild, last: int):
    """Children pairs (2 x 2 per pair; invalid ones and, for a == b, the mirrored pair masked) of the
    kept symmetric node pairs (a <= b).  Children keep their parents' order, so a < b gives
    child(a) < child(b)."""
    two = torch.arange(2, device=a.device)
    ca = torch.clamp(first[a][:, None] + two, max=last)
    cb = torch.clamp(first[b][:, None] + two, max=last)
    va, vb = two < nchild[a][:, None], two < nchild[b][:, None]
    ca, cb = ca[:, :, None].expand(-1, 2, 2), cb[:, None, :].expand(-1, 2, 2)
    return ca.reshape(-1), cb.reshape(-1), (va[:, :, None] & vb[:, None, :] & (ca <= cb)).reshape(-1)


def _dual_tree_pairs(layout, lo, hi, smax, cutoff, beta, inverse_omega2, *, start_nodes=1024, chunk=1 << 20):
    """Symmetric leaf pairs A <= B (int32) with box distance < cutoff / min(beta, kappa_min(A, B)).

    Level-synchronous dual traversal of the bisection tree: node boxes and widths are reduced
    bottom-up from the leaves; all node pairs of the deepest level with <= start_nodes nodes
    are tested, then kept pairs descend one level at a time, expanded and tested in chunks of
    parents (one compaction per chunk).  Work and memory are linear in the kept pairs.
    """
    device = lo.device
    levels, children = layout
    depth = len(levels)
    boxes = [None] * depth
    boxes[-1] = (lo, hi, smax)
    first = [torch.as_tensor(f, device=device) for f, _ in children]
    nchild = [torch.as_tensor(c, device=device) for _, c in children]
    for level in range(depth - 2, -1, -1):
        m = len(levels[level][0])
        par = torch.repeat_interleave(torch.arange(m, device=device), nchild[level],
                                      output_size=len(levels[level + 1][0]))
        clo, chi, cs = boxes[level + 1]
        boxes[level] = (
            torch.full((m, 3), float("inf"), device=device, dtype=clo.dtype).scatter_reduce(
                0, par[:, None].expand(-1, 3), clo, "amin"),
            torch.full((m, 3), -float("inf"), device=device, dtype=chi.dtype).scatter_reduce(
                0, par[:, None].expand(-1, 3), chi, "amax"),
            torch.zeros(m, device=device, dtype=cs.dtype).scatter_reduce(0, par, cs, "amax"))
    begin = max([lv for lv in range(depth) if len(levels[lv][0]) <= start_nodes] or [0])
    keep_fn, expand_fn = _kernel("level_keep"), _kernel("level_expand")
    roots = torch.arange(len(levels[begin][0]), device=device)
    a, b = roots.repeat_interleave(len(roots)), roots.repeat(len(roots))
    nlo, nhi, ns = boxes[begin]
    index = torch.nonzero(keep_fn(a, b, a <= b, nlo, nhi, ns, cutoff, beta, inverse_omega2))[:, 0]
    a, b = a[index].int(), b[index].int()
    for level in range(begin, depth - 1):
        nlo, nhi, ns = boxes[level + 1]
        last = len(levels[level + 1][0]) - 1
        kept_a, kept_b = [], []
        for i in range(0, len(a), chunk):                 # bounded expand-and-test workspace
            ca, cb, valid = expand_fn(a[i:i + chunk].long(), b[i:i + chunk].long(), first[level], nchild[level], last)
            index = torch.nonzero(keep_fn(ca, cb, valid, nlo, nhi, ns, cutoff, beta, inverse_omega2))[:, 0]
            kept_a.append(ca[index].int())
            kept_b.append(cb[index].int())
        a, b = torch.cat(kept_a), torch.cat(kept_b)
    return a, b


# ----------------------------------------------------------------------------- B-spline mesh


def _centered_bspline(x, order):
    """Centred cardinal B-spline M_p(x), support (-p/2, p/2) (FP64 truncated powers; tests only)."""
    degree = order - 1
    out = torch.zeros_like(x)
    for k in range(order + 1):
        out = out + ((-1.0) ** k) * math.comb(order, k) * torch.clamp(x + 0.5 * order - k, min=0.0) ** degree
    return out / math.factorial(degree)


def _bspline_stencil(t, order):
    """Cox-de Boor recursion for the p weights M_p(t + j), j = 0..p-1, t in [0, 1), and their
    derivatives; returned for nodes in increasing order (j reversed), shape [..., p]."""
    a = torch.stack([t, 1.0 - t], -1)                         # M_2(t + j), j = 0, 1
    previous = a
    for n in range(3, order + 1):
        j = torch.arange(n, device=t.device, dtype=t.dtype)
        x = t[..., None] + j                                  # [..., n]
        left = torch.cat([a, torch.zeros_like(a[..., :1])], -1)          # M_{n-1}(t + j)
        right = torch.cat([torch.zeros_like(a[..., :1]), a], -1)         # M_{n-1}(t + j - 1)
        previous = a
        a = (x * left + (n - x) * right) / (n - 1)
    pad = torch.zeros_like(previous[..., :1])
    derivative = torch.cat([previous, pad], -1) - torch.cat([pad, previous], -1)
    return a.flip(-1), derivative.flip(-1)


def _smooth(n):
    """Smallest m >= n with only 2, 3, 5, 7 prime factors."""
    m = max(1, int(n))
    while True:
        r = m
        for f in (2, 3, 5, 7):
            while r % f == 0:
                r //= f
        if r == 1:
            return m
        m += 1


def _spline_dtft_1d(theta, order, kind):
    """1D deconvolution factor R1(theta) with R1 -> 1 + p theta^2/12 at 0."""
    def mhat(t):
        half = 0.5 * t
        safe = torch.where(half.abs() < 1e-12, torch.ones_like(half), half)
        return torch.where(half.abs() < 1e-12, torch.ones_like(half), torch.sin(safe) / safe) ** order
    if kind == "plain":
        return 1.0 / mhat(theta) ** 2
    aliases = [mhat(theta + 2.0 * math.pi * j) for j in range(-6, 7)]
    if kind == "spme":
        return 1.0 / sum(aliases) ** 2
    if kind == "optimal":
        return mhat(theta) ** 2 / sum(a * a for a in aliases) ** 2
    raise ValueError(kind)


_INFLUENCE_CACHE: dict = {}
_INFLUENCE_CACHE_SIZE = 2


class _FarMesh:
    """Lab-fixed B-spline mesh for the far kernel erf(beta r)/r, aperiodic (Hockney)."""

    def __init__(self, coordinates, beta, config: LinearCellConfig):
        p, h = int(config.order), float(config.beta_h) / float(beta)
        if p % 2:
            raise ValueError("B-spline order must be even")
        self.order, self.h, self.beta, self.dtype = p, h, float(beta), config.mesh_dtype
        x = coordinates.double()
        bounds = torch.stack([x.min(0).values, x.max(0).values]).cpu()     # one host synchronisation
        origin = bounds[0] - 0.5 * p * h
        n = [_smooth(int(math.ceil(float(bounds[1, d] - origin[d]) / h)) + p // 2 + 2) for d in range(3)]
        self.origin, self.n = origin.to(x.device), tuple(n)
        self.stencil_entries = int(config.stencil_entries)
        self.use_triton = config.near_backend == "triton"
        self.batch_bytes = int(config.far_batch_bytes)
        self._weights(x)
        self.influence = self._influence(config.influence)

    def _weights(self, x):
        p, h = self.order, self.h
        u = (x - self.origin) / h
        base = torch.floor(u)
        frac = u - base
        start = (base - (p // 2 - 1)).long()
        if os.environ.get("MLES_CELL_J_CHECK") == "1":    # guaranteed by the mesh bounds
            if bool((start < 0).any()) or any(bool((start[:, d] + p > self.n[d]).any()) for d in range(3)):
                raise RuntimeError("B-spline stencil outside the far-field mesh")
        self.start = start.int()
        self.w = torch.empty((len(x), 3, p), dtype=self.dtype, device=x.device)
        self.dw = torch.empty_like(self.w)
        for i in range(0, len(x), 1 << 18):                   # [P, 3, p], nodes start .. start+p-1
            w, dw = _bspline_stencil(frac[i:i + (1 << 18)], p)
            self.w[i:i + (1 << 18)], self.dw[i:i + (1 << 18)] = w, dw / h

    def _influence(self, kind):
        """Real rfft-grid influence [2nx, 2ny, nz+1] (mesh dtype), cached by mesh shape."""
        key = (self.n, self.h, self.beta, self.order, kind, self.dtype, str(self.origin.device))
        if key in _INFLUENCE_CACHE:
            _INFLUENCE_CACHE[key] = _INFLUENCE_CACHE.pop(key)
            return _INFLUENCE_CACHE[key]
        nx, ny, nz = self.n
        dev, h, beta, p = self.origin.device, self.h, self.beta, self.order

        def offsets(m):
            d = torch.arange(2 * m, device=dev, dtype=torch.int64)
            return torch.where(d <= m, d, d - 2 * m)

        ox, oy, oz = offsets(nx), offsets(ny), offsets(nz)
        kernel = torch.empty((2 * nx, 2 * ny, 2 * nz), device=dev, dtype=self.dtype)
        m2yz = oy[:, None] ** 2 + oz[None, :] ** 2
        step = max(1, (1 << 23) // m2yz.numel())
        for i in range(0, 2 * nx, step):
            m2 = ox[i:i + step, None, None] ** 2 + m2yz                     # exact integers
            r = h * torch.sqrt(m2.to(torch.float64))
            v = torch.where(m2 > 0, torch.special.erf(beta * r) / torch.clamp(r, min=1e-300),
                            torch.full_like(r, _TWO_OVER_SQRT_PI * beta))
            kernel[i:i + step] = v.to(self.dtype)
        spectrum = torch.fft.rfftn(kernel).real.contiguous()
        del kernel
        tx = 2.0 * math.pi * torch.fft.fftfreq(2 * nx, device=dev, dtype=torch.float64)
        ty = 2.0 * math.pi * torch.fft.fftfreq(2 * ny, device=dev, dtype=torch.float64)
        tz = 2.0 * math.pi * torch.fft.rfftfreq(2 * nz, device=dev, dtype=torch.float64)
        rx, ry, rz = (_spline_dtft_1d(t, p, kind) for t in (tx, ty, tz))
        t2yz = ty[:, None] ** 2 + tz[None, :] ** 2
        ryz = ry[:, None] * rz[None, :]
        step = max(1, (1 << 23) // t2yz.numel())
        for i in range(0, 2 * nx, step):
            t2 = tx[i:i + step, None, None] ** 2 + t2yz
            excess = rx[i:i + step, None, None] * ryz - 1.0
            corr = 4.0 * math.pi / h * torch.exp(-t2 / (4.0 * beta * beta * h * h)) * excess / torch.clamp(t2, min=1e-300)
            corr = torch.where(t2 > 0, corr, torch.full_like(corr, 4.0 * math.pi / h * p / 12.0))
            spectrum[i:i + step] += corr.to(spectrum.dtype)
        _INFLUENCE_CACHE[key] = spectrum
        while len(_INFLUENCE_CACHE) > _INFLUENCE_CACHE_SIZE:
            _INFLUENCE_CACHE.pop(next(iter(_INFLUENCE_CACHE)))
        return spectrum

    # --- spread / gather on the inner mesh (flattened), batch [B, ...]
    def _flat_index(self, sl):
        p = self.order
        nx, ny, nz = self.n
        s = self.start[sl].long()
        a = torch.arange(p, device=s.device)
        ix = (s[:, 0, None] + a)[:, :, None, None]
        iy = (s[:, 1, None] + a)[:, None, :, None]
        iz = (s[:, 2, None] + a)[:, None, None, :]
        return ((ix * ny + iy) * nz + iz).reshape(len(s), -1).int()

    def _chunk(self, nvec):
        return max(256, self.stencil_entries // (max(1, nvec) * self.order ** 3))

    @property
    def _triton(self):
        return triton is not None and self.dtype == torch.float32 and self.w.is_cuda and self.use_triton

    def spread(self, q):
        """q [B, P] (P = len of the plan's slot arrays) -> mesh [B, nx, ny, nz]."""
        nx, ny, nz = self.n
        b, npts = q.shape
        mesh = q.new_zeros((b, nx * ny * nz), dtype=self.dtype)
        if self._triton:
            qf = q.to(torch.float32).contiguous()
            _tr_spread_kernel[(triton.cdiv(npts, 64),)](qf, self.w, self.start, mesh, npts, b, npts, nx * ny * nz,
                                                        ny, nz, P=self.order, BLOCK=64, num_warps=4)
            return mesh.view(b, nx, ny, nz)
        chunk = self._chunk(b)
        for i in range(0, npts, chunk):
            sl = slice(i, i + chunk)
            w = self.w[sl]
            stencil = (w[:, 0, :, None, None] * w[:, 1, None, :, None] * w[:, 2, None, None, :]).reshape(len(w), -1)
            values = q[:, sl].to(self.dtype)[:, :, None] * stencil[None]
            mesh.index_add_(1, self._flat_index(sl).reshape(-1), values.reshape(b, -1))
        return mesh.view(b, nx, ny, nz)

    def gather(self, psi, *, gradient=False):
        """psi [B, nx, ny, nz] -> values [B, P] (or gradients [B, P, 3])."""
        b = psi.shape[0]
        flat = psi.reshape(b, -1)
        npts = self.w.shape[0]
        out = psi.new_empty((b, npts, 3) if gradient else (b, npts), dtype=self.dtype)
        if self._triton:
            nx, ny, nz = self.n
            _tr_gather_kernel[(triton.cdiv(npts, 64),)](flat.contiguous(), self.w, self.dw, self.start, out, npts, b,
                                                        nx * ny * nz, ny, nz, P=self.order, BLOCK=64,
                                                        GRAD=bool(gradient), num_warps=4)
            return out
        chunk = self._chunk(b * (3 if gradient else 1))
        for i in range(0, npts, chunk):
            sl = slice(i, i + chunk)
            vals = flat[:, self._flat_index(sl)]                # [B, C, p^3]
            w = self.w[sl]
            c, p = w.shape[0], self.order
            vals = vals.view(b, c, p, p, p)
            if not gradient:
                out[:, sl] = torch.einsum("bcxyz,cx,cy,cz->bc", vals, w[:, 0], w[:, 1], w[:, 2])
            else:
                d = self.dw[sl]
                out[:, sl, 0] = torch.einsum("bcxyz,cx,cy,cz->bc", vals, d[:, 0], w[:, 1], w[:, 2])
                out[:, sl, 1] = torch.einsum("bcxyz,cx,cy,cz->bc", vals, w[:, 0], d[:, 1], w[:, 2])
                out[:, sl, 2] = torch.einsum("bcxyz,cx,cy,cz->bc", vals, w[:, 0], w[:, 1], d[:, 2])
        return out

    def convolve(self, mesh):
        """Aperiodic convolution of [B, nx, ny, nz] with the far influence (staged zero-padded FFT)."""
        nx, ny, nz = self.n
        x = torch.fft.rfft(mesh, n=2 * nz, dim=-1)
        x = torch.fft.fft(x, n=2 * ny, dim=-2)
        x = torch.fft.fft(x, n=2 * nx, dim=-3)
        x = x * self.influence
        x = torch.fft.ifft(x, dim=-3)[..., :nx, :, :]
        x = torch.fft.ifft(x, dim=-2)[..., :, :ny, :]
        return torch.fft.irfft(x, n=2 * nz, dim=-1)[..., :nz]

    def potential(self, q, *, gradient=False):
        """Far potential (or its gradient) at the plan points for charges q [B, P], in vector groups
        whose FFT workspace fits far_batch_bytes."""
        nx, ny, nz = self.n
        per_vector = 3 * 4 * nx * ny * (nz + 1) * 2 * torch.finfo(self.dtype).bits // 8
        group = max(1, self.batch_bytes // per_vector)
        outs = [self.gather(self.convolve(self.spread(q[i:i + group])), gradient=gradient)
                for i in range(0, q.shape[0], group)]
        return torch.cat(outs, 0)


# ----------------------------------------------------------------------------- plan


def _near_cache_ok(nbytes, device):
    """MLES_CELL_J_NEAR_CACHE: "auto" (default) = store the near-field blocks (bit-identical values, read instead of two
    erf evaluations per point pair and apply) on GPUs with >= 64 GiB when they need at most MLES_CELL_J_NEAR_CACHE_GB
    (default 4) and a quarter of the free memory; "1" = whenever they fit the budget; "0" = never (the blocks
    recomputed per apply, as before: the RTX 5090's FP32 rate makes the recomputation the cheaper form there)."""
    mode = os.environ.get("MLES_CELL_J_NEAR_CACHE", "auto").strip().lower()
    if mode == "0" or not torch.cuda.is_available() or torch.device(device).type != "cuda":
        return False
    budget = float(os.environ.get("MLES_CELL_J_NEAR_CACHE_GB", "4")) * 2 ** 30
    if nbytes > budget:
        return False
    free, total = torch.cuda.mem_get_info(device)
    if mode == "auto" and total < 64 * 2 ** 30:
        return False
    return nbytes <= 0.25 * (free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))


def _near_cached_warps(cfg):
    return int(os.environ.get("MLES_CELL_J_NEAR_CACHE_WARPS", "4"))


class LinearCellPlan:
    """Geometry-only plan for y = V(x, sigma) q at one geometry (built from detached values)."""

    def __init__(self, coordinates, sigma, omega=None, config: LinearCellConfig | None = None):
        config = config or LinearCellConfig()
        self.config = config
        x = coordinates.detach().double()
        s = sigma.detach().double()
        dev = x.device
        self.npoints = n = x.shape[0]
        self.inverse_omega2 = 0.0 if omega is None else float(omega) ** -2
        self.beta = float(config.beta) if omega is None else min(float(config.beta), float(omega))
        tile = int(config.tile)
        self.tile = tile
        # --- tiles
        classes = _sigma_classes(s, self.beta, config.class_ratio)
        order, leaf, layout = _kd_tiles(x, classes, tile)
        tile_starts, _ = layout[0][-1]
        ntiles = len(tile_starts)
        first = torch.as_tensor(tile_starts, device=dev)
        slot = leaf * tile + (torch.arange(n, device=dev) - first[leaf])
        self.ntiles = ntiles
        self.slot = torch.empty(n, dtype=torch.long, device=dev)
        self.slot[order] = slot                      # original point -> padded slot
        valid = torch.zeros(ntiles * tile, dtype=torch.bool, device=dev)
        valid[slot] = True
        self.valid = valid
        xs = torch.zeros((ntiles * tile, 3), dtype=torch.float64, device=dev)
        xs[slot] = x[order]
        lo = torch.full((ntiles, 3), float("inf"), dtype=torch.float64, device=dev).scatter_reduce(
            0, leaf[:, None].expand(-1, 3), x[order], "amin")
        hi = torch.full((ntiles, 3), -float("inf"), dtype=torch.float64, device=dev).scatter_reduce(
            0, leaf[:, None].expand(-1, 3), x[order], "amax")
        center = 0.5 * (lo + hi)
        # dummy slots sit at their tile centre with zero charge
        xs = torch.where(valid[:, None], xs, center.repeat_interleave(tile, 0))
        ss = torch.ones(ntiles * tile, dtype=torch.float64, device=dev)
        ss[slot] = s[order]
        smax = torch.zeros(ntiles, dtype=torch.float64, device=dev).scatter_reduce(0, leaf, s[order], "amax")
        self.center = center
        nd = config.near_dtype
        local = (xs - center.repeat_interleave(tile, 0)).to(nd).view(ntiles, tile, 3)
        self.tx, self.ty, self.tz = (local[..., i].contiguous() for i in range(3))
        self.sigma_t = ss.to(nd).view(ntiles, tile)
        self.sigma2_t = (ss * ss).to(nd).view(ntiles, tile)
        self.lo, self.hi, self.smax = lo, hi, smax
        self.layout = layout
        self.symmetric_pairs = self._symmetric_tile_pairs()
        # --- far mesh over the padded slot layout (dummies carry zero charge)
        self.mesh = _FarMesh(xs, self.beta, config)
        # the stored near-field blocks, built here (never inside a later CUDA-graph capture of an apply)
        self.near_blocks()

    def _reach(self, sa, sb):
        kappa_min = torch.rsqrt(2.0 * (sa * sa + sb * sb) + self.inverse_omega2)
        return self.config.cutoff / torch.clamp(kappa_min, max=self.beta)

    def _symmetric_tile_pairs(self):
        a, b = _dual_tree_pairs(self.layout, self.lo, self.hi, self.smax, float(self.config.cutoff), self.beta,
                                self.inverse_omega2)
        return a.contiguous(), b.contiguous()

    @property
    def pairs(self):
        """Ordered tile pairs (both orders), sorted by row tile: the torch.compile path and tests."""
        if getattr(self, "_ordered", None) is None:
            a, b = self.symmetric_pairs
            off = a != b
            a2, b2 = torch.cat([a, b[off]]).long(), torch.cat([b, a[off]]).long()
            order = torch.argsort(a2 * self.ntiles + b2)
            self._ordered = (a2[order].int().contiguous(), b2[order].int().contiguous())
        return self._ordered

    @property
    def ordered_pair_count(self):
        a, b = self.symmetric_pairs
        return 2 * len(a) - int((a == b).sum())

    @property
    def triton(self):
        return (self.config.near_backend == "triton" and triton is not None
                and self.config.near_dtype == torch.float32 and self.tx.is_cuda)


    def _tile_pairs_bruteforce(self, chunk=512):
        """O(ntiles^2) reference for the dual-tree search (tests)."""
        nt, out = self.ntiles, []
        for i in range(0, nt, chunk):
            sl = slice(i, i + chunk)
            gap = torch.clamp(torch.maximum(self.lo[None, :, :] - self.hi[sl, None, :],
                                            self.lo[sl, None, :] - self.hi[None, :, :]), min=0.0)
            keep = torch.linalg.vector_norm(gap, dim=-1) < self._reach(self.smax[sl, None], self.smax[None, :])
            a, b = torch.nonzero(keep, as_tuple=True)
            out.append((a + i) * nt + b)
        key = torch.sort(torch.cat(out)).values
        return (key // nt).int(), (key % nt).int()

    # --- layout
    def to_slots(self, q):
        """[..., P] -> [B, ntiles*T] padded slot layout (near-field dtype)."""
        flat = q.reshape(-1, self.npoints)
        out = flat.new_zeros((flat.shape[0], self.ntiles * self.tile), dtype=self.config.near_dtype)
        out[:, self.slot] = flat.to(self.config.near_dtype)
        return out

    def from_slots(self, y, like):
        return y[:, self.slot].reshape(like.shape).to(like.dtype)

    # --- near field
    def near_blocks(self):
        """The near-field blocks [K, T, T] (FP32) of the symmetric tile pairs, stored once per plan when
        MLES_CELL_J_NEAR_CACHE allows (see _near_cache_bytes), else None (recomputed per apply as before)."""
        cached = self.__dict__.get("_near_blocks", False)
        if cached is not False:
            return cached
        pa, pb = self.symmetric_pairs
        blocks = None
        nbytes = 4 * len(pa) * self.tile * self.tile
        if self.triton and len(pa) and _near_cache_ok(nbytes, self.tx.device):
            blocks = torch.empty((len(pa), self.tile, self.tile), dtype=torch.float32, device=self.tx.device)
            _tr_values_kernel[(len(pa),)](self.tx, self.ty, self.tz, self.sigma2_t, self.center, blocks, pa, pb,
                                          self.beta, self.inverse_omega2, T=self.tile,
                                          num_warps=self.config.triton_warps)
        self.__dict__["_near_blocks"] = blocks
        return blocks

    def _near_apply_slots(self, qs):
        """qs [B, ntiles*T] -> [B, ntiles*T] (FP64 accumulation)."""
        cfg, tile = self.config, self.tile
        b = qs.shape[0]
        if self.triton:
            pa, pb = self.symmetric_pairs
            out = torch.zeros((b, self.ntiles * tile), dtype=torch.float64, device=qs.device)
            if len(pa):
                blocks = self.near_blocks()
                if blocks is not None:
                    _tr_apply_cached_kernel[(len(pa),)](blocks, qs.contiguous(), out, pa, pb, b, self.ntiles * tile,
                                                        T=tile, num_warps=_near_cached_warps(cfg))
                    return out
                _tr_apply_kernel[(len(pa),)](self.tx, self.ty, self.tz, self.sigma2_t, self.center, qs.contiguous(),
                                             out, pa, pb, b, self.ntiles * tile, self.beta, self.inverse_omega2,
                                             T=tile, num_warps=cfg.triton_warps)
            return out
        pa, pb = self.pairs
        acc = torch.zeros((b, self.ntiles, tile), dtype=torch.float64, device=qs.device)
        tq = qs.view(b, self.ntiles, tile)
        if b == 1:
            kernel = _kernel("apply")
            for i in range(0, len(pa), cfg.pair_chunk):
                sl = slice(i, i + cfg.pair_chunk)
                out = kernel(self.tx, self.ty, self.tz, self.center, self.sigma2_t, tq[0], pa[sl], pb[sl], self.beta,
                             self.inverse_omega2)
                acc[0].index_add_(0, pa[sl].long(), out.double())
            return acc.view(b, -1)
        kernel = _kernel("block")
        chunk = max(1, cfg.pair_chunk // 4)
        for i in range(0, len(pa), chunk):
            sl = slice(i, i + chunk)
            blocks = kernel(self.tx, self.ty, self.tz, self.center, self.sigma2_t, pa[sl], pb[sl], self.beta,
                            self.inverse_omega2)
            out = torch.bmm(blocks, tq[:, pb[sl]].permute(1, 2, 0))
            acc.index_add_(1, pa[sl].long(), out.permute(2, 0, 1).double())
        return acc.view(b, -1)

    # --- operator in slot layout
    def apply_slots(self, qs, *, near=True, far=True):
        out = torch.zeros(qs.shape, dtype=torch.float64, device=qs.device)
        if near:
            out += self._near_apply_slots(qs)
        if far:
            out += self.mesh.potential(qs).double()
        return out

    def apply(self, q, *, near=True, far=True):
        """V q for q [..., P] (original point order), result in q's dtype."""
        return self.from_slots(self.apply_slots(self.to_slots(q), near=near, far=far), q)

    def geometry(self, g, q):
        """(d/dx [P,3], d/dsigma [P]) of sum_b g_b^T V q_b for g, q [..., P]."""
        gs, qs = self.to_slots(g), self.to_slots(q)
        cfg, tile, nt = self.config, self.tile, self.ntiles
        if self.triton:
            pa, pb = self.symmetric_pairs
            acc = torch.zeros((nt * tile, 4), dtype=torch.float64, device=qs.device)
            for v in range(qs.shape[0]):
                if len(pa):
                    _tr_geometry_kernel[(len(pa),)](self.tx, self.ty, self.tz, self.sigma2_t, self.sigma_t, self.center,
                                                    qs[v].contiguous(), gs[v].contiguous(), acc, pa, pb, self.beta,
                                                    self.inverse_omega2, T=tile, num_warps=cfg.triton_warps)
            grad_c, grad_s = acc[:, :3].contiguous(), acc[:, 3].contiguous()
        else:
            pa, pb = self.pairs
            grad_c = torch.zeros((nt, tile, 3), dtype=torch.float64, device=qs.device)
            grad_s = torch.zeros((nt, tile), dtype=torch.float64, device=qs.device)
            kernel = _kernel("geometry")
            for v in range(qs.shape[0]):
                tq, tg = qs[v].view(nt, tile), gs[v].view(nt, tile)
                for i in range(0, len(pa), cfg.pair_chunk):
                    sl = slice(i, i + cfg.pair_chunk)
                    out = kernel(self.tx, self.ty, self.tz, self.center, self.sigma2_t, self.sigma_t, tq, tg,
                                 pa[sl], pb[sl], self.beta, self.inverse_omega2).double()
                    grad_c.index_add_(0, pa[sl].long(), out[..., :3])
                    grad_s.index_add_(0, pa[sl].long(), out[..., 3])
            grad_c, grad_s = grad_c.view(-1, 3), grad_s
        # far field: g_i grad phi[q](x_i) + q_i grad phi[g](x_i)
        both = torch.cat([qs, gs], 0)
        field_ = self.mesh.potential(both, gradient=True).double()       # [2B, P', 3]
        b = qs.shape[0]
        grad_c += (gs[:, :, None].double() * field_[:b] + qs[:, :, None].double() * field_[b:]).sum(0)
        return grad_c[self.slot], grad_s.view(-1)[self.slot]


# ----------------------------------------------------------------------------- autograd


def linear_cell_apply(q, coordinates, sigma, plan: LinearCellPlan):
    """y = V(x, sigma) q, matrix-free, linear scaling; any order in q, first order in geometry."""
    return (_LinearApplyQ.apply(q, coordinates, sigma, plan)
            + _LinearGeometryTangent.apply(q.detach(), coordinates, sigma, plan))


class _LinearApplyQ(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, coordinates, sigma, plan):
        ctx.plan = plan
        ctx.save_for_backward(coordinates, sigma)
        return plan.apply(q.detach())

    @staticmethod
    def backward(ctx, grad):
        coordinates, sigma = ctx.saved_tensors
        return linear_cell_apply(grad, coordinates, sigma, ctx.plan), None, None, None


class _LinearGeometryTangent(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, coordinates, sigma, plan):
        ctx.plan = plan
        ctx.save_for_backward(q)
        ctx.dtypes = (coordinates.dtype, sigma.dtype)
        return torch.zeros_like(q)

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise NotImplementedError("second geometry derivatives of the Gaussian-cell J are not implemented")
        if not (ctx.needs_input_grad[1] or ctx.needs_input_grad[2]):
            return None, None, None, None
        q, = ctx.saved_tensors
        grad_c, grad_s = ctx.plan.geometry(grad.detach(), q)
        return None, grad_c.to(ctx.dtypes[0]), grad_s.to(ctx.dtypes[1]), None
