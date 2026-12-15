#!/usr/bin/env python3
"""Neighbour-list Becke partition in three Triton kernels (scripts.qm9_b97_tiled.neighbour_becke, opt-in
MLES_BECKE_TRITON=1): the tapered partition without row screening, FP32, as _NeighbourBecke computes it.

* candidates: per point the owner, then every atom within the cutoff in the 27 cells of AtomCells around the point,
  in AtomCells.query's order (cell offsets in meshgrid order, atoms in the cell list's order; FP64 distance test):
  the same candidate sets, without the [Q, 27, width] work arrays and the per-chunk host syncs;
* forward: one program per block of points keeps the candidates' positions, distances and taper weights in registers
  and loops over the cell rows, P~_r = tau_r prod_j (1 - tau_j (1 - s_rj)) (the [n, K, K, 3] row-pair tensors of
  _becke_forward are never formed);
* backward: the closed-form adjoint of _becke_backward in the same row loop (exclusive products from the product of
  the non-zero factors and the count of zero factors), column accumulators in registers, the atom adjoint by FP32
  atomics.
The same arithmetic in another FP32 order (W64: weights to ~1e-7 relative).  An FP32 overflow anywhere in the
backward (non-finite result) reruns it in FP64 through _becke_backward, as the deferred check of the default path.
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

KCAP = 128          # candidates per point (W64 water at a 10 bohr cutoff: <= 77); more: the default path


@triton.jit
def _mul(a, b):
    return a * b


@triton.jit
def _candidates_kernel(PTS, OWNER, ATOMS, ORDER, TSTART, TCOUNT, CAND, COUNT, META,
                       c0x, c0y, c0z, nx, ny, nz, P, width,
                       KC: tl.constexpr, BLOCK: tl.constexpr):
    # META: FP64 [origin x, y, z, cell size] (FP64 scalars, as AtomCells)
    ox = tl.load(META + 0)
    oy = tl.load(META + 1)
    oz = tl.load(META + 2)
    h = tl.load(META + 3)
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pm = p < P
    p64 = p.to(tl.int64)
    qx = tl.load(PTS + p64 * 3 + 0, mask=pm, other=0.0).to(tl.float64)
    qy = tl.load(PTS + p64 * 3 + 1, mask=pm, other=0.0).to(tl.float64)
    qz = tl.load(PTS + p64 * 3 + 2, mask=pm, other=0.0).to(tl.float64)
    owner = tl.load(OWNER + p64, mask=pm, other=0)
    cx = tl.floor((qx - ox) / h).to(tl.int64) - c0x
    cy = tl.floor((qy - oy) / h).to(tl.int64) - c0y
    cz = tl.floor((qz - oz) / h).to(tl.int64) - c0z
    tl.store(CAND + p64 * KC, owner.to(tl.int32), mask=pm)
    count = tl.zeros([BLOCK], dtype=tl.int32)
    for o in range(0, 27):
        ix = cx + (o // 9 - 1)
        iy = cy + ((o // 3) % 3 - 1)
        iz = cz + (o % 3 - 1)
        inside = pm & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
        t = (ix * ny + iy) * nz + iz
        st = tl.load(TSTART + t, mask=inside, other=0)
        cn = tl.load(TCOUNT + t, mask=inside, other=0)
        for j in range(0, width):
            m = inside & (j < cn)
            a = tl.load(ORDER + st + j, mask=m, other=0)
            ax = tl.load(ATOMS + a * 3 + 0, mask=m, other=0.0).to(tl.float64) - qx
            ay = tl.load(ATOMS + a * 3 + 1, mask=m, other=0.0).to(tl.float64) - qy
            az = tl.load(ATOMS + a * 3 + 2, mask=m, other=0.0).to(tl.float64) - qz
            dist = tl.sqrt(ax * ax + ay * ay + az * az)
            ok = m & (dist < h) & (a != owner)
            slot = 1 + count
            tl.store(CAND + p64 * KC + slot, a.to(tl.int32), mask=ok & (slot < KC))
            count += ok.to(tl.int32)
    tl.store(COUNT + p64, 1 + count, mask=pm)


@triton.jit
def _columns(PTS, ATOMS, ELEM, CAND, COUNT, p, pm, r_off, width, KC: tl.constexpr):
    """Per point: candidate data [BP, KC] (atom, element, displacement x - R_j, distance, taper tau and d tau / dd)."""
    p64 = p.to(tl.int64)
    k = tl.arange(0, KC)
    cnt = tl.load(COUNT + p64, mask=pm, other=0)
    valid = (k[None, :] < cnt[:, None]) & pm[:, None]
    c = tl.load(CAND + p64[:, None] * KC + k[None, :], mask=valid, other=0).to(tl.int64)
    px = tl.load(PTS + p64 * 3 + 0, mask=pm, other=0.0)
    py = tl.load(PTS + p64 * 3 + 1, mask=pm, other=0.0)
    pz = tl.load(PTS + p64 * 3 + 2, mask=pm, other=0.0)
    ax = tl.load(ATOMS + c * 3 + 0, mask=valid, other=0.0)
    ay = tl.load(ATOMS + c * 3 + 1, mask=valid, other=0.0)
    az = tl.load(ATOMS + c * 3 + 2, mask=valid, other=0.0)
    e = tl.load(ELEM + c, mask=valid, other=0)
    dx = px[:, None] - ax
    dy = py[:, None] - ay
    dz = pz[:, None] - az
    d = tl.sqrt(dx * dx + dy * dy + dz * dz)
    y = tl.minimum(tl.maximum((r_off - d) / width, 0.0), 1.0)
    tau = y * y * y * (10.0 - 15.0 * y + 6.0 * y * y)
    dtau = -(30.0 * y * y * (1.0 - y) * (1.0 - y)) / width
    first = k[None, :] == 0
    tau = tl.where(first, 1.0, tau)
    dtau = tl.where(first, 0.0, dtau)
    tau = tl.where(valid, tau, 0.0)
    return k, cnt, valid, c, px, py, pz, ax, ay, az, e, dx, dy, dz, d, tau, dtau


@triton.jit
def _row(CAND, ATOMS, ELEM, ATAB, NE, p, pm, r, cnt, valid, k, px, py, pz, ax, ay, az, e, d, tau, r_off, width,
         KC: tl.constexpr, ITER: tl.constexpr):
    """Row r of every point of the block: the factors F_rj [BP, KC] and their intermediates."""
    p64 = p.to(tl.int64)
    rv = pm & (r < cnt)
    cr = tl.load(CAND + p64 * KC + r, mask=rv, other=0).to(tl.int64)
    rx = tl.load(ATOMS + cr * 3 + 0, mask=rv, other=0.0)
    ry = tl.load(ATOMS + cr * 3 + 1, mask=rv, other=0.0)
    rz = tl.load(ATOMS + cr * 3 + 2, mask=rv, other=0.0)
    er = tl.load(ELEM + cr, mask=rv, other=0)
    ddx = px - rx
    ddy = py - ry
    ddz = pz - rz
    d_r = tl.sqrt(ddx * ddx + ddy * ddy + ddz * ddz)
    yr = tl.minimum(tl.maximum((r_off - d_r) / width, 0.0), 1.0)
    tau_r = yr * yr * yr * (10.0 - 15.0 * yr + 6.0 * yr * yr)
    tau_r = tl.where(r == 0, 1.0, tau_r)
    tau_r = tl.where(rv, tau_r, 0.0)
    keep = rv[:, None] & valid & (k[None, :] != r)
    qx = rx[:, None] - ax
    qy = ry[:, None] - ay
    qz = rz[:, None] - az
    pair = tl.sqrt(qx * qx + qy * qy + qz * qz)
    pair = tl.where(keep, pair, 1.0)
    mu = (d_r[:, None] - d) / pair
    a = tl.load(ATAB + er[:, None] * NE + e, mask=keep, other=0.0)
    x0 = mu + a * (1.0 - mu * mu)
    x1 = 0.5 * x0 * (3.0 - x0 * x0)
    x2 = 0.5 * x1 * (3.0 - x1 * x1)
    x3 = 0.5 * x2 * (3.0 - x2 * x2)
    s = 0.5 * (1.0 - x3)
    f = tl.where(keep, 1.0 - tau * (1.0 - s), 1.0)
    return rv, tau_r, keep, qx, qy, qz, pair, mu, a, x0, x1, x2, s, f


@triton.jit
def _forward_kernel(PTS, ATOMS, ELEM, ATAB, CAND, COUNT, VALUE, TOTAL, P, NE, r_off, width,
                    KC: tl.constexpr, BP: tl.constexpr, ITER: tl.constexpr):
    p = tl.program_id(0) * BP + tl.arange(0, BP)
    pm = p < P
    k, cnt, valid, c, px, py, pz, ax, ay, az, e, dx, dy, dz, d, tau, dtau = _columns(
        PTS, ATOMS, ELEM, CAND, COUNT, p, pm, r_off, width, KC)
    kmax = tl.max(cnt, 0)
    total = tl.zeros([BP], dtype=tl.float32)
    cell0 = tl.zeros([BP], dtype=tl.float32)
    for r in range(0, kmax):
        rv, tau_r, keep, qx, qy, qz, pair, mu, a, x0, x1, x2, s, f = _row(
            CAND, ATOMS, ELEM, ATAB, NE, p, pm, r, cnt, valid, k, px, py, pz, ax, ay, az, e, d, tau, r_off, width,
            KC, ITER)
        cell = tau_r * tl.reduce(f, 1, _mul)
        total += cell
        cell0 = tl.where(r == 0, cell, cell0)
    p64 = p.to(tl.int64)
    tl.store(VALUE + p64, cell0 / tl.maximum(total, 0.0), mask=pm)
    tl.store(TOTAL + p64, total, mask=pm)


@triton.jit
def _backward_kernel(PTS, ATOMS, ELEM, ATAB, CAND, COUNT, VALUE, TOTAL, BAR, PBAR, ABAR, P, NE, r_off, width,
                     KC: tl.constexpr, BP: tl.constexpr, ITER: tl.constexpr):
    p = tl.program_id(0) * BP + tl.arange(0, BP)
    pm = p < P
    p64 = p.to(tl.int64)
    k, cnt, valid, c, px, py, pz, ax, ay, az, e, dx, dy, dz, d, tau, dtau = _columns(
        PTS, ATOMS, ELEM, CAND, COUNT, p, pm, r_off, width, KC)
    value = tl.load(VALUE + p64, mask=pm, other=0.0)
    total = tl.load(TOTAL + p64, mask=pm, other=1.0)
    bar = tl.load(BAR + p64, mask=pm, other=0.0)
    safe = tl.maximum(total, 0.0)
    kmax = tl.max(cnt, 0)
    tau_bar = tl.zeros([BP, KC], dtype=tl.float32)
    d_bar = tl.zeros([BP, KC], dtype=tl.float32)
    gx = tl.zeros([BP, KC], dtype=tl.float32)
    gy = tl.zeros([BP, KC], dtype=tl.float32)
    gz = tl.zeros([BP, KC], dtype=tl.float32)
    for r in range(0, kmax):
        rv, tau_r, keep, qx, qy, qz, pair, mu, a, x0, x1, x2, s, f = _row(
            CAND, ATOMS, ELEM, ATAB, NE, p, pm, r, cnt, valid, k, px, py, pz, ax, ay, az, e, d, tau, r_off, width,
            KC, ITER)
        owner = tl.where(r == 0, 1.0, 0.0)
        cell_bar = tl.where(rv, bar * (owner - value) / safe, 0.0)
        zero = f == 0.0
        pnz = tl.reduce(tl.where(zero, 1.0, f), 1, _mul)
        nz = tl.sum(zero.to(tl.int32), 1)
        excl = tl.where(nz[:, None] == 0, pnz[:, None] / f,
                        tl.where((nz[:, None] == 1) & zero, pnz[:, None], 0.0))
        prod = tl.where(nz == 0, pnz, 0.0)
        factor_bar = (cell_bar * tau_r)[:, None] * excl
        s_bar = tl.where(keep, factor_bar * tau, 0.0)
        tau_bar += tl.where(keep, -factor_bar * (1.0 - s), 0.0)
        row = k[None, :] == r
        tau_bar += tl.where(row, (cell_bar * prod)[:, None], 0.0)
        x_bar = -0.5 * s_bar
        x_bar = x_bar * 1.5 * (1.0 - x2 * x2)
        x_bar = x_bar * 1.5 * (1.0 - x1 * x1)
        x_bar = x_bar * 1.5 * (1.0 - x0 * x0)
        g = x_bar * (1.0 - 2.0 * a * mu)
        gr = g / pair
        d_bar += tl.where(row, tl.sum(gr, 1)[:, None], 0.0) - gr
        up = -g * mu / pair / pair
        ux = up * qx
        uy = up * qy
        uz = up * qz
        gx += tl.where(row, tl.sum(ux, 1)[:, None], 0.0) - ux
        gy += tl.where(row, tl.sum(uy, 1)[:, None], 0.0) - uy
        gz += tl.where(row, tl.sum(uz, 1)[:, None], 0.0) - uz
    d_bar += tau_bar * dtau
    inv = 1.0 / tl.maximum(d, 0.0)
    wx = d_bar * dx * inv
    wy = d_bar * dy * inv
    wz = d_bar * dz * inv
    wx = tl.where(valid, wx, 0.0)
    wy = tl.where(valid, wy, 0.0)
    wz = tl.where(valid, wz, 0.0)
    tl.store(PBAR + p64 * 3 + 0, tl.sum(wx, 1), mask=pm)
    tl.store(PBAR + p64 * 3 + 1, tl.sum(wy, 1), mask=pm)
    tl.store(PBAR + p64 * 3 + 2, tl.sum(wz, 1), mask=pm)
    tl.atomic_add(ABAR + c * 3 + 0, gx - wx, mask=valid)
    tl.atomic_add(ABAR + c * 3 + 1, gy - wy, mask=valid)
    tl.atomic_add(ABAR + c * 3 + 2, gz - wz, mask=valid)


def candidates(points, parent, cells):
    """(cand [P, KCAP] int32, count [P] int32) of AtomCells ``cells`` (finite cutoff) or None when a point has more
    than KCAP candidates (one host sync)."""
    P = len(points)
    dev = points.device
    base = cells.base
    key = cells.unique
    cz = key % base
    cy = (key // base) % base
    cx = key // (base * base)
    cell = torch.stack([cx, cy, cz], 1)
    lo, hi = cell.amin(0), cell.amax(0)
    dims = (hi - lo + 1).tolist()                                             # (host sync)
    flat = ((cell[:, 0] - lo[0]) * dims[1] + (cell[:, 1] - lo[1])) * dims[2] + (cell[:, 2] - lo[2])
    tstart = torch.zeros(dims[0] * dims[1] * dims[2], dtype=torch.int64, device=dev)
    tcount = torch.zeros_like(tstart)
    tstart[flat] = cells.starts
    tcount[flat] = cells.counts
    cand = torch.empty(P, KCAP, dtype=torch.int32, device=dev)
    count = torch.empty(P, dtype=torch.int32, device=dev)
    meta = torch.cat([cells.origin.double().reshape(3),
                      torch.tensor([float(cells.cutoff)], dtype=torch.float64, device=dev)])
    lo_ = lo.tolist()
    block = 128
    _candidates_kernel[(triton.cdiv(P, block),)](
        points.contiguous(), parent.to(torch.int64).contiguous(), cells.atoms.to(points.dtype).contiguous(),
        cells.order.contiguous(), tstart, tcount, cand, count, meta, int(lo_[0]), int(lo_[1]), int(lo_[2]), int(dims[0]), int(dims[1]), int(dims[2]),
        P, int(cells.width), KC=KCAP, BLOCK=block, num_warps=4)
    if P and int(count.max()) > KCAP:                                         # (host sync)
        return None
    return cand, count


def forward(points, atoms, elem, a_elem, cand, count, taper):
    P = len(points)
    value = torch.empty(P, dtype=points.dtype, device=points.device)
    total = torch.empty_like(value)
    bp = 8              # RTX 5090 W64 XC grid: 1.4 ms (16 points / 4 warps 2.3 ms; larger tiles spill)
    _forward_kernel[(triton.cdiv(P, bp),)](points.contiguous(), atoms.contiguous(), elem.to(torch.int32).contiguous(),
                                           a_elem.contiguous(), cand, count, value, total, P, int(a_elem.shape[0]),
                                           float(taper[0]), float(taper[1]), KC=KCAP, BP=bp, ITER=3, num_warps=8)
    return value, total


def backward(bar, points, atoms, elem, a_elem, cand, count, value, total, taper):
    P = len(points)
    point_bar = torch.empty(P, 3, dtype=points.dtype, device=points.device)
    atom_bar = torch.zeros_like(atoms)
    bp = 8              # RTX 5090 W64 XC grid: 4.9 ms (16 points / 4 warps 15.6 ms: register spills)
    _backward_kernel[(triton.cdiv(P, bp),)](points.contiguous(), atoms.contiguous(), elem.to(torch.int32).contiguous(),
                                            a_elem.contiguous(), cand, count, value, total, bar.contiguous(),
                                            point_bar, atom_bar, P, int(a_elem.shape[0]), float(taper[0]),
                                            float(taper[1]), KC=KCAP, BP=bp, ITER=3, num_warps=4)
    return point_bar, atom_bar


def padded(cand, count):
    """The candidates as AtomCells.query lays them out ([P, max count] int64, -1 padding)."""
    width = int(count.max())
    k = torch.arange(width, device=cand.device)
    return torch.where(k[None] < count[:, None], cand[:, :width].long(), torch.full_like(cand[:, :width].long(), -1))


class TritonBecke(torch.autograd.Function):
    """neighbour_becke's tapered partition (no row screening, 3 iterations, FP32) by the Triton kernels."""

    @staticmethod
    def forward(ctx, grid_coords, atom_coords, cand, count, a_elem, elem, taper):
        value, total = forward(grid_coords.detach(), atom_coords.detach(), elem, a_elem, cand, count, taper)
        ctx.save_for_backward(grid_coords, atom_coords, cand, count, a_elem, elem, value, total)
        ctx.taper = taper
        return value

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, bar):
        grid_coords, atom_coords, cand, count, a_elem, elem, value, total = ctx.saved_tensors
        point_bar, atom_bar = backward(bar.to(grid_coords.dtype), grid_coords.detach(), atom_coords.detach(), elem,
                                       a_elem, cand, count, value, total, ctx.taper)
        if not bool(torch.isfinite(point_bar).all() & torch.isfinite(atom_bar).all()):
            # an FP32 overflow (rare): the default path's FP64 adjoint for every point
            from scripts.qm9_b97_tiled import _becke_backward
            full = padded(cand, count)
            atom64 = torch.zeros_like(atom_coords, dtype=torch.float64)
            step = max(1, (1 << 22) // max(1, full.shape[1] ** 2))
            for s in range(0, len(full), step):
                u = min(len(full), s + step)
                sub = full[s:u]
                point_bar[s:u] = _becke_backward(bar[s:u].double(), grid_coords[s:u].detach().double(),
                                                 atom_coords.detach().double(), sub, sub >= 0, a_elem.double(), elem,
                                                 3, atom64, ctx.taper, None).to(point_bar.dtype)
            atom_bar = atom64.to(atom_bar.dtype)
        return point_bar, atom_bar, None, None, None, None, None


def neighbour_becke_triton(grid_coords, atom_coords, parent, cells, a_elem, elem, taper):
    """The partition weights, or None when the candidate sets exceed KCAP (the caller takes the default path)."""
    out = candidates(grid_coords.detach(), parent, cells)
    if out is None:
        return None
    cand, count = out
    return TritonBecke.apply(grid_coords, atom_coords, cand, count, a_elem, elem, taper)


def usable(grid_coords, atom_coords, taper, rows_per_point, iterations):
    return (taper is not None and not rows_per_point and iterations == 3 and grid_coords.is_cuda
            and grid_coords.dtype == torch.float32 and atom_coords.dtype == torch.float32
            and math.isfinite(taper[0]))
