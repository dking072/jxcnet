#!/usr/bin/env python3
"""Fused Triton spreading / gathering of the GTH local part's ion functions (scripts/periodic_mesh_hartree.py).

One program per (ion, block of support offsets): the fine-grid index and the Gaussian envelope (a product of per-axis
factor tables) in registers; the spread adds the core-charge and part-2 values atomically into the two FP64 grids,
the gather contracts the two band-limited fields with grad rho_c and grad V_2 and adds the block's partial gradient
atomically into grad[ion].  No [ions, support] intermediate is materialized.

PAR (FP64): [norm, C_1, C_2, C_3, C_4, coef1, coef2]: norm = Z (2 pi r_loc^2)^{-3/2}; coef1 = -norm / r_loc^2 (grad
rho_c = coef1 d e^{-q/2}); coef2 = -2 / r_loc^2 (the part-2 gather weight, times e^{-q/2} (P'(q) - P(q) / 2) u2).
"""
from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _support(OFF, BASE, G, Q, a, p, mask, H0, H1, H2, W0, W1, W2, M0, M1, M2):
    o0 = tl.load(OFF + p * 3 + 0, mask=mask, other=0).to(tl.int64)
    o1 = tl.load(OFF + p * 3 + 1, mask=mask, other=0).to(tl.int64)
    o2 = tl.load(OFF + p * 3 + 2, mask=mask, other=0).to(tl.int64)
    j0 = o0 + H0
    j1 = o1 + H1
    j2 = o2 + H2
    # per-axis tables [ions, W0 + W1 + W2]: the three axes' factors side by side
    row = a * (W0 + W1 + W2)
    g = tl.load(G + row + j0, mask=mask, other=0.0) * tl.load(G + row + W0 + j1, mask=mask, other=0.0) * \
        tl.load(G + row + W0 + W1 + j2, mask=mask, other=0.0)
    q = tl.load(Q + row + j0, mask=mask, other=0.0) + tl.load(Q + row + W0 + j1, mask=mask, other=0.0) + \
        tl.load(Q + row + W0 + W1 + j2, mask=mask, other=0.0)
    i0 = (tl.load(BASE + a * 3 + 0) + o0 + M0) % M0
    i1 = (tl.load(BASE + a * 3 + 1) + o1 + M1) % M1
    i2 = (tl.load(BASE + a * 3 + 2) + o2 + M2) % M2
    return (i0 * M1 + i1) * M2 + i2, g, q, row, j0, j1, j2


@triton.jit
def _spread_kernel(GRID1, GRID2, OFF, BASE, G, Q, PAR, P, H0, H1, H2, W0, W1, W2, M0, M1, M2,
                   PART2: tl.constexpr, BLOCK: tl.constexpr):
    a = tl.program_id(0).to(tl.int64)
    p = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = p < P
    flat, g, q, row, j0, j1, j2 = _support(OFF, BASE, G, Q, a, p, mask, H0, H1, H2, W0, W1, W2, M0, M1, M2)
    tl.atomic_add(GRID1 + flat, tl.load(PAR + 0) * g, mask=mask)
    if PART2:
        poly = tl.load(PAR + 1) + q * (tl.load(PAR + 2) + q * (tl.load(PAR + 3) + q * tl.load(PAR + 4)))
        tl.atomic_add(GRID2 + flat, g * poly, mask=mask)


@triton.jit
def _gather_kernel(GRAD, F1, F2, OFF, BASE, G, Q, D, ATOMS, PAR, P, H0, H1, H2, W0, W1, W2, M0, M1, M2,
                   PART2: tl.constexpr, BLOCK: tl.constexpr):
    a = tl.program_id(0).to(tl.int64)
    p = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = p < P
    flat, g, q, row, j0, j1, j2 = _support(OFF, BASE, G, Q, a, p, mask, H0, H1, H2, W0, W1, W2, M0, M1, M2)
    w = tl.load(PAR + 5) * g * tl.load(F1 + flat, mask=mask, other=0.0)
    if PART2:
        c1 = tl.load(PAR + 2)
        c2 = tl.load(PAR + 3)
        c3 = tl.load(PAR + 4)
        poly = tl.load(PAR + 1) + q * (c1 + q * (c2 + q * c3))
        dpoly = c1 + q * (2.0 * c2 + q * 3.0 * c3)
        w += tl.load(PAR + 6) * g * (dpoly - 0.5 * poly) * tl.load(F2 + flat, mask=mask, other=0.0)
    w = tl.where(mask, w, 0.0)
    d0 = tl.load(D + row + j0, mask=mask, other=0.0)
    d1 = tl.load(D + row + W0 + j1, mask=mask, other=0.0)
    d2 = tl.load(D + row + W0 + W1 + j2, mask=mask, other=0.0)
    atom = tl.load(ATOMS + a)
    tl.atomic_add(GRAD + atom * 3 + 0, tl.sum(w * d0, axis=0))
    tl.atomic_add(GRAD + atom * 3 + 1, tl.sum(w * d1, axis=0))
    tl.atomic_add(GRAD + atom * 3 + 2, tl.sum(w * d2, axis=0))


def _launch_args(sp, el, tables):
    base, g, q, _ = tables
    h, w = el["half"], el["widths"]
    m = sp["fine"]
    return (el["offsets32"], base, g, q), (int(el["offsets"].shape[0]), h[0], h[1], h[2], w[0], w[1], w[2],
                                           m[0], m[1], m[2])


def spread(grid1, grid2, sp, el, tables, par, block=512):
    ptrs, ints = _launch_args(sp, el, tables)
    n = int(tables[0].shape[0])
    if n == 0:
        return
    grid = (n, triton.cdiv(ints[0], block))
    _spread_kernel[grid](grid1, grid2 if grid2 is not None else grid1, *ptrs, par, *ints,
                         PART2=grid2 is not None and el["part2"], BLOCK=block)


def gather(grad, f1, f2, sp, el, tables, par, block=512):
    ptrs, ints = _launch_args(sp, el, tables)
    n = int(tables[0].shape[0])
    if n == 0:
        return
    grid = (n, triton.cdiv(ints[0], block))
    _gather_kernel[grid](grad, f1, f2 if f2 is not None else f1, *ptrs, tables[3], el["atoms"], par, *ints,
                         PART2=f2 is not None and el["part2"], BLOCK=block)
