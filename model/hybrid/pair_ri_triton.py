"""Triton block copies of the pair-RI K0 neighbourhood-union metric (model/hybrid/pair_ri_exchange.py).

A block's union metric M [n_ch, U, U] holds every metric pair block V[aux(X), aux(Y)] of its neighbourhood twice (at
(X, Y) and, transposed, at (Y, X)).  The torch path gathers the pool rows (``pool[key][rows]``) and writes each
placement through an advanced-indexing ``index_put`` on a 5-d slab view; the adjoint reads both placements back with
two strided gathers, adds them and ``index_add``s the sum into the pool gradient.  Here one program copies a 32 x 32
tile of one pair block from the pool straight into both placements (``place``), and one reads both placements and adds
their sum into the pool gradient row (``extract``; the rows of one block are distinct, so no atomics).  Pure copies and
one FP32 add: the same values as the torch path.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:            # pragma: no cover
    triton = None

_TILE = 32

if triton is not None:
    @triton.jit
    def _place_kernel(pool_ptr, rows_ptr, xl_ptr, yl_ptr, m_ptr, U, x0, y0, AX, AY, TX, TY,
                      BX: tl.constexpr, BY: tl.constexpr):
        # one program per (placement, channel); its tiles in a loop (the index loads once per block)
        q = tl.program_id(0)
        ch = tl.program_id(1)
        n_ch = tl.num_programs(1)
        row = tl.load(rows_ptr + q).to(tl.int64)
        xl = tl.load(xl_ptr + q).to(tl.int64)
        yl = tl.load(yl_ptr + q).to(tl.int64)
        src = pool_ptr + ((row * n_ch + ch) * AX) * AY
        base = m_ptr + ch.to(tl.int64) * U * U
        for tx in range(TX):
            i = tx * BX + tl.arange(0, BX)
            r = x0 + xl * AX + i
            for ty in range(TY):
                j = ty * BY + tl.arange(0, BY)
                mask = (i[:, None] < AX) & (j[None, :] < AY)
                block = tl.load(src + i[:, None] * AY + j[None, :], mask=mask, other=0.0)
                c = y0 + yl * AY + j
                tl.store(base + r[:, None] * U + c[None, :], block, mask=mask)
                # the transposed placement from the register-transposed tile (coalesced along i)
                tl.store(base + c[:, None] * U + r[None, :], tl.trans(block), mask=tl.trans(mask))

    @triton.jit
    def _extract_kernel(dm_ptr, rows_ptr, xl_ptr, yl_ptr, dpool_ptr, U, x0, y0, AX, AY, TX, TY,
                        BX: tl.constexpr, BY: tl.constexpr):
        q = tl.program_id(0)
        ch = tl.program_id(1)
        n_ch = tl.num_programs(1)
        row = tl.load(rows_ptr + q).to(tl.int64)
        xl = tl.load(xl_ptr + q).to(tl.int64)
        yl = tl.load(yl_ptr + q).to(tl.int64)
        base = dm_ptr + ch.to(tl.int64) * U * U
        dbase = dpool_ptr + ((row * n_ch + ch) * AX) * AY
        for tx in range(TX):
            i = tx * BX + tl.arange(0, BX)
            r = x0 + xl * AX + i
            for ty in range(TY):
                j = ty * BY + tl.arange(0, BY)
                mask = (i[:, None] < AX) & (j[None, :] < AY)
                c = y0 + yl * AY + j
                a = tl.load(base + r[:, None] * U + c[None, :], mask=mask, other=0.0)
                b = tl.trans(tl.load(base + c[:, None] * U + r[None, :], mask=tl.trans(mask), other=0.0))
                dst = dbase + i[:, None] * AY + j[None, :]
                old = tl.load(dst, mask=mask, other=0.0)
                tl.store(dst, old + (a + b), mask=mask)


def available(m):
    return triton is not None and m.is_cuda and m.dtype == torch.float32


def place(m, pool, rows, xl, yl, x0, y0):
    """m[:, x0 + xl*ax.., y0 + yl*ay..] = pool[rows] and m[:, y0 + yl*ay.., x0 + xl*ax..] = pool[rows]^T for every q.
    m: [n_ch, U, U] contiguous; pool: [P, n_ch, ax, ay] contiguous; rows / xl / yl: [Q] integer tensors."""
    q = int(rows.shape[0])
    if q == 0:
        return
    n_ch, ax, ay = int(pool.shape[1]), int(pool.shape[2]), int(pool.shape[3])
    tx, ty = triton.cdiv(ax, _TILE), triton.cdiv(ay, _TILE)
    _place_kernel[(q, n_ch)](pool, rows, xl, yl, m, int(m.shape[-1]), int(x0), int(y0), ax, ay, tx, ty,
                             BX=_TILE, BY=_TILE, num_warps=4)


def extract(dm, dpool, rows, xl, yl, x0, y0):
    """dpool[rows[q]] += dm[:, x-block(q), y-block(q)] + dm[:, y-block(q), x-block(q)]^T (distinct rows)."""
    q = int(rows.shape[0])
    if q == 0:
        return
    n_ch, ax, ay = int(dpool.shape[1]), int(dpool.shape[2]), int(dpool.shape[3])
    tx, ty = triton.cdiv(ax, _TILE), triton.cdiv(ay, _TILE)
    _extract_kernel[(q, n_ch)](dm, rows, xl, yl, dpool, int(dm.shape[-1]), int(x0), int(y0), ax, ay, tx, ty,
                               BX=_TILE, BY=_TILE, num_warps=4)
