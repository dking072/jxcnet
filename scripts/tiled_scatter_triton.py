#!/usr/bin/env python3
"""Fused symmetric upper-triangle scatter of tile operator blocks (scripts/qm9_b97_tiled.py operator passes).

The operator passes form per batch the local blocks v [D, B, n, n] = Phi^T W (one GEMM per batch) and accumulate
their symmetric part into the FP64 nao x nao operators.  The torch path (``_upper_scatter``, MLES_TILED_UPPER_SCATTER)
gathers the upper triangle twice (v_ij, v_ji), averages, casts to FP64, doubles the image-folded pairs (two images of
one AO in a tile, which land on the diagonal) and index_adds every channel separately: ~7 kernels and four
[D, B, n(n+1)/2] temporaries per batch.  Here one kernel per batch reads each tile of v once and adds the same FP64
values atomically into an upper accumulator U ([D, nao, nao]; the caller forms U + U^T - diag U as before).

Same values: 0.5 (v_ij + v_ji) in the precision of v (``sym64``: in FP64 after the cast, b97_pass's order), x2 on
folded pairs, the same FP64 atomic adds (their order is unordered either way); padding slots (no AO: zero values)
are skipped instead of adding zeros to AO 0.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(V, IDX, VALID, OUT, n, nao, B, NAO2, FOLD: tl.constexpr, SYM64: tl.constexpr, BT: tl.constexpr):
    pid = tl.program_id(0)                      # d * B + b
    ti = tl.program_id(1)
    tj = tl.program_id(2)
    if ti > tj:
        return
    d = pid // B
    b = pid % B
    i = ti * BT + tl.arange(0, BT)
    j = tj * BT + tl.arange(0, BT)
    im = i < n
    jm = j < n
    vi = tl.load(VALID + b * n + i, mask=im, other=0) != 0
    vj = tl.load(VALID + b * n + j, mask=jm, other=0) != 0
    mask = (im & vi)[:, None] & (jm & vj)[None, :] & (i[:, None] <= j[None, :])
    base = V + pid.to(tl.int64) * n * n
    v_ij = tl.load(base + i[:, None] * n + j[None, :], mask=mask, other=0.0)
    v_ji = tl.load(base + j[None, :] * n + i[:, None], mask=mask, other=0.0)
    if SYM64:
        val = 0.5 * (v_ij.to(tl.float64) + v_ji.to(tl.float64))
    else:
        val = (0.5 * (v_ij + v_ji)).to(tl.float64)
    gi = tl.load(IDX + b * n + i, mask=im, other=0).to(tl.int64)
    gj = tl.load(IDX + b * n + j, mask=jm, other=0).to(tl.int64)
    if FOLD:
        fold = (gi[:, None] == gj[None, :]) & (i[:, None] != j[None, :])
        val = tl.where(fold, 2.0 * val, val)
    dest = tl.minimum(gi[:, None], gj[None, :]) * nao + tl.maximum(gi[:, None], gj[None, :])
    tl.atomic_add(OUT + d.to(tl.int64) * NAO2 + dest, val, mask=mask, sem="relaxed")


def available(v):
    return v.is_cuda and v.dtype in (torch.float32, torch.float64)


def upper_scatter(out, v, ao_index, valid, *, fold, sym64=False, tile=32):
    """out [D, nao * nao] FP64 (+=): the symmetric upper-triangle accumulation of v [D, B, n, n] (contiguous) at the
    global AO pairs of ao_index [B, n] (valid [B, n]: real AO slots); ``fold``: double the image-folded pairs."""
    D, B, n = int(v.shape[0]), int(v.shape[1]), int(v.shape[2])
    nao2 = int(out.shape[1])
    nao = int(round(nao2 ** 0.5))
    nt = triton.cdiv(n, tile)
    _kernel[(D * B, nt, nt)](v, ao_index, valid, out, n, nao, B, nao2, FOLD=bool(fold), SYM64=bool(sym64), BT=tile,
                             num_warps=4)
