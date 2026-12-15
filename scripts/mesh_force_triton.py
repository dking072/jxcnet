#!/usr/bin/env python3
"""AO-centre reduction of the fixed-mesh force pass (scripts/pbeh40_fast_roks.mesh_force_pass).

centre[b, j, x] = -sum_t f[b, t, j] dphi[b, x, t, j] for a batch's dE/dphi f [B, T, n] and AO gradients dphi
[B, 3, T, n]: the torch form (f[:, None] * dphi).sum(2) writes and re-reads a [B, 3, T, n] product (196 MB per W64
mesh batch).  One program per (tile, block of AOs) reads f and dphi once; FP32 products, FP64 accumulation (the torch
form summed the FP32 products in FP32), the result negated and laid out [B, n, 3] for the index_add onto the atoms.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _centre_kernel(F, DPHI, OUT, T, n, BT: tl.constexpr, BN: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    jm = j < n
    acc0 = tl.zeros([BN], dtype=tl.float64)
    acc1 = tl.zeros([BN], dtype=tl.float64)
    acc2 = tl.zeros([BN], dtype=tl.float64)
    fb = F + b * T * n
    db = DPHI + b * 3 * T * n
    for t0 in range(0, T, BT):
        t = t0 + tl.arange(0, BT)
        m = (t < T)[:, None] & jm[None, :]
        off = t[:, None] * n + j[None, :]
        f = tl.load(fb + off, mask=m, other=0.0)
        acc0 += tl.sum((f * tl.load(db + off, mask=m, other=0.0)).to(tl.float64), axis=0)
        acc1 += tl.sum((f * tl.load(db + T * n + off, mask=m, other=0.0)).to(tl.float64), axis=0)
        acc2 += tl.sum((f * tl.load(db + 2 * T * n + off, mask=m, other=0.0)).to(tl.float64), axis=0)
    out = OUT + (b * n + j) * 3
    tl.store(out + 0, -acc0, mask=jm)
    tl.store(out + 1, -acc1, mask=jm)
    tl.store(out + 2, -acc2, mask=jm)


def centre_reduce(f, dphi):
    """-sum_t f[b, t, j] dphi[b, x, t, j] -> [B, n, 3] FP64 (f [B, T, n], dphi [B, 3, T, n] FP32 contiguous)."""
    B, T, n = (int(v) for v in f.shape)
    out = torch.empty(B, n, 3, dtype=torch.float64, device=f.device)
    bn = 64
    _centre_kernel[(B, triton.cdiv(n, bn))](f, dphi, out, T, n, BT=32, BN=bn, num_warps=4)
    return out
