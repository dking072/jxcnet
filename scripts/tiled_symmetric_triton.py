#!/usr/bin/env python3
"""Value-only tile passes of a symmetric AO density in Triton: half the GEMM work by the symmetry of P and of the
operator blocks (scripts/qm9_b97_tiled.py features_pass / vjp_pass, opt-in; the M2 mesh passes).

* density: rho_t = phi_t^T B phi_t = 2 sum_j phi_tj sum_{k <= j} phi_tk U_kj (U = B above the diagonal, B / 2 on
  it), B = P[ao, ao] gathered from the FP32 density inside the K loop: per column block only the row blocks up to
  the diagonal (n = 257: 56 % of the dense GEMM's products), the row dot fused (no [B, T, n] product written and
  read back), rho stored at the plan's points (FP64);
* operator: V = Phi^T diag(a) Phi on the upper blocks of each tile only (the lower ones are their transposes), the
  diagonal blocks symmetrized in registers, and accumulated as scripts/tiled_scatter_triton.upper_scatter does
  (the symmetric upper triangle in FP64 atomics, image-folded pairs doubled, padding slots skipped).
FP32 products and FP32 accumulation as the cuBLAS GEMMs of the torch passes, in another order.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _density_kernel(PHI, P, IDX, PTS, RHO, T, n, nao, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    rm = rows < T
    phib = PHI + b * T * n
    total = tl.zeros([BM], dtype=tl.float32)
    for j0 in range(0, n, BN):
        cols = j0 + tl.arange(0, BN)
        cm = cols < n
        gj = tl.load(IDX + b * n + cols, mask=cm, other=0)
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for k0 in range(0, j0 + BN, BK):
            ks = k0 + tl.arange(0, BK)
            km = ks < n
            gk = tl.load(IDX + b * n + ks, mask=km, other=0)
            a = tl.load(phib + rows[:, None] * n + ks[None, :], mask=rm[:, None] & km[None, :], other=0.0)
            bb = tl.load(P + gk[:, None] * nao + gj[None, :], mask=km[:, None] & cm[None, :], other=0.0)
            if k0 + BK > j0:          # blocks meeting the diagonal: the upper triangle, the diagonal halved
                bb = tl.where(ks[:, None] < cols[None, :], bb, tl.where(ks[:, None] == cols[None, :], 0.5 * bb, 0.0))
            acc = tl.dot(a, bb, acc, input_precision="ieee")
        pj = tl.load(phib + rows[:, None] * n + cols[None, :], mask=rm[:, None] & cm[None, :], other=0.0)
        total += tl.sum(acc * pj, axis=1)
    pt = tl.load(PTS + b * T + rows, mask=rm, other=0)
    tl.store(RHO + pt, (2.0 * total).to(tl.float64), mask=rm)


@triton.jit
def _operator_kernel(PHI, A, IDX, VALID, OUT, T, n, nao, BI: tl.constexpr, BT: tl.constexpr, FOLD: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    ti = tl.program_id(1)
    tj = tl.program_id(2)
    if ti > tj:
        return
    i = ti * BI + tl.arange(0, BI)
    j = tj * BI + tl.arange(0, BI)
    im = i < n
    jm = j < n
    phib = PHI + b * T * n
    acc = tl.zeros([BI, BI], dtype=tl.float32)
    for t0 in range(0, T, BT):
        t = t0 + tl.arange(0, BT)
        tm = t < T
        w = tl.load(A + b * T + t, mask=tm, other=0.0)
        pi = tl.load(phib + t[:, None] * n + i[None, :], mask=tm[:, None] & im[None, :], other=0.0)
        pj = tl.load(phib + t[:, None] * n + j[None, :], mask=tm[:, None] & jm[None, :], other=0.0)
        acc = tl.dot(tl.trans(pi * w[:, None]), pj, acc, input_precision="ieee")
    if ti == tj:
        acc = 0.5 * (acc + tl.trans(acc))
    vi = tl.load(VALID + b * n + i, mask=im, other=0) != 0
    vj = tl.load(VALID + b * n + j, mask=jm, other=0) != 0
    mask = (im & vi)[:, None] & (jm & vj)[None, :] & (i[:, None] <= j[None, :])
    val = acc.to(tl.float64)
    gi = tl.load(IDX + b * n + i, mask=im, other=0).to(tl.int64)
    gj = tl.load(IDX + b * n + j, mask=jm, other=0).to(tl.int64)
    if FOLD:
        fold = (gi[:, None] == gj[None, :]) & (i[:, None] != j[None, :])
        val = tl.where(fold, 2.0 * val, val)
    dest = tl.minimum(gi[:, None], gj[None, :]) * nao + tl.maximum(gi[:, None], gj[None, :])
    tl.atomic_add(OUT + dest, val, mask=mask, sem="relaxed")


def density_rows(rho, phi, p32, ao_index, points, *, block=(128, 32, 16), num_warps=4, num_stages=3):
    """rho[points] = phi_t^T P[ao, ao] phi_t (FP64 store) for one batch: phi [B, T, n] FP32 contiguous, p32 [nao, nao]
    FP32 symmetric, ao_index [B, n], points [B, T] (padding rows repeat a real point: identical values).  Default
    launch: the fastest of a 48-configuration sweep on the RTX 5090 W64 mesh (29.9 -> 19.2 ms per pass)."""
    B, T, n = (int(v) for v in phi.shape)
    nao = int(p32.shape[0])
    bm, bn, bk = block
    _density_kernel[(B, triton.cdiv(T, bm))](phi, p32, ao_index, points, rho, T, n, nao, BM=bm, BN=bn, BK=bk,
                                              num_warps=num_warps, num_stages=num_stages)


def operator_upper(out, phi, a, ao_index, valid, *, fold, block=(64, 16), num_warps=4, num_stages=3):
    """out [nao * nao] FP64 (+=): the upper-triangle accumulation (scripts.tiled_scatter_triton.upper_scatter
    convention) of the symmetric tile blocks Phi_b^T diag(a_b) Phi_b of one batch (phi [B, T, n] FP32, a [B, T] FP32).
    Default launch: the fastest of a 24-configuration sweep on the RTX 5090 W64 mesh (22.5 -> 17.0 ms per pass)."""
    B, T, n = (int(v) for v in phi.shape)
    nao = int(round(int(out.numel()) ** 0.5))
    bi, bt = block
    nt = triton.cdiv(n, bi)
    _operator_kernel[(B, nt, nt)](phi, a, ao_index, valid, out, T, n, nao, BI=bi, BT=bt, FOLD=bool(fold),
                                  num_warps=num_warps, num_stages=num_stages)
