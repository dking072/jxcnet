"""Fused pair kernels of the AO (half-transformed) THC exchange action (scripts/qm9_k_thc_linear._half_contract).

Per THC pair p = (A = left, B = right) of a pair sub-chunk and per direction, the torch path gathers the right atom's
chart C_B [300, w] and the left atom's half-transformed rows Y_A[pos_B] [w, 300] into new tensors, forms
gamma = C_B Y_A[pos_B] [300, 300] by a batched GEMM, multiplies by the pair coupling H^T, forms the update
C_B^T (H^T o gamma) [w, 300] by a second batched GEMM and adds it into the left atom's operator buffer W_A at the rows
pos_B (index_add).  Here

  _gamma_kernel   one program per (pair, 64 x 64 tile of gamma): the K loop over the w THC columns reads C_B straight
                  from the chart and the rows of Y_A through the pair's row list (no gathered copies), and the epilogue
                  multiplies by the pair's scale and the transposed coupling tile and stores the action [np, 300, 300];
  _update_kernel  one program per (pair, 64 x 64 tile of the update): the K loop over B's 300 points reads C_B^T from
                  the chart and the action, and the epilogue adds the tile into W_A's rows with FP32 atomics (as
                  index_add) - no update tensor.

The dots run in IEEE FP32 (MLES_K_AO_PRECISION, precision_of: on the H200 faster than the three-TF32 products of the
MO-chart kernel for these tiles), each tile's K sum in FP32 as the cuBLAS GEMMs.  MLES_K_AO_TRITON selects the
kernels (scripts/qm9_k_thc_linear._ao_triton), MLES_K_AO_TRITON_BACKWARD the force backward's gamma / chart-cotangent
kernels (_ao_triton_backward; off by default).  Tests: tests/test_qm9_k_thc_ao_triton.py.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:            # pragma: no cover
    triton = None

if triton is not None:
    @triton.jit
    def _gamma_kernel(chart_ptr, right_ptr, y_ptr, rows_ptr, h_ptr, scale_ptr, out_ptr, e_ptr, W, L6, wcol_ptr,
                      P: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr,
                      ENERGY: tl.constexpr, RAW: tl.constexpr = False, RAGGED: tl.constexpr = False):
        # out[p, m, n] = scale[p] * h[p, n, m] * gamma[p, m, n],  gamma = sum_k chart[right[p], m, k] y[rows[p, k], n]
        # ENERGY: e[p] += sum_mn gamma h^T gamma (FP64 atomics over the tiles of the pair)
        p = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_n = tl.program_id(2)
        b = tl.load(right_ptr + p).to(tl.int64)
        m = pid_m * BM + tl.arange(0, BM)
        n = pid_n * BN + tl.arange(0, BN)
        mm = m < P
        nm = n < P
        c_base = chart_ptr + b * P * L6
        r_base = rows_ptr + p.to(tl.int64) * W
        # RAGGED: the K loop stops at the right atom's own THC column count (its later columns are exact zeros of the
        # chart and its rows point at zero trash rows), not at the sub-chunk's widest atom: the same sums
        if RAGGED:
            wp = tl.minimum(tl.load(wcol_ptr + b), W)
        else:
            wp = W
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, wp, BK):
            k = k0 + tl.arange(0, BK)
            km = k < wp
            c = tl.load(c_base + m[:, None] * L6 + k[None, :], mask=mm[:, None] & km[None, :], other=0.0)
            rows = tl.load(r_base + k, mask=km, other=0).to(tl.int64)
            y = tl.load(y_ptr + rows[:, None] * P + n[None, :], mask=km[:, None] & nm[None, :], other=0.0)
            acc = tl.dot(c, y, acc, input_precision=PREC)
        if RAW:
            ht = tl.zeros((BN, BM), dtype=tl.float32)
        else:
            ht = tl.load(h_ptr + p.to(tl.int64) * P * P + n[:, None] * P + m[None, :],
                         mask=nm[:, None] & mm[None, :], other=0.0)                  # [BN, BM], coalesced along m
        scale = tl.load(scale_ptr + p)
        if RAW:                     # gamma itself (the force backward's bilinear terms)
            tl.store(out_ptr + p.to(tl.int64) * P * P + m[:, None] * P + n[None, :], acc,
                     mask=mm[:, None] & nm[None, :])
            return
        act = acc * tl.trans(ht)
        if ENERGY:
            tl.atomic_add(e_ptr + p, tl.sum(tl.sum(act * acc, axis=1), axis=0).to(tl.float64), sem="relaxed")
        acc = act * scale
        tl.store(out_ptr + p.to(tl.int64) * P * P + m[:, None] * P + n[None, :], acc,
                 mask=mm[:, None] & nm[None, :])

    @triton.jit
    def _update_kernel(chart_ptr, right_ptr, a_ptr, rows_ptr, ws_ptr, W, L6, wcol_ptr,
                       P: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr,
                       RAGGED: tl.constexpr = False):
        # ws[rows[p, m], n] += sum_k chart[right[p], k, m] * a[p, k, n]   (m < W THC columns, n < P points of A)
        p = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_n = tl.program_id(2)
        b = tl.load(right_ptr + p).to(tl.int64)
        if RAGGED:                  # rows beyond the right atom's columns would add zeros into trash rows
            wp = tl.minimum(tl.load(wcol_ptr + b), W)
        else:
            wp = W
        if pid_m * BM >= wp:
            return
        m = pid_m * BM + tl.arange(0, BM)
        n = pid_n * BN + tl.arange(0, BN)
        mm = m < wp
        nm = n < P
        c_base = chart_ptr + b * P * L6
        a_base = a_ptr + p.to(tl.int64) * P * P
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, P, BK):
            k = k0 + tl.arange(0, BK)
            km = k < P
            ct = tl.load(c_base + k[:, None] * L6 + m[None, :], mask=km[:, None] & mm[None, :], other=0.0)  # [BK, BM]
            a = tl.load(a_base + k[:, None] * P + n[None, :], mask=km[:, None] & nm[None, :], other=0.0)
            acc = tl.dot(tl.trans(ct), a, acc, input_precision=PREC)
        rows = tl.load(rows_ptr + p.to(tl.int64) * W + m, mask=mm, other=0).to(tl.int64)
        tl.atomic_add(ws_ptr + rows[:, None] * P + n[None, :], acc, mask=mm[:, None] & nm[None, :], sem="relaxed")


if triton is not None:
    @triton.jit
    def _chart_grad_kernel(g_ptr, y_ptr, rows_ptr, right_ptr, gc_ptr, W, L6,
                           P: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
                           PREC: tl.constexpr):
        # gc[right[p], m, k] += sum_n g[p, m, n] * y[rows[p, k], n]   (m < P points of B, k < W THC columns)
        p = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_k = tl.program_id(2)
        b = tl.load(right_ptr + p).to(tl.int64)
        m = pid_m * BM + tl.arange(0, BM)
        k = pid_k * BK + tl.arange(0, BK)
        mm = m < P
        km = k < W
        rows = tl.load(rows_ptr + p.to(tl.int64) * W + k, mask=km, other=0).to(tl.int64)
        g_base = g_ptr + p.to(tl.int64) * P * P
        acc = tl.zeros((BM, BK), dtype=tl.float32)
        for n0 in range(0, P, BN):
            n = n0 + tl.arange(0, BN)
            nm = n < P
            g = tl.load(g_base + m[:, None] * P + n[None, :], mask=mm[:, None] & nm[None, :], other=0.0)
            yt = tl.load(y_ptr + rows[:, None] * P + n[None, :], mask=km[:, None] & nm[None, :], other=0.0)  # [BK, BN]
            acc = tl.dot(g, tl.trans(yt), acc, input_precision=PREC)
        tl.atomic_add(gc_ptr + b * P * L6 + m[:, None] * L6 + k[None, :], acc, mask=mm[:, None] & km[None, :],
                      sem="relaxed")


def pair_gamma(chart, right, y_flat, rows, width, precision, out=None):
    """gamma [np, 300, 300] = C_B Y_A[pos_B] of a pair sub-chunk (no coupling)."""
    npairs = int(right.shape[0])
    points, l6 = int(chart.shape[1]), int(chart.shape[2])
    if out is None:
        out = torch.empty(npairs, points, points, dtype=torch.float32, device=chart.device)
    bm, bn, bk, warps, stages = _config("gamma")
    grid = (npairs, triton.cdiv(points, bm), triton.cdiv(points, bn))
    _gamma_kernel[grid](chart, right, y_flat, rows, out, out, out, out, int(width), l6, right, P=points, BM=bm, BN=bn,
                        BK=bk, PREC=precision, ENERGY=False, RAW=True, num_warps=warps, num_stages=stages)
    return out


def pair_chart_grad(g, y_flat, rows, right, chart_grad, width, precision):
    """chart_grad[right, :, :width] += g Y_A[pos_B]^T per pair (FP32 atomics; the index_add of the torch path)."""
    npairs = int(right.shape[0])
    points, l6 = int(chart_grad.shape[1]), int(chart_grad.shape[2])
    bm, bn, bk, warps, stages = _config("chart")
    grid = (npairs, triton.cdiv(points, bm), triton.cdiv(int(width), bn))
    _chart_grad_kernel[grid](g, y_flat, rows, right, chart_grad, int(width), l6, P=points, BM=bm, BK=bn, BN=bk,
                             PREC=precision, num_warps=warps, num_stages=stages)


def _config(kind):
    """(BM, BN, BK, warps, stages) of a kernel: MLES_K_AO_CONFIG_<KIND> or MLES_K_AO_CONFIG = "BM,BN,BK,warps,stages"
    or "BMxBNxBKxWARPSxSTAGES" (sweeps), else the default 64 x 64 x 16, 4 warps, 4 stages.  Tile sides are powers of
    two >= 16 (tl.dot's minimum)."""
    import os
    value = os.environ.get("MLES_K_AO_CONFIG_" + kind.upper()) or os.environ.get("MLES_K_AO_CONFIG")
    if value:
        bm, bn, bk, warps, stages = (int(v) for v in value.replace("x", ",").split(","))
        if min(bm, bn, bk) < 16 or any(t & (t - 1) for t in (bm, bn, bk)):
            raise ValueError(f"MLES_K_AO_CONFIG {value!r}: tile sides must be powers of two >= 16")
        return bm, bn, bk, warps, stages
    # H200 sweep (W64, 3 vectors): IEEE 64 x 64 x 16, 4 warps, 4 stages TDA
    # 1403 / CPHF 761 ms against cuBLAS 1555 / 885 and the best tf32x3 tile (128 x 64 x 32) 1608 / 864
    return 64, 64, 16, 4, 4


def precision_of(device):
    """MLES_K_AO_PRECISION: "ieee" (default: FP32 FMA dots; on the H200 faster than Triton's three-TF32 products for
    these tiles, TDA 1403 vs 1608 ms at W64) or "tf32x3"."""
    import os
    value = os.environ.get("MLES_K_AO_PRECISION", "ieee").strip().lower()
    if value in ("ieee", "tf32x3"):
        return value
    return "ieee"


def padded_chart(chart, cache=None):
    """The chart [natm, 300, L6] with its rows padded to a multiple of 16 columns (zeros), so that the kernels' chart
    loads are aligned 16-byte vectors (an L6 of 1166 columns, W64, makes every row stride unaligned); cached on
    ``cache`` (an object: the THC context) for the chart's storage and version.  MLES_K_AO_PAD=0: the chart itself."""
    import os
    if os.environ.get("MLES_K_AO_PAD", "1") == "0":
        return chart.contiguous()
    natm, points, l6 = chart.shape
    padded = -(-l6 // 16) * 16
    if padded == l6 and chart.is_contiguous():
        return chart
    key = (chart.data_ptr(), chart._version, tuple(chart.shape), tuple(chart.stride()))
    held = getattr(cache, "_ao_padded_chart", None) if cache is not None else None
    if held is not None and held[0] == key:
        return held[1]
    out = chart.new_zeros(natm, points, padded)
    out[:, :, :l6] = chart.detach()
    if cache is not None:
        try:
            cache._ao_padded_chart = (key, out)
        except AttributeError:
            pass
    return out


def available(chart):
    return triton is not None and chart.is_cuda and chart.dtype == torch.float32


def column_widths(topology, nao=None):
    """Per-atom THC column counts [natm] int32 (columns of loc6 below nao; loc6 lists an atom's columns first and its
    pads, = nao, last), cached on the topology: the per-pair K-loop bounds of the ragged fused kernels.  None when
    MLES_K_AO_RAGGED=0 (default 1)."""
    import os
    if os.environ.get("MLES_K_AO_RAGGED", "1") == "0":
        return None
    held = getattr(topology, "_ao_column_widths", None)
    if held is None:
        nao = topology.nao if nao is None else nao
        held = (topology.loc6 < nao).sum(1).to(torch.int32).contiguous()
        try:
            topology._ao_column_widths = held
        except AttributeError:
            pass
    return held


def pair_action(chart, right, y_flat, rows, coupling, scale, width, precision, out=None, energy=None, widths=None):
    """The scaled action [np, 300, 300] = scale * (C_B Y_A[pos_B]) o H^T of a pair sub-chunk; ``energy`` [np] FP64
    (optional) accumulates sum gamma o H^T o gamma per pair.

    chart [natm, 300, L6] FP32 contiguous; right [np]; y_flat [rows_total, 300] FP32 (the chunk's Y buffer); rows [np *
    width] flat rows into y_flat; coupling [np, 300, 300] (H, the transpose of h_t); scale [np] FP32."""
    npairs = int(right.shape[0])
    points, l6 = int(chart.shape[1]), int(chart.shape[2])
    if out is None:
        out = torch.empty(npairs, points, points, dtype=torch.float32, device=chart.device)
    bm, bn, bk, warps, stages = _config("gamma")
    grid = (npairs, triton.cdiv(points, bm), triton.cdiv(points, bn))
    _gamma_kernel[grid](chart, right, y_flat, rows, coupling, scale, out, out if energy is None else energy,
                        int(width), l6, right if widths is None else widths, P=points, BM=bm, BN=bn, BK=bk,
                        PREC=precision, ENERGY=energy is not None, RAGGED=widths is not None,
                        num_warps=warps, num_stages=stages)
    return out


def pair_update(chart, right, action, rows, ws_flat, width, precision, widths=None):
    """ws_flat[rows] += C_B^T action (FP32 atomics), per pair of the sub-chunk; ``widths`` (column_widths): each pair's
    rows stop at its right atom's own column count."""
    npairs = int(right.shape[0])
    points, l6 = int(chart.shape[1]), int(chart.shape[2])
    bm, bn, bk, warps, stages = _config("update")
    grid = (npairs, triton.cdiv(int(width), bm), triton.cdiv(points, bn))
    _update_kernel[grid](chart, right, action, rows, ws_flat, int(width), l6, right if widths is None else widths,
                         P=points, BM=bm, BN=bn, BK=bk, PREC=precision, RAGGED=widths is not None,
                         num_warps=warps, num_stages=stages)
