"""Fused pair kernel of the MO-chart THC exchange action (scripts/qm9_k_thc_mo_tda.py) in Triton.

The action accumulates, for every directed atom pair S -> T of the THC context (both orders of an off-diagonal pair,
once for a diagonal one) and every vector b,

    R[b, T] += Phi_S^T (M_ST o G),   G = Phi_S Z[b, T]  (+ Z[b, S]^T Phi_T^T in the symmetric, CPHF form),

with Phi_S = Phi_o^S [300, nocc], Z[b, T] = X_b Phi_v^T^T [nocc, 300] and M_ST the pair coupling H_ST (S = left) or
H_TS^T.  The torch path forms every G [nb, np, 300, 300] in memory, multiplies it by the coupling in a separate pass and
scatters the FP64 products per pair (index_add): at 49 atoms ~3.5 GB of memory traffic per vector and FP32 GEMMs at
~10% of peak.  Here one program owns (b, T, 32 columns of T's points), keeps Z[b, T] on chip, loops over T's source
atoms (a CSR list of directed pairs sorted by target) and 32-point slices of S, and never writes G: the two products
and the coupling product are fused, each pair's [nocc, 32] contribution is summed in FP32 over the 300 points (as the
GEMM does) and added to an FP64 accumulator (as index_add does).  Same operands, same per-pair FP32 / cross-pair FP64
summation structure; no ordering-dependent atomics (deterministic).

The occupied dimension is split into a power-of-2 block plus a smaller power-of-2 remainder (79 -> 64 + 16) so that the
dot shapes waste little padding.
"""
from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
except ImportError:            # pragma: no cover
    triton = None


def occupied_split(n):
    """(NA, NB): power-of-2 blocks with NA + NB >= n, NB < NA (NB = 0: one block); dot dimensions >= 16."""
    na = 16
    while na * 2 <= n:
        na *= 2
    rest = n - na
    if rest <= 0:
        return na, 0
    nb = 16
    while nb < rest:
        nb *= 2
    if nb >= na:
        return 2 * na, 0
    return na, nb


if triton is not None:
    @triton.jit
    def _mo_pair_kernel(phi_ptr, z_ptr, zt_ptr, h_ptr, out_ptr, src_ptr, pk_ptr, tr_ptr, off_ptr,
                        natm, NO, nbt, P: tl.constexpr, MODE: tl.constexpr, ACC: tl.constexpr, BP: tl.constexpr,
                        BQ: tl.constexpr, NA: tl.constexpr, NB: tl.constexpr, PREC: tl.constexpr,
                        SPLIT: tl.constexpr, NC: tl.constexpr = 0):
        # phi [natm, P, NO]; z [nb, natm, NO, P]; zt [nb, natm, P, NO]; h [npairs, P, P]; out [SPLIT, nb, natm, NO, P]
        # MODE 0: G = Phi_S Z_T (TDA A); 1: G = Z_S^T Phi_T^T (the B part); 2: both (symmetric A + B).
        # ACC: add into out instead of storing.  SPLIT > 1: program axis 2 takes the c-th of SPLIT equal parts of the
        # target's source list and writes its own partial sum (out slice c; summed by the caller in a fixed order)
        pid_bt = tl.program_id(0)
        pid_q = tl.program_id(1)
        pid_c = tl.program_id(2)
        b = pid_bt // natm
        t = pid_bt % natm
        rq = pid_q * BQ + tl.arange(0, BQ)
        qm = rq < P
        ra = tl.arange(0, NA)
        z_t = z_ptr + (b * natm + t).to(tl.int64) * NO * P
        if NB > 0:
            rb = NA + tl.arange(0, NB)
        if NC > 0:
            rc = NA + NB + tl.arange(0, NC)
        if MODE != 1:
            za = tl.load(z_t + ra[:, None] * P + rq[None, :], mask=(ra[:, None] < NO) & qm[None, :], other=0.0)
            if NB > 0:
                zb = tl.load(z_t + rb[:, None] * P + rq[None, :], mask=(rb[:, None] < NO) & qm[None, :], other=0.0)
            if NC > 0:
                zc = tl.load(z_t + rc[:, None] * P + rq[None, :], mask=(rc[:, None] < NO) & qm[None, :], other=0.0)
        acc_a = tl.zeros((NA, BQ), dtype=tl.float64)
        if NB > 0:
            acc_b = tl.zeros((NB, BQ), dtype=tl.float64)
        if NC > 0:
            acc_c = tl.zeros((NC, BQ), dtype=tl.float64)
        if MODE != 0:
            phi_t = phi_ptr + t.to(tl.int64) * P * NO
            pta = tl.load(phi_t + rq[None, :] * NO + ra[:, None], mask=(ra[:, None] < NO) & qm[None, :], other=0.0)
            if NB > 0:
                ptb = tl.load(phi_t + rq[None, :] * NO + rb[:, None], mask=(rb[:, None] < NO) & qm[None, :],
                              other=0.0)
            if NC > 0:
                ptc = tl.load(phi_t + rq[None, :] * NO + rc[:, None], mask=(rc[:, None] < NO) & qm[None, :],
                              other=0.0)
        start = tl.load(off_ptr + t)
        stop = tl.load(off_ptr + t + 1)
        if SPLIT > 1:
            count = stop - start
            first = start + (count * pid_c) // SPLIT
            stop = start + (count * (pid_c + 1)) // SPLIT
            start = first
        for e in range(start, stop):
            s = tl.load(src_ptr + e)
            k = tl.load(pk_ptr + e)
            trans = tl.load(tr_ptr + e)
            phi_s = phi_ptr + s.to(tl.int64) * P * NO
            h_base = h_ptr + k.to(tl.int64) * P * P
            zt_s = zt_ptr + (b * natm + s).to(tl.int64) * P * NO
            pa = tl.zeros((NA, BQ), dtype=tl.float32)
            if NB > 0:
                pb = tl.zeros((NB, BQ), dtype=tl.float32)
            if NC > 0:
                pc = tl.zeros((NC, BQ), dtype=tl.float32)
            for p0 in range(0, P, BP):
                rp = p0 + tl.arange(0, BP)
                pm = rp < P
                a = tl.load(phi_s + rp[:, None] * NO + ra[None, :], mask=pm[:, None] & (ra[None, :] < NO), other=0.0)
                if NB > 0:
                    a2 = tl.load(phi_s + rp[:, None] * NO + rb[None, :], mask=pm[:, None] & (rb[None, :] < NO),
                                 other=0.0)
                if NC > 0:
                    a3 = tl.load(phi_s + rp[:, None] * NO + rc[None, :], mask=pm[:, None] & (rc[None, :] < NO),
                                 other=0.0)
                g = tl.zeros((BP, BQ), dtype=tl.float32)
                if MODE != 1:
                    g = tl.dot(a, za, g, input_precision=PREC)
                    if NB > 0:
                        g = tl.dot(a2, zb, g, input_precision=PREC)
                    if NC > 0:
                        g = tl.dot(a3, zc, g, input_precision=PREC)
                if MODE != 0:     # + Z_S^T Phi_T^T on the slice: Z_S^T rows [BP, NA] from the transposed copy
                    zs = tl.load(zt_s + rp[:, None] * NO + ra[None, :], mask=pm[:, None] & (ra[None, :] < NO),
                                 other=0.0)
                    g = tl.dot(zs, pta, g, input_precision=PREC)
                    if NB > 0:
                        zs2 = tl.load(zt_s + rp[:, None] * NO + rb[None, :], mask=pm[:, None] & (rb[None, :] < NO),
                                      other=0.0)
                        g = tl.dot(zs2, ptb, g, input_precision=PREC)
                    if NC > 0:
                        zs3 = tl.load(zt_s + rp[:, None] * NO + rc[None, :], mask=pm[:, None] & (rc[None, :] < NO),
                                      other=0.0)
                        g = tl.dot(zs3, ptc, g, input_precision=PREC)
                mask_pq = pm[:, None] & qm[None, :]
                if trans == 0:
                    h = tl.load(h_base + rp[:, None] * P + rq[None, :], mask=mask_pq, other=0.0)
                else:
                    h = tl.load(h_base + rq[None, :] * P + rp[:, None], mask=mask_pq, other=0.0)
                g = g * h
                pa = tl.dot(tl.trans(a), g, pa, input_precision=PREC)
                if NB > 0:
                    pb = tl.dot(tl.trans(a2), g, pb, input_precision=PREC)
                if NC > 0:
                    pc = tl.dot(tl.trans(a3), g, pc, input_precision=PREC)
            acc_a += pa.to(tl.float64)
            if NB > 0:
                acc_b += pb.to(tl.float64)
            if NC > 0:
                acc_c += pc.to(tl.float64)
        out_t = out_ptr + (pid_c.to(tl.int64) * nbt + b * natm + t) * NO * P
        mask_a = (ra[:, None] < NO) & qm[None, :]
        if ACC:
            acc_a += tl.load(out_t + ra[:, None] * P + rq[None, :], mask=mask_a, other=0.0)
        tl.store(out_t + ra[:, None] * P + rq[None, :], acc_a, mask=mask_a)
        if NB > 0:
            mask_b = (rb[:, None] < NO) & qm[None, :]
            if ACC:
                acc_b += tl.load(out_t + rb[:, None] * P + rq[None, :], mask=mask_b, other=0.0)
            tl.store(out_t + rb[:, None] * P + rq[None, :], acc_b, mask=mask_b)
        if NC > 0:
            mask_c = (rc[:, None] < NO) & qm[None, :]
            if ACC:
                acc_c += tl.load(out_t + rc[:, None] * P + rq[None, :], mask=mask_c, other=0.0)
            tl.store(out_t + rc[:, None] * P + rq[None, :], acc_c, mask=mask_c)


def occupied_split3(n):
    """(NA, NB, NC): up to three power-of-2 blocks (>= 16, decreasing) covering n with less padding than
    occupied_split where a third block helps (97 occupied: 64 + 32 + 16 = 112 instead of 128); else occupied_split's."""
    na, nb = occupied_split(n)
    a = 16
    while a * 2 <= n:
        a *= 2
    rest = n - a
    if rest <= 0:
        return na, nb, 0
    b = 16
    while b * 2 <= rest:
        b *= 2
    rest2 = rest - b
    if rest2 <= 0 or b >= a:
        return na, nb, 0
    c = 16
    while c < rest2:
        c *= 2
    if c >= b or a + b + c >= na + nb:
        return na, nb, 0
    return a, b, c


def _datacentre(device):
    device = torch.device(device)
    return device.type == "cuda" and torch.cuda.get_device_capability(device) in ((8, 0), (9, 0), (10, 0))


def symmetric_on_torch(device, na, nb, precision):
    """The symmetric (CPHF) action on the torch path instead of the fused kernel: FMA dots (ieee) on wide occupied
    blocks (> 96: the split two-pass kernel is not faster on the RTX 5090, atorvastatin S1 force +5%) and on the B200
    at any width (ibuprofen S1 force 0.466 fused ieee vs 0.445 s torch, testosterone 0.915 vs 0.865 s)."""
    if precision != "ieee":
        return False
    device = torch.device(device)
    blackwell_dc = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 10
    return na + nb > 96 or blackwell_dc


def fused_precision(device):
    """Triton dot precision: MLES_K_TDA_MO_PRECISION = "ieee" (FP32 FMA), "tf32x3" (three TF32 tensor-core products,
    FP32-level accuracy: the action's error against FP64 1.615e-6 vs 1.602e-6 for the FP32 torch path, testosterone)
    or "auto" (default: tf32x3 on compute capability 8.0 / 9.0 (H200: FP32 FMA rate below the TF32 tensor rate);
    ieee elsewhere: the RTX 5090's FMA path is the faster one, and on the B200 (10.0) Triton's tf32x3 dots are the
    slowest variant (atorvastatin action 68 ms vs 41 ms ieee, 47 ms torch; TDA 2.08 -> 1.52 s with ieee))."""
    mode = os.environ.get("MLES_K_TDA_MO_PRECISION", "auto")
    if mode == "auto":
        device = torch.device(device)
        tensor_dots = device.type == "cuda" and torch.cuda.get_device_capability(device) in ((8, 0), (9, 0))
        return "tf32x3" if tensor_dots else "ieee"
    if mode not in ("ieee", "tf32x3"):
        raise ValueError(f"MLES_K_TDA_MO_PRECISION={mode!r}")
    return mode


class DirectedPairs:
    """CSR of the directed pairs (S -> T) of a THC topology, sorted by target T (both orders off the diagonal)."""

    def __init__(self, left, right):
        device = left.device
        off = left != right
        npairs = left.numel()
        src = torch.cat((left, right[off]))
        tgt = torch.cat((right, left[off]))
        pk = torch.cat((torch.arange(npairs, device=device), torch.nonzero(off).flatten()))
        tr = torch.cat((torch.zeros(npairs, dtype=torch.int32, device=device),
                        torch.ones(int(off.sum()), dtype=torch.int32, device=device)))
        order = torch.argsort(tgt, stable=True)
        self.src = src[order].to(torch.int32).contiguous()
        self.pair = pk[order].to(torch.int32).contiguous()
        self.transposed = tr[order].contiguous()
        natm = int(max(int(left.max()), int(right.max()))) + 1
        self.count = int(src.numel())                    # directed pairs
        counts = torch.bincount(tgt, minlength=natm)
        self.offsets = torch.zeros(natm + 1, dtype=torch.int32, device=device)
        self.offsets[1:] = torch.cumsum(counts, 0)


def _launch_config(nocc, symmetric, precision):
    """(block_p, block_q, warps, stages, split) per occupied width and dot precision, from sweeps of the frames' tables
    on an RTX 5090 (ieee) and an H200 (tf32x3).  ieee: 32-point slices, 16 for
    wide occupied blocks (> 96: 76 atoms), whose symmetric form runs as two passes (A, then B added; the fused A + B
    form spills there).  tf32x3: 64-column slices of T (32-point slices of S), the narrow symmetric form 64 x 32."""
    na, nbk = occupied_split(nocc)
    wide = na + nbk > 96
    if precision == "tf32x3":
        if os.environ.get("MLES_K_TDA_MO_CONFIG", "v2").strip().lower() == "v2":
            # H200 sweeps with the source split (c12 / ibuprofen / w16 / c24, nb 1 and 3):
            # TDA 64 x 64 up to 64 occupied, else 32 x 64; symmetric 32 x 64 up to 64,
            # 64 x 32 up to 96, 32 x 64 with 8 warps above (c24 symmetric 15.1 -> 9.5 ms per vector)
            width = na + nbk
            if not symmetric:
                # (64 x 64 up to 64 occupied: c12 TDA 2.57 -> 2.25 ms at 3 vectors with the source split)
                return (64, 64, 4, 2, False) if width <= 64 else (32, 64, 4, 2, False)
            if width <= 64:
                return 32, 64, 4, 2, False
            return (64, 32, 4, 2, False) if width <= 96 else (32, 64, 8, 2, False)
        if symmetric and not wide:
            return 64, 32, 4, 2, False
        return 32, 64, 4, 2, False
    if symmetric and wide:
        return 16, 32, 4, 2, True
    if symmetric:
        return 32, 32, 4, 2, False
    return (16, 32, 4, 2, False) if wide else (32, 32, 4, 2, False)


def source_split(nb, natm, nocc, points, block_q, pairs, device, passes=1):
    """Source-list parts per (vector, target, column block) program of the fused kernel: MLES_K_TDA_MO_SPLIT = "auto"
    (default: MLES_K_TDA_MO_SPLIT_MAX (default 8) parts, fewer when the mean source list per target is shorter than
    MLES_K_TDA_MO_SPLIT_MIN (default 4) atoms per part or the FP64 partial sums [parts, nb, natm, nocc, P] would exceed
    MLES_K_TDA_MO_SPLIT_GB (default 1)), or a fixed count (1 = the single program per target of the original kernel).
    Small molecules run a few hundred long programs (natm x 5 column blocks, each looping over every source atom), one
    or two per SM; the parts run concurrently and their FP64 partial sums are added in a fixed order afterwards (the
    per-pair FP32 products are unchanged).  H200, 33-74 atoms: 1.1-1.6x per action."""
    mode = os.environ.get("MLES_K_TDA_MO_SPLIT", "auto").strip().lower()
    if mode != "auto":
        return max(1, int(mode))
    if device.type != "cuda":
        return 1
    sources = pairs.count / max(natm, 1)                 # mean directed sources per target
    cap = min(int(os.environ.get("MLES_K_TDA_MO_SPLIT_MAX", "8")),
              int(sources // max(1, int(os.environ.get("MLES_K_TDA_MO_SPLIT_MIN", "4")))))
    per_part = 8.0 * passes * nb * natm * nocc * points
    cap = min(cap, int(float(os.environ.get("MLES_K_TDA_MO_SPLIT_GB", "1")) * 2 ** 30 // max(per_part, 1.0)))
    split = 1
    while split * 2 <= cap:
        split *= 2
    return max(1, split)


def fused_pair_accumulate(phi_o, z, couplings, pairs, *, symmetric=False, precision=None, config=None, split=None):
    """R [nb, natm, nocc, P] (FP64) of the directed-pair sum above; phi_o [natm, P, nocc], z [nb, natm, nocc, P] and
    couplings [npairs, P, P] FP32 contiguous.  ``config``: (block_p, block_q, warps, stages, split) to override
    _launch_config (sweeps); ``split``: source-list parts (source_split by default)."""
    nb, natm, nocc, points = z.shape
    precision = fused_precision(z.device) if precision is None else precision
    phi_o, z, couplings = phi_o.contiguous(), z.contiguous(), couplings.contiguous()
    zt = z.transpose(-1, -2).contiguous() if symmetric else z
    na, nbk = occupied_split(nocc)
    nck = 0
    if (not symmetric and os.environ.get("MLES_K_TDA_MO_CONFIG", "v2").strip().lower() == "v2"
            and os.environ.get("MLES_K_TDA_MO_THIRD", "1") != "0"):
        # a third block where it removes padding (c24 128 -> 112 rows): the TDA form only (H200: c24 TDA -8 ms; the
        # symmetric CPHF form with three blocks is slower, z-vector +25 ms)
        na, nbk, nck = occupied_split3(nocc)
    block_p, block_q, warps, stages, two_pass = config or _launch_config(nocc, symmetric, precision)
    passes = [(2, False)] if symmetric and not two_pass else [(0, False), (1, True)] if symmetric else [(0, False)]
    parts = (source_split(nb, natm, nocc, points, block_q, pairs, z.device, len(passes)) if split is None
             else max(1, int(split)))
    if parts > 1:
        # each pass and part writes its own slice; the parts (and the passes) summed in a fixed order
        buffer = torch.empty(len(passes) * parts, nb, natm, nocc, points, dtype=torch.float64, device=z.device)
        grid = (nb * natm, triton.cdiv(points, block_q), parts)
        for index, (mode, _) in enumerate(passes):
            _mo_pair_kernel[grid](phi_o, z, zt, couplings, buffer[index * parts:], pairs.src, pairs.pair,
                                  pairs.transposed, pairs.offsets, natm, nocc, nb * natm, points, mode, False,
                                  block_p, block_q, na, nbk, precision, parts, NC=nck, num_warps=warps,
                                  num_stages=stages)
        return buffer.sum(0)
    out = torch.empty(nb, natm, nocc, points, dtype=torch.float64, device=z.device)
    grid = (nb * natm, triton.cdiv(points, block_q), 1)
    for mode, accumulate in passes:
        _mo_pair_kernel[grid](phi_o, z, zt, couplings, out, pairs.src, pairs.pair, pairs.transposed, pairs.offsets,
                              natm, nocc, nb * natm, points, mode, accumulate, block_p, block_q, na, nbk, precision, 1,
                              NC=nck, num_warps=warps, num_stages=stages)
    return out
