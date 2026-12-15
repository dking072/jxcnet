#!/usr/bin/env python3
"""Fused Triton tile-pair kernels of the AO-basis point exchange (scripts/periodic_ao_exchange.py).

One program per (tile pair, block of BM row points): rho = Z_r[:, U(s)] Phi_s^T (K loop over the column tile's AOs,
Z_r gathered through the chunk's AO lookup), the tapered truncated-Coulomb cell kernel G in registers, the energy
partial, and the operator action c G o rho Phi_s accumulated atomically into the chunk's Q^T (L2 resident).  No
[pairs, T, T] or [pairs, T, W] intermediate is materialized.  ROKS adds the open-orbital pair products and actions.

Minimum image: box rounding (L0, L1, L2) of an orthorhombic cell, or (GENERAL) rounding in the reduced basis of a
general cell, BOX = [R (rows, 9), R^-1 (9)] (scripts/periodic_ao_exchange.py: ``lengths`` [3] or [2, 3, 3]).
"""
from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from scripts.triton_jit_stable import jit as _jit

# Per-launch values that change with the geometry: R (tiles of the chunk: the last chunk's count varies), U (column AOs
# of the chunk), and the pair / segment lists and energy slots (slices of buffers formed once per plan or evaluation,
# at any offset).  Not specialized, so no MD step meets a new specialization key (scripts/triton_jit_stable.py).
_SIZES = ("R", "U")
_TABLES = ("RL", "RT", "SO", "ST", "F", "EOUT", "PERM", "SEG", "SEGSO")


@triton.jit
def _min_image(d0, d1, d2, L0, L1, L2, BOX, GENERAL: tl.constexpr):
    """Rounding minimum image of the displacement (d0, d1, d2): box (orthorhombic) or reduced basis (GENERAL)."""
    if GENERAL:
        f0 = libdevice.rint(d0 * tl.load(BOX + 9) + d1 * tl.load(BOX + 12) + d2 * tl.load(BOX + 15))
        f1 = libdevice.rint(d0 * tl.load(BOX + 10) + d1 * tl.load(BOX + 13) + d2 * tl.load(BOX + 16))
        f2 = libdevice.rint(d0 * tl.load(BOX + 11) + d1 * tl.load(BOX + 14) + d2 * tl.load(BOX + 17))
        e0 = d0 - (f0 * tl.load(BOX + 0) + f1 * tl.load(BOX + 3) + f2 * tl.load(BOX + 6))
        e1 = d1 - (f0 * tl.load(BOX + 1) + f1 * tl.load(BOX + 4) + f2 * tl.load(BOX + 7))
        e2 = d2 - (f0 * tl.load(BOX + 2) + f1 * tl.load(BOX + 5) + f2 * tl.load(BOX + 8))
    else:
        e0 = d0 - L0 * libdevice.rint(d0 / L0)
        e1 = d1 - L1 * libdevice.rint(d1 / L1)
        e2 = d2 - L2 * libdevice.rint(d2 / L2)
    return e0, e1, e2


@_jit(tables=("rt", "st", "rows", "cols"))
def _cell_kernel(XT, WT, S2T, rt, st, rows, cols, T: tl.constexpr, L0, L1, L2, BOX, GENERAL: tl.constexpr, rc, cutoff,
                 taper):
    """w_p w_q G(|x_p - x_q|; s_p, s_q) taper for row slots ``rows`` of tile rt and slots ``cols`` of tile st."""
    pr = rt * T + rows
    pc = st * T + cols
    d0 = tl.load(XT + pr * 3 + 0)[:, None] - tl.load(XT + pc * 3 + 0)[None, :]
    d1 = tl.load(XT + pr * 3 + 1)[:, None] - tl.load(XT + pc * 3 + 1)[None, :]
    d2 = tl.load(XT + pr * 3 + 2)[:, None] - tl.load(XT + pc * 3 + 2)[None, :]
    d0, d1, d2 = _min_image(d0, d1, d2, L0, L1, L2, BOX, GENERAL)
    r = tl.sqrt(tl.maximum(d0 * d0 + d1 * d1 + d2 * d2, 1e-24))
    k = libdevice.rsqrt(2.0 * (tl.load(S2T + pr)[:, None] + tl.load(S2T + pc)[None, :]))
    small = k * r < 1e-3
    rs = tl.where(small, 1.0, r)
    val = (libdevice.erf(k * rs) + 0.5 * (libdevice.erf(k * (rc - rs)) - libdevice.erf(k * (rc + rs)))) / rs
    lim = 1.1283791670955126 * k * (1.0 - tl.exp(-(k * rc) * (k * rc)))
    g = tl.where(small, lim, val)
    t = tl.minimum(tl.maximum((r - (cutoff - taper)) / taper, 0.0), 1.0)
    cut = 1.0 - t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)
    return g * cut * tl.load(WT + pr)[:, None] * tl.load(WT + pc)[None, :]


@_jit(sizes=_SIZES, tables=_TABLES)
def _pair_forward(ZT, QT, PHI, AO, WID, LUT, XT, WT, S2T, YO, ACTO, RL, RT, SO, ST, F, EOUT,
                  R, W, U, L0, L1, L2, BOX, rc, cutoff, taper,
                  T: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, MODE: tl.constexpr,
                  PREC: tl.constexpr, APREC: tl.constexpr, GENERAL: tl.constexpr):
    """MODE 0: energy; 1: energy and operator (closed shell); 2: ROKS (energy, core operator, open actions)."""
    pid = tl.program_id(0)
    mb = tl.program_id(1)
    rl = tl.load(RL + pid).to(tl.int64)
    rt = tl.load(RT + pid).to(tl.int64)
    so = tl.load(SO + pid).to(tl.int64)
    st = tl.load(ST + pid).to(tl.int64)
    f = tl.load(F + pid)
    rows = mb * BM + tl.arange(0, BM)
    cols = tl.arange(0, T)
    phi = PHI + so * T * W
    wid = tl.load(WID + so)
    acc = tl.zeros([BM, T], dtype=tl.float32)
    for k0 in range(0, wid, BK):
        kk = k0 + tl.arange(0, BK)
        km = kk < wid
        ao = tl.load(AO + so * W + kk, mask=km, other=0)
        pos = tl.load(LUT + ao, mask=km, other=0).to(tl.int64)
        a = tl.load(ZT + ((pos * R + rl) * T)[:, None] + rows[None, :], mask=km[:, None], other=0.0)  # [BK, BM]
        b = tl.load(phi + cols[None, :] * W + kk[:, None], mask=km[:, None], other=0.0)              # [BK, T]
        acc = tl.dot(tl.trans(a), b, acc, input_precision=PREC)
    g = _cell_kernel(XT, WT, S2T, rt, st, rows, cols, T, L0, L1, L2, BOX, GENERAL, rc, cutoff, taper)
    if MODE == 2:
        pr = rt * T + rows
        pc = st * T + cols
        yr0 = tl.load(YO + pr * 2 + 0)
        yr1 = tl.load(YO + pr * 2 + 1)
        ys0 = tl.load(YO + pc * 2 + 0)
        ys1 = tl.load(YO + pc * 2 + 1)
        eo = yr0[:, None] * ys0[None, :] + yr1[:, None] * ys1[None, :]
        gr = g * acc
        tl.atomic_add(EOUT + pid, tl.sum(tl.sum(gr * (2.0 * acc + 2.0 * eo), axis=1), axis=0) * f)
        mc = (2.0 * gr + g * eo) * (0.5 * f)
        tl.atomic_add(ACTO + pr * 2 + 0, tl.sum(gr * ys0[None, :], axis=1))
        tl.atomic_add(ACTO + pr * 2 + 1, tl.sum(gr * ys1[None, :], axis=1))
        if f > 1.5:
            tl.atomic_add(ACTO + pc * 2 + 0, tl.sum(gr * yr0[:, None], axis=0))
            tl.atomic_add(ACTO + pc * 2 + 1, tl.sum(gr * yr1[:, None], axis=0))
    else:
        m = g * acc
        tl.atomic_add(EOUT + pid, tl.sum(tl.sum(m * acc, axis=1), axis=0) * f)
        mc = m * (0.5 * f)
    if MODE >= 1:
        for k0 in range(0, wid, BK):
            kk = k0 + tl.arange(0, BK)
            km = kk < wid
            ao = tl.load(AO + so * W + kk, mask=km, other=0)
            pos = tl.load(LUT + ao, mask=km, other=0).to(tl.int64)
            b = tl.load(phi + cols[:, None] * W + kk[None, :], mask=km[None, :], other=0.0)          # [T, BK]
            out = tl.dot(mc, b, input_precision=APREC)                                              # [BM, BK]
            keep = km & (pos < U)
            tl.atomic_add(QT + ((pos * R + rl) * T)[None, :] + rows[:, None], out, mask=keep[None, :])


def _metric(lengths, dummy):
    """(L0, L1, L2, BOX, GENERAL) kernel arguments of a minimum-image metric [3] or [2, 3, 3] (FP32, on the device)."""
    if lengths.dim() == 1:
        box = getattr(lengths, "_host_box", None)       # (host floats kept by periodic_ao_exchange._options)
        if box is None:
            box = (float(lengths[0]), float(lengths[1]), float(lengths[2]))
        return box[0], box[1], box[2], dummy, False
    return 0.0, 0.0, 0.0, lengths.reshape(-1), True


def pair_forward(zt, qt, phi, ao, wid, lut, xt, wt, s2t, yo, acto, rl, rt, so, st, f, eout, *, rows_per_chunk, width,
                 u_count, lengths, rc, cutoff, taper, tile_points, mode, precision="ieee", action_precision="ieee",
                 block_m=None, block_k=32, num_warps=4, num_stages=2):
    n = rl.numel()
    if n == 0:
        return
    bm = block_m or min(tile_points, 64)
    grid = (n, tile_points // bm)
    dummy = xt
    l0, l1, l2, box, general = _metric(lengths, dummy)
    _pair_forward[grid](zt, qt if qt is not None else dummy, phi, ao, wid, lut, xt, wt, s2t,
                        yo if yo is not None else dummy, acto if acto is not None else dummy,
                        rl, rt, so, st, f, eout, rows_per_chunk, width, u_count,
                        l0, l1, l2, box, float(rc), float(cutoff),
                        float(taper), T=tile_points, BM=bm, BK=block_k, MODE=mode, PREC=precision,
                        APREC=action_precision, GENERAL=general, num_warps=num_warps, num_stages=num_stages)


@_jit(sizes=_SIZES, tables=_TABLES)
def _pair_backward(ZT, QB, PHI, PHIBAR, AO, WID, LUT, XT, WT, S2T, YO, BX, BW, BY, RL, RT, SO, ST, F,
                   R, W, U, L0, L1, L2, BOX, rc, cutoff, taper, hscale,
                   T: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, ROKS: tl.constexpr, PREC: tl.constexpr,
                   GENERAL: tl.constexpr):
    """Backward of one batch of tile pairs: kernel bars (points, weights), the row-side Q_b = M Phi_s (all pairs,
    into QB), the column-side dE/dPhi_s = M^T Z_r[:, U(s)] (off-diagonal pairs, into PHIBAR) and, for ROKS, the open
    point bars.  M = G rho (closed) or G (2 rho + e) (ROKS); kernel cotangent hscale f rho^2 or hscale f (2 rho^2 +
    2 rho e)."""
    pid = tl.program_id(0)
    mb = tl.program_id(1)
    rl = tl.load(RL + pid).to(tl.int64)
    rt = tl.load(RT + pid).to(tl.int64)
    so = tl.load(SO + pid).to(tl.int64)
    st = tl.load(ST + pid).to(tl.int64)
    f = tl.load(F + pid)
    rows = mb * BM + tl.arange(0, BM)
    cols = tl.arange(0, T)
    phi = PHI + so * T * W
    wid = tl.load(WID + so)
    acc = tl.zeros([BM, T], dtype=tl.float32)
    for k0 in range(0, wid, BK):
        kk = k0 + tl.arange(0, BK)
        km = kk < wid
        ao = tl.load(AO + so * W + kk, mask=km, other=0)
        pos = tl.load(LUT + ao, mask=km, other=0).to(tl.int64)
        a = tl.load(ZT + ((pos * R + rl) * T)[:, None] + rows[None, :], mask=km[:, None], other=0.0)
        b = tl.load(phi + cols[None, :] * W + kk[:, None], mask=km[:, None], other=0.0)
        acc = tl.dot(tl.trans(a), b, acc, input_precision=PREC)
    pr = rt * T + rows
    pc = st * T + cols
    # geometry of the pair block
    d0 = tl.load(XT + pr * 3 + 0)[:, None] - tl.load(XT + pc * 3 + 0)[None, :]
    d1 = tl.load(XT + pr * 3 + 1)[:, None] - tl.load(XT + pc * 3 + 1)[None, :]
    d2 = tl.load(XT + pr * 3 + 2)[:, None] - tl.load(XT + pc * 3 + 2)[None, :]
    d0, d1, d2 = _min_image(d0, d1, d2, L0, L1, L2, BOX, GENERAL)
    r = tl.sqrt(tl.maximum(d0 * d0 + d1 * d1 + d2 * d2, 1e-24))
    s2r = tl.load(S2T + pr)
    s2c = tl.load(S2T + pc)
    wr = tl.load(WT + pr)
    wc = tl.load(WT + pc)
    k = libdevice.rsqrt(2.0 * (s2r[:, None] + s2c[None, :]))
    cc = 1.1283791670955126
    small = k * r < 1e-3
    rs = tl.where(small, 1.0, r)
    e0 = tl.exp(-(k * rs) * (k * rs))
    em = tl.exp(-(k * (rc - rs)) * (k * (rc - rs)))
    ep = tl.exp(-(k * (rc + rs)) * (k * (rc + rs)))
    num = libdevice.erf(k * rs) + 0.5 * (libdevice.erf(k * (rc - rs)) - libdevice.erf(k * (rc + rs)))
    ec = tl.exp(-(k * rc) * (k * rc))
    g = tl.where(small, cc * k * (1.0 - ec), num / rs)
    dg_dr = tl.where(small, 0.0, (cc * k * (e0 - 0.5 * em - 0.5 * ep)) / rs - num / (rs * rs))
    dg_dk = tl.where(small, cc * (1.0 - ec) + cc * k * 2.0 * k * rc * rc * ec,
                     cc * (rs * e0 + 0.5 * (rc - rs) * em - 0.5 * (rc + rs) * ep) / rs)
    tt = (r - (cutoff - taper)) / taper
    t = tl.minimum(tl.maximum(tt, 0.0), 1.0)
    cut = 1.0 - t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)
    dcut = tl.where((tt > 0.0) & (tt < 1.0), -30.0 * t * t * (1.0 - t) * (1.0 - t) / taper, 0.0)
    ww = wr[:, None] * wc[None, :]
    G = ww * g * cut
    if ROKS:
        yr0 = tl.load(YO + pr * 2 + 0)
        yr1 = tl.load(YO + pr * 2 + 1)
        ys0 = tl.load(YO + pc * 2 + 0)
        ys1 = tl.load(YO + pc * 2 + 1)
        eo = yr0[:, None] * ys0[None, :] + yr1[:, None] * ys1[None, :]
        h = (hscale * f) * (2.0 * acc * (acc + eo))
        m = G * (2.0 * acc + eo)
        mo = G * acc
        tl.atomic_add(BY + pr * 2 + 0, tl.sum(mo * ys0[None, :], axis=1))
        tl.atomic_add(BY + pr * 2 + 1, tl.sum(mo * ys1[None, :], axis=1))
        if f > 1.5:
            tl.atomic_add(BY + pc * 2 + 0, tl.sum(mo * yr0[:, None], axis=0))
            tl.atomic_add(BY + pc * 2 + 1, tl.sum(mo * yr1[:, None], axis=0))
    else:
        h = (hscale * f) * (acc * acc)
        m = G * acc
    hw = h * ww
    radial = hw * (dg_dr * cut + g * dcut) / r
    tl.atomic_add(BX + pr * 3 + 0, tl.sum(radial * d0, axis=1))
    tl.atomic_add(BX + pr * 3 + 1, tl.sum(radial * d1, axis=1))
    tl.atomic_add(BX + pr * 3 + 2, tl.sum(radial * d2, axis=1))
    tl.atomic_add(BX + pc * 3 + 0, -tl.sum(radial * d0, axis=0))
    tl.atomic_add(BX + pc * 3 + 1, -tl.sum(radial * d1, axis=0))
    tl.atomic_add(BX + pc * 3 + 2, -tl.sum(radial * d2, axis=0))
    dk = hw * cut * dg_dk * (-2.0 * k * k * k)
    hgc = h * g * cut
    safe_r = tl.where(wr == 0.0, 1.0, wr)
    safe_c = tl.where(wc == 0.0, 1.0, wc)
    tl.atomic_add(BW + pr, tl.sum(hgc * wc[None, :], axis=1) + tl.sum(dk, axis=1) * s2r / (3.0 * safe_r))
    tl.atomic_add(BW + pc, tl.sum(hgc * wr[:, None], axis=0) + tl.sum(dk, axis=0) * s2c / (3.0 * safe_c))
    off = f > 1.5
    phib = PHIBAR + so * T * W
    for k0 in range(0, wid, BK):
        kk = k0 + tl.arange(0, BK)
        km = kk < wid
        ao = tl.load(AO + so * W + kk, mask=km, other=0)
        pos = tl.load(LUT + ao, mask=km, other=0).to(tl.int64)
        b = tl.load(phi + cols[:, None] * W + kk[None, :], mask=km[None, :], other=0.0)              # [T, BK]
        out = tl.dot(m, b, input_precision=PREC)                                                    # [BM, BK]
        keep = km & (pos < U)
        tl.atomic_add(QB + ((pos * R + rl) * T)[None, :] + rows[:, None], out, mask=keep[None, :])
        if off:
            a = tl.load(ZT + ((pos * R + rl) * T)[:, None] + rows[None, :], mask=km[:, None], other=0.0)  # [BK, BM]
            colbar = tl.dot(tl.trans(m), tl.trans(a), input_precision=PREC)                          # [T, BK]
            tl.atomic_add(phib + cols[:, None] * W + kk[None, :], colbar, mask=km[None, :])


def pair_backward(zt, qb, phi, phibar, ao, wid, lut, xt, wt, s2t, yo, bx, bw, by, rl, rt, so, st, f, *,
                  rows_per_chunk, width, u_count, lengths, rc, cutoff, taper, hscale, tile_points, roks,
                  precision="ieee", block_m=None, block_k=32, num_warps=4, num_stages=2):
    n = rl.numel()
    if n == 0:
        return
    bm = block_m or min(tile_points, 64)
    dummy = xt
    l0, l1, l2, box, general = _metric(lengths, dummy)
    _pair_backward[(n, tile_points // bm)](zt, qb, phi, phibar, ao, wid, lut, xt, wt, s2t,
                                            yo if yo is not None else dummy, bx, bw, by if by is not None else dummy,
                                            rl, rt, so, st, f, rows_per_chunk, width, u_count,
                                            l0, l1, l2, box, float(rc),
                                            float(cutoff), float(taper), float(hscale), T=tile_points, BM=bm,
                                            BK=block_k, ROKS=bool(roks), PREC=precision, GENERAL=general,
                                            num_warps=num_warps, num_stages=num_stages)


@_jit(sizes=_SIZES, tables=_TABLES)
def _pair_backward_rows(ZT, QB, PHI, AO, WID, LUT, XT, WT, S2T, YO, BX, BW, BY, MBUF, RL, RT, SO, ST, F,
                        R, W, U, L0, L1, L2, BOX, rc, cutoff, taper, hscale,
                        T: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, ROKS: tl.constexpr, PREC: tl.constexpr,
                        GENERAL: tl.constexpr):
    """_pair_backward without the column side: kernel bars, the row-side Q_b = M Phi_s and, for ROKS, the open point
    bars as there; M [BM, T] of every pair is stored in MBUF [pairs, T, T] for _pair_colbar (no register transposes
    of M and Z in this kernel)."""
    pid = tl.program_id(0)
    mb = tl.program_id(1)
    rl = tl.load(RL + pid).to(tl.int64)
    rt = tl.load(RT + pid).to(tl.int64)
    so = tl.load(SO + pid).to(tl.int64)
    st = tl.load(ST + pid).to(tl.int64)
    f = tl.load(F + pid)
    rows = mb * BM + tl.arange(0, BM)
    cols = tl.arange(0, T)
    phi = PHI + so * T * W
    wid = tl.load(WID + so)
    acc = tl.zeros([BM, T], dtype=tl.float32)
    for k0 in range(0, wid, BK):
        kk = k0 + tl.arange(0, BK)
        km = kk < wid
        ao = tl.load(AO + so * W + kk, mask=km, other=0)
        pos = tl.load(LUT + ao, mask=km, other=0).to(tl.int64)
        a = tl.load(ZT + ((pos * R + rl) * T)[:, None] + rows[None, :], mask=km[:, None], other=0.0)
        b = tl.load(phi + cols[None, :] * W + kk[:, None], mask=km[:, None], other=0.0)
        acc = tl.dot(tl.trans(a), b, acc, input_precision=PREC)
    pr = rt * T + rows
    pc = st * T + cols
    d0 = tl.load(XT + pr * 3 + 0)[:, None] - tl.load(XT + pc * 3 + 0)[None, :]
    d1 = tl.load(XT + pr * 3 + 1)[:, None] - tl.load(XT + pc * 3 + 1)[None, :]
    d2 = tl.load(XT + pr * 3 + 2)[:, None] - tl.load(XT + pc * 3 + 2)[None, :]
    d0, d1, d2 = _min_image(d0, d1, d2, L0, L1, L2, BOX, GENERAL)
    r = tl.sqrt(tl.maximum(d0 * d0 + d1 * d1 + d2 * d2, 1e-24))
    s2r = tl.load(S2T + pr)
    s2c = tl.load(S2T + pc)
    wr = tl.load(WT + pr)
    wc = tl.load(WT + pc)
    k = libdevice.rsqrt(2.0 * (s2r[:, None] + s2c[None, :]))
    cc = 1.1283791670955126
    small = k * r < 1e-3
    rs = tl.where(small, 1.0, r)
    e0 = tl.exp(-(k * rs) * (k * rs))
    em = tl.exp(-(k * (rc - rs)) * (k * (rc - rs)))
    ep = tl.exp(-(k * (rc + rs)) * (k * (rc + rs)))
    num = libdevice.erf(k * rs) + 0.5 * (libdevice.erf(k * (rc - rs)) - libdevice.erf(k * (rc + rs)))
    ec = tl.exp(-(k * rc) * (k * rc))
    g = tl.where(small, cc * k * (1.0 - ec), num / rs)
    dg_dr = tl.where(small, 0.0, (cc * k * (e0 - 0.5 * em - 0.5 * ep)) / rs - num / (rs * rs))
    dg_dk = tl.where(small, cc * (1.0 - ec) + cc * k * 2.0 * k * rc * rc * ec,
                     cc * (rs * e0 + 0.5 * (rc - rs) * em - 0.5 * (rc + rs) * ep) / rs)
    tt = (r - (cutoff - taper)) / taper
    t = tl.minimum(tl.maximum(tt, 0.0), 1.0)
    cut = 1.0 - t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)
    dcut = tl.where((tt > 0.0) & (tt < 1.0), -30.0 * t * t * (1.0 - t) * (1.0 - t) / taper, 0.0)
    ww = wr[:, None] * wc[None, :]
    G = ww * g * cut
    if ROKS:
        yr0 = tl.load(YO + pr * 2 + 0)
        yr1 = tl.load(YO + pr * 2 + 1)
        ys0 = tl.load(YO + pc * 2 + 0)
        ys1 = tl.load(YO + pc * 2 + 1)
        eo = yr0[:, None] * ys0[None, :] + yr1[:, None] * ys1[None, :]
        h = (hscale * f) * (2.0 * acc * (acc + eo))
        m = G * (2.0 * acc + eo)
        mo = G * acc
        tl.atomic_add(BY + pr * 2 + 0, tl.sum(mo * ys0[None, :], axis=1))
        tl.atomic_add(BY + pr * 2 + 1, tl.sum(mo * ys1[None, :], axis=1))
        if f > 1.5:
            tl.atomic_add(BY + pc * 2 + 0, tl.sum(mo * yr0[:, None], axis=0))
            tl.atomic_add(BY + pc * 2 + 1, tl.sum(mo * yr1[:, None], axis=0))
    else:
        h = (hscale * f) * (acc * acc)
        m = G * acc
    hw = h * ww
    radial = hw * (dg_dr * cut + g * dcut) / r
    tl.atomic_add(BX + pr * 3 + 0, tl.sum(radial * d0, axis=1))
    tl.atomic_add(BX + pr * 3 + 1, tl.sum(radial * d1, axis=1))
    tl.atomic_add(BX + pr * 3 + 2, tl.sum(radial * d2, axis=1))
    tl.atomic_add(BX + pc * 3 + 0, -tl.sum(radial * d0, axis=0))
    tl.atomic_add(BX + pc * 3 + 1, -tl.sum(radial * d1, axis=0))
    tl.atomic_add(BX + pc * 3 + 2, -tl.sum(radial * d2, axis=0))
    dk = hw * cut * dg_dk * (-2.0 * k * k * k)
    hgc = h * g * cut
    safe_r = tl.where(wr == 0.0, 1.0, wr)
    safe_c = tl.where(wc == 0.0, 1.0, wc)
    tl.atomic_add(BW + pr, tl.sum(hgc * wc[None, :], axis=1) + tl.sum(dk, axis=1) * s2r / (3.0 * safe_r))
    tl.atomic_add(BW + pc, tl.sum(hgc * wr[:, None], axis=0) + tl.sum(dk, axis=0) * s2c / (3.0 * safe_c))
    if f > 1.5:
        tl.store(MBUF + pid.to(tl.int64) * T * T + rows[:, None] * T + cols[None, :], m)
    for k0 in range(0, wid, BK):
        kk = k0 + tl.arange(0, BK)
        km = kk < wid
        ao = tl.load(AO + so * W + kk, mask=km, other=0)
        pos = tl.load(LUT + ao, mask=km, other=0).to(tl.int64)
        b = tl.load(phi + cols[:, None] * W + kk[None, :], mask=km[None, :], other=0.0)              # [T, BK]
        out = tl.dot(m, b, input_precision=PREC)                                                    # [BM, BK]
        keep = km & (pos < U)
        tl.atomic_add(QB + ((pos * R + rl) * T)[None, :] + rows[:, None], out, mask=keep[None, :])


@_jit(sizes=_SIZES, tables=_TABLES)
def _pair_colbar(ZT, PHIBAR, MBUF, AO, WID, LUT, RL, SO, F, R, W, T: tl.constexpr, BK: tl.constexpr,
                 PREC: tl.constexpr):
    """Column side of the backward of the off-diagonal pairs: dE/dPhi_s += M^T Z_r[:, U(s)] ([T, BK] per program),
    M^T and Z_r loaded in the dot's layouts (strided reads of MBUF / Z^T)."""
    pid = tl.program_id(0)
    kb = tl.program_id(1)
    f = tl.load(F + pid)
    so = tl.load(SO + pid).to(tl.int64)
    wid = tl.load(WID + so)
    if (f > 1.5) & (kb * BK < wid):
        rl = tl.load(RL + pid).to(tl.int64)
        rows = tl.arange(0, T)
        cols = tl.arange(0, T)
        kk = kb * BK + tl.arange(0, BK)
        km = kk < wid
        ao = tl.load(AO + so * W + kk, mask=km, other=0)
        pos = tl.load(LUT + ao, mask=km, other=0).to(tl.int64)
        mt = tl.load(MBUF + pid.to(tl.int64) * T * T + rows[None, :] * T + cols[:, None])               # [T(c), T(r)]
        a = tl.load(ZT + ((pos * R + rl) * T)[None, :] + rows[:, None], mask=km[None, :], other=0.0)    # [T(r), BK]
        colbar = tl.dot(mt, a, input_precision=PREC)                                                    # [T(c), BK]
        tl.atomic_add(PHIBAR + so * T * W + cols[:, None] * W + kk[None, :], colbar, mask=km[None, :])


@_jit(sizes=_SIZES, tables=_TABLES)
def _pair_colbar_owner(ZT, PHIBAR, MBUF, AO, WID, LUT, RL, PERM, SEG, SEGSO, R, W, T: tl.constexpr, BK: tl.constexpr,
                       PREC: tl.constexpr):
    """_pair_colbar with one program per (column tile slot, AO block) of a launch: the off-diagonal pairs of that
    column tile (PERM[SEG[g]:SEG[g + 1]]) accumulated in registers and added once (read-modify-write: every
    (slot, AO block) of PHIBAR has one owner per launch; launches run in stream order), instead of one atomic block
    per pair."""
    g = tl.program_id(0)
    kb = tl.program_id(1)
    so = tl.load(SEGSO + g).to(tl.int64)
    wid = tl.load(WID + so)
    if kb * BK < wid:
        rows = tl.arange(0, T)
        cols = tl.arange(0, T)
        kk = kb * BK + tl.arange(0, BK)
        km = kk < wid
        ao = tl.load(AO + so * W + kk, mask=km, other=0)
        pos = tl.load(LUT + ao, mask=km, other=0).to(tl.int64)
        acc = tl.zeros([T, BK], dtype=tl.float32)
        start = tl.load(SEG + g)
        stop = tl.load(SEG + g + 1)
        for q in range(start, stop):
            pid = tl.load(PERM + q).to(tl.int64)
            rl = tl.load(RL + pid).to(tl.int64)
            mt = tl.load(MBUF + pid * T * T + rows[None, :] * T + cols[:, None])                         # [T(c), T(r)]
            a = tl.load(ZT + ((pos * R + rl) * T)[None, :] + rows[:, None], mask=km[None, :], other=0.0)  # [T(r), BK]
            acc = tl.dot(mt, a, acc, input_precision=PREC)
        ptr = PHIBAR + so * T * W + cols[:, None] * W + kk[None, :]
        tl.store(ptr, tl.load(ptr, mask=km[None, :], other=0.0) + acc, mask=km[None, :])


def pair_backward_split(zt, qb, phi, phibar, ao, wid, lut, xt, wt, s2t, yo, bx, bw, by, rl, rt, so, st, f, mbuf, *,
                        rows_per_chunk, width, u_count, lengths, rc, cutoff, taper, hscale, tile_points, roks,
                        precision="ieee", block_m=32, block_k=32, num_warps=4, num_stages=2, colbar_block_k=64,
                        colbar_warps=2, segments=None):
    """pair_backward as two kernels: _pair_backward_rows (M into ``mbuf`` [>= pairs * T * T] FP32) and the column side
    (_pair_colbar_owner with ``segments`` = (perm, seg, seg_so) of the launch's off-diagonal pairs grouped by column
    slot, else _pair_colbar).  Default launch: the fastest of sweeps on the RTX 5090 at W64 (rows kernel BM 32: 62 ms
    against 86 ms with BM 64; column side BK 64 / 2 warps: 19 ms; the fused kernel: 140 ms at its best, BM 64)."""
    n = rl.numel()
    if n == 0:
        return
    bm = block_m or min(tile_points, 64)
    dummy = xt
    l0, l1, l2, box, general = _metric(lengths, dummy)
    _pair_backward_rows[(n, tile_points // bm)](zt, qb, phi, ao, wid, lut, xt, wt, s2t,
                                                 yo if yo is not None else dummy, bx, bw,
                                                 by if by is not None else dummy, mbuf,
                                                 rl, rt, so, st, f, rows_per_chunk, width, u_count,
                                                 l0, l1, l2, box, float(rc), float(cutoff), float(taper),
                                                 float(hscale), T=tile_points, BM=bm, BK=block_k, ROKS=bool(roks),
                                                 PREC=precision, GENERAL=general, num_warps=num_warps,
                                                 num_stages=num_stages)
    if segments is not None:
        perm, seg, seg_so = segments
        if seg_so.numel():
            _pair_colbar_owner[(seg_so.numel(), triton.cdiv(width, colbar_block_k))](
                zt, phibar, mbuf, ao, wid, lut, rl, perm, seg, seg_so, rows_per_chunk, width, T=tile_points,
                BK=colbar_block_k, PREC=precision, num_warps=colbar_warps)
        return
    _pair_colbar[(n, triton.cdiv(width, colbar_block_k))](zt, phibar, mbuf, ao, wid, lut, rl, so, f, rows_per_chunk,
                                                          width, T=tile_points, BK=colbar_block_k, PREC=precision,
                                                          num_warps=colbar_warps)


@triton.jit
def _mm_kernel(A, B, C, M, N, K, sam, sak, sbk, sbn, scm, scn,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr, GROUP: tl.constexpr):
    """C = A @ B (FP32 in and out) with a chosen dot precision (3xTF32: FP32-accurate on tensor cores)."""
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    width = GROUP * grid_n
    group = pid // width
    first = group * GROUP
    size = tl.minimum(grid_m - first, GROUP)
    pm = first + (pid % size)
    pn = (pid % width) // size
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(A + rm[:, None].to(tl.int64) * sam + rk[None, :] * sak,
                    mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        b = tl.load(B + rk[:, None].to(tl.int64) * sbk + rn[None, :] * sbn,
                    mask=(rk[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc, input_precision=PREC)
    tl.store(C + rm[:, None].to(tl.int64) * scm + rn[None, :] * scn, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


def matmul(a, b, precision="tf32x3", out=None, block=(128, 128, 32), num_warps=8, num_stages=3):
    """a [M, K] @ b [K, N] in FP32 through Triton dots of the given precision (any strides)."""
    m, k = a.shape
    k2, n = b.shape
    assert k == k2 and a.dtype == b.dtype == float32_dtype()
    if out is None:
        import torch
        out = torch.empty(m, n, dtype=a.dtype, device=a.device)
    bm, bn, bk = block
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    _mm_kernel[grid](a, b, out, m, n, k, a.stride(0), a.stride(1), b.stride(0), b.stride(1), out.stride(0),
                     out.stride(1), BM=bm, BN=bn, BK=bk, PREC=precision, GROUP=8, num_warps=num_warps,
                     num_stages=num_stages)
    return out


def float32_dtype():
    import torch
    return torch.float32
