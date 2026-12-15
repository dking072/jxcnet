#!/usr/bin/env python3
"""Fused pair-block contraction of the periodic pair-RI K0 (scripts/periodic_pair_ri_k0._FoldedEngine, ``fused``).

The per-centre contraction of the pair-RI exchange reference (model/hybrid/pair_ri_exchange.py)

  K^C = sum_a F_a M_L F_a^T        (a: the natural orbitals of the centre C; L: C and the atoms within the fit
                                    cutoff of C; M_L: the auxiliary metric over L; F_a: the two-centre fits)

is evaluated straight from the metric-pair pool and the fit tables, without the dense M_L ([n_aux(L)]^2, ~4000^2 per
W64 centre), the fitted products X = F M_L, the zero-padded fit assembly or the per-batch scatter: ~20 Triton launches
per geometry for the forward and ~30 for the adjoint instead of ~45 and ~90 per centre (RTX 5090 W64: K0 forward
90 -> 46 ms, force 210 -> 97 ms, the tables unchanged).

The fit of an AO mu on atom A (A != C) has auxiliaries on A (``FA_A``, [n_ao_A, n_no, a_A]) and on C (``Psi_A``,
[n_ao_A, n_no, a_C]); the AOs of C itself fit on C only (Psi_C = the one-centre fit, FA_C = 0).  With the pair blocks
V_XY = M[aux(X), aux(Y)] (pool, transposed placements, or the one-centre blocks for X = Y):

  K^C_AB = sum_a [ FA_A V_AB FA_B^T + H_A Psi_B^T + Psi_A H_B^T ],     H_A = FA_A V_AC + 1/2 Psi_A V_CC,

the same quantity as F M_L F^T: the C-row / C-column terms of M_L enter through H.  The first (pair) term runs per
atom pair (_fwd_pair, slot(B) >= slot(A), placed with its transpose, the diagonal halved: K is exactly symmetric);
the rank-(n_no a_C) term H Psi^T + Psi H^T runs as a dense GEMM over the flat AO rows of each L (_fwd_rank; H and Psi
gathered per centre by _fwd_h), its own-atom blocks exactly in FP64 (_fwd_self).  Adjoint for the symmetric cotangent
g (Y_a = g F_a, dE/dF_a = 2 Y_a M_L, dE/dM_L = sum_a F_a^T g F_a), with YC = g Psi and GH = g H as dense GEMMs over the
AO rows of L (_bwd_gl):

  dFA_A = 2 [ sum_{B != C} g_AB FA_B V_BA + YC_A V_CA ],   dPsi_A = 2 [ GH_A + 1/2 YC_A V_CC ],
  dpool{A,B} += 2 FA_A^T g_AB FA_B (A, B != C, A != B),   dpool{A,C} += 2 FA_A^T YC_A.

Numerics: FP32 FMA dots (``input_precision="ieee"``) on 32-wide slabs; K accumulates in FP64 (the engine's buffer);
the pool gradient by FP32 atomics, the fit gradient per row without atomics.  Against the FP64 contraction of the same
FP32 tables (three W64 frames, at the converged S0 density) the K0 energy is off by -0.1..+0.4 uHa (the batch path:
+1.5..+4.0 uHa) and K by <= 2e-7 (8e-7); FP32 accumulation of K had biased the large diagonal by +56 uHa, and the
own-atom blocks of the rank term (Gram-like sums) carried -2.3 (diagonal) and -1.1 uHa in FP32.  One channel (K0's).
"""
from __future__ import annotations

import numpy as np
import torch

try:
    import triton
    import triton.language as tl
except ImportError:            # pragma: no cover
    triton = None

__all__ = ["available", "build_arrays", "forward", "adjoint"]

ROWS = 16          # AO rows of one atom (n_ao <= 16), padded


def available(device):
    return triton is not None and torch.device(device).type == "cuda"


def _p2(n):
    return max(16, 1 << (int(n) - 1).bit_length())


# ---------------------------------------------------------------------------------------------------------- plan
def build_arrays(centres, fit_keys, pool_keys, symbols, rank, element, ao0, n_ao, natm):
    """Integer arrays of the fused contraction of one super-block.

    centres: [n_c] centre atoms (the super-block's NO centres, block order); fit_keys: {(A sym, C sym): (A atoms,
    C atoms)} in the super-block's fit-group row order; pool_keys: {(X sym, Y sym): sorted unique codes X natm + Y}
    (the pool rows); rank / element: per atom element rank / index into the present elements; ao0 / n_ao: per atom
    first (folded) AO and AO count.  Returns (arrays {name: int64 ndarray}, groups [(C element, A element, forward
    start, stop, adjoint start, stop)], centre groups [(C element, start, count, padded AO rows of L)]) with the L
    lists of every centre (C and its fit partners, element-major then atom index) and the flat AO rows of every L."""
    centres = np.asarray(centres, dtype=np.int64)
    n_c = len(centres)
    cpos = np.full(natm, -1, dtype=np.int64)
    cpos[centres] = np.arange(n_c)
    a_parts, c_parts, r_parts = [centres], [centres], [np.full(n_c, -1, dtype=np.int64)]
    for (sa, sc), (a_atoms, c_atoms) in fit_keys.items():
        a_parts.append(np.asarray(a_atoms, dtype=np.int64))
        c_parts.append(np.asarray(c_atoms, dtype=np.int64))
        r_parts.append(np.arange(len(a_atoms), dtype=np.int64))
    a_all, c_all, r_all = np.concatenate(a_parts), np.concatenate(c_parts), np.concatenate(r_parts)
    if (cpos[c_all] < 0).any():
        raise RuntimeError("fused K0: a fit pair's centre is not a centre of its super-block")
    order = np.lexsort((a_all, rank[a_all], cpos[c_all]))
    l_atom, l_fit, l_c = a_all[order], r_all[order], cpos[c_all[order]]
    if len(l_atom) > 1 and np.any((np.diff(l_c) == 0) & (np.diff(l_atom) == 0)):
        raise RuntimeError("fused K0: duplicate fit pair")
    l_ptr = np.searchsorted(l_c, np.arange(n_c + 1)).astype(np.int64)
    n_l = np.diff(l_ptr)
    slot = np.arange(len(l_atom), dtype=np.int64) - l_ptr[l_c]
    n_el = int(element.max()) + 1
    counts = np.bincount(l_c * n_el + element[l_atom], minlength=n_c * n_el).reshape(n_c, n_el)
    e_start = (l_ptr[:-1, None] + np.cumsum(counts, axis=1) - counts).astype(np.int64)
    is_c = l_fit < 0
    c_slot = np.zeros(n_c, dtype=np.int64)
    c_slot[l_c[is_c]] = slot[is_c]
    # oriented pair codes per centre: [n_L, n_L] row-major (slot A, slot B): 2 * pool row + (pool stores (B, A)),
    # -1 on the diagonal (one-centre block)
    sq = n_l * n_l
    p_ptr = np.concatenate([[0], np.cumsum(sq)]).astype(np.int64)
    total = int(p_ptr[-1])
    cc = np.repeat(np.arange(n_c, dtype=np.int64), sq)
    t = np.arange(total, dtype=np.int64) - p_ptr[cc]
    i, j = t // n_l[cc], t % n_l[cc]
    pa, pb = l_atom[l_ptr[cc] + i], l_atom[l_ptr[cc] + j]
    swap = (rank[pa] > rank[pb]) | ((rank[pa] == rank[pb]) & (pa > pb))
    px, py = np.where(swap, pb, pa), np.where(swap, pa, pb)
    codes = px * natm + py
    ptab = np.full(total, -1, dtype=np.int64)
    off = i != j
    ex, ey = element[px], element[py]
    for (sx, sy), unique in pool_keys.items():
        sel = off & (ex == symbols.index(sx)) & (ey == symbols.index(sy))
        if not sel.any():
            continue
        rows = np.searchsorted(unique, codes[sel])
        if (rows >= len(unique)).any() or not np.array_equal(unique[np.minimum(rows, len(unique) - 1)], codes[sel]):
            raise RuntimeError(f"fused K0: a pair of a neighbourhood is missing from the {sx}-{sy} pool")
        ptab[sel] = 2 * rows + swap[sel]
    if (ptab[off] < 0).any():
        raise RuntimeError("fused K0: a pair of a neighbourhood is missing from the pool")
    # programs per (C element, A element): forward over all of L, adjoint without A = C
    el_c, el_a = element[centres[l_c]], element[l_atom]
    grp = el_c * n_el + el_a
    prog, prog_c, groups = [], [], []
    l_prog = np.zeros(len(l_atom), dtype=np.int64)                # forward program of each L entry in its group
    start = 0
    for ic in range(n_el):
        for ia in range(n_el):
            ks = np.nonzero(grp == ic * n_el + ia)[0]
            if not len(ks):
                continue
            ks = np.concatenate([ks[is_c[ks]], ks[~is_c[ks]]])          # A = C rows first (forward only)
            n_self = int(is_c[ks].sum())
            prog.append(ks)
            prog_c.append(l_c[ks])
            l_prog[ks] = np.arange(len(ks))
            groups.append((ic, ia, start, start + len(ks), start + n_self, start + len(ks)))
            start += len(ks)
    # flat AO rows of every L (dense rank update / g products): per L entry its first row in L, per centre the folded
    # AO of every row; centres grouped by element with their index in the group
    ao0 = np.asarray(ao0, dtype=np.int64)
    l_nao = np.asarray(n_ao, dtype=np.int64)[l_atom]
    cum = np.cumsum(l_nao) - l_nao
    l_aorow = cum - cum[l_ptr[l_c]]
    c_nao = np.add.reduceat(l_nao, l_ptr[:-1]) if n_c else np.zeros(0, np.int64)
    c_aoptr = np.concatenate([[0], np.cumsum(c_nao)])[:-1].astype(np.int64)
    fold_rows = (np.repeat(ao0[l_atom] - cum, l_nao) + np.arange(int(l_nao.sum()), dtype=np.int64))
    row_entry = np.repeat(np.arange(len(l_atom), dtype=np.int64), l_nao)          # the L entry of every AO row
    el_cent = element[centres]
    cent, cidx, cgroups = [], np.zeros(n_c, dtype=np.int64), []
    start = 0
    for ic in range(n_el):
        members = np.nonzero(el_cent == ic)[0]
        if not len(members):
            continue
        cent.append(members)
        cidx[members] = np.arange(len(members))
        rp = int(-(-int(c_nao[members].max()) // 64) * 64)
        cgroups.append((ic, start, len(members), rp))
        start += len(members)
    arrays = dict(l_fit=l_fit, l_ao=ao0[l_atom], l_ptr=l_ptr,
                  e_start=e_start.reshape(-1), e_count=counts.reshape(-1).astype(np.int64), c_slot=c_slot,
                  p_ptr=p_ptr[:-1].copy(), ptab=ptab, l_prog=l_prog,
                  prog=np.concatenate(prog) if prog else np.zeros(0, np.int64),
                  prog_c=np.concatenate(prog_c) if prog_c else np.zeros(0, np.int64),
                  l_aorow=l_aorow.astype(np.int64), c_nao=c_nao.astype(np.int64), c_aoptr=c_aoptr,
                  fold_rows=fold_rows, row_entry=row_entry, c_idx=cidx,
                  cent=np.concatenate(cent) if cent else np.zeros(0, np.int64))
    return arrays, groups, cgroups


# ---------------------------------------------------------------------------------------------------------- kernels
# Every dot runs on 32-wide slabs of the auxiliary dimensions, loaded from global memory (L1 / L2 resident), and every
# accumulator is one such slab: register tiles stay small (no spills) and the operands fit the shared memory of
# consumer GPUs (99 KB on the RTX 5090).  Per-atom rows are (natural orbital a, AO mu) with mu padded to 16; the
# rank-(n_no a_C) terms run as dense per-centre GEMMs over the flat AO rows of L (no per-atom padding):
#   HL, PsiL [centre, AO row of L, a * ACP + c]   (H / Psi of every atom of L, written by _fwd_h).
JB = 32

if triton is not None:
    from scripts.triton_jit_stable import jit as _jit
    _JB = tl.constexpr(JB)
    # the plan's integer arrays and their per-group slices sit at geometry-dependent offsets of one buffer: not
    # specialized on alignment (scalar / gathered loads), so an MD step never meets a new specialization key
    _TABLES = ("prog", "prog_c", "l_fit", "l_ao", "l_ptr", "c_slot", "p_ptr", "ptab", "e_start", "e_count", "c_idx",
               "l_aorow", "cent", "c_nao", "c_aoptr", "fold_rows", "row_entry")

    @triton.jit
    def _fit_cols(base, R: tl.constexpr, OFF: tl.constexpr, NAO: tl.constexpr, NNO: tl.constexpr,
                  NNOP: tl.constexpr, W: tl.constexpr, J0, JW: tl.constexpr):
        """[NNOP, 16, JW]: entries (mu, a, OFF + J0 + j) of a fit row [NAO, NNO, R] at ``base`` (zero padded beyond
        NAO / NNO / W)."""
        a = tl.arange(0, NNOP)[:, None, None]
        mu = tl.arange(0, 16)[None, :, None]
        j = J0 + tl.arange(0, JW)[None, None, :]
        return tl.load(base + mu * (NNO * R) + a * R + OFF + j, mask=(a < NNO) & (mu < NAO) & (j < W), other=0.0)

    @triton.jit
    def _fit_cols_t(base, R: tl.constexpr, OFF: tl.constexpr, NAO: tl.constexpr, NNO: tl.constexpr,
                    NNOP: tl.constexpr, W: tl.constexpr, J0, JW: tl.constexpr):
        """[JW, NNOP * 16]: the transposed _fit_cols slab (rows j, columns a * 16 + mu)."""
        j = J0 + tl.arange(0, JW)[:, None]
        r = tl.arange(0, NNOP * 16)[None, :]
        a = r // 16
        mu = r % 16
        return tl.load(base + mu * (NNO * R) + a * R + OFF + j, mask=(a < NNO) & (mu < NAO) & (j < W), other=0.0)

    @triton.jit
    def _add_fit_cols(base, val, R: tl.constexpr, OFF: tl.constexpr, NAO: tl.constexpr, NNO: tl.constexpr,
                      NNOP: tl.constexpr, W: tl.constexpr, J0, JW: tl.constexpr):
        """fit row [mu, a, OFF + J0 + j] += val [NNOP, 16, JW] (one program per row and slab: no atomics)."""
        a = tl.arange(0, NNOP)[:, None, None]
        mu = tl.arange(0, 16)[None, :, None]
        j = J0 + tl.arange(0, JW)[None, None, :]
        ptr = base + mu * (NNO * R) + a * R + OFF + j
        m = (a < NNO) & (mu < NAO) & (j < W)
        tl.store(ptr, tl.load(ptr, mask=m, other=0.0) + val, mask=m)

    @triton.jit
    def _pair_block(pool, selfb, code, AX: tl.constexpr, AY: tl.constexpr, P0, PW: tl.constexpr, Q0,
                    QW: tl.constexpr):
        """V[P0 + p, Q0 + q] (p < PW, q < QW; rows aux(X), columns aux(Y)) of an oriented pair: code = 2 row + t (t:
        the pool row holds V_YX), code < 0: the one-centre block ``selfb`` (X = Y)."""
        p = P0 + tl.arange(0, PW)[:, None]
        q = Q0 + tl.arange(0, QW)[None, :]
        ok = code >= 0
        t = tl.where(ok, code & 1, 0)
        row = tl.where(ok, code >> 1, 0).to(tl.int64)
        base = tl.where(ok, pool + row * (AX * AY), selfb)
        sp = tl.where(t == 1, 1, AY)
        sq = tl.where(t == 1, AX, 1)
        return tl.load(base + p * sp + q * sq, mask=(p < AX) & (q < AY), other=0.0)

    @triton.jit
    def _add_pair(pool, code, val, AX: tl.constexpr, AY: tl.constexpr, P0, PW: tl.constexpr, Q0,
                  QW: tl.constexpr):
        """pool gradient: V[P0 + p, Q0 + q] += val [PW, QW] at the oriented pair's stored position (FP32 atomics)."""
        p = P0 + tl.arange(0, PW)[:, None]
        q = Q0 + tl.arange(0, QW)[None, :]
        t = code & 1
        row = (code >> 1).to(tl.int64)
        off = tl.where(t == 1, q * AX + p, p * AY + q)
        tl.atomic_add(pool + row * (AX * AY) + off, val, mask=(p < AX) & (q < AY), sem="relaxed")

    @triton.jit
    def _self_block(selfb, A: tl.constexpr, P0, PW: tl.constexpr, Q0, QW: tl.constexpr):
        p = P0 + tl.arange(0, PW)[:, None]
        q = Q0 + tl.arange(0, QW)[None, :]
        return tl.load(selfb + p * A + q, mask=(p < A) & (q < A), other=0.0)

    @triton.jit
    def _row_info(prog, prog_c, l_fit, l_ptr, c_slot, pid):
        k = tl.load(prog + pid)
        c = tl.load(prog_c + pid)
        l0 = tl.load(l_ptr + c)
        n = tl.load(l_ptr + c + 1) - l0
        return k, c, l0, n, k - l0, tl.load(c_slot + c), tl.load(l_fit + k)

    @triton.jit
    def _lbase(buf, c_idx, l_aorow, c, k, RP, KW: tl.constexpr):
        """First row of the atom of L entry k in a per-centre [RP, KW] matrix (scalar pointer)."""
        return buf + (tl.load(c_idx + c).to(tl.int64) * RP + tl.load(l_aorow + k)) * KW

    @triton.jit
    def _loffs(c0, NNOP: tl.constexpr, ACP: tl.constexpr):
        """[NNOP, 16, JB] int32 offsets mu * KW + a * ACP + c0 + j of an atom's slab in a per-centre L matrix."""
        a = tl.arange(0, NNOP)[:, None, None]
        mu = tl.arange(0, 16)[None, :, None]
        j = c0 + tl.arange(0, _JB)[None, None, :]
        return mu * (NNOP * ACP) + a * ACP + j

    @triton.jit
    def _lmask(NNO: tl.constexpr, NNOP: tl.constexpr, NAO: tl.constexpr):
        return (tl.arange(0, NNOP)[:, None, None] < NNO) & (tl.arange(0, 16)[None, :, None] < NAO)

    @_jit(tables=_TABLES)
    def _fwd_h(fit_a, self_row, pool_ac, self_a, self_c, hl, psil, prog, prog_c, l_fit, l_ptr, c_slot, p_ptr, ptab,
               c_idx, l_aorow, RP, NCH: tl.constexpr, NNO: tl.constexpr, NNOP: tl.constexpr, NAOA: tl.constexpr,
               AA: tl.constexpr, AAP: tl.constexpr, AC: tl.constexpr, ACP: tl.constexpr):
        """H_A[:, slab] = FA_A V_AC[:, slab] + 1/2 Psi_A V_CC[:, slab] of one (centre, atom) row, written with
        Psi_A[:, slab] to the centre's HL / PsiL rows of A."""
        pid = tl.program_id(0)
        row_id = pid // NCH
        c0 = (pid % NCH) * _JB
        k, c, l0, n, sa, sc, fr = _row_info(prog, prog_c, l_fit, l_ptr, c_slot, row_id)
        RA: tl.constexpr = AA + AC
        base = tl.where(fr >= 0, fit_a + fr * (NAOA * NNO * RA), self_row)
        code = tl.load(ptab + tl.load(p_ptr + c) + sa * n + sc)
        h = tl.zeros((NNOP * 16, _JB), dtype=tl.float32)
        for p0 in tl.static_range(0, AAP, _JB):
            fa = tl.reshape(_fit_cols(base, RA, 0, NAOA, NNO, NNOP, AA, p0, _JB), [NNOP * 16, _JB])
            h += tl.dot(fa, _pair_block(pool_ac, self_a, code, AA, AC, p0, _JB, c0, _JB), input_precision="ieee")
        for q0 in tl.static_range(0, ACP, _JB):
            psi = tl.reshape(_fit_cols(base, RA, AA, NAOA, NNO, NNOP, AC, q0, _JB), [NNOP * 16, _JB])
            h += 0.5 * tl.dot(psi, _self_block(self_c, AC, q0, _JB, c0, _JB), input_precision="ieee")
        KW: tl.constexpr = NNOP * ACP
        m3 = _lmask(NNO, NNOP, NAOA)
        offs = _loffs(c0, NNOP, ACP)
        tl.store(_lbase(hl, c_idx, l_aorow, c, k, RP, KW) + offs, tl.reshape(h, [NNOP, 16, _JB]), mask=m3)
        tl.store(_lbase(psil, c_idx, l_aorow, c, k, RP, KW) + offs,
                 _fit_cols(base, RA, AA, NAOA, NNO, NNOP, AC, c0, _JB), mask=m3)

    @_jit(tables=_TABLES)
    def _fwd_rank(hl, psil, kout, NF, cent, c_nao, c_aoptr, fold_rows, row_entry, RP, KW: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """K[fold i, fold j] += X_ij and K[fold j, fold i] += X_ij, X = HL PsiL^T over the AO rows of one centre's L
        (the rank-(n_no a_C) part H Psi^T + Psi H^T of K^C) for i, j on different atoms: FP32 slab dots summed in
        FP64.  The blocks of one atom (Gram-like sums whose FP32 rounding shifts their mean: W64 K0 energy -2.3 uHa
        on the diagonal, -1.1 uHa off it) are _fwd_self's."""
        g = tl.program_id(0)
        ti = tl.program_id(1)
        tj = tl.program_id(2)
        c = tl.load(cent + g)
        nao = tl.load(c_nao + c)
        if (ti * BM < nao) & (tj * BN < nao):
            i = ti * BM + tl.arange(0, BM)
            j = tj * BN + tl.arange(0, BN)
            kk = tl.arange(0, BK)
            cb = g.to(tl.int64) * RP * KW
            hrow = hl + cb + i[:, None] * KW
            prow = psil + cb + j[None, :] * KW
            acc = tl.zeros((BM, BN), dtype=tl.float64)
            for k0 in range(0, KW, BK):
                acc += tl.dot(tl.load(hrow + k0 + kk[None, :]), tl.load(prow + k0 + kk[:, None]),
                              input_precision="ieee").to(tl.float64)
            mi = i < nao
            mj = j < nao
            fp = fold_rows + tl.load(c_aoptr + c)
            fi = tl.load(fp + i, mask=mi, other=0)
            fj = tl.load(fp + j, mask=mj, other=0)
            ep = row_entry + tl.load(c_aoptr + c)
            ei = tl.load(ep + i, mask=mi, other=-1)
            ej = tl.load(ep + j, mask=mj, other=-2)
            m = mi[:, None] & mj[None, :] & (ei[:, None] != ej[None, :])
            tl.atomic_add(kout + fi[:, None] * NF + fj[None, :], acc, mask=m, sem="relaxed")
            tl.atomic_add(kout + fj[None, :] * NF + fi[:, None], acc, mask=m, sem="relaxed")

    @_jit(tables=_TABLES)
    def _fwd_self(hl, psil, kout, NF, prog, prog_c, l_ao, c_idx, l_aorow, RP, KW: tl.constexpr, NAOA: tl.constexpr,
                  MU: tl.constexpr, BK: tl.constexpr):
        """The atom's own block of the rank part, X_AA = H_A Psi_A^T exactly in FP64 (from the FP32 HL / PsiL rows),
        placed with its transpose: K[A, A] += X_AA + X_AA^T."""
        pid = tl.program_id(0)
        k = tl.load(prog + pid)
        c = tl.load(prog_c + pid)
        hb = _lbase(hl, c_idx, l_aorow, c, k, RP, KW)
        pb = _lbase(psil, c_idx, l_aorow, c, k, RP, KW)
        mu = tl.arange(0, MU)
        kk = tl.arange(0, BK)
        mm = mu < NAOA
        x = tl.zeros((MU, MU), dtype=tl.float64)
        for k0 in range(0, KW, BK):
            h = tl.load(hb + mu[:, None] * KW + k0 + kk[None, :], mask=mm[:, None], other=0.0).to(tl.float64)
            q = tl.load(pb + mu[:, None] * KW + k0 + kk[None, :], mask=mm[:, None], other=0.0).to(tl.float64)
            x += tl.sum(h[:, None, :] * q[None, :, :], axis=2)
        ao = tl.load(l_ao + k)
        m = mm[:, None] & mm[None, :]
        tl.atomic_add(kout + (ao + mu[:, None]) * NF + ao + mu[None, :], x, mask=m, sem="relaxed")
        tl.atomic_add(kout + (ao + mu[None, :]) * NF + ao + mu[:, None], x, mask=m, sem="relaxed")

    @_jit(tables=_TABLES)
    def _fwd_pair(fit_a, fit_b, pool_ab, self_a, kout, NF, prog, prog_c, l_fit, l_ao, l_ptr, c_slot, p_ptr, ptab,
                  e_start, e_count, EB, NE, NCH: tl.constexpr, NNO: tl.constexpr, NNOP: tl.constexpr,
                  NAOA: tl.constexpr, AA: tl.constexpr, NAOB: tl.constexpr, AB: tl.constexpr, ABP: tl.constexpr,
                  AC: tl.constexpr):
        """K^C_AB += sum_a FA_A[:, slab] (FA_B V_BA[:, slab])^T (and the transpose at BA) for the atoms B != C of one
        element of L with slot(B) >= slot(A) (A != C; the diagonal halved); one program per (row, slab of aux(A))."""
        pid = tl.program_id(0)
        row_id = pid // NCH
        p0 = (pid % NCH) * _JB
        k, c, l0, n, sa, sc, fr = _row_info(prog, prog_c, l_fit, l_ptr, c_slot, row_id)
        RA: tl.constexpr = AA + AC
        RB: tl.constexpr = AB + AC
        fa = _fit_cols(fit_a + fr * (NAOA * NNO * RA), RA, 0, NAOA, NNO, NNOP, AA, p0, _JB)        # [NNOP, 16, JB]
        ao_a = tl.load(l_ao + k)
        pp = tl.load(p_ptr + c)
        b0 = tl.load(e_start + c * NE + EB)
        b1 = b0 + tl.load(e_count + c * NE + EB)
        mu = tl.arange(0, 16)[:, None]
        nu = tl.arange(0, 16)[None, :]
        m = (mu < NAOA) & (nu < NAOB)
        for kb in range(tl.maximum(b0, k), b1):
            sb = kb - l0
            if sb != sc:
                frb = tl.load(l_fit + kb)
                ao_b = tl.load(l_ao + kb)
                base_b = fit_b + frb * (NAOB * NNO * RB)
                code_ba = tl.load(ptab + pp + sb * n + sa)
                z = tl.zeros((NNOP * 16, _JB), dtype=tl.float32)
                for q0 in tl.static_range(0, ABP, _JB):
                    fb = tl.reshape(_fit_cols(base_b, RB, 0, NAOB, NNO, NNOP, AB, q0, _JB), [NNOP * 16, _JB])
                    z += tl.dot(fb, _pair_block(pool_ab, self_a, code_ba, AB, AA, q0, _JB, p0, _JB),
                                input_precision="ieee")
                acc = tl.sum(tl.dot(fa, tl.permute(tl.reshape(z, [NNOP, 16, _JB]), (0, 2, 1)),
                                    input_precision="ieee"), axis=0)
                acc = tl.where(sb == sa, 0.5, 1.0) * acc
                acc = acc.to(kout.dtype.element_ty)
                tl.atomic_add(kout + (ao_a + mu) * NF + ao_b + nu, acc, mask=m, sem="relaxed")
                tl.atomic_add(kout + (ao_b + nu) * NF + ao_a + mu, acc, mask=m, sem="relaxed")

    @_jit(tables=_TABLES)
    def _bwd_gl(gsym, NF, src, dst, cent, c_nao, c_aoptr, fold_rows, RP, KW: tl.constexpr, BM: tl.constexpr,
                BN: tl.constexpr, BK: tl.constexpr):
        """dst = g_LL src over the AO rows of one centre's L (g_LL: the cotangent at the folded AOs; src: PsiL -> YC,
        HL -> GH)."""
        g = tl.program_id(0)
        ti = tl.program_id(1)
        tj = tl.program_id(2)
        c = tl.load(cent + g)
        nao = tl.load(c_nao + c)
        if ti * BM < nao:
            i = ti * BM + tl.arange(0, BM)
            j = tj * BN + tl.arange(0, BN)
            kk = tl.arange(0, BK)
            fp = fold_rows + tl.load(c_aoptr + c)
            mi = i < nao
            fi = tl.load(fp + i, mask=mi, other=0)
            cb = g.to(tl.int64) * RP * KW
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in range(0, nao, BK):
                mk = (k0 + kk) < nao
                fk = tl.load(fp + k0 + kk, mask=mk, other=0)
                gt = tl.load(gsym + fi[:, None] * NF + fk[None, :], mask=mi[:, None] & mk[None, :], other=0.0)
                acc += tl.dot(gt, tl.load(src + cb + (k0 + kk[:, None]) * KW + j[None, :]), input_precision="ieee")
            tl.store(dst + cb + i[:, None] * KW + j[None, :], acc)

    @_jit(tables=_TABLES)
    def _bwd_fa(fit_a, fit_b, pool_ab, self_a, gsym, NF, dfit_a, prog, prog_c, l_fit, l_ao, l_ptr, c_slot, p_ptr,
                ptab, e_start, e_count, EB, NE, NCH: tl.constexpr, NNO: tl.constexpr, NNOP: tl.constexpr,
                NAOA: tl.constexpr, AA: tl.constexpr, NAOB: tl.constexpr, AB: tl.constexpr, ABP: tl.constexpr,
                AC: tl.constexpr):
        """dFA_A[slab] += 2 sum_{B != C} g_AB (FA_B V_BA[:, slab]) over the atoms B of one element of L (one program
        per (A != C row, 32-wide slab of aux(A)))."""
        pid = tl.program_id(0)
        row_id = pid // NCH
        p0 = (pid % NCH) * _JB
        k, c, l0, n, sa, sc, fr = _row_info(prog, prog_c, l_fit, l_ptr, c_slot, row_id)
        RA: tl.constexpr = AA + AC
        RB: tl.constexpr = AB + AC
        ao_a = tl.load(l_ao + k)
        pp = tl.load(p_ptr + c)
        b0 = tl.load(e_start + c * NE + EB)
        b1 = b0 + tl.load(e_count + c * NE + EB)
        mu = tl.arange(0, 16)[:, None]
        nu = tl.arange(0, 16)[None, :]
        gm = (mu < NAOA) & (nu < NAOB)
        dfa = tl.zeros((NNOP, 16, _JB), dtype=tl.float32)
        for kb in range(b0, b1):
            sb = kb - l0
            if sb != sc:
                frb = tl.load(l_fit + kb)
                ao_b = tl.load(l_ao + kb)
                base_b = fit_b + frb * (NAOB * NNO * RB)
                code_ba = tl.load(ptab + pp + sb * n + sa)
                z = tl.zeros((NNOP * 16, _JB), dtype=tl.float32)
                for q0 in tl.static_range(0, ABP, _JB):
                    fb = tl.reshape(_fit_cols(base_b, RB, 0, NAOB, NNO, NNOP, AB, q0, _JB), [NNOP * 16, _JB])
                    z += tl.dot(fb, _pair_block(pool_ab, self_a, code_ba, AB, AA, q0, _JB, p0, _JB),
                                input_precision="ieee")
                g = tl.load(gsym + (ao_a + mu) * NF + ao_b + nu, mask=gm, other=0.0)
                g3 = tl.broadcast_to(g[None, :, :], (NNOP, 16, 16))
                dfa += tl.dot(g3, tl.reshape(z, [NNOP, 16, _JB]), input_precision="ieee")
        _add_fit_cols(dfit_a + fr * (NAOA * NNO * RA), 2.0 * dfa, RA, 0, NAOA, NNO, NNOP, AA, p0, _JB)

    @_jit(tables=_TABLES)
    def _bwd_dm(fit_a, fit_b, gsym, NF, dpool_ab, prog, prog_c, l_fit, l_ao, l_ptr, c_slot, p_ptr, ptab, e_start,
                e_count, EB, NE, NNO: tl.constexpr, NNOP: tl.constexpr, NAOA: tl.constexpr, AA: tl.constexpr,
                AAP: tl.constexpr, NAOB: tl.constexpr, AB: tl.constexpr, ABP: tl.constexpr, AC: tl.constexpr):
        """dpool{A,B} += 2 FA_A^T g_AB FA_B for the atoms B != C of one element of L after A (slot(B) > slot(A))."""
        pid = tl.program_id(0)
        k, c, l0, n, sa, sc, fr = _row_info(prog, prog_c, l_fit, l_ptr, c_slot, pid)
        RA: tl.constexpr = AA + AC
        RB: tl.constexpr = AB + AC
        base = fit_a + fr * (NAOA * NNO * RA)
        ao_a = tl.load(l_ao + k)
        pp = tl.load(p_ptr + c) + sa * n
        b0 = tl.load(e_start + c * NE + EB)
        b1 = b0 + tl.load(e_count + c * NE + EB)
        mu = tl.arange(0, 16)[:, None]
        nu = tl.arange(0, 16)[None, :]
        gm = (mu < NAOA) & (nu < NAOB)
        for kb in range(tl.maximum(b0, k + 1), b1):
            sb = kb - l0
            if sb != sc:
                frb = tl.load(l_fit + kb)
                ao_b = tl.load(l_ao + kb)
                base_b = fit_b + frb * (NAOB * NNO * RB)
                code = tl.load(ptab + pp + sb)
                g = tl.load(gsym + (ao_a + mu) * NF + ao_b + nu, mask=gm, other=0.0)
                g3 = tl.broadcast_to(g[None, :, :], (NNOP, 16, 16))
                for q0 in tl.static_range(0, ABP, _JB):
                    fb = _fit_cols(base_b, RB, 0, NAOB, NNO, NNOP, AB, q0, _JB)
                    y = tl.reshape(tl.dot(g3, fb, input_precision="ieee"), [NNOP * 16, _JB])
                    for p0 in tl.static_range(0, AAP, _JB):
                        fat = _fit_cols_t(base, RA, 0, NAOA, NNO, NNOP, AA, p0, _JB)
                        _add_pair(dpool_ab, code, 2.0 * tl.dot(fat, y, input_precision="ieee"), AA, AB, p0, _JB, q0,
                                  _JB)

    @_jit(tables=_TABLES)
    def _bwd_post(fit_a, pool_ac, self_c, ycl, ghl, dfit_a, dpool_ac, prog, prog_c, l_fit, l_ptr, c_slot, p_ptr,
                  ptab, c_idx, l_aorow, RP, NCHC: tl.constexpr, NCHA: tl.constexpr, NNO: tl.constexpr,
                  NNOP: tl.constexpr, NAOA: tl.constexpr, AA: tl.constexpr, AC: tl.constexpr, ACP: tl.constexpr):
        """The aux(C) column of one (centre, A != C) row, one program per (row, slab): slab < NCHC: dPsi_A[slab] =
        2 [GH_A + 1/2 YC_A V_CC][slab]; else (aux(A) slab p): dFA_A[p] += 2 YC_A V_CA[:, p], dpool{A,C}[p, :] +=
        2 FA_A[:, p]^T YC_A."""
        pid = tl.program_id(0)
        row_id = pid // (NCHC + NCHA)
        slab = pid % (NCHC + NCHA)
        k, c, l0, n, sa, sc, fr = _row_info(prog, prog_c, l_fit, l_ptr, c_slot, row_id)
        RA: tl.constexpr = AA + AC
        KW: tl.constexpr = NNOP * ACP
        drow = dfit_a + fr * (NAOA * NNO * RA)
        m3 = _lmask(NNO, NNOP, NAOA)
        ybase = _lbase(ycl, c_idx, l_aorow, c, k, RP, KW)
        if slab < NCHC:
            c0 = slab * _JB
            acc = tl.reshape(tl.load(_lbase(ghl, c_idx, l_aorow, c, k, RP, KW) + _loffs(c0, NNOP, ACP), mask=m3,
                                     other=0.0), [NNOP * 16, _JB])
            for c1 in tl.static_range(0, ACP, _JB):
                yc = tl.reshape(tl.load(ybase + _loffs(c1, NNOP, ACP), mask=m3, other=0.0), [NNOP * 16, _JB])
                acc += 0.5 * tl.dot(yc, _self_block(self_c, AC, c1, _JB, c0, _JB), input_precision="ieee")
            _add_fit_cols(drow, 2.0 * tl.reshape(acc, [NNOP, 16, _JB]), RA, AA, NAOA, NNO, NNOP, AC, c0, _JB)
        else:
            p0 = (slab - NCHC) * _JB
            pp = tl.load(p_ptr + c)
            code_ca = tl.load(ptab + pp + sc * n + sa)
            code_ac = tl.load(ptab + pp + sa * n + sc)
            fat = _fit_cols_t(fit_a + fr * (NAOA * NNO * RA), RA, 0, NAOA, NNO, NNOP, AA, p0, _JB)
            acc = tl.zeros((NNOP * 16, _JB), dtype=tl.float32)
            for c1 in tl.static_range(0, ACP, _JB):
                yc = tl.reshape(tl.load(ybase + _loffs(c1, NNOP, ACP), mask=m3, other=0.0), [NNOP * 16, _JB])
                acc += tl.dot(yc, _pair_block(pool_ac, self_c, code_ca, AC, AA, c1, _JB, p0, _JB),
                              input_precision="ieee")
                _add_pair(dpool_ac, code_ac, 2.0 * tl.dot(fat, yc, input_precision="ieee"), AA, AC, p0, _JB, c1, _JB)
            _add_fit_cols(drow, 2.0 * tl.reshape(acc, [NNOP, 16, _JB]), RA, 0, NAOA, NNO, NNOP, AA, p0, _JB)


# ---------------------------------------------------------------------------------------------------------- launches
BM_RANK = BN_RANK = 64


class _Context:
    """Per-evaluation launch context: element sizes, the fit / pool / one-centre tensors (dummies for absent keys)."""

    def __init__(self, engine, sup, fits, pool, self_blocks):
        self.engine, self.f = engine, sup._fused
        self.groups, self.cgroups = sup._fused_groups, sup._fused_cgroups
        self.present = engine.present
        self.rank = {s: engine.rt.order[s] for s in self.present}
        self.dummy = torch.zeros(1, dtype=torch.float32, device=engine.device)
        self.fits, self.pool = fits, pool
        self.self_blocks = {s: v[0].contiguous() for s, v in self_blocks.items()}
        self.el = {s: engine.rt.element(s) for s in self.present}
        for s in self.present:
            if self.el[s].n_ao > ROWS:
                raise ValueError(f"fused K0: {s} has {self.el[s].n_ao} AOs (> {ROWS})")
        self.self_rows = engine._fused_self_rows()

    def fit(self, sa, sc):
        return self.fits.get((sa, sc), self.dummy)

    def pool_of(self, sx, sy, pool=None):
        key = (sx, sy) if self.rank[sx] <= self.rank[sy] else (sy, sx)
        return (self.pool if pool is None else pool).get(key, self.dummy)

    def sizes(self, s):
        e = self.el[s]
        return e.n_ao, e.n_aux, _p2(e.n_aux)

    def centre(self, ic):
        sc = self.present[ic]
        n_no = self.el[sc].n_no
        return sc, n_no, max(1, 1 << (n_no - 1).bit_length())

    def lmatrices(self, device):
        """Zeroed HL / PsiL per centre element ([centres, RP, NNOP * ACP])."""
        out = {}
        for ic, _, count, rp in self.cgroups:
            sc, n_no, nnop = self.centre(ic)
            acp = self.sizes(sc)[2]
            out[ic] = (torch.zeros(count, rp, nnop * acp, dtype=torch.float32, device=device),
                       torch.zeros(count, rp, nnop * acp, dtype=torch.float32, device=device))
        return out

    def fill_h(self, lmat):
        """H and Psi of every (centre, atom) row into HL / PsiL (_fwd_h)."""
        f = self.f
        rp = {ic: r for ic, _, _, r in self.cgroups}
        for ic, ia, s0, s1, _, _ in self.groups:
            if s1 <= s0:
                continue
            sc, n_no, nnop = self.centre(ic)
            sa = self.present[ia]
            nao_a, aa, aap = self.sizes(sa)
            _, ac, acp = self.sizes(sc)
            nch = acp // JB
            hl, psil = lmat[ic]
            _fwd_h[((s1 - s0) * nch,)](self.fit(sa, sc), self.self_rows[sc], self.pool_of(sa, sc),
                                       self.self_blocks[sa], self.self_blocks[sc], hl, psil, f["prog"][s0:s1],
                                       f["prog_c"][s0:s1], f["l_fit"], f["l_ptr"], f["c_slot"], f["p_ptr"],
                                       f["ptab"], f["c_idx"], f["l_aorow"], rp[ic], NCH=nch, NNO=n_no, NNOP=nnop,
                                       NAOA=nao_a, AA=aa, AAP=aap, AC=ac, ACP=acp, num_warps=4, num_stages=1)


def forward(engine, sup, fits, pool, self_blocks, k, parts=("rank", "pair")):
    """K += sum_C K^C of one super-block (``k``: [n_fold, n_fold] FP64 accumulator (or FP32), contiguous); ``parts``
    (validation): the rank term ("rank": H Psi^T + Psi H^T) and / or the pair term ("pair": FA V FA^T)."""
    cx = _Context(engine, sup, fits, pool, self_blocks)
    f, n_el = cx.f, len(cx.present)
    nf = int(k.shape[-1])
    lmat = cx.lmatrices(k.device)
    cx.fill_h(lmat)
    rps = {ic: rp for ic, _, _, rp in cx.cgroups}
    for ic, start, count, rp in (cx.cgroups if "rank" in parts else ()):
        sc, n_no, nnop = cx.centre(ic)
        kw = nnop * cx.sizes(sc)[2]
        hl, psil = lmat[ic]
        _fwd_rank[(count, rp // BM_RANK, rp // BN_RANK)](hl, psil, k, nf, f["cent"][start:start + count], f["c_nao"],
                                                       f["c_aoptr"], f["fold_rows"], f["row_entry"], rp, KW=kw,
                                                       BM=BM_RANK, BN=BN_RANK, BK=JB, num_warps=4, num_stages=1)
    for ic, ia, s0, s1, _, _ in (cx.groups if "rank" in parts else ()):
        if s1 <= s0:
            continue
        sc, n_no, nnop = cx.centre(ic)
        kw = nnop * cx.sizes(sc)[2]
        hl, psil = lmat[ic]
        nao_self = cx.sizes(cx.present[ia])[0]
        _fwd_self[(s1 - s0,)](hl, psil, k, nf, f["prog"][s0:s1], f["prog_c"][s0:s1], f["l_ao"], f["c_idx"],
                              f["l_aorow"], rps[ic], KW=kw, NAOA=nao_self, MU=max(4, 1 << (nao_self - 1).bit_length()),
                              BK=8, num_warps=4, num_stages=1)
    del lmat
    for ic, ia, _, _, s0, s1 in (cx.groups if "pair" in parts else ()):
        if s1 <= s0:
            continue
        sc, n_no, nnop = cx.centre(ic)
        sa = cx.present[ia]
        nao_a, aa, aap = cx.sizes(sa)
        ac = cx.sizes(sc)[1]
        nch = aap // JB
        for ib, sb in enumerate(cx.present):
            nao_b, ab, abp = cx.sizes(sb)
            _fwd_pair[((s1 - s0) * nch,)](cx.fit(sa, sc), cx.fit(sb, sc), cx.pool_of(sa, sb), cx.self_blocks[sa], k,
                                          nf, f["prog"][s0:s1], f["prog_c"][s0:s1], f["l_fit"], f["l_ao"],
                                          f["l_ptr"], f["c_slot"], f["p_ptr"], f["ptab"], f["e_start"],
                                          f["e_count"], ib, n_el, NCH=nch, NNO=n_no, NNOP=nnop, NAOA=nao_a, AA=aa,
                                          NAOB=nao_b, AB=ab, ABP=abp, AC=ac, num_warps=4, num_stages=1)
    return k


def adjoint(engine, sup, fits, pool, self_blocks, gsym):
    """(dfits, dpool) of one super-block for the symmetric cotangent ``gsym`` ([n_fold, n_fold] FP32)."""
    cx = _Context(engine, sup, fits, pool, self_blocks)
    f, n_el = cx.f, len(cx.present)
    nf = int(gsym.shape[-1])
    dfits = {key: torch.zeros_like(v) for key, v in fits.items()}
    dpool = {key: torch.zeros_like(v) for key, v in pool.items()}
    lmat = cx.lmatrices(gsym.device)
    cx.fill_h(lmat)
    gmat = {}
    for ic, start, count, rp in cx.cgroups:
        sc, n_no, nnop = cx.centre(ic)
        kw = nnop * cx.sizes(sc)[2]
        hl, psil = lmat[ic]
        ycl, ghl = torch.empty_like(hl), torch.empty_like(hl)
        bn = min(BN_RANK, kw)
        for src, dst in ((psil, ycl), (hl, ghl)):
            _bwd_gl[(count, rp // BM_RANK, kw // bn)](gsym, nf, src, dst, f["cent"][start:start + count], f["c_nao"],
                                                     f["c_aoptr"], f["fold_rows"], rp, KW=kw, BM=BM_RANK, BN=bn,
                                                     BK=JB, num_warps=4, num_stages=1)
        gmat[ic] = (ycl, ghl)
    del lmat
    rp = {ic: r for ic, _, _, r in cx.cgroups}
    for ic, ia, _, _, s0, s1 in cx.groups:
        if s1 <= s0:
            continue
        sc, n_no, nnop = cx.centre(ic)
        sa = cx.present[ia]
        nao_a, aa, aap = cx.sizes(sa)
        _, ac, acp = cx.sizes(sc)
        prog, prog_c = f["prog"][s0:s1], f["prog_c"][s0:s1]
        rows = s1 - s0
        dfit = dfits[(sa, sc)]
        nch_a = aap // JB
        common = (prog, prog_c, f["l_fit"], f["l_ao"], f["l_ptr"], f["c_slot"], f["p_ptr"], f["ptab"], f["e_start"],
                  f["e_count"])
        for ib, sb in enumerate(cx.present):
            nao_b, ab, abp = cx.sizes(sb)
            _bwd_fa[(rows * nch_a,)](cx.fit(sa, sc), cx.fit(sb, sc), cx.pool_of(sa, sb), cx.self_blocks[sa], gsym, nf,
                                     dfit, *common, ib, n_el, NCH=nch_a, NNO=n_no, NNOP=nnop, NAOA=nao_a, AA=aa,
                                     NAOB=nao_b, AB=ab, ABP=abp, AC=ac, num_warps=4, num_stages=1)
            _bwd_dm[(rows,)](cx.fit(sa, sc), cx.fit(sb, sc), gsym, nf, cx.pool_of(sa, sb, dpool), *common, ib, n_el,
                             NNO=n_no, NNOP=nnop, NAOA=nao_a, AA=aa, AAP=aap, NAOB=nao_b, AB=ab, ABP=abp, AC=ac,
                             num_warps=8 if n_no > 1 else 4, num_stages=1)
        ycl, ghl = gmat[ic]
        nch_c = acp // JB
        _bwd_post[(rows * (nch_c + nch_a),)](cx.fit(sa, sc), cx.pool_of(sa, sc), cx.self_blocks[sc], ycl, ghl, dfit,
                                             cx.pool_of(sa, sc, dpool), prog, prog_c, f["l_fit"], f["l_ptr"],
                                             f["c_slot"], f["p_ptr"], f["ptab"], f["c_idx"], f["l_aorow"], rp[ic],
                                             NCHC=nch_c, NCHA=nch_a, NNO=n_no, NNOP=nnop, NAOA=nao_a, AA=aa, AC=ac,
                                             ACP=acp, num_warps=4, num_stages=1)
    return dfits, dpool
