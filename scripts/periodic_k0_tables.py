#!/usr/bin/env python3
"""Fused evaluation of the pair-RI K0 fit and metric tables and their pull-back (scripts/periodic_pair_ri_k0, fused
engine with ``fused_tables``).

The eager evaluator (model/hybrid/pair_ri_exchange.py: _fit_chunk / _metric_chunk) interpolates the
canonical (pair-frame) block of every pair from its spline table, scatters the nonzero entries into a dense block
and rotates each index by the pair's real-spherical Wigner matrices, per l-group (bmm, cat, movedim), in 2048-pair
chunks; with the graph kept for the force, the pull-back is several thousand small launches (RTX 5090 W64: tables
22 ms, their pull-back ~70 ms, ~8.8k launches).  Here one autograd function evaluates every table of a super-block
from the distances r and the concatenated Wigner rows of the plan's pairs, driven by the canonical nonzeros:

  out[o] = sum_{e in block(o)} C_e(r) prod_d W_{l_d}[a_{e,d}, m_{o,d}]          (d: the 2 or 3 rotated indices)

with block(o) the nonzeros sharing o's shells (the same sum as the eager rotations: W_l acts on each shell's m), and
the backward

  dC_e = sum_{o in block(e)} dOut[o] prod_d W[a_{e,d}, m_{o,d}],   dr = sum_e dC_e dC_e/dr,
  dW_l[a, m'] = sum over the terms with a_{e,d} = a, m_{o,d} = m' of dOut[o] C_e prod_{d' != d} W[...].

Kernels per table: _eval (spline / taper / range weights -> C [rows, nnz]), _rotate (forward), _dc (dC and dr, one
atomic per program and pair), _dw (dW over chunked term lists, one atomic per chunk).  The index structures of each
table are built once per process.  FP32 throughout (the eager path's arithmetic in another summation order).
"""
from __future__ import annotations

import numpy as np
import torch

try:
    import triton
    import triton.language as tl
except ImportError:            # pragma: no cover
    triton = None

__all__ = ["wigner_rows", "tables"]

BLOCK = 128          # outputs / nonzeros / work items per program
CHUNK = 32           # terms per dW work item


def _woff(l):
    """Offset of W_l in the concatenated Wigner row [1, W_1 (9), W_2 (25), ...] (column 0: W_0 = 1)."""
    return sum((2 * k + 1) ** 2 for k in range(l))


def wigner_rows(wigner, lmax):
    """[N, 1 + sum_{l=1..lmax} (2l+1)^2]: the constant W_0 = 1 and every W_l of each pair, row-major."""
    n = next(iter(wigner.values())).shape[0]
    first = next(iter(wigner.values()))
    parts = [first.new_ones(n, 1)] + [wigner[l].reshape(n, -1) for l in range(1, lmax + 1)]
    return torch.cat(parts, dim=1)


# ---------------------------------------------------------------------------------------------------------- structure
def _shell_tables(groups):
    """Per index of a dimension: l, m within its shell, shell id (a contiguous-l group list [(l, offset, count)])."""
    l_of, m_of, s_of = [], [], []
    shell = 0
    for l, _, count in groups:
        for _ in range(count):
            for m in range(2 * l + 1):
                l_of.append(l)
                m_of.append(m)
                s_of.append(shell)
            shell += 1
    return np.array(l_of, np.int64), np.array(m_of, np.int64), np.array(s_of, np.int64)


class _Structure:
    """Index lists of one table (2 or 3 rotated dimensions) on the device, in one int32 buffer."""

    def __init__(self, dims, shape, index, device):
        nd = len(dims)
        if nd not in (2, 3):
            raise ValueError("2 or 3 rotated dimensions")
        tabs = [_shell_tables(g) for g in dims]
        shape = tuple(int(s) for s in shape)
        if tuple(len(t[0]) for t in tabs) != shape:
            raise ValueError("shell tables do not match the table shape")
        index = np.asarray(index, dtype=np.int64)
        nnz, size = len(index), int(np.prod(shape))
        if size >= 1 << 14 or nnz >= 1 << 14 or max(max(t[0]) for t in tabs) > 8:
            raise ValueError("table too large for the packed index lists")
        ec = np.array(np.unravel_index(index, shape))                   # [nd, nnz]
        oc = np.array(np.unravel_index(np.arange(size), shape))          # [nd, size]
        el = np.array([tabs[d][0][ec[d]] for d in range(nd)])
        ea = np.array([tabs[d][1][ec[d]] for d in range(nd)])
        ol = np.array([tabs[d][0][oc[d]] for d in range(nd)])
        om = np.array([tabs[d][1][oc[d]] for d in range(nd)])
        nshell = [int(t[2].max()) + 1 for t in tabs]
        eb = np.ravel_multi_index(tuple(tabs[d][2][ec[d]] for d in range(nd)), nshell)
        ob = np.ravel_multi_index(tuple(tabs[d][2][oc[d]] for d in range(nd)), nshell)
        nblock = int(np.prod(nshell))
        woff = np.array([_woff(l) for l in range(9)], np.int64)
        pad = lambda a, fill=0: np.concatenate([a, np.full((3 - nd,) + a.shape[1:], fill, a.dtype)])  # noqa: E731
        el, ea, ol, om = pad(el), pad(ea), pad(ol), pad(om)
        ebase = woff[el] + ea * (2 * el + 1)                                       # W index = ebase + m_o
        obase = woff[ol] + om                                                      # W index = obase + a_e * ostride
        ostride = 2 * ol + 1
        if nd == 2:
            ebase[2] = 0
            obase[2], ostride[2] = 0, 0
        # forward: per output its block's nonzeros (packed e | a0 << 14 | a1 << 18 | a2 << 22)
        e_order = np.argsort(eb, kind="stable")
        e_cnt = np.bincount(eb, minlength=nblock)
        e_ptr = np.concatenate([[0], np.cumsum(e_cnt)])
        flist = (e_order | (ea[0][e_order] << 14) | (ea[1][e_order] << 18) | (ea[2][e_order] << 22))
        ocnt = e_cnt[ob]
        operm = np.argsort(-ocnt, kind="stable")                                    # tiles of equal work
        o_tmax = ocnt[operm][::BLOCK]
        opack = np.stack([operm, e_ptr[ob][operm], ocnt[operm]]
                         + [(obase[d][operm] << 4) | ostride[d][operm] for d in range(3)], 1)       # [size, 6]
        # dC: per nonzero its block's outputs (packed o | m0 << 14 | m1 << 18 | m2 << 22)
        o_order = np.argsort(ob, kind="stable")
        b_cnt = np.bincount(ob, minlength=nblock)
        b_ptr = np.concatenate([[0], np.cumsum(b_cnt)])
        clist = (o_order | (om[0][o_order] << 14) | (om[1][o_order] << 18) | (om[2][o_order] << 22))
        ecnt = b_cnt[eb]
        eperm = np.argsort(-ecnt, kind="stable")
        e_tmax = ecnt[eperm][::BLOCK]
        epack = np.stack([eperm, b_ptr[eb][eperm], ecnt[eperm]] + [ebase[d][eperm] for d in range(3)], 1)
        # dW: every forward term (o, e) once per rotated dimension d with l > 0, grouped by target W index into work
        # items of <= CHUNK terms (o | e << 14), stored per tile of BLOCK items as [CHUNK, BLOCK] (coalesced across
        # the lanes); items ordered chunk-major so that the lanes of a tile add into different targets.  The W
        # indices of the other dimensions come from the per-nonzero bases (ebase3: 8 bits per dimension) and the
        # per-output m (om3: 4 bits per dimension)
        oo = np.repeat(np.arange(size), ocnt)
        ee = e_order[np.concatenate([np.arange(e_ptr[b], e_ptr[b + 1]) for b in ob])] if size else oo
        rows_ = []
        for d in range(nd):
            keep = ol[d][oo] > 0
            o_, e_ = oo[keep], ee[keep]
            rows_.append(np.stack([ebase[d][e_] + om[d][o_], np.full(len(o_), d), o_ | (e_ << 14)], 1))
        terms = np.concatenate(rows_) if rows_ else np.zeros((0, 3), np.int64)
        terms = terms[np.lexsort((terms[:, 1], terms[:, 0]))]                  # by target (then dimension)
        key_ = terms[:, 0] * 4 + terms[:, 1]
        starts = np.nonzero(np.r_[True, key_[1:] != key_[:-1]])[0] if len(terms) else np.zeros(0, np.int64)
        ends = np.r_[starts[1:], len(terms)]
        chunk_of = np.concatenate([np.arange(e_ - s_) // CHUNK for s_, e_ in zip(starts, ends)]) if len(terms) \
            else np.zeros(0, np.int64)
        group_of = np.repeat(np.arange(len(starts)), ends - starts)
        item_key = chunk_of * (len(starts) + 1) + group_of                     # chunk-major, then target
        uniq, item_of, item_cnt = np.unique(item_key, return_inverse=True, return_counts=True)
        n_items = len(uniq)
        first = np.r_[0, np.cumsum(item_cnt)][:-1]
        order = np.argsort(item_of, kind="stable")
        slot = np.empty(len(terms), np.int64)
        slot[order] = np.arange(len(terms)) - np.repeat(first, item_cnt)
        n_tiles = -(-n_items // BLOCK)
        tterms = np.zeros(max(1, n_tiles) * CHUNK * BLOCK, np.int64)
        tterms[(item_of // BLOCK) * CHUNK * BLOCK + slot * BLOCK + item_of % BLOCK] = terms[:, 2]
        item_first = np.zeros(n_items, np.int64)
        item_first[item_of] = np.arange(len(terms))                              # any term of the item
        items = np.stack([terms[item_first, 0], item_cnt, terms[item_first, 1]], 1)
        ebase3 = ebase[0] | (ebase[1] << 8) | (ebase[2] << 16)
        om3 = om[0] | (om[1] << 4) | (om[2] << 8)
        self.nd, self.shape, self.size, self.nnz = nd, shape, size, nnz
        self.n_items, self.terms = n_items, int(ocnt.sum())
        parts = dict(index=index, flist=flist, opack=opack.reshape(-1), o_tmax=o_tmax, clist=clist,
                     epack=epack.reshape(-1), e_tmax=e_tmax, tterms=tterms, items=items.reshape(-1), ebase3=ebase3,
                     om3=om3)
        spans, size_, buf = {}, 0, []
        for k, a in parts.items():
            a = np.asarray(a, np.int64)
            if a.size and (a.max() >= 2 ** 31 or a.min() < 0):
                raise ValueError("index overflow")
            spans[k] = (size_, size_ + a.size)
            buf.append(a)
            size_ += a.size
        dev = torch.as_tensor(np.concatenate(buf).astype(np.int32), device=device)
        for k, (a, b) in spans.items():
            setattr(self, k, dev[a:b])


_STRUCTURES = {}


def structure(engine, kind, key):
    """The cached index lists of a fit ("fit", (A, C)) or metric ("metric", (X, Y)) table."""
    cache_key = (kind, key, str(engine.device), id(engine.tables))
    s = _STRUCTURES.get(cache_key)
    if s is None:
        if kind == "fit":
            ea, ec = engine.rt.element(key[0]), engine.rt.element(key[1])
            t = engine.rt.fit(*key)
            aux = list(ea.aux_groups) + [(l, o + ea.n_aux, n) for l, o, n in ec.aux_groups]
            dims = [ea.ao_groups, ec.no_groups, aux]
        else:
            ex, ey = engine.rt.element(key[0]), engine.rt.element(key[1])
            t = engine.rt.metric(*key)
            dims = [ex.aux_groups, ey.aux_groups]
        s = _Structure(dims, t.shape, t.index.cpu().numpy(), engine.device)
        if not torch.equal(s.index.long(), t.index.long()):
            raise RuntimeError("table index changed")
        _STRUCTURES[cache_key] = s
    return s


# ---------------------------------------------------------------------------------------------------------- kernels
if triton is not None:
    from scripts.triton_jit_stable import jit as _jit     # rows: slices of the plan buffer (any alignment)

    @triton.jit
    def _spline(coef, r, e, m, KIND: tl.constexpr, NI: tl.constexpr, NNZ: tl.constexpr, R0, SPACING, R_END, W0, W1,
                CUTOFF, WIDTH, amp, power):
        """(C_e(r), dC_e/dr) of the nonzeros e (mask m) at the distance r (one pair): the eager evaluate()."""
        if KIND == 0:
            scaled = (r - R0) / SPACING
        else:
            scaled = r / SPACING
        iv = tl.minimum(tl.maximum(tl.floor(scaled), 0.0), NI - 1.0)
        tr = scaled - iv
        t = tl.minimum(tl.maximum(tr, 0.0), 1.0)
        dt = tl.where((tr >= 0.0) & (tr <= 1.0), 1.0 / SPACING, 0.0)
        ivi = iv.to(tl.int64)
        if KIND == 0:
            base = coef + (ivi * NNZ + e) * 4
            c0 = tl.load(base, mask=m, other=0.0)
            c1 = tl.load(base + 1, mask=m, other=0.0)
            c2 = tl.load(base + 2, mask=m, other=0.0)
            c3 = tl.load(base + 3, mask=m, other=0.0)
            poly = c0 + t * (c1 + t * (c2 + t * c3))
            dpoly = (c1 + t * (2.0 * c2 + 3.0 * t * c3)) * dt
            x = tl.minimum(tl.maximum((r - (CUTOFF - WIDTH)) / WIDTH, 0.0), 1.0)
            taper = 1.0 - x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)
            xin = ((r - (CUTOFF - WIDTH)) / WIDTH >= 0.0) & ((r - (CUTOFF - WIDTH)) / WIDTH <= 1.0)
            dtaper = tl.where(xin, -(30.0 * x * x - 60.0 * x * x * x + 30.0 * x * x * x * x) / WIDTH, 0.0)
            return poly * taper, dpoly * taper + poly * dtaper
        else:
            value = tl.zeros_like(r + 0.0 * e.to(tl.float32))
            deriv = tl.zeros_like(value)
            far = r > R_END
            for n in tl.static_range(2):
                wn = W0 if n == 0 else W1
                base = coef + ((ivi * NNZ + e) * 2 + n) * 4
                c0 = tl.load(base, mask=m, other=0.0)
                c1 = tl.load(base + 1, mask=m, other=0.0)
                c2 = tl.load(base + 2, mask=m, other=0.0)
                c3 = tl.load(base + 3, mask=m, other=0.0)
                poly = c0 + t * (c1 + t * (c2 + t * c3))
                dpoly = (c1 + t * (2.0 * c2 + 3.0 * t * c3)) * dt
                a = tl.load(amp + e * 2 + n, mask=m, other=0.0)
                pw = tl.load(power + e, mask=m, other=0.0)
                ratio = R_END / tl.maximum(r, R_END)
                tail = a * tl.exp2(pw * tl.log2(ratio))
                dtail = -pw * tail / tl.maximum(r, R_END)
                value += wn * tl.where(far, tail, poly)
                deriv += wn * tl.where(far, dtail, dpoly)
            return value, deriv

    @_jit(tables=("rows",))
    def _eval(r_all, rows, coef, amp, power, cs, NI: tl.constexpr, NNZ: tl.constexpr, KIND: tl.constexpr, R0, SPACING,
              R_END, W0, W1, CUTOFF, WIDTH, B: tl.constexpr):
        """C [rows, nnz] of one table's pairs."""
        i = tl.program_id(0)
        e = tl.program_id(1) * B + tl.arange(0, B)
        m = e < NNZ
        r = tl.load(r_all + tl.load(rows + i))
        c, _ = _spline(coef, r, e, m, KIND, NI, NNZ, R0, SPACING, R_END, W0, W1, CUTOFF, WIDTH, amp, power)
        tl.store(cs + i.to(tl.int64) * NNZ + e, c, mask=m)

    @_jit(tables=("rows",))
    def _rotate(wall, rows, cs, out, opack, o_tmax, flist, NW: tl.constexpr, NNZ: tl.constexpr, SIZE: tl.constexpr,
                B: tl.constexpr):
        """out[o] = sum_{e in block(o)} C_e prod_d W[a_{e,d}, m_{o,d}] for one pair and BLOCK outputs (tiles of equal
        block counts)."""
        i = tl.program_id(0)
        tile = tl.program_id(1)
        q = tile * B + tl.arange(0, B)
        m = q < SIZE
        o = tl.load(opack + q * 6, mask=m, other=0)
        st = tl.load(opack + q * 6 + 1, mask=m, other=0)
        cnt = tl.load(opack + q * 6 + 2, mask=m, other=0)
        p0 = tl.load(opack + q * 6 + 3, mask=m, other=0)
        p1 = tl.load(opack + q * 6 + 4, mask=m, other=0)
        p2 = tl.load(opack + q * 6 + 5, mask=m, other=0)
        b0, s0 = p0 >> 4, p0 & 15
        b1, s1 = p1 >> 4, p1 & 15
        b2, s2 = p2 >> 4, p2 & 15
        wrow = wall + tl.load(rows + i).to(tl.int64) * NW
        crow = cs + i.to(tl.int64) * NNZ
        acc = tl.zeros((B,), dtype=tl.float32)
        for k in range(0, tl.load(o_tmax + tile)):
            mk = m & (k < cnt)
            ent = tl.load(flist + st + k, mask=mk, other=0)
            e = ent & 16383
            a0 = (ent >> 14) & 15
            a1 = (ent >> 18) & 15
            a2 = (ent >> 22) & 15
            c = tl.load(crow + e, mask=mk, other=0.0)
            w = (tl.load(wrow + b0 + a0 * s0, mask=mk, other=0.0) * tl.load(wrow + b1 + a1 * s1, mask=mk, other=0.0)
                 * tl.load(wrow + b2 + a2 * s2, mask=mk, other=0.0))
            acc += c * w
        tl.store(out + i.to(tl.int64) * SIZE + o, acc, mask=m)

    @_jit(tables=("rows",))
    def _dc(r_all, rows, wall, dout, coef, amp, power, epack, e_tmax, clist, dr_all, NW: tl.constexpr,
            NNZ: tl.constexpr, SIZE: tl.constexpr, NI: tl.constexpr, KIND: tl.constexpr, R0, SPACING, R_END, W0, W1,
            CUTOFF, WIDTH, B: tl.constexpr):
        """dC_e = sum_{o in block(e)} dOut[o] prod_d W[a_{e,d}, m_{o,d}]; dr += sum_e dC_e dC_e/dr (one atomic)."""
        i = tl.program_id(0)
        tile = tl.program_id(1)
        q = tile * B + tl.arange(0, B)
        m = q < NNZ
        e = tl.load(epack + q * 6, mask=m, other=0)
        st = tl.load(epack + q * 6 + 1, mask=m, other=0)
        cnt = tl.load(epack + q * 6 + 2, mask=m, other=0)
        eb0 = tl.load(epack + q * 6 + 3, mask=m, other=0)
        eb1 = tl.load(epack + q * 6 + 4, mask=m, other=0)
        eb2 = tl.load(epack + q * 6 + 5, mask=m, other=0)
        row = tl.load(rows + i)
        wrow = wall + row.to(tl.int64) * NW
        grow = dout + i.to(tl.int64) * SIZE
        acc = tl.zeros((B,), dtype=tl.float32)
        for k in range(0, tl.load(e_tmax + tile)):
            mk = m & (k < cnt)
            ent = tl.load(clist + st + k, mask=mk, other=0)
            o = ent & 16383
            m0 = (ent >> 14) & 15
            m1 = (ent >> 18) & 15
            m2 = (ent >> 22) & 15
            g = tl.load(grow + o, mask=mk, other=0.0)
            w = (tl.load(wrow + eb0 + m0, mask=mk, other=0.0) * tl.load(wrow + eb1 + m1, mask=mk, other=0.0)
                 * tl.load(wrow + eb2 + m2, mask=mk, other=0.0))
            acc += g * w
        r = tl.load(r_all + row)
        _, dcdr = _spline(coef, r, e, m, KIND, NI, NNZ, R0, SPACING, R_END, W0, W1, CUTOFF, WIDTH, amp, power)
        tl.atomic_add(dr_all + row, tl.sum(tl.where(m, acc * dcdr, 0.0), axis=0), sem="relaxed")

    @_jit(tables=("rows",))
    def _dw(rows, wall, cs, dout, items, tterms, ebase3, om3, dwall, NW: tl.constexpr, NNZ: tl.constexpr,
            SIZE: tl.constexpr, NITEMS: tl.constexpr, CH: tl.constexpr, B: tl.constexpr):
        """dW[target] += sum over a work item's terms of dOut[o] C_e W[other dims] (one atomic per item)."""
        i = tl.program_id(0)
        tile = tl.program_id(1)
        lane = tl.arange(0, B)
        q = tile * B + lane
        m = q < NITEMS
        tgt = tl.load(items + q * 3, mask=m, other=0)
        cnt = tl.load(items + q * 3 + 1, mask=m, other=0)
        d = tl.load(items + q * 3 + 2, mask=m, other=0)
        sh1 = tl.where(d == 0, 1, 0)                   # the other two dimensions (dimension 2 of a 2-d table: W_0)
        sh2 = tl.where(d == 2, 1, 2)
        row = tl.load(rows + i)
        wrow = wall + row.to(tl.int64) * NW
        crow = cs + i.to(tl.int64) * NNZ
        grow = dout + i.to(tl.int64) * SIZE
        tbase = tterms + tile.to(tl.int64) * (CH * B) + lane
        acc = tl.zeros((B,), dtype=tl.float32)
        for k in range(0, CH):
            mk = m & (k < cnt)
            t_ = tl.load(tbase + k * B, mask=mk, other=0)
            o = t_ & 16383
            e = t_ >> 14
            eb = tl.load(ebase3 + e, mask=mk, other=0)
            om = tl.load(om3 + o, mask=mk, other=0)
            w1 = ((eb >> (8 * sh1)) & 255) + ((om >> (4 * sh1)) & 15)
            w2 = ((eb >> (8 * sh2)) & 255) + ((om >> (4 * sh2)) & 15)
            g = tl.load(grow + o, mask=mk, other=0.0)
            c = tl.load(crow + e, mask=mk, other=0.0)
            w = tl.load(wrow + w1, mask=mk, other=0.0) * tl.load(wrow + w2, mask=mk, other=0.0)
            acc += g * c * w
        tl.atomic_add(dwall + row.to(tl.int64) * NW + tgt, acc, mask=m, sem="relaxed")


# ---------------------------------------------------------------------------------------------------------- function
class _Table:
    """One fit or metric table group of a super-block: its rows (plan pairs), structure and spline constants."""

    def __init__(self, engine, kind, key, rows, weights):
        self.kind, self.key, self.rows = kind, key, rows.to(torch.int32).contiguous()
        self.s = structure(engine, kind, key)
        if kind == "fit":
            t = engine.rt.fit(*key)
            self.coef, self.amp, self.power = t.coefficients, t.coefficients, t.coefficients
            self.consts = dict(KIND=0, R0=float(t.r0), SPACING=float(t.spacing), R_END=0.0, W0=1.0, W1=0.0,
                               CUTOFF=float(engine.fit_cutoff), WIDTH=float(engine.fit_taper))
            ea, ec = engine.rt.element(key[0]), engine.rt.element(key[1])
            self.out_shape = (ea.n_ao, ec.n_no, ea.n_aux + ec.n_aux)
        else:
            t = engine.rt.metric(*key)
            w = [float(v) for v in weights[:, 0].tolist()]
            if weights.shape[1] != 1:
                raise ValueError("fused tables: one channel")
            self.coef, self.amp, self.power = t.coefficients, t.amplitude, t.power
            self.consts = dict(KIND=1, R0=0.0, SPACING=float(t.spacing), R_END=float(t.r_end), W0=w[0], W1=w[1],
                               CUTOFF=0.0, WIDTH=1.0)
            self.out_shape = (1,) + tuple(t.shape)
        if self.coef.dtype != torch.float32:
            raise ValueError("fused tables: FP32 spline tables")
        self.ni = int(t.coefficients.shape[0])

    def forward(self, r_all, wall):
        n, s = int(self.rows.shape[0]), self.s
        cs = torch.empty(n, s.nnz, dtype=torch.float32, device=r_all.device)
        out = torch.empty((n,) + self.out_shape, dtype=torch.float32, device=r_all.device)
        if n:
            _eval[(n, triton.cdiv(s.nnz, BLOCK))](r_all, self.rows, self.coef, self.amp, self.power, cs, NI=self.ni,
                                                  NNZ=s.nnz, B=BLOCK, **self.consts, num_warps=4)
            _rotate[(n, triton.cdiv(s.size, BLOCK))](wall, self.rows, cs, out, s.opack, s.o_tmax, s.flist,
                                                     NW=wall.shape[1], NNZ=s.nnz, SIZE=s.size, B=BLOCK, num_warps=4)
        return out, cs

    def backward(self, r_all, wall, cs, dout, dr_all, dwall):
        n, s = int(self.rows.shape[0]), self.s
        if not n or dout is None:
            return
        dout = dout.contiguous()
        _dc[(n, triton.cdiv(s.nnz, BLOCK))](r_all, self.rows, wall, dout, self.coef, self.amp, self.power, s.epack,
                                            s.e_tmax, s.clist, dr_all, NW=wall.shape[1], NNZ=s.nnz, SIZE=s.size,
                                            NI=self.ni, B=BLOCK, **self.consts, num_warps=4)
        _dw[(n, triton.cdiv(s.n_items, BLOCK))](self.rows, wall, cs, dout, s.items, s.tterms, s.ebase3, s.om3,
                                                dwall, NW=wall.shape[1], NNZ=s.nnz, SIZE=s.size, NITEMS=s.n_items,
                                                CH=CHUNK, B=BLOCK, num_warps=4)


class _TablesFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r_all, wall, groups):
        outs, scratch = [], []
        for g in groups:
            out, cs = g.forward(r_all, wall)
            outs.append(out)
            scratch.append(cs)
        ctx.groups, ctx.scratch = groups, scratch
        ctx.save_for_backward(r_all, wall)
        return tuple(outs)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *grads):
        r_all, wall = ctx.saved_tensors
        dr_all, dwall = torch.zeros_like(r_all), torch.zeros_like(wall)
        for g, cs, dout in zip(ctx.groups, ctx.scratch, grads):
            g.backward(r_all, wall, cs, dout, dr_all, dwall)
        return dr_all, dwall, None


def pair_inputs(engine, positions, plan, wigner):
    """(r of every plan pair, the concatenated Wigner rows): the differentiable inputs of tables()."""
    d = (positions[plan.pair_dst] - positions[plan.pair_src]).to(engine.dtype)
    return torch.linalg.vector_norm(d, dim=-1).contiguous(), wigner_rows(wigner, engine.lmax).contiguous()


def tables(engine, sup, r_all, wall, weights):
    """(fits, pool) of one super-block, as PairRIExchangeReference._tables (FP32), differentiable in r_all / wall."""
    groups = [_Table(engine, "fit", key, rows, weights) for key, rows in sup.fit_groups]
    groups += [_Table(engine, "metric", key, rows, weights) for key, rows in sup.pool_groups]
    outs = _TablesFunction.apply(r_all, wall, groups)
    nf = len(sup.fit_groups)
    fits = {key: out for (key, _), out in zip(sup.fit_groups, outs[:nf])}
    pool = {key: out for (key, _), out in zip(sup.pool_groups, outs[nf:])}
    return fits, pool
