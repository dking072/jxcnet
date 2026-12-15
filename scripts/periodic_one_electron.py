#!/usr/bin/env python3
"""Linear-scaling periodic one-electron core terms of the M2 water runtime (Gamma point, GTH pseudopotentials).

GPU4PySCF's lattice-summed int1e and GTH nonlocal projectors, and PySCF's host Ewald, grow as N^2 to N^3 with the
cell (5090, W64 -> W256: nonlocal-PP gradient 0.13 -> 6.4 s, Ewald energy 0.08 -> 7.6 s; H200 W512 force_core_gpu
13.3 s).  Here every term is a sum over screened pairs of compact (screened) Gaussians, so the work grows with the
number of atoms:

  S_{mu nu} = sum_L <mu_0 | nu_L>,   T_{mu nu} = sum_L <mu_0 | -1/2 nabla^2 | nu_L>          (Obara-Saika, FP64)
  V_nl = B H B^T,   B_{mu, Ci} = sum_L <mu_{-L} | r_C^{2(i-1)} p_C^l>    (PySCF fake_cell_vnl projectors and h_ij)
  E_nn = Ewald: erfc pairs within a fixed cutoff + Gaussian ions (width 1 / 2 eta) spread on a coarse FFT mesh.

Pairs are (home atom A, image B + L) within the reach of their primitive pairs, one entry per unordered pair (the
transposed block is its partner's); a primitive pair is kept while |c_a c_b| (pi/p)^{3/2} (1 + a + b) (1 + r)^{L+2}
exp(-ab r^2 / p) > tol.  The gradients at fixed P and W gather the density blocks of the kept pairs only:

  dTr(P T)/dR,   dTr(P V_nl)/dR = 2 sum dB : (P B H),   -dTr(W S)/dR,   dE_nn/dR,

with P B H formed on each projector's AO rows (|B| > pp_tol), so no dense nao x nao product appears anywhere.
Validated against GPU4PySCF / PySCF by tests/test_periodic_one_electron.py.
Any lattice: images within the reach of the cell parallelepiped (model.periodic.periodic_lattice), the
Ewald Gaussians spread on a mesh along the lattice vectors with the full-metric |G|^2 (orthorhombic cells keep the
separable box formulas).
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch

try:
    import triton
    import triton.language as tl
except ImportError:            # pragma: no cover
    triton = None

F64 = torch.float64

# CUDA: the index arithmetic, gathers and scatters of each S / T entry chunk in one Triton kernel (_st_scatter: the
# block and, for non-self pairs, its transpose into S and T; _pw_gather / _grad_scatter for the gradients) instead of
# ~16 small torch launches per chunk (W64 core matrices 1.9k and gradients 1.9k launches per evaluation).  The same
# FP64 values and atomic adds (index_add_ adds atomically as well).  The chunk's entry count m and its pair / row
# slices change with the geometry: not specialized (scripts/triton_jit_stable.py), no compile inside an MD step.
if triton is not None:
    from scripts.triton_jit_stable import jit as _jit

    @_jit(sizes=("m",), tables=("pair", "rows"))
    def _st_scatter(S, T, s_sph, t_sph, pair, rows, A, B, is_self, ao_off, m, n, RS: tl.constexpr,
                    NSA: tl.constexpr, NSB: tl.constexpr, NP: tl.constexpr, BM: tl.constexpr):
        e = tl.program_id(0) * BM + tl.arange(0, BM)
        me = e < m
        p = tl.load(pair + e, mask=me, other=0)
        ra = tl.load(ao_off + tl.load(A + p, mask=me, other=0), mask=me, other=0) + \
            tl.load(rows + e * RS + 6, mask=me, other=0.0).to(tl.int64)
        rb = tl.load(ao_off + tl.load(B + p, mask=me, other=0), mask=me, other=0) + \
            tl.load(rows + e * RS + 7, mask=me, other=0.0).to(tl.int64)
        ns = tl.load(is_self + p, mask=me, other=1) == 0
        k = tl.arange(0, NP)
        i = k // NSB
        j = k % NSB
        mk = me[:, None] & (k < NSA * NSB)[None, :]
        r = ra[:, None] + i[None, :]
        c = rb[:, None] + j[None, :]
        sv = tl.load(s_sph + e[:, None] * (NSA * NSB) + k[None, :], mask=mk, other=0.0)
        tv = tl.load(t_sph + e[:, None] * (NSA * NSB) + k[None, :], mask=mk, other=0.0)
        tl.atomic_add(S + r * n + c, sv, mask=mk, sem="relaxed")
        tl.atomic_add(T + r * n + c, tv, mask=mk, sem="relaxed")
        mt = mk & ns[:, None]
        tl.atomic_add(S + c * n + r, sv, mask=mt, sem="relaxed")
        tl.atomic_add(T + c * n + r, tv, mask=mt, sem="relaxed")

    @_jit(sizes=("m",), tables=("pair", "rows"))
    def _pw_gather(P, W, pv, wv, pair, rows, A, B, ao_off, m, n, RS: tl.constexpr, NSA: tl.constexpr,
                   NSB: tl.constexpr, NP: tl.constexpr, BM: tl.constexpr):
        """pv = (2 c) P[block], wv = (2 c) W[block] of each entry (half pairs: the transposed partner doubles)."""
        e = tl.program_id(0) * BM + tl.arange(0, BM)
        me = e < m
        p = tl.load(pair + e, mask=me, other=0)
        ra = tl.load(ao_off + tl.load(A + p, mask=me, other=0), mask=me, other=0) + \
            tl.load(rows + e * RS + 6, mask=me, other=0.0).to(tl.int64)
        rb = tl.load(ao_off + tl.load(B + p, mask=me, other=0), mask=me, other=0) + \
            tl.load(rows + e * RS + 7, mask=me, other=0.0).to(tl.int64)
        cf = 2.0 * tl.load(rows + e * RS + 5, mask=me, other=0.0)
        k = tl.arange(0, NP)
        i = k // NSB
        j = k % NSB
        mk = me[:, None] & (k < NSA * NSB)[None, :]
        flat = (ra[:, None] + i[None, :]) * n + rb[:, None] + j[None, :]
        out = e[:, None] * (NSA * NSB) + k[None, :]
        tl.store(pv + out, cf[:, None] * tl.load(P + flat, mask=mk, other=0.0), mask=mk)
        tl.store(wv + out, cf[:, None] * tl.load(W + flat, mask=mk, other=0.0), mask=mk)

    @_jit(sizes=("m",), tables=("pair", "rows"))
    def _grad_scatter(g_t, g_s, gt, gs, pair, A, B, m, BM: tl.constexpr):
        """g_t[A] += gt, g_t[B] -= gt, g_s[A] += gs, g_s[B] -= gs ([m, 3] per entry)."""
        e = tl.program_id(0) * BM + tl.arange(0, BM)
        me = e < m
        p = tl.load(pair + e, mask=me, other=0)
        a = tl.load(A + p, mask=me, other=0)
        b = tl.load(B + p, mask=me, other=0)
        x = tl.arange(0, 4)
        mx = me[:, None] & (x < 3)[None, :]
        vt = tl.load(gt + e[:, None] * 3 + x[None, :], mask=mx, other=0.0)
        vs = tl.load(gs + e[:, None] * 3 + x[None, :], mask=mx, other=0.0)
        tl.atomic_add(g_t + a[:, None] * 3 + x[None, :], vt, mask=mx, sem="relaxed")
        tl.atomic_add(g_t + b[:, None] * 3 + x[None, :], -vt, mask=mx, sem="relaxed")
        tl.atomic_add(g_s + a[:, None] * 3 + x[None, :], vs, mask=mx, sem="relaxed")
        tl.atomic_add(g_s + b[:, None] * 3 + x[None, :], -vs, mask=mx, sem="relaxed")


def _np2(k):
    return max(2, 1 << (int(k) - 1).bit_length())


def _cart(l):
    """libcint Cartesian order: xx, xy, xz, yy, yz, zz."""
    return [(lx, ly, l - lx - ly) for lx in range(l, -1, -1) for ly in range(l - lx, -1, -1)]


def _r2k_terms(k):
    """r^{2k} = sum_t c_t x^{2 ex} y^{2 ey} z^{2 ez}: [(c_t, (ex, ey, ez))]."""
    out = []
    for ex in range(k, -1, -1):
        for ey in range(k - ex, -1, -1):
            ez = k - ex - ey
            out.append((math.factorial(k) // (math.factorial(ex) * math.factorial(ey) * math.factorial(ez)),
                        (ex, ey, ez)))
    return out


def _os_tables(a, b, x, I, J):
    """1D Obara-Saika overlaps S[n, 3, I, J] = int (x-A)^i (x-B)^j exp(-a (x-A)^2 - b (x-B)^2) dx; x = A - B [n, 3]."""
    p = a + b
    pa = (-(b / p))[:, None] * x
    pb = (a / p)[:, None] * x
    h = (0.5 / p)[:, None]
    s = [[None] * J for _ in range(I)]
    s[0][0] = torch.sqrt(math.pi / p)[:, None] * torch.exp(-(a * b / p)[:, None] * x * x)
    for i in range(I - 1):
        s[i + 1][0] = pa * s[i][0] + (i * h * s[i - 1][0] if i > 0 else 0.0)
    for j in range(J - 1):
        for i in range(I):
            v = pb * s[i][j]
            if i > 0:
                v = v + i * h * s[i - 1][j]
            if j > 0:
                v = v + j * h * s[i][j - 1]
            s[i][j + 1] = v
    return torch.stack([torch.stack(row, -1) for row in s], -2)


def _good_fft_size(n):
    while True:
        m = n
        for f in (2, 3, 5):
            while m % f == 0:
                m //= f
        if m == 1:
            return n
        n += 1


class _OverlapClass:
    """S, T and their bra-centre derivatives of one angular class (la, lb) from the 1D tables."""

    def __init__(self, la, lb, device):
        from pyscf import gto
        self.la, self.lb = la, lb
        self.I, self.J = la + 2, lb + 3
        comps = [(ca, cb) for ca in _cart(la) for cb in _cart(lb)]
        I, J = self.I, self.J

        def index(di, dj):
            return torch.as_tensor([[d * I * J + (ca[d] + di) * J + (cb[d] + dj) if 0 <= ca[d] + di and 0 <= cb[d] + dj
                                     else 0 for ca, cb in comps] for d in range(3)], device=device)
        self.idx = {(di, dj): index(di, dj) for di in (-1, 0, 1) for dj in (-2, 0, 2)}
        self.i = torch.as_tensor([[ca[d] for ca, _ in comps] for d in range(3)], device=device, dtype=F64)
        self.j = torch.as_tensor([[cb[d] for _, cb in comps] for d in range(3)], device=device, dtype=F64)
        kron = np.kron(np.asarray(gto.cart2sph(la), dtype=np.float64), np.asarray(gto.cart2sph(lb), dtype=np.float64))
        self.kron = torch.as_tensor(np.ascontiguousarray(kron), device=device)          # [ncart_a ncart_b, nsa nsb]
        self.nsa, self.nsb = 2 * la + 1, 2 * lb + 1

    def terms(self, a, b, x, *, derivative):
        """Cartesian S, T [n, ncomp] (and dS/dA, dT/dA [n, 3, ncomp] with ``derivative``)."""
        n = a.shape[0]
        flat = _os_tables(a, b, x, self.I, self.J).reshape(n, -1)
        bb = b[:, None]

        def g(d, di, dj):
            return flat.index_select(1, self.idx[(di, dj)][d])

        def kin(d, di):        # 1D -1/2 d^2/dx^2 on the ket, bra power i + di
            j = self.j[d]
            return -0.5 * (j * (j - 1) * g(d, di, -2) - 2.0 * bb * (2 * j + 1) * g(d, di, 0) + 4.0 * bb * bb * g(d, di, 2))
        s = [g(d, 0, 0) for d in range(3)]
        t = [kin(d, 0) for d in range(3)]
        S = s[0] * s[1] * s[2]
        T = t[0] * s[1] * s[2] + s[0] * t[1] * s[2] + s[0] * s[1] * t[2]
        if not derivative:
            return S, T
        aa = 2.0 * a[:, None]
        ds = [aa * g(d, 1, 0) - self.i[d] * g(d, -1, 0) for d in range(3)]
        dt = [aa * kin(d, 1) - self.i[d] * kin(d, -1) for d in range(3)]
        dS = torch.stack([ds[0] * s[1] * s[2], s[0] * ds[1] * s[2], s[0] * s[1] * ds[2]], 1)
        dT = torch.stack([dt[0] * s[1] * s[2] + ds[0] * (t[1] * s[2] + s[1] * t[2]),
                          dt[1] * s[0] * s[2] + ds[1] * (t[0] * s[2] + s[0] * t[2]),
                          dt[2] * s[0] * s[1] + ds[2] * (t[0] * s[1] + s[0] * t[1])], 1)
        return S, T, dS, dT


class _ProjectorClass:
    """<a | r_C^{2k} p_C^{lp}> and its bra-centre derivative for one (la, lp, k)."""

    def __init__(self, la, lp, k, device):
        from pyscf import gto
        self.la, self.lp, self.k = la, lp, k
        self.I, self.J = la + 2, lp + 2 * k + 1
        comps = [(ca, cb) for ca in _cart(la) for cb in _cart(lp)]
        I, J = self.I, self.J
        self.terms_r2k = _r2k_terms(k)

        def index(di, e):
            return torch.as_tensor([[d * I * J + max(ca[d] + di, 0) * J + cb[d] + 2 * e[d] for ca, cb in comps]
                                    for d in range(3)], device=device)
        self.idx = {(di, t): index(di, e) for di in (-1, 0, 1) for t, (_, e) in enumerate(self.terms_r2k)}
        self.i = torch.as_tensor([[ca[d] for ca, _ in comps] for d in range(3)], device=device, dtype=F64)
        kron = np.kron(np.asarray(gto.cart2sph(la), dtype=np.float64), np.asarray(gto.cart2sph(lp), dtype=np.float64))
        self.kron = torch.as_tensor(np.ascontiguousarray(kron), device=device)
        self.nsa, self.nsb = 2 * la + 1, 2 * lp + 1

    def terms(self, a, b, x, *, derivative):
        n = a.shape[0]
        flat = _os_tables(a, b, x, self.I, self.J).reshape(n, -1)
        aa = 2.0 * a[:, None]
        val = 0.0
        dval = 0.0
        for t, (c, _) in enumerate(self.terms_r2k):
            s = [flat.index_select(1, self.idx[(0, t)][d]) for d in range(3)]
            val = val + c * s[0] * s[1] * s[2]
            if derivative:
                ds = [aa * flat.index_select(1, self.idx[(1, t)][d]) - self.i[d] * flat.index_select(1, self.idx[(-1, t)][d])
                      for d in range(3)]
                dval = dval + c * torch.stack([ds[0] * s[1] * s[2], s[0] * ds[1] * s[2], s[0] * s[1] * ds[2]], 1)
        return (val, dval) if derivative else (val,)


def _reach(c, a, b, power, tol, rmax=80.0):
    """Largest r (bohr) where |c| (pi/p)^{3/2} (1 + a + b) (1 + r)^power exp(-ab r^2 / p) >= tol (per template)."""
    c, a, b, power = (np.asarray(v, dtype=np.float64) for v in (c, a, b, power))
    p = a + b
    r = np.linspace(0.0, rmax, 8001)
    log_bound = (np.log(np.abs(c) + 1e-300) + 1.5 * np.log(np.pi / p) + np.log1p(a + b))[:, None] \
        + power[:, None] * np.log1p(r)[None] - (a * b / p)[:, None] * r[None] ** 2
    above = log_bound >= math.log(tol)
    last = np.where(above.any(1), above.shape[1] - 1 - np.argmax(above[:, ::-1], 1), 0)
    return r[np.minimum(last + 1, len(r) - 1)]


class PeriodicOneElectron:
    """Screened S, T, V_nl (FP64, dense outputs) and their fixed-P/W gradients plus the Ewald ion term for one cell
    composition; ``set_geometry`` per step (positions bohr, any image)."""

    def __init__(self, cell, *, device="cuda", tol=1e-13, pp_tol=1e-11, ewald_eta=0.5, ewald_tol=1e-14,
                 chunk_elements=1 << 25):
        from pyscf import gto
        from pyscf.pbc.gto.pseudo import pp_int
        dev = self.device = torch.device(device)
        from model.periodic.periodic_lattice import is_orthorhombic
        lat = np.asarray(cell.lattice_vectors(), dtype=np.float64)
        self.orthorhombic = is_orthorhombic(lat)
        self.lattice = torch.as_tensor(lat, dtype=F64, device=dev)
        self.inverse = torch.linalg.inv(self.lattice)
        self.lengths = torch.as_tensor(np.diag(lat).copy(), dtype=F64, device=dev) if self.orthorhombic else None
        self.volume = float(np.prod(np.diag(lat))) if self.orthorhombic else abs(float(np.linalg.det(lat)))
        self.natm, self.nao = int(cell.natm), int(cell.nao_nr())
        self.tol, self.pp_tol, self.chunk = float(tol), float(pp_tol), int(chunk_elements)
        symbols = [cell.atom_pure_symbol(i) for i in range(self.natm)]
        self.elements = sorted(set(symbols), key=symbols.index)
        ne = len(self.elements)
        self.el = torch.as_tensor([self.elements.index(s) for s in symbols], device=dev)
        self.charges = torch.as_tensor(cell.atom_charges(), dtype=F64, device=dev)
        self.ao_off = torch.as_tensor(cell.aoslice_by_atom()[:, 2], device=dev)
        # ---- per-element sub-shells (general contractions split by column): (l, AO offset in atom, exps, coeff)
        bas_atom = cell._bas[:, gto.ATOM_OF]
        self.shells = {}
        for e, sym in enumerate(self.elements):
            per_atom = []
            for atom in [i for i, s in enumerate(symbols) if s == sym][:2]:
                subs, off = [], 0
                for i in np.nonzero(bas_atom == atom)[0]:
                    l, exps, cc = cell.bas_angular(i), cell.bas_exp(i), cell._libcint_ctr_coeff(i)
                    for k in range(cc.shape[1]):
                        subs.append((int(l), off, np.asarray(exps, dtype=np.float64).copy(), cc[:, k].copy()))
                        off += 2 * l + 1
                per_atom.append(subs)
            if len(per_atom) > 1 and any(x[0] != y[0] or x[1] != y[1] or not np.array_equal(x[2], y[2])
                                         or not np.array_equal(x[3], y[3]) for x, y in zip(*per_atom)):
                raise ValueError(f"atoms of {sym} do not share one basis")
            self.shells[e] = per_atom[0]
        # ---- GTH nonlocal projectors (PySCF's fake cell: p = norm r^l e^{-alpha r^2} Y_lm, h_ij with its factors)
        fake, hl_blocks = pp_int.fake_cell_vnl(cell)
        per_atom_proj = {}
        for ib, hl in enumerate(hl_blocks):
            ia, l = int(fake._bas[ib, 0]), int(fake._bas[ib, 1])
            alpha, norm = float(fake._env[fake._bas[ib, 5]]), float(fake._env[fake._bas[ib, 6]])
            per_atom_proj.setdefault(ia, []).append((l, alpha, norm, np.asarray(hl, dtype=np.float64)))
        self.proj = {}          # element -> (blocks [(l, k, alpha, norm, function offset)], H [m, m])
        for e, sym in enumerate(self.elements):
            atoms = [i for i, s in enumerate(symbols) if s == sym]
            shells = per_atom_proj.get(atoms[0], [])
            for other in atoms[1:2]:
                o = per_atom_proj.get(other, [])
                if len(o) != len(shells) or any(x[0] != y[0] or x[1] != y[1] or not np.array_equal(x[3], y[3])
                                                for x, y in zip(o, shells)):
                    raise ValueError(f"atoms of {sym} do not share one pseudopotential")
            if not shells:
                continue
            blocks, offs = [], []
            m = 0
            for l, alpha, norm, hl in shells:
                start = []
                for k in range(hl.shape[0]):
                    blocks.append((l, k, alpha, norm, m))
                    start.append(m)
                    m += 2 * l + 1
                offs.append((l, start, hl))
            H = np.zeros((m, m))
            for l, start, hl in offs:
                for i, si in enumerate(start):
                    for j, sj in enumerate(start):
                        H[si:si + 2 * l + 1, sj:sj + 2 * l + 1] += hl[i, j] * np.eye(2 * l + 1)
            self.proj[e] = (blocks, torch.as_tensor(H, device=dev))
        nfun = torch.zeros(self.natm, dtype=torch.long)
        for e, (blocks, H) in self.proj.items():
            nfun[self.el.cpu() == e] = H.shape[0]
        self.proj_count = nfun.to(dev)
        self.proj_off = (torch.cumsum(nfun, 0) - nfun).to(dev)
        self.nproj = int(nfun.sum())
        # ---- templates
        self._overlap_templates(ne)
        self._projector_templates(ne)
        # ---- Ewald
        self.eta = float(ewald_eta)
        self.ewald_rc = float(_erfc_root(ewald_tol) / self.eta)
        self.reach = max(self.st_reach, self.pp_reach, self.ewald_rc)
        s = 0.5 / self.eta
        # spacing |a_i| / n_i <= s / 3: the G parallelepiped of the mesh contains the sphere |G| <= 3 pi / s
        axis = self.lengths.tolist() if self.orthorhombic else np.linalg.norm(lat, axis=1).tolist()
        self.ewald_mesh = [_good_fft_size(int(math.ceil(float(L) / (s / 3.0)))) for L in axis]
        self.positions = None
        self.classes = {}
        self._fused_scatter = triton is not None and dev.type == "cuda"

    # ------------------------------------------------------------------ templates
    def _overlap_templates(self, ne):
        rows = []                       # (la, lb, code, a, b, c, offa, offb)
        for ea in range(ne):
            for eb in range(ne):
                for la, offa, ea_, ca_ in self.shells[ea]:
                    for lb, offb, eb_, cb_ in self.shells[eb]:
                        for a, ca in zip(ea_, ca_):
                            for b, cb in zip(eb_, cb_):
                                if ca != 0.0 and cb != 0.0:
                                    rows.append((la, lb, ea * ne + eb, a, b, ca * cb, offa, offb))
        t = np.asarray(rows, dtype=np.float64)
        reach = _reach(t[:, 5], t[:, 3], t[:, 4], t[:, 0] + t[:, 1] + 2, self.tol)
        self.st_reach = float(reach.max())
        self.st_templates = self._group(t, reach, key_cols=(0, 1))

    def _projector_templates(self, ne):
        rows = []                       # (la, lp, k, code, a, alpha, c, offa, foff)
        for ea in range(ne):
            for ec, (blocks, _) in self.proj.items():
                for la, offa, ea_, ca_ in self.shells[ea]:
                    for lp, k, alpha, norm, foff in blocks:
                        for a, ca in zip(ea_, ca_):
                            if ca != 0.0:
                                rows.append((la, lp, k, ea * ne + ec, a, alpha, ca * norm, offa, foff))
        if not rows:
            self.pp_reach, self.pp_templates = 0.0, {}
            return
        t = np.asarray(rows, dtype=np.float64)
        reach = _reach(t[:, 6], t[:, 4], t[:, 5], t[:, 0] + t[:, 1] + 2 * t[:, 2] + 1, self.pp_tol * 1e-2)
        self.pp_reach = float(reach.max())
        self.pp_templates = self._group(t[:, [0, 1, 2, 3, 4, 5, 6, 7, 8]], reach, key_cols=(0, 1, 2), code_col=3)

    def _group(self, t, reach, key_cols, code_col=2):
        """{class key: {code: dict(r2 descending, fields)}} on the device."""
        dev = self.device
        out = {}
        keys = sorted(set(tuple(int(v) for v in row) for row in t[:, list(key_cols)]))
        for key in keys:
            sel = np.all(t[:, list(key_cols)] == np.asarray(key), axis=1)
            by_code = {}
            for code in sorted(set(t[sel, code_col].astype(int).tolist())):
                s2 = sel & (t[:, code_col] == code)
                order = np.argsort(-reach[s2], kind="stable")
                rows = t[s2][order]
                by_code[code] = dict(neg_r2=torch.as_tensor(-(reach[s2][order] ** 2), device=dev),
                                     rows=torch.as_tensor(rows, device=dev))
            out[key] = by_code
        return out

    def _cls(self, key):
        if key not in self.classes:
            if len(key) == 2:
                # MLES_PERIODIC_SHARED_ST (default 1): S, T and their derivatives from the
                # molecular runtime's Gaussian kernel (scripts/qm9_local_one_electron.OverlapKineticClass: compiled
                # McMurchie-Davidson E coefficients); 0 = this module's Obara-Saika tables (_OverlapClass)
                import os
                if os.environ.get("MLES_PERIODIC_SHARED_ST", "1") != "0":
                    from scripts.qm9_local_one_electron import OverlapKineticClass
                    self.classes[key] = OverlapKineticClass(*key, self.device)
                else:
                    self.classes[key] = _OverlapClass(*key, self.device)
            else:
                self.classes[key] = _ProjectorClass(*key, self.device)
        return self.classes[key]

    # ------------------------------------------------------------------ geometry
    @torch.no_grad()
    def set_geometry(self, positions):
        """Half pair list (home A, image B + L) within the largest reach, plus the self pairs."""
        from model.periodic.periodic_lattice import periodic_images, wrap_offset
        dev = self.device
        x = torch.as_tensor(positions, dtype=F64, device=dev).detach()
        x = x - wrap_offset(x, self.lattice)
        self.positions = x
        rc = self.reach
        parent, image = periodic_images(x, self.lattice, rc)
        y = x[parent] + image.to(F64) @ self.lattice
        positive = (image[:, 0] > 0) | ((image[:, 0] == 0) & (image[:, 1] > 0)) | \
            ((image[:, 0] == 0) & (image[:, 1] == 0) & (image[:, 2] > 0))
        # cell list of the extended atoms (bins >= rc) over the bounding box of the cell grown by rc; each home atom
        # scans its 27 neighbouring bins
        if self.orthorhombic:
            lo, extent = -rc, self.lengths + 2 * rc
        else:
            corners = torch.as_tensor(list(itertools.product((0.0, 1.0), repeat=3)), dtype=F64, device=dev) @ self.lattice
            lo = corners.amin(0) - rc
            extent = corners.amax(0) + rc - lo
        nb = torch.clamp(torch.floor(extent / rc).long(), min=1)
        size = extent / nb
        bin_of = lambda v: torch.minimum(torch.floor((v - lo) / size).long().clamp_min(0), nb - 1)  # noqa: E731
        by = bin_of(y)
        key = (by[:, 0] * nb[1] + by[:, 1]) * nb[2] + by[:, 2]
        order = torch.argsort(key)
        skey = key[order]
        bx = bin_of(x)
        offs = torch.stack(torch.meshgrid(*(torch.arange(-1, 2, device=dev),) * 3, indexing="ij"), -1).view(-1, 3)
        nc = bx[:, None, :] + offs[None]
        valid = ((nc >= 0) & (nc < nb)).all(-1)
        nkey = ((nc[..., 0] * nb[1] + nc[..., 1]) * nb[2] + nc[..., 2]).reshape(-1)
        start = torch.searchsorted(skey, nkey)
        cnt = torch.where(valid.reshape(-1), torch.searchsorted(skey, nkey, right=True) - start, 0)
        total = int(cnt.sum())
        i = torch.repeat_interleave(torch.arange(self.natm, device=dev).repeat_interleave(27), cnt, output_size=total)
        off = torch.arange(total, device=dev) - torch.repeat_interleave(cnt.cumsum(0) - cnt, cnt, output_size=total)
        j = order[torch.repeat_interleave(start, cnt, output_size=total) + off]
        pj = parent[j]
        keep = (pj > i) | ((pj == i) & positive[j])
        i, j, pj = i[keep], j[keep], pj[keep]
        d = x[i] - y[j]
        r2 = (d * d).sum(-1)
        keep = r2 < rc * rc
        self.pair_i, self.pair_j, self.pair_x, self.pair_r2 = i[keep], pj[keep], d[keep], r2[keep]
        self.ewald_cache = None
        return self

    # ------------------------------------------------------------------ entries
    def _entries(self, templates, code_of_pair, r2):
        """Per class: (pair index, template row) for every pair x template within the template reach."""
        for key, by_code in templates.items():
            for code, tp in by_code.items():
                sel = torch.nonzero(code_of_pair == code).flatten()
                if sel.numel() == 0:
                    continue
                count = torch.searchsorted(tp["neg_r2"], -r2[sel].contiguous())
                total = int(count.sum())
                if total == 0:
                    continue
                pair = torch.repeat_interleave(sel, count, output_size=total)
                first = torch.cumsum(count, 0) - count
                tix = torch.arange(total, device=self.device) - torch.repeat_interleave(first, count, output_size=total)
                yield key, pair, tp["rows"][tix]

    def _chunks(self, n, per_entry):
        step = max(1024, self.chunk // max(per_entry, 1))
        for s in range(0, n, step):
            yield slice(s, min(n, s + step))

    def _overlap_pairs(self):
        """(A, B, x = R_A - R_B', r2, self flag) over half pairs + self pairs."""
        ar = torch.arange(self.natm, device=self.device)
        A = torch.cat([self.pair_i, ar])
        B = torch.cat([self.pair_j, ar])
        X = torch.cat([self.pair_x, torch.zeros(self.natm, 3, dtype=F64, device=self.device)])
        r2 = torch.cat([self.pair_r2, torch.zeros(self.natm, dtype=F64, device=self.device)])
        is_self = torch.cat([torch.zeros_like(self.pair_i, dtype=torch.bool), torch.ones_like(ar, dtype=torch.bool)])
        return A, B, X, r2, is_self

    def _projector_pairs(self):
        """(projector atom C home, AO atom A, x = R_A' - R_C, r2) in both orientations of each half pair + self."""
        has = self.proj_count > 0
        i, j, d, r2 = self.pair_i, self.pair_j, self.pair_x, self.pair_r2
        ar = torch.arange(self.natm, device=self.device)
        C = torch.cat([i, j, ar])
        A = torch.cat([j, i, ar])
        X = torch.cat([-d, d, torch.zeros(self.natm, 3, dtype=F64, device=self.device)])
        R2 = torch.cat([r2, r2, torch.zeros(self.natm, dtype=F64, device=self.device)])
        keep = has[C] & (R2 < self.pp_reach ** 2)
        return C[keep], A[keep], X[keep], R2[keep]

    # ------------------------------------------------------------------ public API
    @torch.no_grad()
    def matrices(self, *, combine=False):
        """(S, T, V_nl) dense [nao, nao] FP64 at the current geometry; ``combine``: (S, T + V_nl), V_nl accumulated into
        the kinetic buffer (one dense matrix less: 1.1 GB at W512)."""
        n = self.nao
        S = torch.zeros(n * n, dtype=F64, device=self.device)
        T = torch.zeros_like(S)
        A, B, X, r2, is_self = self._overlap_pairs()
        self_i8 = is_self.to(torch.int8) if self._fused_scatter else None
        ne = len(self.elements)
        code = self.el[A] * ne + self.el[B]
        for key, pair, rows in self._entries(self.st_templates, code, r2):
            cls = self._cls(key)
            per = 8 * cls.I * cls.J * 3 + 4 * cls.kron.shape[0]
            for sl in self._chunks(pair.numel(), per):
                p, t = pair[sl], rows[sl]
                s_c, t_c = cls.terms(t[:, 3], t[:, 4], X[p], derivative=False)
                c = t[:, 5:6]
                s_sph, t_sph = (c * s_c) @ cls.kron, (c * t_c) @ cls.kron
                if self._fused_scatter:
                    m = p.numel()
                    _st_scatter[(triton.cdiv(m, 64),)](S, T, s_sph.contiguous(), t_sph.contiguous(), p, t, A, B,
                                                       self_i8, self.ao_off, m, n, RS=t.shape[1], NSA=cls.nsa,
                                                       NSB=cls.nsb, NP=_np2(cls.nsa * cls.nsb), BM=64, num_warps=4)
                    continue
                r0 = (self.ao_off[A[p]] + t[:, 6].long())[:, None, None] + \
                    torch.arange(cls.nsa, device=self.device)[None, :, None]
                c0 = (self.ao_off[B[p]] + t[:, 7].long())[:, None, None] + \
                    torch.arange(cls.nsb, device=self.device)[None, None, :]
                flat = (r0 * n + c0).reshape(-1)
                S.index_add_(0, flat, s_sph.reshape(-1))
                T.index_add_(0, flat, t_sph.reshape(-1))
                # the transposed block of every non-self pair: self pairs add exact zeros (a weight, not a boolean
                # selection: no host synchronization per chunk)
                ns = (~is_self[p]).to(s_sph.dtype)[:, None, None]
                flat_t = (c0 * n + r0).expand(-1, cls.nsa, cls.nsb).reshape(-1)
                S.index_add_(0, flat_t, (s_sph.reshape(-1, cls.nsa, cls.nsb) * ns).reshape(-1))
                T.index_add_(0, flat_t, (t_sph.reshape(-1, cls.nsa, cls.nsb) * ns).reshape(-1))
        if combine:
            if self.nproj:
                self._nonlocal(None, out=T)
            return S.view(n, n), T.view(n, n)
        S, T = S.view(n, n), T.view(n, n)
        V = self._nonlocal(None)[0] if self.nproj else torch.zeros_like(S)
        return S, T, V

    def _projector_matrix(self, derivative=False):
        """Dense B [nao, nproj] (lattice-summed <mu | proj>) and, with ``derivative``, the per-entry dB/dA list."""
        n = self.nao
        Bm = torch.zeros(n * self.nproj, dtype=F64, device=self.device)
        C, A, X, r2 = self._projector_pairs()
        ne = len(self.elements)
        code = self.el[A] * ne + self.el[C]
        kept = []
        for key, pair, rows in self._entries(self.pp_templates, code, r2):
            cls = self._cls(key)
            per = 8 * cls.I * cls.J * 3 + 4 * cls.kron.shape[0]
            for sl in self._chunks(pair.numel(), per):
                p, t = pair[sl], rows[sl]
                out = cls.terms(t[:, 4], t[:, 5], X[p], derivative=derivative)
                c = t[:, 6:7]
                val = (c * out[0]) @ cls.kron
                r0 = (self.ao_off[A[p]] + t[:, 7].long())[:, None, None] + \
                    torch.arange(cls.nsa, device=self.device)[None, :, None]
                c0 = (self.proj_off[C[p]] + t[:, 8].long())[:, None, None] + \
                    torch.arange(cls.nsb, device=self.device)[None, None, :]
                flat = (r0 * self.nproj + c0).reshape(-1)
                Bm.index_add_(0, flat, val.reshape(-1))
                if derivative:
                    dval = (c[:, None] * out[1]) @ cls.kron                     # [m, 3, nsa nsb]
                    kept.append((flat.view(-1, cls.nsa * cls.nsb), dval, A[p], C[p]))
        return Bm.view(n, self.nproj), kept

    def _row_lists(self, Bm):
        """Per projector atom: its AO rows with max |B| > pp_tol (padded [nC, R], mask) and its function columns."""
        atoms = torch.nonzero(self.proj_count > 0).flatten()
        out = {}
        for e, (blocks, H) in self.proj.items():
            sel = atoms[self.el[atoms] == e]
            m = H.shape[0]
            cols = self.proj_off[sel][:, None] + torch.arange(m, device=self.device)[None]       # [nC, m]
            mag = Bm[:, cols.reshape(-1)].view(self.nao, sel.numel(), m).abs().amax(-1)         # [nao, nC]
            live = mag > self.pp_tol
            cnt = live.sum(0)
            R = int(cnt.max()) if cnt.numel() else 0
            rows = torch.zeros(sel.numel(), max(R, 1), dtype=torch.long, device=self.device)
            mask = torch.zeros_like(rows, dtype=torch.bool)
            ci, ri = torch.nonzero(live.T, as_tuple=True)
            pos = torch.arange(ci.numel(), device=self.device) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
            rows[ci, pos] = ri
            mask[ci, pos] = True
            out[e] = (sel, cols, rows, mask, H)
        return out

    def _nonlocal(self, density, out=None):
        """V_nl dense (density None; added into the flat ``out`` if given) or (E_nl, gradient [natm, 3]) at fixed P."""
        n = self.nao
        Bm, kept = self._projector_matrix(derivative=density is not None)
        lists = self._row_lists(Bm)
        V = None
        if density is None:
            V = torch.zeros(n * n, dtype=F64, device=self.device) if out is None else out
        Y = torch.zeros(n, self.nproj, dtype=F64, device=self.device) if density is not None else None
        energy = 0.0
        for e, (sel, cols, rows, mask, H) in lists.items():
            nC, R = rows.shape
            step = max(1, self.chunk // max(R * R, 1))
            for c0 in range(0, nC, step):
                rr, mm, cc = rows[c0:c0 + step], mask[c0:c0 + step], cols[c0:c0 + step]
                bc = Bm[rr[:, :, None], cc[:, None, :]] * mm[..., None]                    # [c, R, m]
                if density is None:
                    blk = bc @ H @ bc.mT                                                   # [c, R, R]
                    flat = (rr[:, :, None] * n + rr[:, None, :])
                    both = (mm[:, :, None] & mm[:, None, :])
                    V.index_add_(0, flat[both], blk[both])
                else:
                    pc = density[rr[:, :, None], rr[:, None, :]] * (mm[:, :, None] & mm[:, None, :])
                    y = pc @ bc @ H                                                        # [c, R, m]
                    energy += float((y * bc).sum())
                    Y[rr[:, :, None].expand_as(y)[mm], cc[:, None, :].expand_as(y)[mm]] = y[mm]
        if density is None:
            return (V.view(n, n),)
        grad = torch.zeros(self.natm, 3, dtype=F64, device=self.device)
        Yf = Y.reshape(-1)
        for flat, dval, A, C in kept:
            g = 2.0 * torch.einsum("mxk,mk->mx", dval, Yf[flat])
            grad.index_add_(0, A, g)
            grad.index_add_(0, C, -g)
        return energy, grad

    @torch.no_grad()
    def gradients(self, density, energy_weighted):
        """dTr(P T)/dR, dTr(P V_nl)/dR and -dTr(W S)/dR [natm, 3] FP64 at fixed P, W (dense symmetric)."""
        n = self.nao
        P = density.detach().to(self.device, F64).reshape(-1)
        W = energy_weighted.detach().to(self.device, F64).reshape(-1)
        g_t = torch.zeros(self.natm, 3, dtype=F64, device=self.device)
        g_s = torch.zeros_like(g_t)
        ne = len(self.elements)
        A, B, X, r2 = self.pair_i, self.pair_j, self.pair_x, self.pair_r2
        code = self.el[A] * ne + self.el[B]
        for key, pair, rows in self._entries(self.st_templates, code, r2):
            cls = self._cls(key)
            per = 8 * cls.I * cls.J * 3 + 12 * cls.kron.shape[0]
            for sl in self._chunks(pair.numel(), per):
                p, t = pair[sl], rows[sl]
                _, _, dS, dT = cls.terms(t[:, 3], t[:, 4], X[p], derivative=True)
                if self._fused_scatter:
                    m, nk = p.numel(), cls.nsa * cls.nsb
                    pv = torch.empty(m, nk, dtype=F64, device=self.device)
                    wv = torch.empty_like(pv)
                    grid = (triton.cdiv(m, 64),)
                    _pw_gather[grid](P, W, pv, wv, p, t, A, B, self.ao_off, m, n, RS=t.shape[1], NSA=cls.nsa,
                                     NSB=cls.nsb, NP=_np2(nk), BM=64, num_warps=4)
                    gt = torch.einsum("mxk,mk->mx", dT, pv @ cls.kron.T).contiguous()
                    gs = torch.einsum("mxk,mk->mx", dS, wv @ cls.kron.T).contiguous()
                    _grad_scatter[grid](g_t, g_s, gt, gs, p, A, B, m, BM=64, num_warps=4)
                    continue
                r0 = (self.ao_off[A[p]] + t[:, 6].long())[:, None, None] + \
                    torch.arange(cls.nsa, device=self.device)[None, :, None]
                c0 = (self.ao_off[B[p]] + t[:, 7].long())[:, None, None] + \
                    torch.arange(cls.nsb, device=self.device)[None, None, :]
                flat = (r0 * n + c0).reshape(p.numel(), -1)
                c = 2.0 * t[:, 5:6]                                  # half pairs: the transposed partner doubles
                wp = (c * P[flat]) @ cls.kron.T                      # Cartesian weights [m, ncomp]
                ww = (c * W[flat]) @ cls.kron.T
                gt = torch.einsum("mxk,mk->mx", dT, wp)
                gs = torch.einsum("mxk,mk->mx", dS, ww)
                g_t.index_add_(0, A[p], gt)
                g_t.index_add_(0, B[p], -gt)
                g_s.index_add_(0, A[p], gs)
                g_s.index_add_(0, B[p], -gs)
        g_nl = self._nonlocal(density.detach().to(self.device, F64))[1] if self.nproj else torch.zeros_like(g_t)
        return dict(kinetic=g_t, nonlocal_pp=g_nl, pulay=-g_s)

    # ------------------------------------------------------------------ Ewald
    @torch.no_grad()
    def ewald(self, gradient=True):
        """(E_nn, dE_nn/dR [natm, 3]) of the valence point charges (PySCF cell.energy_nuc convention)."""
        if self.ewald_cache is not None and (self.ewald_cache[1] is not None or not gradient):
            return self.ewald_cache
        dev, eta, Z = self.device, self.eta, self.charges
        sel = (self.pair_r2 < self.ewald_rc ** 2) & (self.pair_r2 > 0)
        i, j, d = self.pair_i[sel], self.pair_j[sel], self.pair_x[sel]
        r = d.norm(dim=-1)
        zz = Z[i] * Z[j]
        erfc = torch.special.erfc(eta * r)
        e_real = float((zz * erfc / r).sum())
        q = float(Z.sum())
        e_self = -eta / math.sqrt(math.pi) * float((Z * Z).sum()) - math.pi * q * q / (2 * eta * eta * self.volume)
        # reciprocal part: Gaussian ions of width s = 1 / (2 eta) on a coarse mesh
        s = 0.5 / eta
        mesh = self.ewald_mesh
        x = self.positions
        half = 8.0 * s
        if not self.orthorhombic:
            energy, grad = self._ewald_reciprocal_general(x, s, half, Z, gradient)
            energy += e_real + e_self
            if gradient:
                fp = -(erfc / (r * r) + 2 * eta / math.sqrt(math.pi) * torch.exp(-(eta * r) ** 2) / r)
                g = (zz * fp / r)[:, None] * d
                grad.index_add_(0, i, g)
                grad.index_add_(0, j, -g)
            self.ewald_cache = (energy, grad)
            return energy, grad
        L = self.lengths
        h = L / torch.as_tensor(mesh, dtype=F64, device=dev)
        npatch = [int(math.ceil(2 * half / float(h[k]))) + 2 for k in range(3)]
        rho = torch.zeros(mesh[0] * mesh[1] * mesh[2], dtype=F64, device=dev)
        norm = (2 * math.pi * s * s) ** -1.5

        def factors(atoms):
            out = []
            for k in range(3):
                i0 = torch.floor((x[atoms, k] - half) / h[k]).long()
                idx = i0[:, None] + torch.arange(npatch[k], device=dev)[None]
                u = idx.double() * h[k] - x[atoms, k][:, None]
                g = torch.exp(-u * u / (2 * s * s))
                out.append((idx % mesh[k], g, u))
            return out
        step = max(1, (1 << 24) // (npatch[0] * npatch[1] * npatch[2]))
        for a0 in range(0, self.natm, step):
            atoms = torch.arange(a0, min(self.natm, a0 + step), device=dev)
            (ix, gx, _), (iy, gy, _), (iz, gz, _) = factors(atoms)
            vals = (Z[atoms] * norm)[:, None, None, None] * gx[:, :, None, None] * gy[:, None, :, None] * gz[:, None, None, :]
            flat = (ix[:, :, None, None] * mesh[1] + iy[:, None, :, None]) * mesh[2] + iz[:, None, None, :]
            rho.index_add_(0, flat.reshape(-1), vals.reshape(-1))
        g_axes = [torch.fft.fftfreq(m, d=1.0 / m, device=dev, dtype=F64) * (2 * math.pi / float(l))
                  for m, l in zip(mesh[:2], L.tolist())]
        gz_ax = torch.fft.rfftfreq(mesh[2], d=1.0 / mesh[2], device=dev, dtype=F64) * (2 * math.pi / float(L[2]))
        g2 = g_axes[0][:, None, None] ** 2 + g_axes[1][None, :, None] ** 2 + gz_ax[None, None, :] ** 2
        kernel = torch.where(g2 > 0, 4 * math.pi / g2.clamp_min(1e-30), torch.zeros_like(g2))
        phi = torch.fft.irfftn(kernel * torch.fft.rfftn(rho.view(mesh)), s=mesh).reshape(-1)
        dv = self.volume / float(np.prod(mesh))
        e_rec = 0.5 * dv * float(torch.dot(rho, phi))
        energy = e_real + e_self + e_rec
        grad = None
        if gradient:
            grad = torch.zeros(self.natm, 3, dtype=F64, device=dev)
            fp = -(erfc / (r * r) + 2 * eta / math.sqrt(math.pi) * torch.exp(-(eta * r) ** 2) / r)
            g = (zz * fp / r)[:, None] * d
            grad.index_add_(0, i, g)
            grad.index_add_(0, j, -g)
            for a0 in range(0, self.natm, step):
                atoms = torch.arange(a0, min(self.natm, a0 + step), device=dev)
                (ix, gx, ux), (iy, gy, uy), (iz, gz, uz) = factors(atoms)
                flat = (ix[:, :, None, None] * mesh[1] + iy[:, None, :, None]) * mesh[2] + iz[:, None, None, :]
                ph = phi[flat]                                                            # [a, px, py, pz]
                w = (Z[atoms] * norm * dv / (s * s))[:, None]
                dx = torch.einsum("aijk,ai,aj,ak->a", ph, gx * ux, gy, gz)
                dy = torch.einsum("aijk,ai,aj,ak->a", ph, gx, gy * uy, gz)
                dz = torch.einsum("aijk,ai,aj,ak->a", ph, gx, gy, gz * uz)
                grad[atoms] += w * torch.stack([dx, dy, dz], -1)
        self.ewald_cache = (energy, grad)
        return energy, grad

    def _ewald_reciprocal_general(self, x, s, half, Z, gradient):
        """(E_rec, dE_rec/dR [natm, 3] or None) of a general cell: each ion's Gaussian (width s) on the mesh points of
        its patch, the fractional index box that holds the sphere of radius ``half`` (+-half / h_k along axis k with
        the perpendicular widths h_k), with Cartesian displacements (the envelope does not factorize over skew axes),
        the full-metric Coulomb kernel 4 pi / |G|^2 and the transposed gather for the gradient."""
        from model.periodic.periodic_lattice import perpendicular_widths
        dev = self.device
        mesh = self.ewald_mesh
        m_t = torch.as_tensor(mesh, dtype=F64, device=dev)
        step = self.lattice / m_t[:, None]                                    # mesh steps along the lattice vectors
        span = (half * m_t / torch.as_tensor(perpendicular_widths(self.lattice), dtype=F64, device=dev)).tolist()
        npatch = [int(math.ceil(2 * v)) + 2 for v in span]
        grid = torch.stack(torch.meshgrid(*(torch.arange(n, device=dev) for n in npatch), indexing="ij"), -1).reshape(-1, 3)
        norm = (2 * math.pi * s * s) ** -1.5
        dv = self.volume / float(np.prod(mesh))
        fx = x @ self.inverse * m_t                                           # fractional mesh coordinates
        start = torch.floor(fx - torch.as_tensor(span, dtype=F64, device=dev)).long()
        flat_m = torch.as_tensor([mesh[1] * mesh[2], mesh[2], 1], device=dev)
        rho = torch.zeros(mesh[0] * mesh[1] * mesh[2], dtype=F64, device=dev)
        step_atoms = max(1, (1 << 22) // grid.shape[0])

        def patch(atoms):
            idx = start[atoms][:, None, :] + grid[None]                       # [a, P, 3]
            u = idx.double() @ step - x[atoms][:, None, :]
            g = torch.exp(-u.square().sum(-1) / (2 * s * s))
            flat = (torch.remainder(idx, torch.as_tensor(mesh, device=dev)) * flat_m).sum(-1)
            return flat, g, u
        for a0 in range(0, self.natm, step_atoms):
            atoms = torch.arange(a0, min(self.natm, a0 + step_atoms), device=dev)
            flat, g, _ = patch(atoms)
            rho.index_add_(0, flat.reshape(-1), ((Z[atoms] * norm)[:, None] * g).reshape(-1))
        m = [torch.fft.fftfreq(n, d=1.0 / n, device=dev, dtype=F64) for n in mesh[:2]]
        m.append(torch.fft.rfftfreq(mesh[2], d=1.0 / mesh[2], device=dev, dtype=F64))
        recip = 2 * math.pi * self.inverse.mT
        gvec = m[0][:, None, None, None] * recip[0] + m[1][None, :, None, None] * recip[1] + \
            m[2][None, None, :, None] * recip[2]
        g2 = gvec.square().sum(-1)
        kernel = torch.where(g2 > 0, 4 * math.pi / g2.clamp_min(1e-30), torch.zeros_like(g2))
        phi = torch.fft.irfftn(kernel * torch.fft.rfftn(rho.view(mesh)), s=mesh).reshape(-1)
        energy = 0.5 * dv * float(torch.dot(rho, phi))
        if not gradient:
            return energy, None
        grad = torch.zeros(self.natm, 3, dtype=F64, device=dev)
        for a0 in range(0, self.natm, step_atoms):
            atoms = torch.arange(a0, min(self.natm, a0 + step_atoms), device=dev)
            flat, g, u = patch(atoms)
            w = (Z[atoms] * norm * dv / (s * s))[:, None]
            grad[atoms] += w * torch.einsum("ap,ap,apk->ak", phi[flat], g, u)
        return energy, grad

    # ------------------------------------------------------------------ runtime adaptors
    def core_matrices(self):
        """(S, T + V_nl) as the runtime's core_matrices(cell, local_part2=False)."""
        return self.matrices(combine=True)

    def core_force_terms(self, density, energy_weighted):
        """(core, pulay, ewald) gradients [natm, 3] as periodic_mesh_hartree.core_force_terms(local_part2=False)."""
        g = self.gradients(density, energy_weighted)
        return g["kinetic"] + g["nonlocal_pp"], g["pulay"], self.ewald()[1]


def _erfc_root(tol):
    """x with erfc(x) = tol."""
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if math.erfc(mid) > tol:
            lo = mid
        else:
            hi = mid
    return hi
