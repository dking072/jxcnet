"""Integral-free pair-atomic RI exchange reference ``K_omega[P0]`` from two-centre tables.

For a rigid promolecular density ``P0 = sum_C P0_C`` of spherical free atoms,

    K[P0]_ij = sum_C sum_{k,l in C} P0_kl (ik|jl).

Each AO product ``chi_i chi_k`` (``i`` on atom A, ``k`` on C) is fitted only with
the auxiliary functions of A and C in the full Coulomb metric (pair-atomic or
local RI).  Writing ``P0_C = L_C L_C^T`` with pure-l natural orbitals ``a``,

    K[P0_C]_ij ~ sum_a D^{AC}_{i a mu} V_omega[mu, nu] D^{BC}_{j a nu},

where ``D^{AC}`` depends only on the vector ``R_C - R_A`` and ``V_omega`` only on
two auxiliary centres.  Both are tabulated offline (PySCF, partner atom on +z,
compressed to their bond-axis-invariant nonzeros) and evaluated at runtime by
cubic interpolation and real-spherical rotation.  Runtime evaluation performs
no integral call.  The product-complete even-tempered auxiliary set
(``aug_etb``) is required: the standard JKFIT sets leave ~1 mHa OV operator
errors in local fitting.

Linear-scaling runtime (``PairRIExchangeReference``)
----------------------------------------------------
* Fits ``D^{AC}`` are kept only for ``|R_AC| < fit_cutoff`` and multiplied by a C2
  smoothstep taper on ``[fit_cutoff - fit_taper, fit_cutoff]`` (default 14-16
  bohr), so energy and force stay continuous.  ``K`` is then local: the
  contribution of NO centre ``C`` lives on ``ao(N(C)) x ao(N(C))``.
* Auxiliary metrics: tables to 25 bohr, the optional 25-35 bohr extension
  (the erf metric is not yet multipolar at 25 bohr), then the exact multipole
  asymptote ``V_QR = A_QR / R^(l_Q + l_R + 1)`` continued from the table end.
* Evaluation streams over spatial blocks of NO centres (recursive bisection,
  bounded neighbourhood-union metric).  Consecutive blocks form super-blocks
  whose fits and distinct metric pair blocks are evaluated once (a pool shared
  by the blocks); Wigner matrices are evaluated once per geometry on the
  de-duplicated pair list.  Centres of one element are contracted in batches
  over a common atom layout (block-sparse fits: AO on A x NO on C x aux on
  A u C; dense GEMMs), and each batch's symmetrised ``K`` is scattered into the
  dense ``nao^2`` output.  Memory is O(nao^2 + block), time O(N).
* Arithmetic is FP32-safe: the per-atom auxiliary basis is replaced by its
  Coulomb-orthonormal form (exact change of basis, per-l Cholesky of the
  on-site metric) and long FP32 inner sums are split into short partial
  products (batched GEMMs accumulate sequentially; see ``_mm``).
* The position derivative is a custom autograd function: the backward pass
  recomputes each super-block, forms dE/dfit and dE/dmetric by GEMMs, and pulls
  them back through chunked recomputation of interpolation and rotation.  No
  global tape is kept; the forward graph holds only the integer plan.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import os

import numpy as np
import torch

from model.nao.solid_harmonics import real_spherical_rotation, rotation_z_to_vector

FULL, LONG_RANGE = "full", "long_range"
CX_SR = 0.222036   # K_omega = CX_SR K_full + (1 - CX_SR) K_erf(omega)


# --------------------------------------------------------------------------- offline


@dataclass
class ElementData:
    symbol: str
    ao_shells: list[tuple[int, int]]          # (angular, contractions), PySCF order
    aux_shells: list[int]                     # angular momenta (uncontracted), PySCF order
    no_shells: list[tuple[int, int]]          # (angular, radial count) natural orbitals, contraction-major
    no_factor: np.ndarray                     # (n_ao, n_no), P0_X = L L^T
    aux_basis: list = field(repr=False, default_factory=list)

    @property
    def n_ao(self):
        return sum((2 * l + 1) * n for l, n in self.ao_shells)

    @property
    def n_aux(self):
        return sum(2 * l + 1 for l in self.aux_shells)

    @property
    def n_no(self):
        return sum((2 * l + 1) * n for l, n in self.no_shells)


def _atom(symbol, basis, coordinate=(0.0, 0.0, 0.0)):
    from pyscf import gto
    return gto.M(atom=[(symbol, coordinate)], basis={symbol: basis}, unit="Bohr", cart=False,
                 spin=int(gto.charge(symbol) % 2), verbose=0)


def natural_orbital_factor(mol, p0, tolerance=1e-10):
    """Pure-l, m-resolved factor of a spherical atomic block: P0 = L L^T.

    For each angular momentum the radial block (shared by all m) is diagonalized;
    columns are contraction-major ``(radial, m)`` so that the natural-orbital set
    rotates like a contracted PySCF shell.
    """
    shells, columns = [], []
    location = mol.ao_loc_nr()
    for l in sorted({int(mol.bas_angular(s)) for s in range(mol.nbas)}):
        rows = []                                  # AO indices of every radial function of angular l, per m
        for s in range(mol.nbas):
            if int(mol.bas_angular(s)) != l:
                continue
            start = location[s]
            for c in range(int(mol.bas_nctr(s))):
                rows.append(start + c * (2 * l + 1) + np.arange(2 * l + 1))
        rows = np.asarray(rows)                    # (radial, m)
        blocks = [p0[np.ix_(rows[:, m], rows[:, m])] for m in range(2 * l + 1)]
        if max(np.abs(b - blocks[0]).max() for b in blocks) > 1e-8:
            raise ValueError("P0 block is not spherical")
        w, u = np.linalg.eigh(blocks[0])
        keep = w > tolerance
        if not keep.any():
            continue
        u, w = u[:, keep], w[keep]
        shells.append((l, int(keep.sum())))
        for n in range(len(w)):
            for m in range(2 * l + 1):
                col = np.zeros(p0.shape[0])
                col[rows[:, m]] = u[:, n] * np.sqrt(w[n])
                columns.append(col)
    factor = np.stack(columns, axis=1)
    if np.abs(factor @ factor.T - p0).max() > 1e-8:
        raise ValueError("natural-orbital factor does not reproduce P0")
    return shells, factor


def element_data(symbol, p0_block, *, basis="def2-svpd", aux_beta=2.0):
    from pyscf.df import addons
    mol = _atom(symbol, basis)
    aux_basis = addons.aug_etb(mol, beta=aux_beta)[symbol]
    aux = _atom(symbol, aux_basis)
    no_shells, factor = natural_orbital_factor(mol, p0_block)
    return ElementData(
        symbol=symbol,
        ao_shells=[(int(mol.bas_angular(s)), int(mol.bas_nctr(s))) for s in range(mol.nbas)],
        aux_shells=[int(aux.bas_angular(s)) for s in range(aux.nbas)],
        no_shells=no_shells, no_factor=factor, aux_basis=aux_basis)


def _pair_molecules(a: ElementData, c: ElementData, separation, basis):
    from pyscf import gto
    atoms = [(a.symbol, (0.0, 0.0, 0.0)), (c.symbol, (0.0, 0.0, float(separation)))]
    spin = int((gto.charge(a.symbol) + gto.charge(c.symbol)) % 2)
    mol = gto.M(atom=atoms, basis={a.symbol: basis, c.symbol: basis}, unit="Bohr", cart=False,
                spin=spin, verbose=0)
    aux = gto.M(atom=atoms, basis={a.symbol: a.aux_basis, c.symbol: c.aux_basis}, unit="Bohr",
                cart=False, spin=spin, verbose=0)
    if a.symbol == c.symbol:   # one basis per element symbol
        aux = gto.M(atom=atoms, basis={a.symbol: a.aux_basis}, unit="Bohr", cart=False, spin=spin, verbose=0)
    return mol, aux


def fit_block(a: ElementData, c: ElementData, separation, basis):
    """D^{AC}[i, a, mu] at A=(0,0,0), C=(0,0,R): (n_ao_A, n_no_C, n_aux_A + n_aux_C)."""
    from pyscf.df import incore
    mol, aux = _pair_molecules(a, c, separation, basis)
    ao = mol.aoslice_by_atom()
    three = incore.aux_e2(mol, aux, intor="int3c2e", aosym="s1",
                          shls_slice=(ao[0][0], ao[0][1], ao[1][0], ao[1][1], 0, aux.nbas))
    three = three.reshape(a.n_ao, c.n_ao, -1)
    metric = aux.intor("int2c2e")
    fitted = np.linalg.solve(metric, three.reshape(-1, metric.shape[0]).T).T.reshape(three.shape)
    return np.einsum("ikm,ka->iam", fitted, c.no_factor)


def one_centre_fit(c: ElementData, basis):
    """D^{CC}[i, a, mu] (rotation invariant): products of C's AOs fitted on aux(C)."""
    from pyscf.df import incore
    mol, aux = _atom(c.symbol, basis), _atom(c.symbol, c.aux_basis)
    three = incore.aux_e2(mol, aux, intor="int3c2e", aosym="s1").reshape(c.n_ao, c.n_ao, -1)
    metric = aux.intor("int2c2e")
    fitted = np.linalg.solve(metric, three.reshape(-1, metric.shape[0]).T).T.reshape(three.shape)
    return np.einsum("ikm,ka->iam", fitted, c.no_factor)


def metric_block(x: ElementData, y: ElementData, separation, omega):
    """(V_omega[aux(X at 0), aux(Y at +z R)], d/dR of it)."""
    from pyscf import gto
    mx, my = _atom(x.symbol, x.aux_basis), _atom(y.symbol, y.aux_basis, (0.0, 0.0, float(separation)))
    with mx.with_range_coulomb(omega), my.with_range_coulomb(omega):
        value = gto.intor_cross("int2c2e_sph", mx, my)
        derivative = gto.intor_cross("int2c2e_ip1_sph", mx, my, comp=3)[2]
    return value, derivative


@dataclass
class CompressedRadialTable:
    """Cubic table over r = r0 + t*spacing of a fixed-shape block, nonzeros only."""
    shape: tuple[int, ...]
    index: torch.Tensor         # (nnz,) flat indices into prod(shape)
    coefficients: torch.Tensor  # (intervals, nnz, 4) ascending powers of t in [0,1]
    r0: float
    spacing: float

    @property
    def r_max(self):
        return self.r0 + self.spacing * self.coefficients.shape[0]

    def to(self, device=None, dtype=None):
        return CompressedRadialTable(self.shape, self.index.to(device),
                                     self.coefficients.to(device=device, dtype=dtype), self.r0, self.spacing)

    def evaluate(self, radius, *, compact=False):
        """(batch,) radii -> (batch, *shape) canonical blocks (differentiable in radius).

        ``compact`` tables vanish beyond their domain (fits of non-overlapping
        products); non-compact ones (Coulomb metrics) raise instead.
        """
        scaled = (radius - self.r0) / self.spacing
        beyond = radius > self.r_max
        if bool((scaled < 0).any()) or (not compact and bool(beyond.any())):
            raise ValueError(f"pair distance outside table domain [{self.r0}, {self.r_max}] bohr")
        interval = torch.floor(scaled).long().clamp(0, self.coefficients.shape[0] - 1)
        t = (scaled - interval).clamp(max=1.0)[:, None]
        c = self.coefficients[interval]                       # (batch, nnz, 4)
        values = c[..., 0] + t * (c[..., 1] + t * (c[..., 2] + t * c[..., 3]))
        values = values.masked_fill(beyond[:, None], 0.0)
        out = values.new_zeros(radius.shape[0], int(np.prod(self.shape)))
        out = out.index_copy(1, self.index, values)
        return out.reshape(radius.shape[0], *self.shape)


def _compress(samples, coefficients, r0, spacing, dtype, tolerance=1e-14):
    flat = samples.reshape(samples.shape[0], -1)
    keep = np.abs(flat).max(axis=0) > tolerance * max(1.0, np.abs(flat).max())
    index = np.nonzero(keep)[0]
    coeff = coefficients.reshape(coefficients.shape[0], -1, 4)[:, index]
    return CompressedRadialTable(tuple(samples.shape[1:]), torch.as_tensor(index),
                                 torch.as_tensor(coeff, dtype=dtype), float(r0), float(spacing))


def _spline_coefficients(radius, values):
    from scipy.interpolate import CubicSpline
    spline = CubicSpline(radius, values, axis=0)
    h = float(radius[1] - radius[0])
    c = spline.c                                               # (4, intervals, ...) descending powers
    return np.stack((c[3], c[2] * h, c[1] * h ** 2, c[0] * h ** 3), axis=-1)


def _hermite(values, derivatives, spacing):
    left, right = values[:-1], values[1:]
    dl, dr = derivatives[:-1] * spacing, derivatives[1:] * spacing
    return np.stack((left, dl, 3 * (right - left) - 2 * dl - dr, 2 * (left - right) + dl + dr), axis=-1)


@dataclass
class PairRIExchangeTables:
    elements: dict[str, ElementData]
    fit: dict[tuple[str, str], CompressedRadialTable]
    fit_self: dict[str, torch.Tensor]
    metric: dict[tuple[str, str, str], CompressedRadialTable]     # (X, Y, range), X <= Y in element order
    metric_self: dict[tuple[str, str], torch.Tensor]              # (X, range)
    omega: float
    basis: str
    aux_beta: float
    # Optional metric continuation {r0, spacing, metric: {(X, Y, range): Hermite coefficients}} that starts at
    # the end of ``metric``; not part of ``state()``.
    metric_extension: dict | None = None

    def state(self):
        def table(t):
            return dict(shape=t.shape, index=t.index, coefficients=t.coefficients, r0=t.r0, spacing=t.spacing)
        return dict(
            elements={k: dict(symbol=v.symbol, ao_shells=v.ao_shells, aux_shells=v.aux_shells,
                              no_shells=v.no_shells, no_factor=v.no_factor) for k, v in self.elements.items()},
            fit={k: table(v) for k, v in self.fit.items()}, fit_self=self.fit_self,
            metric={k: table(v) for k, v in self.metric.items()}, metric_self=self.metric_self,
            omega=self.omega, basis=self.basis, aux_beta=self.aux_beta)

    @classmethod
    def from_state(cls, state):
        def table(t):
            return CompressedRadialTable(tuple(t["shape"]), t["index"], t["coefficients"], t["r0"], t["spacing"])
        elements = {k: ElementData(v["symbol"], [tuple(s) for s in v["ao_shells"]], list(v["aux_shells"]),
                                   [tuple(s) for s in v["no_shells"]], np.asarray(v["no_factor"]))
                    for k, v in state["elements"].items()}
        return cls(elements, {tuple(k): table(v) for k, v in state["fit"].items()}, state["fit_self"],
                   {tuple(k): table(v) for k, v in state["metric"].items()}, state["metric_self"],
                   state["omega"], state["basis"], state["aux_beta"])


def build_pair_ri_exchange_tables(p0_blocks: dict[str, np.ndarray], *, basis="def2-svpd", aux_beta=2.0,
                                  omega=0.2, fit_r0=0.8, fit_r_max=20.0, fit_spacing=0.05,
                                  metric_r_max=25.0, metric_spacing=0.05, dtype=torch.float64,
                                  log=None, fit_pairs=None, metric_pairs=None, long_range=True):
    """Offline construction (PySCF integrals; never called by the runtime).

    ``fit_pairs`` (ordered (A, C)) and ``metric_pairs`` (unordered) restrict the two-centre tables to the element
    pairs that occur together (the transition-metal model: no metal-metal pairs in mononuclear complexes); every
    element keeps its one-centre fit and metric.  ``long_range=False`` (full-range exchange only, e.g. B3LYP) stores
    no erf metric: the long-range channel aliases the full-range tables (the same tensors, saved once) with
    ``omega = 0``, PySCF's full-range value, so ``operator(positions, c, 0)`` is exactly ``c K_full``."""
    symbols = tuple(p0_blocks)
    elements = {s: element_data(s, p0_blocks[s], basis=basis, aux_beta=aux_beta) for s in symbols}
    fit, fit_self, metric, metric_self = {}, {}, {}, {}
    if not long_range:
        omega = 0.0
    ranges = ((FULL, 0.0), (LONG_RANGE, omega)) if long_range else ((FULL, 0.0),)
    wanted_fit = None if fit_pairs is None else {tuple(q) for q in fit_pairs}
    wanted_metric = None if metric_pairs is None else {tuple(sorted(q, key=symbols.index)) for q in metric_pairs}
    radius = fit_r0 + fit_spacing * np.arange(int(np.ceil((fit_r_max - fit_r0) / fit_spacing)) + 1)
    for sa in symbols:
        for sc in symbols:
            if wanted_fit is not None and (sa, sc) not in wanted_fit:
                continue
            samples = np.stack([fit_block(elements[sa], elements[sc], r, basis) for r in radius])
            fit[(sa, sc)] = _compress(samples, _spline_coefficients(radius, samples), radius[0], fit_spacing, dtype)
            if log:
                log(f"fit {sa}-{sc}: {samples.shape[1:]} nnz {fit[(sa, sc)].index.numel()}")
        fit_self[sa] = torch.as_tensor(one_centre_fit(elements[sa], basis), dtype=dtype)
    radius = metric_spacing * np.arange(int(np.ceil(metric_r_max / metric_spacing)) + 1)
    radius[0] = 1e-6   # the derivative at exactly zero separation is undefined; the value is continuous
    for i, sx in enumerate(symbols):
        for sy in symbols[i:]:
            if wanted_metric is not None and (sx, sy) not in wanted_metric:
                continue
            for name, w in ranges:
                pairs = [metric_block(elements[sx], elements[sy], r, w) for r in radius]
                values = np.stack([p[0] for p in pairs])
                derivatives = np.stack([p[1] for p in pairs])
                metric[(sx, sy, name)] = _compress(values, _hermite(values, derivatives, metric_spacing),
                                                   0.0, metric_spacing, dtype)
            if not long_range:
                metric[(sx, sy, LONG_RANGE)] = metric[(sx, sy, FULL)]
            if log:
                log(f"metric {sx}-{sy}: nnz {metric[(sx, sy, FULL)].index.numel()}")
        for name, w in ranges:
            aux = _atom(sx, elements[sx].aux_basis)
            with aux.with_range_coulomb(w):
                metric_self[(sx, name)] = torch.as_tensor(aux.intor("int2c2e"), dtype=dtype)
        if not long_range:
            metric_self[(sx, LONG_RANGE)] = metric_self[(sx, FULL)]
    return PairRIExchangeTables(elements, fit, fit_self, metric, metric_self, float(omega), basis, float(aux_beta))


# --------------------------------------------------------------------------- runtime


def _shell_index(shells):
    """Per-l lists of (start offsets) for a contraction-major shell list [(l, n)]."""
    starts, offset = {}, 0
    for l, n in shells:
        for _ in range(n):
            starts.setdefault(l, []).append(offset)
            offset += 2 * l + 1
    return starts, offset


def pair_frame(vector):
    """Rotation taking +z to ``vector``, smooth on each hemisphere.

    rotation_z_to_vector (Rodrigues from +z) is singular at -z: near it the frame's
    azimuth turns as 1/sqrt(1 + u_z), which magnifies any departure of the tabulated
    blocks from exact axial symmetry into large spurious forces (QM9's standard
    orientation puts bonds on the axes).  For u_z < 0 the frame is built from -vector
    and composed with a pi rotation about x; the two differ only by a turn about the
    pair axis, to which the pair blocks are invariant.
    """
    north = rotation_z_to_vector(vector)
    flip = torch.diag(vector.new_tensor([1.0, -1.0, -1.0]))
    south = rotation_z_to_vector(-vector) @ flip
    return torch.where((vector[..., 2] >= 0)[..., None, None], north, south)


def _block_rotation(shells, rotation):
    """Block-diagonal PySCF real-spherical rotation for a shell list [(l, n)] (batch, dim, dim)."""
    starts, dim = _shell_index(shells)
    out = rotation.new_zeros(rotation.shape[0], dim, dim)
    for l, offsets in starts.items():
        block = real_spherical_rotation(l, rotation)               # (batch, 2l+1, 2l+1)
        width = 2 * l + 1
        idx = torch.as_tensor(offsets, device=rotation.device)[:, None] + torch.arange(width, device=rotation.device)
        rows = idx[:, :, None].expand(-1, width, width).reshape(-1)
        cols = idx[:, None, :].expand(-1, width, width).reshape(-1)
        values = block[:, None].expand(-1, len(offsets), width, width).reshape(rotation.shape[0], -1)
        out = out.index_put((torch.arange(rotation.shape[0], device=rotation.device)[:, None], rows[None], cols[None]),
                            values)
    return out


class _PairRotations:
    """Pair frames and real-spherical rotations of every ordered off-diagonal atom pair.

    Built once per geometry and shared by all element-pair groups and both ranges
    (the per-group recomputation was thousands of tiny kernel launches)."""

    def __init__(self, positions, slots, ii, jj, dtype):
        d = (positions[jj] - positions[ii]).to(dtype)
        self.frames, self.slots, self.wigner = pair_frame(d), slots, {}

    def block(self, shells, i, j):
        """_block_rotation(shells, pair_frame(R_j - R_i)) for the pairs (i, j)."""
        index = self.slots[i, j]
        starts, dim = _shell_index(shells)
        out = self.frames.new_zeros(len(index), dim, dim)
        for l, offsets in starts.items():
            if l not in self.wigner:
                self.wigner[l] = real_spherical_rotation(l, self.frames)
            block = self.wigner[l].index_select(0, index)
            width = 2 * l + 1
            idx = torch.as_tensor(offsets, device=out.device)[:, None] + torch.arange(width, device=out.device)
            rows = idx[:, :, None].expand(-1, width, width).reshape(-1)
            cols = idx[:, None, :].expand(-1, width, width).reshape(-1)
            values = block[:, None].expand(-1, len(offsets), width, width).reshape(len(index), -1)
            out = out.index_put((torch.arange(len(index), device=out.device)[:, None], rows[None], cols[None]),
                                values)
        return out


class DensePairRIExchangeReference:
    """Original dense evaluator (validation reference for small molecules only).

    K_full[P0], K_LR[P0] (AO, PySCF order) for one composition; differentiable in positions.
    Holds a dense (n_no, n_ao, n_aux) fit tensor and an n_aux^2 metric, and raises beyond
    the table range.  All scatter indices are fixed per composition.  The two large contractions
    (fit blocks x metric, and the pairing over natural orbitals and auxiliaries)
    run as single GEMMs, optionally in FP32 (``gemm_dtype``); tables, rotations
    and the returned operators stay in ``dtype``.
    """

    def __init__(self, tables: PairRIExchangeTables, symbols, *, device="cpu", dtype=torch.float64,
                 gemm_dtype=None):
        self.tables, self.symbols = tables, list(symbols)
        self.device, self.dtype = torch.device(device), dtype
        self.gemm_dtype = gemm_dtype or dtype
        el = [tables.elements[s] for s in self.symbols]
        natm = len(el)
        self.ao_offset = np.concatenate([[0], np.cumsum([e.n_ao for e in el])])
        self.aux_offset = np.concatenate([[0], np.cumsum([e.n_aux for e in el])])
        self.no_offset = np.concatenate([[0], np.cumsum([e.n_no for e in el])])
        self.n_ao, self.n_aux, self.n_no = int(self.ao_offset[-1]), int(self.aux_offset[-1]), int(self.no_offset[-1])
        present = set(self.symbols)
        off = [(i, j) for i in range(natm) for j in range(natm) if i != j]
        slots = np.full((natm, natm), -1)
        for n, (i, j) in enumerate(off):
            slots[i, j] = n
        self._pairs = (torch.as_tensor([q[0] for q in off], device=self.device),
                       torch.as_tensor([q[1] for q in off], device=self.device),
                       torch.as_tensor(slots, device=self.device))
        self.fit = {k: v.to(self.device, dtype) for k, v in tables.fit.items() if set(k) <= present}
        self.metric = {k: v.to(self.device, dtype) for k, v in tables.metric.items() if set(k[:2]) <= present}
        dev = self.device
        order = {s: i for i, s in enumerate(tables.elements)}

        def grid(rows, cols):
            r = torch.as_tensor(rows, device=dev)[:, None]
            c = torch.as_tensor(cols, device=dev)[None, :]
            return r, c

        # Metric: diagonal (one-centre) constants and per-element-pair groups of off-diagonal blocks.
        diag_rows, diag_cols, diag_values = [], [], {FULL: [], LONG_RANGE: []}
        for a in range(natm):
            idx = np.arange(self.aux_offset[a], self.aux_offset[a + 1])
            diag_rows.append(np.repeat(idx, len(idx)))
            diag_cols.append(np.tile(idx, len(idx)))
            for name in (FULL, LONG_RANGE):
                diag_values[name].append(tables.metric_self[(self.symbols[a], name)].reshape(-1))
        self._metric_diag = (torch.as_tensor(np.concatenate(diag_rows), device=dev),
                             torch.as_tensor(np.concatenate(diag_cols), device=dev),
                             {n: torch.cat(v).to(dev, dtype) for n, v in diag_values.items()})
        groups = {}
        for a in range(natm):
            for b in range(a + 1, natm):
                x, y = self.symbols[a], self.symbols[b]
                key, pair = ((x, y), (a, b)) if order[x] <= order[y] else ((y, x), (b, a))
                groups.setdefault(key, []).append(pair)
        self._metric_groups = []
        for (x, y), pairs in groups.items():
            i = torch.as_tensor([q[0] for q in pairs], device=dev)
            j = torch.as_tensor([q[1] for q in pairs], device=dev)
            rows = np.stack([np.arange(self.aux_offset[q[0]], self.aux_offset[q[0] + 1]) for q in pairs])
            cols = np.stack([np.arange(self.aux_offset[q[1]], self.aux_offset[q[1] + 1]) for q in pairs])
            r = torch.as_tensor(rows, device=dev)[:, :, None].expand(-1, -1, cols.shape[1])
            c = torch.as_tensor(cols, device=dev)[:, None, :].expand(-1, rows.shape[1], -1)
            self._metric_groups.append((x, y, i, j, r.reshape(-1), c.reshape(-1),
                                        [(l, 1) for l in tables.elements[x].aux_shells],
                                        [(l, 1) for l in tables.elements[y].aux_shells]))

        # Fits: stacked tensor F[(C, a), i, mu] of shape (n_no, n_ao, n_aux).
        self_rows, self_values = [], []
        for c in range(natm):
            e = el[c]
            no = np.arange(self.no_offset[c], self.no_offset[c + 1])
            ao = np.arange(self.ao_offset[c], self.ao_offset[c + 1])
            aux = np.arange(self.aux_offset[c], self.aux_offset[c + 1])
            # fit_self[i, a, mu] -> F[no(a), ao(i), aux(mu)]
            flat = (no[None, :, None] * self.n_ao + ao[:, None, None]) * self.n_aux + aux[None, None, :]
            self_rows.append(flat.reshape(-1))
            self_values.append(tables.fit_self[self.symbols[c]].reshape(-1))
        self._fit_self = (torch.as_tensor(np.concatenate(self_rows), device=dev),
                          torch.cat(self_values).to(dev, dtype))
        groups = {}
        for a in range(natm):
            for c in range(natm):
                if a != c:
                    groups.setdefault((self.symbols[a], self.symbols[c]), []).append((a, c))
        self._fit_groups = []
        for (sa, sc), pairs in groups.items():
            ea, ec = tables.elements[sa], tables.elements[sc]
            flats = []
            for a, c in pairs:
                no = np.arange(self.no_offset[c], self.no_offset[c + 1])
                ao = np.arange(self.ao_offset[a], self.ao_offset[a + 1])
                aux = np.concatenate([np.arange(self.aux_offset[a], self.aux_offset[a + 1]),
                                      np.arange(self.aux_offset[c], self.aux_offset[c + 1])])
                flats.append(((no[None, :, None] * self.n_ao + ao[:, None, None]) * self.n_aux
                              + aux[None, None, :]).reshape(-1))
            i = torch.as_tensor([q[0] for q in pairs], device=dev)
            j = torch.as_tensor([q[1] for q in pairs], device=dev)
            aux_shells = [(l, 1) for l in ea.aux_shells] + [(l, 1) for l in ec.aux_shells]
            self._fit_groups.append((sa, sc, i, j, torch.as_tensor(np.stack(flats), device=dev),
                                     ea.ao_shells, ec.no_shells, aux_shells))

    def _rotations(self, positions):
        ii, jj, slots = self._pairs
        return _PairRotations(positions, slots, ii, jj, self.dtype)

    def metrics(self, positions, rotations=None):
        """{range: (n_aux, n_aux)} aux Coulomb metrics."""
        rotations = rotations or self._rotations(positions)
        rows, cols, diag = self._metric_diag
        values = {name: positions.new_zeros(self.n_aux * self.n_aux, dtype=self.dtype).index_put(
            (rows * self.n_aux + cols,), diag[name]) for name in (FULL, LONG_RANGE)}
        for x, y, i, j, r, c, left_shells, right_shells in self._metric_groups:
            distance = torch.linalg.vector_norm((positions[j] - positions[i]).to(self.dtype), dim=-1)
            left, right = rotations.block(left_shells, i, j), rotations.block(right_shells, i, j)
            for name in (FULL, LONG_RANGE):
                blocks = (left.transpose(-1, -2) @ self.metric[(x, y, name)].evaluate(distance) @ right).reshape(-1)
                values[name] = values[name].index_put((r * self.n_aux + c,), blocks)
                values[name] = values[name].index_put((c * self.n_aux + r,), blocks)
        return {name: v.reshape(self.n_aux, self.n_aux) for name, v in values.items()}

    def fit_blocks(self, positions, rotations=None):
        """(n_no, n_ao, n_aux): lab-frame pair-RI coefficients, natural orbitals of each centre stacked."""
        rotations = rotations or self._rotations(positions)
        rows, values = self._fit_self
        f = positions.new_zeros(self.n_no * self.n_ao * self.n_aux, dtype=self.dtype).index_put((rows,), values)
        for sa, sc, i, j, flat, ao_shells, no_shells, aux_shells in self._fit_groups:
            d = (positions[j] - positions[i]).to(self.dtype)
            canon = self.fit[(sa, sc)].evaluate(torch.linalg.vector_norm(d, dim=-1), compact=True)
            lab = torch.einsum("bpi,bpqr->biqr", rotations.block(ao_shells, i, j), canon)
            lab = torch.einsum("bqa,biqr->biar", rotations.block(no_shells, i, j), lab)
            lab = torch.einsum("brm,biar->biam", rotations.block(aux_shells, i, j), lab)
            f = f.index_put((flat.reshape(-1),), lab.reshape(-1))
        return f.reshape(self.n_no, self.n_ao, self.n_aux)

    def operators(self, positions):
        """{range: K_omega[P0]} (n_ao, n_ao); positions in bohr, (natm, 3)."""
        positions = positions.to(self.device)
        rotations = self._rotations(positions)
        metrics = self.metrics(positions, rotations)
        f = self.fit_blocks(positions, rotations).to(self.gemm_dtype)
        stacked = torch.cat([metrics[FULL], metrics[LONG_RANGE]], dim=1).to(self.gemm_dtype)
        x = (f.reshape(-1, self.n_aux) @ stacked).reshape(self.n_no, self.n_ao, 2, self.n_aux)
        right = f.permute(1, 0, 2).reshape(self.n_ao, -1)
        out = {}
        for n, name in enumerate((FULL, LONG_RANGE)):
            k = (x[:, :, n].permute(1, 0, 2).reshape(self.n_ao, -1) @ right.T).to(self.dtype)
            out[name] = 0.5 * (k + k.T)
        return out


# --------------------------------------------------------------------------- linear-scaling runtime


def load_pair_ri_tables(path, extension=None, map_location="cpu", mmap=False):
    """PairRIExchangeTables from ``path`` plus the optional 25-35 bohr metric continuation file.  ``mmap`` maps the
    file instead of reading it (the transition-metal tables: only the element pairs a molecule touches are paged in)."""
    state = torch.load(path, map_location=map_location, weights_only=False, **({"mmap": True} if mmap else {}))
    tables = PairRIExchangeTables.from_state(state)
    if extension is not None:
        tables.metric_extension = torch.load(extension, map_location=map_location, weights_only=False)
    return tables


def _l_groups(shells):
    """Contiguous same-l runs [(l, offset, count)] of a contraction-major shell list [(l, n)], and its size."""
    groups, offset = [], 0
    for l, n in shells:
        l, n = int(l), int(n)
        if groups and groups[-1][0] == l:
            groups[-1] = (l, groups[-1][1], groups[-1][2] + n)
        else:
            groups.append((l, offset, n))
        offset += (2 * l + 1) * n
    return groups, offset


def _rotate_dim(x, dim, groups, wigner):
    """Real-spherical rotation of index ``dim`` of ``x`` (pair batch first): new[m'] = sum_m W_l[m, m'] x[m].

    Equivalent to contracting with the block-diagonal ``_block_rotation`` matrix, at
    O(sum (2l+1)^2) instead of O(dim^2) per element.
    """
    if all(l == 0 for l, _, _ in groups):
        return x
    xm = x.movedim(dim, -1)
    lead, batch = xm.shape[:-1], x.shape[0]
    pieces = []
    for l, offset, count in groups:
        width = 2 * l + 1
        piece = xm[..., offset:offset + count * width]
        if l > 0:
            piece = torch.bmm(piece.reshape(batch, -1, width), wigner[l]).reshape(*lead, count * width)
        pieces.append(piece)
    return torch.cat(pieces, -1).movedim(-1, dim)


def _mm_batched():
    """MLES_PAIR_RI_MM_BATCHED: "auto" (default) under the data-centre small-system rule (scripts.qm9_b97_tiled.
    small_system: <= 100 atoms on A100 / H100 / H200 / B200), "1" always, "0" never.  The batched form saves launches
    in the launch-bound small frames (H200 atorvastatin K0 force 422 -> 376 ms) but pads and copies its operands:
    in dense water the eager loop over views is faster (H200 K0 force W64 1238 -> 1138 ms, W128 4256 -> 3817 ms,
    alkane c96 285 -> 302 ms the other way; RTX 5090 c12 / c24 +0.8 / +0.9 ms)."""
    value = (os.environ.get("MLES_PAIR_RI_MM_BATCHED", "auto") or "auto").strip().lower()
    if value == "auto":
        from scripts.qm9_b97_tiled import small_system
        return small_system()
    return value != "0"


def _mm(a, b, block=512):
    """matmul with the inner dimension split into <= ``block``-term partial products.

    Batched FP32 GEMM kernels accumulate the whole inner dimension sequentially (no
    split-K), which for the 10^4-term contractions here costs ~10x the rounding error of
    one large GEMM; short partial sums restore it.
    """
    k = a.shape[-1]
    if k <= block + block // 2:
        return torch.matmul(a, b)
    if _mm_batched() and a.dim() >= 2 and b.dim() >= 2:
        # MLES_PAIR_RI_MM_BATCHED: the <= ``block``-term partial products as one batched GEMM over the split inner
        # dimension and one sum (5 launches instead of 2 k / block - 1); the same partial-sum structure
        nb = -(-k // block)
        pad = nb * block - k
        a_ = torch.nn.functional.pad(a, (0, pad)) if pad else a
        b_ = torch.nn.functional.pad(b, (0, 0, 0, pad)) if pad else b
        a_ = a_.unflatten(-1, (nb, block)).movedim(-2, -3)               # [..., nb, M, block]
        b_ = b_.unflatten(-2, (nb, block))                               # [..., nb, block, N]
        return torch.matmul(a_, b_).sum(-3)
    out = torch.matmul(a[..., :block], b[..., :block, :])
    for s in range(block, k, block):
        out = out + torch.matmul(a[..., s:s + block], b[..., s:s + block, :])
    return out


def _taper(r, cutoff, width):
    """C2 smoothstep: 1 below ``cutoff - width``, 0 above ``cutoff``."""
    x = ((r - (cutoff - width)) / width).clamp(0.0, 1.0)
    return 1.0 - x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)


def _wigner(frames, lmax):
    return {l: real_spherical_rotation(l, frames) for l in range(1, lmax + 1)}


# ---------------------------------------------------------------------------- compiled table evaluation
#
# The geometry part of the evaluator (pair frames, Wigner matrices, spline interpolation, tapers, real-spherical
# rotations) is a few hundred small elementwise / bmm launches per element-pair chunk, and its autograd backward
# (the K0 force through the retained tables) several times that: at 38 atoms (alkane c12) 600 of the forward's
# 776 launches and 1923 of the force's 2232 (RTX 5090).  MLES_PAIR_RI_COMPILE (default auto; TM family "0") evaluates
# them through torch.compile'd functions (the same operations; forward and backward fused by inductor).

_COMPILED = {}


def table_compile_enabled(device=None):
    """MLES_PAIR_RI_COMPILE: compiled Wigner / fit / metric chunk evaluation on CUDA devices; "auto" (default) under
    the data-centre small-system rule (scripts.qm9_b97_tiled.small_system: <= 100 atoms on A100 / H100 / H200 / B200,
    the launch-bound frames), "1" at every size, "0" eager.  Above that the compiled tables are within 1-3 % of the
    eager ones (H200 K0 force c96 279 vs 285 ms, W128 4176 vs 4256 ms) but every process pays their compilation at
    its first call (78 s at c96, 56 s at W128 with a warm inductor cache, 447 s cold at W256; M2's W64 cell on the RTX
    5090: K0 setup 101 s and K0 force 202 s instead of ~1 s), and M2 (periodic cells, no system size set) stays
    eager."""
    value = (os.environ.get("MLES_PAIR_RI_COMPILE", "auto") or "auto").strip().lower()
    if value == "0":
        return False
    if device is not None and torch.device(device).type != "cuda":
        return False
    if value == "auto":
        from scripts.qm9_b97_tiled import small_system
        return small_system()
    return True


def _rotation_data(lmax, dtype, device):
    """Per l = 1..lmax the sample points, Cartesian-to-spherical matrix and inverse of real_spherical_rotation, and
    the monomial powers (tensors passed to the compiled Wigner function, which builds the monomials by products)."""
    from model.nao.solid_harmonics import _torch_reference_polynomial_data
    data = [_torch_reference_polynomial_data(l, dtype, torch.device(device)) for l in range(1, lmax + 1)]
    return (tuple(x[0] for x in data), tuple(x[2] for x in data), tuple(x[3] for x in data),
            tuple(tuple(x[1]) for x in data))


def _wigner_math(d, samples: tuple, matrices: tuple, inverses: tuple, powers: tuple):
    """pair_frame + real_spherical_rotation(l) for l = 1..lmax, with monomials as products of coordinate powers."""
    frames = pair_frame(d)
    out = []
    for sample, matrix, left, pw in zip(samples, matrices, inverses, powers):
        rotated = torch.einsum("...ij,pj->...pi", frames, sample)
        x, y, z = rotated.unbind(-1)
        top = max(max(p) for p in pw)
        xs, ys, zs = [torch.ones_like(x)], [torch.ones_like(y)], [torch.ones_like(z)]
        for _ in range(top):
            xs.append(xs[-1] * x)
            ys.append(ys[-1] * y)
            zs.append(zs[-1] * z)
        cartesian = torch.stack([xs[lx] * ys[ly] * zs[lz] for lx, ly, lz in pw], dim=-1)
        out.append(torch.einsum("qp,...pr->...qr", left, cartesian @ matrix))
    return tuple(out)


def _fit_math(d, wigner, coefficients, index, r0: float, spacing: float, shape: tuple, cutoff: float, width: float,
              ao_groups: tuple, no_groups: tuple, aux_groups: tuple):
    """_FitRuntime.evaluate + the three rotations of _fit_chunk for pair vectors ``d`` and their Wigner rows."""
    r = torch.linalg.vector_norm(d, dim=-1)
    scaled = (r - r0) / spacing
    interval = torch.floor(scaled.detach()).long().clamp(0, coefficients.shape[0] - 1)
    t = (scaled - interval).clamp(0.0, 1.0)[:, None]
    c = coefficients[interval].to(r.dtype)
    values = (c[..., 0] + t * (c[..., 1] + t * (c[..., 2] + t * c[..., 3]))) * _taper(r, cutoff, width)[:, None]
    size = shape[0] * shape[1] * shape[2]
    canon = values.new_zeros(r.shape[0], size).index_copy(1, index, values).reshape(r.shape[0], *shape)
    w = {l + 1: v for l, v in enumerate(wigner)}
    x = _rotate_dim(canon, 1, ao_groups, w)
    x = _rotate_dim(x, 2, no_groups, w)
    return _rotate_dim(x, 3, aux_groups, w)


def _metric_math(d, wigner, coefficients, index, amplitude, power, weights, spacing: float, r_end: float,
                 shape: tuple, x_groups: tuple, y_groups: tuple):
    """_MetricRuntime.evaluate + the two rotations of _metric_chunk."""
    r = torch.linalg.vector_norm(d, dim=-1)
    scaled = r / spacing
    interval = torch.floor(scaled.detach()).long().clamp(0, coefficients.shape[0] - 1)
    t = (scaled - interval).clamp(0.0, 1.0)[:, None, None]
    c = coefficients[interval].to(r.dtype)                                        # (P, nnz, 2, 4)
    table = c[..., 0] + t * (c[..., 1] + t * (c[..., 2] + t * c[..., 3]))
    far = r.clamp(min=r_end)
    tail = amplitude.to(r.dtype) * (r_end / far)[:, None, None] ** power.to(r.dtype)[None, :, None]
    values = torch.where((r > r_end)[:, None, None], tail, table) @ weights      # (P, nnz, n_ch)
    n_ch = weights.shape[1]
    out = values.new_zeros(r.shape[0] * n_ch, shape[0] * shape[1])
    out = out.index_copy(1, index, values.transpose(1, 2).reshape(-1, values.shape[1]))
    canon = out.reshape(r.shape[0], n_ch, *shape)
    w = {l + 1: v for l, v in enumerate(wigner)}
    return _rotate_dim(_rotate_dim(canon, 2, x_groups, w), 3, y_groups, w)


class _PhaseTimer:
    """MLES_PAIR_RI_PROFILE=1: synchronized wall seconds per phase of the evaluator's forward / backward, accumulated in
    ``times`` (the evaluator's last_profile); otherwise free."""

    def __init__(self):
        import contextlib
        self.on = os.environ.get("MLES_PAIR_RI_PROFILE", "0") == "1"
        self.times = {}
        self._null = contextlib.nullcontext()

    def __call__(self, name):
        if not self.on:
            return self._null
        import contextlib
        import time

        @contextlib.contextmanager
        def scope():
            torch.cuda.synchronize()
            tick = time.perf_counter()
            yield
            torch.cuda.synchronize()
            self.times[name] = self.times.get(name, 0.0) + time.perf_counter() - tick
        return scope()


def _union_triton(m, part="extract"):
    """MLES_PAIR_RI_UNION_TRITON: Triton block copies (model/hybrid/pair_ri_triton.py; the same values) for the
    union metric's adjoint ("extract", default: both placements read and added into the pool gradient; RTX 5090 W64
    K0 force 0.44 -> 0.16 s in that step), also for its pair-block placements ("all": slower than torch's index_put on
    the RTX 5090, 0.34 vs 0.30 s at W64) or neither ("0")."""
    value = (os.environ.get("MLES_PAIR_RI_UNION_TRITON", "extract") or "extract").strip().lower()
    if value == "0" or (value == "extract" and part != "extract"):
        return False
    from model.hybrid import pair_ri_triton
    return pair_ri_triton.available(m)


def _compiled(name):
    if name not in _COMPILED:
        from scripts.qm9_b97_tiled import _raise_recompile_limit, _with_recompile_limit
        _raise_recompile_limit()
        function = dict(wigner=_wigner_math, fit=_fit_math, metric=_metric_math)[name]
        _COMPILED[name] = _with_recompile_limit(torch.compile(function, dynamic=True))
    return _COMPILED[name]


def _padded_call(function, d, wigner, *args):
    """``function(d, wigner, *args)`` (``wigner``: per-pair rows or None, then not passed) with a one-row batch padded
    to two rows (no size-1 specialization of the compiled graphs: every pair count shares one dynamic-shape variant
    per element pair)."""
    n = int(d.shape[0])
    if n == 1:
        d = torch.cat((d, d))
        if wigner is not None:
            wigner = tuple(torch.cat((v, v)) for v in wigner)
    out = function(d, *args) if wigner is None else function(d, wigner, *args)
    if n != 1:
        return out
    return tuple(v[:1] for v in out) if isinstance(out, tuple) else out[:1]


def neighbour_pairs(x, cutoff, *, brute_force_atoms=512):
    """Unordered atom pairs ``i < j`` with ``|x_i - x_j| < cutoff`` (GPU cell list; O(N) for fixed density)."""
    n, dev = x.shape[0], x.device
    empty = torch.zeros(0, dtype=torch.long, device=dev)
    if n < 2:
        return empty, empty
    if n <= brute_force_atoms:
        i, j = torch.nonzero(torch.triu(torch.cdist(x, x) < cutoff, 1), as_tuple=True)
        return i, j
    cell = torch.floor((x - x.min(0).values) / cutoff).long() + 1      # +1: neighbour offsets stay >= 0
    dims = cell.max(0).values + 2
    key = (cell[:, 0] * dims[1] + cell[:, 1]) * dims[2] + cell[:, 2]
    order = torch.argsort(key)
    occupied, counts = torch.unique_consecutive(key[order], return_counts=True)
    starts = torch.cumsum(counts, 0) - counts
    atoms = torch.arange(n, device=dev)
    ii, jj = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                target = key + (dx * dims[1] + dy) * dims[2] + dz
                slot = torch.searchsorted(occupied, target).clamp(max=occupied.numel() - 1)
                count = torch.where(occupied[slot] == target, counts[slot], 0)
                total = int(count.sum())
                if total == 0:
                    continue
                src = torch.repeat_interleave(atoms, count)
                first = torch.repeat_interleave(starts[slot] - (torch.cumsum(count, 0) - count), count)
                dst = order[first + torch.arange(total, device=dev)]
                keep = (src < dst) & (torch.linalg.vector_norm(x[src] - x[dst], dim=-1) < cutoff)
                ii.append(src[keep])
                jj.append(dst[keep])
    return (torch.cat(ii), torch.cat(jj)) if ii else (empty, empty)


def _orthonormal_factor(metric, groups):
    """Lower factor L (L L^T = metric) of a spherical one-centre auxiliary metric.

    Built per angular momentum from the radial block (identical for all m), so it
    commutes with real-spherical rotations and keeps the canonical m-selection
    sparsity of the pair tables.
    """
    out = torch.zeros_like(metric)
    for l, offset, count in groups:
        width = 2 * l + 1
        first = offset + width * torch.arange(count)
        factor = torch.linalg.cholesky(metric[first][:, first])
        for m in range(width):
            out[(first + m)[:, None], (first + m)[None, :]] = factor
    if float((out @ out.T - metric).abs().max()) > 1e-9 * float(metric.abs().max()):
        raise ValueError("one-centre auxiliary metric is not spherical")
    return out


class _ElementRuntime:
    """Element data on the device; with ``orthonormal`` the auxiliary basis is replaced by the
    Coulomb-orthonormal chi' = L^{-1} chi of its own full-range metric (an exact change of basis
    that removes the on-site ill-conditioning of the even-tempered set from the FP32 GEMMs)."""

    def __init__(self, data: ElementData, fit_self, metric_self, device, dtype, orthonormal):
        self.symbol = data.symbol
        self.ao_groups, self.n_ao = _l_groups(data.ao_shells)
        self.no_groups, self.n_no = _l_groups(data.no_shells)
        self.aux_groups, self.n_aux = _l_groups([(l, 1) for l in data.aux_shells])
        if (self.n_ao, self.n_no, self.n_aux) != (data.n_ao, data.n_no, data.n_aux):
            raise ValueError(f"{data.symbol}: inconsistent shell bookkeeping")
        self.aux_l = np.concatenate([[l] * (2 * l + 1) for l in data.aux_shells]).astype(np.int64)
        self.lmax = max(max(l for l, _ in data.ao_shells), max(l for l, _ in data.no_shells), max(data.aux_shells))
        fit_self = torch.as_tensor(fit_self).detach().cpu().double()
        metric_self = torch.stack([torch.as_tensor(metric_self[n]).detach().cpu().double() for n in (FULL, LONG_RANGE)])
        if orthonormal:
            self.factor = _orthonormal_factor(metric_self[0], self.aux_groups)          # chi = L chi'
            self.inverse = torch.linalg.solve_triangular(self.factor, torch.eye(self.n_aux, dtype=torch.float64),
                                                         upper=False)
            fit_self = fit_self @ self.factor
            metric_self = self.inverse @ metric_self @ self.inverse.T
        else:
            self.factor = self.inverse = None
        self.fit_self = fit_self.to(device, dtype)                                      # (n_ao, n_no, n_aux)
        self.metric_self = metric_self.to(device, dtype)                                # (2, n_aux, n_aux)


def _block_diagonal(*blocks):
    return torch.block_diag(*blocks)


class _FitRuntime:
    """Canonical fit block D^{AC}(r) with the smooth cutoff applied."""

    def __init__(self, table: CompressedRadialTable, ea: _ElementRuntime, ec: _ElementRuntime, device, dtype,
                 chunk=32):
        # ``dtype``: storage of the spline coefficients; evaluation runs in the dtype of ``r``.
        self.shape = tuple(int(s) for s in table.shape)
        self.size = int(np.prod(self.shape))
        self.r0, self.spacing, self.r_max = float(table.r0), float(table.spacing), float(table.r_max)
        index = table.index.to(device)
        coefficients = table.coefficients.to(device)
        if ea.factor is not None:      # D' = D blockdiag(L_A, L_C) on the auxiliary index
            factor = _block_diagonal(ea.factor, ec.factor).to(device)
            rows, a = self.size // self.shape[2], self.shape[2]
            mask = torch.zeros(self.size, device=device, dtype=torch.float64)
            mask[index] = 1.0
            support = ((mask.view(rows, a) @ (factor != 0).double()) > 0).reshape(-1)
            new_index = torch.nonzero(support).reshape(-1)
            # each transformed FP64 chunk goes straight into the storage-dtype table (the same values as casting the
            # concatenated FP64 table, without holding it: the transient was 2 x 8 bytes per stored coefficient)
            stored = torch.empty(coefficients.shape[0], new_index.numel(), 4, dtype=dtype, device=device)
            for s in range(0, coefficients.shape[0], chunk):
                c = coefficients[s:s + chunk].double()
                dense = c.new_zeros(c.shape[0], 4, self.size)
                dense[:, :, index] = c.transpose(1, 2)
                dense = (dense.view(c.shape[0], 4, rows, a) @ factor).view(c.shape[0], 4, self.size)
                stored[s:s + c.shape[0]] = dense[:, :, new_index].transpose(1, 2)
                del c, dense
            index, coefficients = new_index, stored
        self.index = index
        self.coefficients = coefficients.to(dtype=dtype)                                  # (intervals, nnz, 4)

    def evaluate(self, r, cutoff, width):
        scaled = (r - self.r0) / self.spacing
        interval = torch.floor(scaled.detach()).long().clamp(0, self.coefficients.shape[0] - 1)
        t = (scaled - interval).clamp(0.0, 1.0)[:, None]
        c = self.coefficients[interval].to(r.dtype)
        values = (c[..., 0] + t * (c[..., 1] + t * (c[..., 2] + t * c[..., 3]))) * _taper(r, cutoff, width)[:, None]
        out = values.new_zeros(r.shape[0], self.size).index_copy(1, self.index, values)
        return out.reshape(r.shape[0], *self.shape)


class _MetricRuntime:
    """V_full and V_erf blocks between aux(X at 0) and aux(Y at +z r) for all r.

    Hermite tables (0-25 bohr, optional continuation to 35 bohr), then each entry
    continues as its exact multipole asymptote A / r^(l_Q + l_R + 1), matched in
    value at the table end (the derivative there agrees to <= 4e-11 relative with
    the 35-bohr continuation; to 3e-5 for the erf metric without it).
    """

    def __init__(self, tables: PairRIExchangeTables, x, y, ex: _ElementRuntime, ey: _ElementRuntime, device, dtype,
                 chunk=16):
        full, lr = tables.metric[(x, y, FULL)], tables.metric[(x, y, LONG_RANGE)]
        if full.shape != lr.shape or full.r0 != 0.0 or lr.r0 != 0.0 or full.spacing != lr.spacing:
            raise ValueError("metric tables of both ranges must share their grid")
        self.shape = tuple(int(s) for s in full.shape)
        size = self.shape[0] * self.shape[1]
        index = np.union1d(full.index.cpu().numpy(), lr.index.cpu().numpy())
        parts = [full.coefficients.shape[0]]
        ext = tables.metric_extension
        if ext is not None:
            if abs(ext["r0"] - full.r_max) > 1e-9 or abs(ext["spacing"] - full.spacing) > 1e-12:
                raise ValueError("metric continuation does not start at the table end")
            parts.append(ext["metric"][(x, y, FULL)].shape[0])
        # assembled on the device (the same FP64 values; the host assembly of these [intervals, nnz, 2, 4] arrays took
        # most of a cold evaluator's time at def2-TZVP)
        coefficients = torch.zeros(sum(parts), len(index), 2, 4, dtype=torch.float64, device=device)
        for n, (name, table) in enumerate(((FULL, full), (LONG_RANGE, lr))):
            column = torch.as_tensor(np.searchsorted(index, table.index.cpu().numpy()), device=device)
            coefficients[:parts[0], column, n] = table.coefficients.detach().to(device).double()
            if ext is not None:
                coefficients[parts[0]:, column, n] = torch.as_tensor(ext["metric"][(x, y, name)]).to(device).double()
        index = torch.as_tensor(index, device=device)
        if ex.factor is not None:      # V' = L_X^{-1} V L_Y^{-T}
            left, right = ex.inverse.to(device), ey.inverse.to(device)
            mask = torch.zeros(size, device=device, dtype=torch.float64)
            mask[index] = 1.0
            support = ((left != 0).double() @ mask.view(self.shape) @ (right != 0).double().T) > 0
            new_index = torch.nonzero(support.reshape(-1)).reshape(-1)
            # transformed FP64 chunks go straight into the storage-dtype table (as _FitRuntime); the asymptote
            # amplitude below reads the FP64 last interval
            stored = torch.empty(coefficients.shape[0], new_index.numel(), 2, 4, dtype=dtype, device=device)
            last = None
            for s in range(0, coefficients.shape[0], chunk):
                c = coefficients[s:s + chunk]
                dense = c.new_zeros(c.shape[0], 8, size)
                dense[:, :, index] = c.reshape(c.shape[0], -1, 8).transpose(1, 2)
                dense = left @ dense.view(c.shape[0], 8, *self.shape) @ right.T
                block = dense.reshape(c.shape[0], 8, size)[:, :, new_index].transpose(1, 2).reshape(c.shape[0], -1, 2, 4)
                stored[s:s + c.shape[0]] = block
                last = block[-1].clone()
                del c, dense, block
            del coefficients
            index, coefficients, final = new_index, stored, last
        else:
            final = coefficients[-1]
        self.spacing = float(full.spacing)
        self.r_end = self.spacing * coefficients.shape[0]
        amplitude = final.sum(-1)                                                         # (nnz, 2) value at r_end
        rows, cols = (index // self.shape[1]).cpu().numpy(), (index % self.shape[1]).cpu().numpy()
        power = torch.as_tensor(ex.aux_l[rows] + ey.aux_l[cols] + 1, dtype=torch.float64)
        self.index = index
        self.coefficients = coefficients.to(dtype)
        self.amplitude, self.power = amplitude.to(dtype), power.to(device, dtype)

    def evaluate(self, r, weights):
        """(P,) radii, (2, n_ch) range weights -> (P, n_ch, a_x, a_y) canonical blocks."""
        scaled = r / self.spacing
        interval = torch.floor(scaled.detach()).long().clamp(0, self.coefficients.shape[0] - 1)
        t = (scaled - interval).clamp(0.0, 1.0)[:, None, None]
        c = self.coefficients[interval].to(r.dtype)                                        # (P, nnz, 2, 4)
        table = c[..., 0] + t * (c[..., 1] + t * (c[..., 2] + t * c[..., 3]))
        far = r.clamp(min=self.r_end)
        tail = self.amplitude.to(r.dtype) * (self.r_end / far)[:, None, None] ** self.power.to(r.dtype)[None, :, None]
        values = torch.where((r > self.r_end)[:, None, None], tail, table) @ weights      # (P, nnz, n_ch)
        n_ch = weights.shape[1]
        out = values.new_zeros(r.shape[0] * n_ch, self.shape[0] * self.shape[1])
        out = out.index_copy(1, self.index, values.transpose(1, 2).reshape(-1, values.shape[1]))
        return out.reshape(r.shape[0], n_ch, *self.shape)


_TABLE_TENSORS = ("index", "coefficients", "amplitude", "power")


def _table_bytes(runtime):
    return sum(t.numel() * t.element_size() for t in (getattr(runtime, n, None) for n in _TABLE_TENSORS)
               if t is not None)


def _move_table(runtime, device):
    """Move a fit / metric runtime's tensors (pinned host memory for the CPU side: fast reloads)."""
    for name in _TABLE_TENSORS:
        t = getattr(runtime, name, None)
        if t is None:
            continue
        if device.type == "cpu":
            host = torch.empty(t.shape, dtype=t.dtype, pin_memory=torch.cuda.is_available())
            host.copy_(t)
            setattr(runtime, name, host)
        else:
            setattr(runtime, name, t.to(device, non_blocking=True))


class _RuntimeTables:
    """Device copies of the tables an evaluator needs, built lazily and shared by all compositions.

    ``offload`` moves them to pinned host memory (the orthonormalized FP32 tables, so a reload is one copy instead
    of a rebuild from the stored tables); host copies beyond ``host_bytes`` are dropped, least recently used first.
    """

    def __init__(self, tables: PairRIExchangeTables, device, dtype, orthonormal, storage=None):
        self.tables, self.device, self.dtype, self.orthonormal = tables, torch.device(device), dtype, orthonormal
        self.storage = storage or dtype
        self.order = {s: i for i, s in enumerate(tables.elements)}
        self._elements, self._fits, self._metrics = {}, {}, {}
        self._host = {}            # ("fit" | "metric", key) -> use counter of the tables currently on the host
        self._clock = 0

    def _resident(self, kind, key, runtime):
        self._clock += 1
        if (kind, key) in self._host:
            _move_table(runtime, self.device)
        self._host.pop((kind, key), None)
        runtime._last_use = self._clock
        return runtime

    def device_bytes(self):
        return sum(_table_bytes(r) for kind, store in (("fit", self._fits), ("metric", self._metrics))
                   for key, r in store.items() if (kind, key) not in self._host)

    def offload(self, host_bytes=None):
        """Device tables -> pinned host memory, keeping at most ``host_bytes`` there (default MLES_PAIR_RI_HOST_GB,
        8 GiB; 0 drops them)."""
        import os
        if self.device.type == "cpu":            # host tables already
            return
        if host_bytes is None:
            host_bytes = float(os.environ.get("MLES_PAIR_RI_HOST_GB", "8")) * 2 ** 30
        stores = {"fit": self._fits, "metric": self._metrics}
        if host_bytes > 0:
            for kind, store in stores.items():
                for key, runtime in store.items():
                    if (kind, key) not in self._host:
                        _move_table(runtime, torch.device("cpu"))
                        self._host[(kind, key)] = runtime._last_use if hasattr(runtime, "_last_use") else 0
            if torch.cuda.is_available():
                torch.cuda.current_stream().synchronize()
        else:
            for store in stores.values():
                store.clear()
            self._host.clear()
            return
        used = sum(_table_bytes(stores[kind][key]) for kind, key in self._host)
        for kind, key in sorted(self._host, key=self._host.get):         # least recently used first
            if used <= host_bytes:
                break
            used -= _table_bytes(stores[kind][key])
            del stores[kind][key]
            del self._host[(kind, key)]

    def element(self, s) -> _ElementRuntime:
        if s not in self._elements:
            t = self.tables
            self._elements[s] = _ElementRuntime(t.elements[s], t.fit_self[s],
                                                {n: t.metric_self[(s, n)] for n in (FULL, LONG_RANGE)},
                                                self.device, self.dtype, self.orthonormal)
        return self._elements[s]

    def fit(self, sa, sc) -> _FitRuntime:
        if (sa, sc) not in self._fits:
            self._fits[(sa, sc)] = _FitRuntime(self.tables.fit[(sa, sc)], self.element(sa), self.element(sc),
                                               self.device, self.storage)
        return self._resident("fit", (sa, sc), self._fits[(sa, sc)])

    def metric(self, sx, sy) -> _MetricRuntime:
        if (sx, sy) not in self._metrics:
            self._metrics[(sx, sy)] = _MetricRuntime(self.tables, sx, sy, self.element(sx), self.element(sy),
                                                     self.device, self.storage)
        return self._resident("metric", (sx, sy), self._metrics[(sx, sy)])


def _runtime_tables(tables, device, dtype, orthonormal=True, storage=None):
    cache = tables.__dict__.setdefault("_runtime_cache", {})
    key = (str(torch.device(device)), dtype, bool(orthonormal), storage or dtype)
    if key not in cache:
        cache[key] = _RuntimeTables(tables, device, dtype, bool(orthonormal), storage)
    return cache[key]


class _Ref:
    """Placeholder for a slice of the plan's single device upload."""
    __slots__ = ("start", "stop")

    def __init__(self, start, stop):
        self.start, self.stop = start, stop


class _Uploader:
    """Collects the plan's integer index arrays and moves them to the device in one transfer
    (hundreds of small host-to-device copies stall behind other work on a shared GPU)."""

    def __init__(self):
        self.parts, self.size = [], 0

    def __call__(self, values):
        a = np.asarray(values, dtype=np.int64).reshape(-1)
        ref = _Ref(self.size, self.size + len(a))
        self.parts.append(a)
        self.size += len(a)
        return ref

    def resolve(self, obj, device):
        buffer = torch.as_tensor(np.concatenate(self.parts) if self.parts else np.zeros(0, np.int64), device=device)

        def walk(x):
            if isinstance(x, _Ref):
                return buffer[x.start:x.stop]
            if isinstance(x, list):
                return [walk(v) for v in x]
            if isinstance(x, tuple):
                return tuple(walk(v) for v in x)
            if isinstance(x, (_Batch, _Block, _Super, _Plan)):
                for name in x.__dataclass_fields__:
                    setattr(x, name, walk(getattr(x, name)))
            return x
        return walk(obj)


@dataclass
class _Batch:
    """NO centres of one element contracted together in a common element-major atom layout L.

    Each centre's fit is laid out over all of L (zero rows for atoms outside its
    neighbourhood); batches are formed only while that padding stays cheap.
    """
    symbol: str
    m: int
    layout: list                       # [(symbol, count, ao offset, aux offset)] element-major over L
    n_ao: int
    n_aux: int
    metric_index: torch.Tensor | None  # U-local auxiliary indices of L (None: L is U, same order)
    ao_index: torch.Tensor             # global AO indices of L
    slot: torch.Tensor                 # (m,) position of each centre among the atoms of its element in L
    pieces: list                       # [(fit-group key, start, stop in group, centre index (P,), A position (P,))]

    def entry(self, symbol):
        return next(e for e in self.layout if e[0] == symbol)


@dataclass
class _Block:
    """Spatial block of NO centres sharing one dense neighbourhood-union metric."""
    n_aux: int                         # auxiliary functions of the neighbourhood union U
    slabs: dict                        # symbol -> (aux start in U, atom count, n_aux), element-major
    self_groups: list                  # [(symbol, positions in the element slab)]
    metric_place: list                 # [((X symbol, Y symbol), pool rows, X positions, Y positions)]
    batches: list
    fit_lists: dict = None             # planning only: (A symbol, C symbol) -> (A atoms, C atoms)
    metric_pairs: dict = None          # planning only: (X symbol, Y symbol) -> (X atoms, Y atoms, X pos, Y pos)
    complete: bool = False             # every atom pair of the union is placed (single-centre blocks): no zero fill


@dataclass
class _Super:
    """Consecutive blocks whose tables are evaluated together: fits of all their centres and a pool of
    the distinct metric pair blocks they need (each evaluated once and shared by the blocks)."""
    fit_groups: list                   # [((A symbol, C symbol), plan pair rows)]
    pool_groups: list                  # [((X symbol, Y symbol), plan pair rows)]
    blocks: list


@dataclass
class _Plan:
    """One geometry: super-blocks plus the de-duplicated oriented pair list (vectors R[dst] - R[src]) whose
    Wigner matrices are evaluated once and shared."""
    supers: list
    pair_src: object
    pair_dst: object


class _PairRIFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, positions, engine, channels):
        plan = engine.plan(positions, n_channels=len(channels))
        ctx.engine, ctx.plan, ctx.channels = engine, plan, channels
        ctx.save_for_backward(positions)
        # engines overriding _forward (the periodic folded engine) keep the two-pass backward
        if type(engine)._forward is not PairRIExchangeReference._forward:
            ctx.retained = None
            return engine._forward(positions.detach(), plan, channels)
        retain = positions.requires_grad and engine._retain_tables(plan, len(channels))
        # retained compiled tables (MLES_PAIR_RI_COMPILE) serve one force request: _backward_retained's note
        ctx.retain_once = retain and table_compile_enabled(engine.device)
        k, ctx.retained = engine._forward(positions.detach(), plan, channels, retain=retain)
        return k

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        positions, = ctx.saved_tensors
        if ctx.retained is not None:
            g = ctx.engine._backward_retained(ctx.plan, ctx.channels, grad, ctx.retained, keep=not ctx.retain_once)
            if ctx.retain_once:
                ctx.retained = None          # later requests of this context re-evaluate the tables (_backward)
        else:
            g = ctx.engine._backward(positions.detach(), ctx.plan, ctx.channels, grad)
        return g.to(positions.dtype), None, None


class PairRIExchangeReference:
    """Linear-scaling K_full[P0], K_LR[P0] (AO, PySCF order) for one composition; differentiable in positions.

    ``fit_cutoff``/``fit_taper`` (bohr): smooth pair-fit cutoff.  ``block_atoms``/``block_aux``
    bound the NO-centre blocks (a block holds its neighbourhood-union metric,
    ``n_ch * block_aux^2`` numbers).  Centres of one element are batched while the padded
    contraction costs at most ``batch_waste`` times the unpadded one and its work array stays
    below ``batch_bytes``.  Consecutive blocks form super-blocks whose distinct metric pair blocks
    are evaluated once and shared (pool and fits each bounded by ``pool_bytes``).  ``chunk_pairs`` bounds table-evaluation batches.  ``orthonormal_aux``
    evaluates in the per-atom Coulomb-orthonormal auxiliary basis (an exact change of basis).
    ``table_dtype`` stores the spline tables (default ``dtype``; e.g. FP32 storage with FP64 arithmetic).
    """

    def __init__(self, tables: PairRIExchangeTables, symbols, *, device="cpu", dtype=torch.float64,
                 gemm_dtype=None, fit_cutoff=16.0, fit_taper=2.0, block_atoms=64, block_aux=8000,
                 batch_waste=1.3, batch_bytes=2 ** 28, pool_bytes=2 ** 28, chunk_pairs=128, orthonormal_aux=True,
                 table_dtype=None):
        self.tables, self.symbols = tables, list(symbols)
        self.device, self.dtype = torch.device(device), dtype
        self.gemm_dtype = gemm_dtype or dtype
        self.fit_cutoff, self.fit_taper = float(fit_cutoff), float(fit_taper)
        self.block_atoms, self.block_aux = int(block_atoms), int(block_aux)
        self.batch_waste, self.batch_bytes, self.chunk_pairs = float(batch_waste), int(batch_bytes), int(chunk_pairs)
        self.pool_bytes = int(pool_bytes)
        self.rt = _runtime_tables(tables, self.device, dtype, orthonormal_aux, table_dtype)
        el = [self.rt.element(s) for s in self.symbols]
        self.present = sorted(set(self.symbols), key=self.rt.order.get)
        counts = {s: self.symbols.count(s) for s in self.present}
        pairs = []
        for sa in self.present:
            for sc in self.present:
                try:
                    fit = self.rt.fit(sa, sc)
                except KeyError:
                    # mononuclear tables (transition-metal complexes) hold no metal-metal pair: a same-element pair
                    # of an element with one atom never occurs between distinct atoms
                    if sa == sc and counts[sa] == 1:
                        continue
                    raise
                pairs.append(fit)
                if self.fit_cutoff > fit.r_max + 1e-9:
                    raise ValueError(f"fit_cutoff {fit_cutoff} exceeds the {sa}-{sc} fit table "
                                     f"({fit.r_max} bohr)")
        self.fit_r0 = max(fit.r0 for fit in pairs)
        self.atom_ao = np.array([e.n_ao for e in el])
        self.atom_aux = np.array([e.n_aux for e in el])
        self.atom_no = np.array([e.n_no for e in el])
        self.ao_offset = np.concatenate([[0], np.cumsum(self.atom_ao)])
        self.n_ao, self.n_aux, self.n_no = int(self.atom_ao.sum()), int(self.atom_aux.sum()), int(self.atom_no.sum())
        self.rank = np.array([self.rt.order[s] for s in self.symbols])
        self.lmax = max(e.lmax for e in el)
        self.last_plan_stats = {}

    # ------------------------------------------------------------------ public API

    def release_device_tables(self, host_bytes=None):
        """Move the device copies of the fit and metric tables (the largest part of the evaluator's memory for the
        transition-metal def2-TZVP tables: GiBs per composition) to pinned host memory (_RuntimeTables.offload; LRU
        within MLES_PAIR_RI_HOST_GB, 0 drops them); the next evaluation reloads the ones it reads.  They are shared
        by the evaluators of every composition in the process (_runtime_tables)."""
        self.rt.offload(host_bytes)

    def device_table_bytes(self):
        """Bytes of the device fit / metric tables currently held (all compositions of the process)."""
        return self.rt.device_bytes()

    def operators(self, positions):
        """{range: K_omega[P0]} (n_ao, n_ao); positions in bohr, (natm, 3)."""
        k = _PairRIFunction.apply(positions.to(self.device), self, ((1.0, 0.0), (0.0, 1.0)))
        return {FULL: k[0], LONG_RANGE: k[1]}

    def operator(self, positions, full_weight=CX_SR, long_range_weight=1.0 - CX_SR):
        """``full_weight K_full + long_range_weight K_LR`` at the cost of one range."""
        return _PairRIFunction.apply(positions.to(self.device), self,
                                     ((float(full_weight), float(long_range_weight)),))[0]

    # ------------------------------------------------------------------ plan (integer bookkeeping)

    def plan(self, positions, n_channels=2):
        """Neighbour lists, NO-centre blocks, super-blocks and contraction batches for one geometry."""
        x = positions.detach().to(self.device, torch.float64)
        natm = x.shape[0]
        if natm != len(self.symbols):
            raise ValueError("positions do not match the composition")
        i, j = neighbour_pairs(x, self.fit_cutoff)
        xyz = x.cpu().numpy()
        i, j = i.cpu().numpy(), j.cpu().numpy()
        if len(i) and float(np.linalg.norm(xyz[i] - xyz[j], axis=-1).min()) < self.fit_r0:
            raise ValueError(f"pair distance below the fit table start ({self.fit_r0} bohr)")
        src, dst = np.concatenate([i, j]), np.concatenate([j, i])
        order = np.lexsort((dst, src))
        src, dst = src[order], dst[order]
        ptr = np.searchsorted(src, np.arange(natm + 1))
        neigh = [dst[ptr[c]:ptr[c + 1]] for c in range(natm)]
        closed = [np.union1d([c], neigh[c]) for c in range(natm)]
        up = _Uploader()
        partition = self._partition(xyz, closed)
        self._plan_waste = self._waste(len(partition))
        if os.environ.get("MLES_PAIR_RI_PLAN_LOOPS", "0") == "1":     # the reference (per-atom Python loops) planner
            blocks = [self._block(b, neigh, closed, n_channels, up) for b in partition]
        else:
            csr = (ptr, dst, np.concatenate(closed), np.concatenate([[0], np.cumsum([len(c) for c in closed])]))
            blocks = [self._block_vectorized(b, closed, csr, n_channels, up) for b in partition]
        supers, codes = [], []
        for group in self._super_groups(blocks, n_channels):
            supers.append(self._super(group, natm, up, codes))
        codes = np.concatenate(codes) if codes else np.zeros(0, np.int64)
        unique, inverse = np.unique(codes, return_inverse=True)
        start = 0
        for sup in supers:                       # rows of each group in the de-duplicated plan pair list
            for groups in (sup.fit_groups, sup.pool_groups):
                for n, (key, count) in enumerate(groups):
                    groups[n] = (key, up(inverse[start:start + count]))
                    start += count
        plan = up.resolve(_Plan(supers, up(unique // natm), up(unique % natm)), self.device)
        self.last_plan_stats = dict(
            atoms=natm, fit_pairs=int(len(src)), blocks=len(blocks), super_blocks=len(supers),
            batches=sum(len(b.batches) for b in blocks), max_union_aux=max(b.n_aux for b in blocks),
            mean_neighbourhood_atoms=float(np.mean([len(c) for c in closed])),
            metric_pair_uses=sum(len(m[1]) for b in blocks for m in b.metric_place),
            metric_pair_evaluations=sum(int(g[1].shape[0]) for sp in supers for g in sp.pool_groups),
            unique_pairs=int(len(unique)))
        return plan

    def _pair_bytes(self, sx, sy, n_channels):
        return n_channels * self.rt.element(sx).n_aux * self.rt.element(sy).n_aux * (torch.finfo(self.gemm_dtype).bits // 8)

    def _pool_bytes(self):
        """The super-block pool budget: MLES_PAIR_RI_POOL_GB when set (read per plan), else ``pool_bytes``."""
        value = float(os.environ.get("MLES_PAIR_RI_POOL_GB", "0") or 0)
        return int(value * 2 ** 30) if value > 0 else self.pool_bytes

    def _super_groups(self, blocks, n_channels):
        """Consecutive blocks (spatial order) grouped while their distinct metric pairs, and separately
        their fit blocks, each fit ``pool_bytes`` (the backward also holds the gradients of both)."""
        word = torch.finfo(self.gemm_dtype).bits // 8
        pool_bytes = self._pool_bytes()

        def fit_bytes(blk):
            return sum(len(a) * self.rt.element(sa).n_ao * self.rt.element(sc).n_no
                       * (self.rt.element(sa).n_aux + self.rt.element(sc).n_aux) * word
                       for (sa, sc), (a, _) in blk.fit_lists.items())

        def pair_codes(blk):
            return {code: key for key, (gx, gy, _, _) in blk.metric_pairs.items()
                    for code in (gx.astype(np.int64) << 32 | gy.astype(np.int64)).tolist()}

        if os.environ.get("MLES_PAIR_RI_PLAN_LOOPS", "0") != "1":
            return self._super_groups_arrays(blocks, n_channels, fit_bytes)
        out, cur, seen, used, fits = [], [], set(), 0, 0
        for blk in blocks:
            new = {code: key for code, key in pair_codes(blk).items() if code not in seen}
            extra = sum(self._pair_bytes(*key, n_channels) for key in new.values())
            fb = fit_bytes(blk)
            if cur and (used + extra > pool_bytes or fits + fb > pool_bytes):
                out.append(cur)
                cur, seen, used, fits = [], set(), 0, 0
                new = pair_codes(blk)
                extra = sum(self._pair_bytes(*key, n_channels) for key in new.values())
            cur.append(blk)
            seen.update(new)
            used += extra
            fits += fb
        if cur:
            out.append(cur)
        return out

    def _super_groups_arrays(self, blocks, n_channels, fit_bytes):
        """_super_groups with a boolean seen-pair table in place of the per-pair dictionaries (the same grouping)."""
        natm = len(self.symbols)
        pool_bytes = self._pool_bytes()
        seen = np.zeros(natm * natm, dtype=bool)
        touched = []

        def block_pairs(blk):
            codes, sizes = [], []
            for key, (gx, gy, _, _) in blk.metric_pairs.items():
                codes.append(gx.astype(np.int64) * natm + gy)
                sizes.append(np.full(len(gx), self._pair_bytes(*key, n_channels), dtype=np.int64))
            if not codes:
                return np.zeros(0, np.int64), np.zeros(0, np.int64)
            return np.concatenate(codes), np.concatenate(sizes)

        out, cur, used, fits = [], [], 0, 0
        for blk in blocks:
            codes, sizes = block_pairs(blk)
            fresh = ~seen[codes]
            extra = int(sizes[fresh].sum())
            fb = fit_bytes(blk)
            if cur and (used + extra > pool_bytes or fits + fb > pool_bytes):
                out.append(cur)
                for t in touched:
                    seen[t] = False
                cur, touched, used, fits = [], [], 0, 0
                fresh = np.ones(len(codes), dtype=bool)
                extra = int(sizes.sum())
            cur.append(blk)
            seen[codes] = True
            touched.append(codes)
            used += extra
            fits += fb
        if cur:
            out.append(cur)
        return out

    def _super(self, blocks, natm, up, codes):
        """Fit groups and the metric-pair pool of consecutive blocks; offsets of each block into them."""
        fit_groups, pool_groups = {}, {}
        for key in sorted({k for blk in blocks for k in blk.fit_lists},
                          key=lambda k: (self.rt.order[k[1]], self.rt.order[k[0]])):
            offset, a_all, c_all = 0, [], []
            for blk in blocks:                  # block-local piece offsets become super-block offsets
                if key not in blk.fit_lists:
                    continue
                a_atoms, c_atoms = blk.fit_lists[key]
                if offset:
                    for batch in blk.batches:
                        batch.pieces = [(k, p0 + offset, p1 + offset, ii, kk) if k == key else (k, p0, p1, ii, kk)
                                        for k, p0, p1, ii, kk in batch.pieces]
                a_all.append(a_atoms)
                c_all.append(c_atoms)
                offset += len(a_atoms)
            codes.append(np.concatenate(a_all) * natm + np.concatenate(c_all))
            fit_groups[key] = offset
        for key in sorted({k for blk in blocks for k in blk.metric_pairs},
                          key=lambda k: (self.rt.order[k[0]], self.rt.order[k[1]])):
            parts = [blk.metric_pairs[key] for blk in blocks if key in blk.metric_pairs]
            pair_codes = np.concatenate([gx.astype(np.int64) * natm + gy for gx, gy, _, _ in parts])
            unique, inverse = np.unique(pair_codes, return_inverse=True)
            codes.append(unique)
            pool_groups[key] = len(unique)
            start = 0
            for blk in blocks:
                if key in blk.metric_pairs:
                    gx, gy, xl, yl = blk.metric_pairs[key]
                    blk.metric_place.append((key, up(inverse[start:start + len(gx)]), xl, yl))
                    start += len(gx)
        for blk in blocks:
            blk.fit_lists = blk.metric_pairs = None
        return _Super(list(fit_groups.items()), list(pool_groups.items()), blocks)

    def _block_bounds(self):
        """(block_atoms, block_aux) of the NO-centre blocks: the evaluator's, unless MLES_PAIR_RI_BLOCK_ATOMS /
        MLES_PAIR_RI_BLOCK_AUX are set (read per plan: multi-centre blocks of dense 3D
        clusters, whose 16-bohr unions all exceed 8000 auxiliaries)."""
        atoms = os.environ.get("MLES_PAIR_RI_BLOCK_ATOMS")
        aux = os.environ.get("MLES_PAIR_RI_BLOCK_AUX")
        return (int(atoms) if atoms else self.block_atoms), (int(aux) if aux else self.block_aux)

    def _partition(self, xyz, closed):
        """Recursive coordinate bisection into blocks whose neighbourhood union fits ``block_aux``."""
        block_atoms, block_aux = self._block_bounds()
        out, stack = [], [np.arange(len(closed))]
        while stack:
            ids = stack.pop()
            if len(ids) > 1:
                union = np.unique(np.concatenate([closed[c] for c in ids]))
                if len(ids) > block_atoms or self.atom_aux[union].sum() > block_aux:
                    axis = int(np.argmax(np.ptp(xyz[ids], axis=0)))
                    ordered = ids[np.argsort(xyz[ids, axis], kind="stable")]
                    half = len(ordered) // 2
                    stack += [ordered[half:], ordered[:half]]
                    continue
            out.append(ids)          # spatially ordered along the last split axis
        return out

    def _waste(self, blocks=None):
        """MLES_PAIR_RI_BATCH_WASTE: the batch padding bound (a number), or "auto" (default): 3 for a plan of one NO-centre
        block under the data-centre small-system rule (scripts/qm9_b97_tiled.small_system: the host-bound frames;
        H200 alkane c12 9 -> 2 batches, K0 forward + force 39.2 -> 36.1 ms, a two-block c24 slower), else the
        evaluator's ``batch_waste`` (1.3)."""
        value = (os.environ.get("MLES_PAIR_RI_BATCH_WASTE", "auto") or "auto").strip().lower()
        if value != "auto":
            return float(value)
        if blocks == 1:
            from scripts.qm9_b97_tiled import small_system
            if small_system():
                return max(self.batch_waste, 3.0)
        return self.batch_waste

    def _batch_sets(self, block, closed, n_channels):
        """Greedy grouping of the block's centres (per element, in spatial order) into contraction batches."""
        out = []
        word = torch.finfo(self.gemm_dtype).bits // 8
        waste = getattr(self, "_plan_waste", None) or self._waste()
        for s in self.present:
            n_no = self.rt.element(s).n_no
            cur, union, unpadded = [], None, 0.0
            for c in (c for c in block if self.symbols[c] == s):
                cost = float(self.atom_ao[closed[c]].sum()) * float(self.atom_aux[closed[c]].sum())
                if cur:
                    merged = np.union1d(union, closed[c])
                    m_ao, m_aux = float(self.atom_ao[merged].sum()), float(self.atom_aux[merged].sum())
                    padded = (len(cur) + 1) * m_ao * m_aux
                    work = n_channels * (len(cur) + 1) * n_no * m_ao * m_aux * word
                    if padded <= waste * (unpadded + cost) and work <= self.batch_bytes:
                        cur.append(c)
                        union, unpadded = merged, unpadded + cost
                        continue
                    out.append((s, cur, union))
                cur, union, unpadded = [c], closed[c], cost
            if cur:
                out.append((s, cur, union))
        return out

    @staticmethod
    def _ranges(starts, counts):
        """concatenate(arange(s, s + c) for s, c in zip(starts, counts)) without a Python loop."""
        counts = np.asarray(counts, dtype=np.int64)
        total = int(counts.sum())
        if total == 0:
            return np.zeros(0, dtype=np.int64)
        offsets = np.repeat(np.cumsum(counts) - counts, counts)
        return np.repeat(np.asarray(starts, dtype=np.int64), counts) + (np.arange(total, dtype=np.int64) - offsets)

    def _block_vectorized(self, block, closed, csr, n_channels, up):
        """_block with array operations in place of its per-atom Python loops: the same plan (orders, layouts, pieces,
        fit and metric pair lists; MLES_PAIR_RI_PLAN_LOOPS=1 runs the reference)."""
        ptr, dst, closed_flat, closed_ptr = csr
        sym, rank = self.symbols, self.rank
        order = self.rt.order
        block = np.asarray(block)
        closed_rows = self._ranges(closed_ptr[block], closed_ptr[block + 1] - closed_ptr[block])
        members = closed_flat[closed_rows]
        union = np.unique(members)
        u_order = union[np.lexsort((union, rank[union]))]               # element-major, then atom index
        natm = len(sym)
        slabs, start = {}, 0
        position = np.full(natm, -1, dtype=np.int64)
        aux_u = np.full(natm, -1, dtype=np.int64)
        u_rank = rank[u_order]
        self_groups = []
        for s in self.present:
            atoms = u_order[u_rank == order[s]]
            if not len(atoms):
                continue
            a = self.rt.element(s).n_aux
            slabs[s] = (start, len(atoms), a)
            position[atoms] = np.arange(len(atoms))
            aux_u[atoms] = start + np.arange(len(atoms)) * a
            start += len(atoms) * a
            self_groups.append((s, up(np.arange(len(atoms)))))
        # Metric pairs: both atoms in the closed neighbourhood of one centre of the block.
        where = np.full(natm, -1, dtype=np.int64)
        where[union] = np.arange(len(union))
        member = np.zeros((len(block), len(union)), dtype=np.float32)
        member[np.repeat(np.arange(len(block)), closed_ptr[block + 1] - closed_ptr[block]), where[members]] = 1.0
        iu, ju = np.nonzero(np.triu((member.T @ member) > 0, 1))
        xs, ys = union[iu], union[ju]
        swap = rank[xs] > rank[ys]
        xs, ys = np.where(swap, ys, xs), np.where(swap, xs, ys)
        # Contraction batches and the fit pairs they need, grouped by element pair in batch order.
        batches, fit_lists = [], {}
        slot = np.full(natm, -1, dtype=np.int64)
        for s, centres, lset in self._batch_sets(block.tolist(), closed, n_channels):
            l_order = lset[np.lexsort((lset, rank[lset]))]
            l_rank = rank[l_order]
            layout, n_ao, n_aux, ordered = [], 0, 0, []
            for e in self.present:
                atoms = l_order[l_rank == order[e]]
                if not len(atoms):
                    continue
                el = self.rt.element(e)
                layout.append((e, len(atoms), n_ao, n_aux))
                slot[atoms] = np.arange(len(atoms))
                ordered.append(atoms)
                n_ao += len(atoms) * el.n_ao
                n_aux += len(atoms) * el.n_aux
            ordered = np.concatenate(ordered)
            ao_index = self._ranges(self.ao_offset[ordered], self.atom_ao[ordered])
            aux_index = self._ranges(aux_u[ordered], self.atom_aux[ordered])
            identity = n_aux == start and bool(np.all(aux_index == np.arange(start)))
            centres = np.asarray(centres, dtype=np.int64)
            counts = ptr[centres + 1] - ptr[centres]
            neighbours = dst[self._ranges(ptr[centres], counts)]          # centre order, then neighbour order
            which = np.repeat(np.arange(len(centres)), counts)
            n_rank = rank[neighbours]
            pieces = []
            for e in self.present:
                lst = fit_lists.setdefault((e, s), [[], [], 0])
                mask = n_rank == order[e]
                if not mask.any():
                    continue
                a_e, i_e = neighbours[mask], which[mask]
                first = lst[2]
                lst[0].append(a_e)
                lst[1].append(centres[i_e])
                lst[2] += len(a_e)
                pieces.append(((e, s), first, lst[2], up(i_e), up(slot[a_e])))
            batches.append(_Batch(s, len(centres), layout, n_ao, n_aux,
                                  None if identity else up(aux_index), up(ao_index),
                                  up(slot[centres]), pieces))
        fit_raw = {key: (np.concatenate(lst[0]).astype(np.int64), np.concatenate(lst[1]).astype(np.int64))
                   for key, lst in fit_lists.items() if lst[2]}
        metric_raw = {}
        if len(xs):
            width = int(rank.max()) + 1
            code = rank[xs].astype(np.int64) * width + rank[ys]
            for value in np.unique(code):                                   # sorted (rank x, rank y) as the loops
                sel = code == value
                gx, gy = xs[sel], ys[sel]
                metric_raw[(sym[gx[0]], sym[gy[0]])] = (gx, gy, up(position[gx]), up(position[gy]))
        n_union = len(union)
        return _Block(start, slabs, self_groups, [], batches, fit_raw, metric_raw,
                      complete=bool(len(xs) == n_union * (n_union - 1) // 2))

    def _block(self, block, neigh, closed, n_channels, up):
        sym, rank = self.symbols, self.rank
        union = np.unique(np.concatenate([closed[c] for c in block]))
        u_order = union[np.lexsort((union, rank[union]))]               # element-major, then atom index
        slabs, position, aux_u, start = {}, {}, {}, 0
        for s in self.present:
            atoms = [a for a in u_order if sym[a] == s]
            if not atoms:
                continue
            a = self.rt.element(s).n_aux
            slabs[s] = (start, len(atoms), a)
            for k, atom in enumerate(atoms):
                position[atom], aux_u[atom] = k, start + k * a
            start += len(atoms) * a
        self_groups = [(s, up([position[a] for a in u_order if sym[a] == s])) for s in slabs]
        # Metric pairs: both atoms in the closed neighbourhood of one centre of the block.
        where = {a: k for k, a in enumerate(union)}
        member = np.zeros((len(block), len(union)), dtype=np.float32)
        for r, c in enumerate(block):
            member[r, [where[a] for a in closed[c]]] = 1.0
        iu, ju = np.nonzero(np.triu((member.T @ member) > 0, 1))
        xs, ys = union[iu], union[ju]
        swap = rank[xs] > rank[ys]
        xs, ys = np.where(swap, ys, xs), np.where(swap, xs, ys)
        # Contraction batches and the fit pairs they need, grouped by element pair in batch order.
        batches, fit_lists = [], {}
        for s, centres, lset in self._batch_sets(block, closed, n_channels):
            ec = self.rt.element(s)
            l_order = lset[np.lexsort((lset, rank[lset]))]
            layout, slot, ao_index, aux_index, n_ao, n_aux = [], {}, [], [], 0, 0
            for e in self.present:
                atoms = [a for a in l_order if sym[a] == e]
                if not atoms:
                    continue
                el = self.rt.element(e)
                layout.append((e, len(atoms), n_ao, n_aux))
                for k, a in enumerate(atoms):
                    slot[a] = k
                    ao_index.append(np.arange(self.ao_offset[a], self.ao_offset[a + 1]))
                    aux_index.append(np.arange(aux_u[a], aux_u[a] + el.n_aux))
                n_ao += len(atoms) * el.n_ao
                n_aux += len(atoms) * el.n_aux
            aux_index = np.concatenate(aux_index)
            identity = n_aux == start and bool(np.all(aux_index == np.arange(start)))
            pieces = []
            for e in self.present:
                lst = fit_lists.setdefault((e, s), [])
                first, ii, kk = len(lst), [], []
                for i, c in enumerate(centres):
                    for a in neigh[c]:
                        if sym[a] == e:
                            lst.append((a, c))
                            ii.append(i)
                            kk.append(slot[a])
                if ii:
                    pieces.append(((e, s), first, len(lst), up(ii), up(kk)))
            batches.append(_Batch(s, len(centres), layout, n_ao, n_aux,
                                  None if identity else up(aux_index), up(np.concatenate(ao_index)),
                                  up([slot[c] for c in centres]), pieces))
        fit_raw = {key: (np.array([q[0] for q in lst], dtype=np.int64), np.array([q[1] for q in lst], dtype=np.int64))
                   for key, lst in fit_lists.items() if lst}
        metric_raw = {}
        keys = np.stack([rank[xs], rank[ys]], 1) if len(xs) else np.zeros((0, 2), dtype=np.int64)
        for kx, ky in sorted({tuple(k) for k in keys.tolist()}):
            sel = (keys[:, 0] == kx) & (keys[:, 1] == ky)
            gx, gy = xs[sel], ys[sel]
            metric_raw[(sym[gx[0]], sym[gy[0]])] = (gx, gy, up([position[a] for a in gx]),
                                                     up([position[a] for a in gy]))
        return _Block(start, slabs, self_groups, [], batches, fit_raw, metric_raw)

    # ------------------------------------------------------------------ table evaluation

    def _chunks(self, rows):
        return [rows[q:q + self.chunk_pairs] for q in range(0, int(rows.shape[0]), self.chunk_pairs)]

    def _wigner(self, positions, plan, rows=slice(None)):
        d = (positions[plan.pair_dst[rows]] - positions[plan.pair_src[rows]]).to(self.dtype)
        if not d.shape[0]:
            return {}
        if table_compile_enabled(d.device):
            values = _padded_call(_compiled("wigner"), d, None, *_rotation_data(self.lmax, d.dtype, d.device))
            return {l + 1: v for l, v in enumerate(values)}
        return _wigner(pair_frame(d), self.lmax)

    def _wigner_rows(self, wigner, rows):
        return tuple(wigner[l][rows] for l in range(1, self.lmax + 1))

    def _fit_chunk(self, key, plan, rows, positions, wigner):
        """Lab-frame tapered fit blocks D^{AC}: (P, n_ao_A, n_no_C, n_aux_A + n_aux_C)."""
        ea, ec = self.rt.element(key[0]), self.rt.element(key[1])
        d = (positions[plan.pair_dst[rows]] - positions[plan.pair_src[rows]]).to(self.dtype)
        if table_compile_enabled(d.device) and d.shape[0]:
            fit = self.rt.fit(*key)
            aux = tuple(ea.aux_groups) + tuple((l, o + ea.n_aux, n) for l, o, n in ec.aux_groups)
            return _padded_call(_compiled("fit"), d, self._wigner_rows(wigner, rows), fit.coefficients, fit.index,
                                fit.r0, fit.spacing, fit.shape, self.fit_cutoff, self.fit_taper, tuple(ea.ao_groups),
                                tuple(ec.no_groups), aux)
        canon = self.rt.fit(*key).evaluate(torch.linalg.vector_norm(d, dim=-1), self.fit_cutoff, self.fit_taper)
        w = {l: v[rows] for l, v in wigner.items()}
        x = _rotate_dim(canon, 1, ea.ao_groups, w)
        x = _rotate_dim(x, 2, ec.no_groups, w)
        return _rotate_dim(x, 3, ea.aux_groups + [(l, o + ea.n_aux, n) for l, o, n in ec.aux_groups], w)

    def _metric_chunk(self, key, plan, rows, positions, weights, wigner):
        """Lab-frame metric blocks V[aux(X), aux(Y)]: (P, n_ch, n_aux_X, n_aux_Y)."""
        ex, ey = self.rt.element(key[0]), self.rt.element(key[1])
        d = (positions[plan.pair_dst[rows]] - positions[plan.pair_src[rows]]).to(self.dtype)
        if table_compile_enabled(d.device) and d.shape[0]:
            m = self.rt.metric(*key)
            return _padded_call(_compiled("metric"), d, self._wigner_rows(wigner, rows), m.coefficients, m.index,
                                m.amplitude, m.power, weights.to(self.dtype), m.spacing, m.r_end, m.shape,
                                tuple(ex.aux_groups), tuple(ey.aux_groups))
        canon = self.rt.metric(*key).evaluate(torch.linalg.vector_norm(d, dim=-1), weights)
        w = {l: v[rows] for l, v in wigner.items()}
        return _rotate_dim(_rotate_dim(canon, 2, ex.aux_groups, w), 3, ey.aux_groups, w)

    def _stacked(self, rows, chunk):
        """chunk(rows[q:q + chunk_pairs]) for every chunk, stacked along the pair axis into one preallocated gemm-dtype
        tensor (the same values as torch.cat of the chunks, without holding the chunk list and the result at once)."""
        parts = self._chunks(rows)
        if not parts:
            return chunk(rows).to(self.gemm_dtype)
        out = None
        start = 0
        for r in parts:
            value = chunk(r)
            if out is None:
                out = value.new_empty((int(rows.shape[0]),) + tuple(value.shape[1:]), dtype=self.gemm_dtype)
            out[start:start + value.shape[0]] = value
            start += value.shape[0]
            del value
        return out

    def _tables(self, positions, plan, sup, weights, wigner):
        """Fit groups and metric-pair pool of one super-block (gemm dtype)."""
        fits = {key: self._stacked(rows, lambda r, key=key: self._fit_chunk(key, plan, r, positions, wigner))
                for key, rows in sup.fit_groups}
        pool = {key: self._stacked(rows, lambda r, key=key: self._metric_chunk(key, plan, r, positions, weights, wigner))
                for key, rows in sup.pool_groups}
        return fits, pool

    @staticmethod
    def _slab_view(m, block, sx, sy):
        x0, nx, ax = block.slabs[sx]
        y0, ny, ay = block.slabs[sy]
        return m[:, x0:x0 + nx * ax, y0:y0 + ny * ay].view(m.shape[0], nx, ax, ny, ay)

    def _metric_union(self, block, pool, weights):
        """Metric over the neighbourhood union U from the super-block pool (pair blocks no centre of the
        block needs stay zero)."""
        # a complete union (every atom pair placed below: dense 3D clusters, whose blocks are single centres) is
        # written in full, so it skips the zero fill (MLES_PAIR_RI_UNION_EMPTY, default 1)
        alloc = (torch.empty if getattr(block, "complete", False)
                 and os.environ.get("MLES_PAIR_RI_UNION_EMPTY", "1") != "0" else torch.zeros)
        m = alloc(weights.shape[1], block.n_aux, block.n_aux, dtype=self.gemm_dtype, device=self.device)
        for s, k in block.self_groups:
            v = torch.einsum("rc,rab->cab", weights, self.rt.element(s).metric_self).to(self.gemm_dtype)
            self._slab_view(m, block, s, s)[:, k, :, k, :] = v
        triton_copy = _union_triton(m, "place")
        for key, rows, xl, yl in block.metric_place:
            if triton_copy:
                from model.hybrid import pair_ri_triton
                pair_ri_triton.place(m, pool[key], rows, xl, yl, block.slabs[key[0]][0], block.slabs[key[1]][0])
                continue
            b = pool[key][rows]
            self._slab_view(m, block, key[0], key[1])[:, xl, :, yl, :] = b
            self._slab_view(m, block, key[1], key[0])[:, yl, :, xl, :] = b.transpose(-1, -2)
        return m

    def _extract_pool(self, block, dmetric, dpool):
        """dpool[key][rows] += both placements of each pair block of ``dmetric`` (the adjoint of _metric_union)."""
        triton_copy = _union_triton(dmetric)
        for key, rows, xl, yl in block.metric_place:   # both placements of each pair block
            if triton_copy:
                from model.hybrid import pair_ri_triton
                pair_ri_triton.extract(dmetric, dpool[key], rows, xl, yl, block.slabs[key[0]][0],
                                       block.slabs[key[1]][0])
                continue
            g = (self._slab_view(dmetric, block, key[0], key[1])[:, xl, :, yl, :]
                 + self._slab_view(dmetric, block, key[1], key[0])[:, yl, :, xl, :].transpose(-1, -2))
            dpool[key].index_add_(0, rows, g)

    # ------------------------------------------------------------------ contraction

    def _assemble(self, batch, fits, metric):
        """Batch fit pieces (zero-padded over L) and the metric of L."""
        ec = self.rt.element(batch.symbol)
        m, n_no, a_c = batch.m, ec.n_no, ec.n_aux
        zc = torch.zeros(m, batch.n_ao, n_no, a_c, dtype=self.gemm_dtype, device=self.device)
        za = {s: torch.zeros(m, n, self.rt.element(s).n_ao, n_no, self.rt.element(s).n_aux,
                             dtype=self.gemm_dtype, device=self.device) for s, n, _, _ in batch.layout}
        for key, start, stop, ii, kk in batch.pieces:
            e = self.rt.element(key[0])
            g = fits[key][start:stop]
            za[key[0]][ii, kk] = g[..., :e.n_aux]
            self._zc_slab(zc, batch, key[0])[ii, kk] = g[..., e.n_aux:]
        za[batch.symbol][torch.arange(m, device=self.device), batch.slot] = ec.fit_self.to(self.gemm_dtype)
        idx = batch.metric_index
        return za, zc, (metric if idx is None else metric[:, idx[:, None], idx[None, :]])

    def _zc_slab(self, zc, batch, s):
        _, n, ao_off, _ = batch.entry(s)
        e = self.rt.element(s)
        return zc[:, ao_off:ao_off + n * e.n_ao].view(zc.shape[0], n, e.n_ao, zc.shape[2], zc.shape[3])

    def _batch_forward(self, batch, za, zc, ml):
        """sum_i F_i M_L F_i^T over the batch: (n_ch, n_ao(L), n_ao(L))."""
        ec = self.rt.element(batch.symbol)
        m, n_no, a_c, n_ao, n_aux, n_ch = batch.m, ec.n_no, ec.n_aux, batch.n_ao, batch.n_aux, ml.shape[0]
        _, n_c, _, aux_c = batch.entry(batch.symbol)
        mc = ml[:, aux_c:aux_c + n_c * a_c].view(n_ch, n_c, a_c, n_aux)[:, batch.slot]      # rows aux(C_i)
        x = torch.matmul(zc.view(m, n_ao * n_no, a_c), mc)                                  # (n_ch, m, rows, n_aux)
        for s, n, ao_off, aux_off in batch.layout:
            e = self.rt.element(s)
            r = e.n_ao * n_no
            x[:, :, ao_off * n_no:(ao_off + n * e.n_ao) * n_no].view(n_ch, m, n, r, n_aux).add_(torch.matmul(
                za[s].view(m, n, r, e.n_aux), ml[:, aux_off:aux_off + n * e.n_aux].view(n_ch, 1, n, e.n_aux, n_aux)))
        xv = x.view(n_ch, m, n_ao, n_no, n_aux)
        ar = torch.arange(m, device=self.device)
        # X_i restricted to the centre's own auxiliaries: (n_ch, m, n_ao, n_no, a_c)
        xc = xv[..., aux_c:aux_c + n_c * a_c].view(n_ch, m, n_ao, n_no, n_c, a_c)[:, ar, :, :, batch.slot].transpose(0, 1)
        zc_atoms = zc.view(m, n_ao, n_no, a_c)
        k = torch.empty(n_ch, n_ao, n_ao, dtype=x.dtype, device=self.device)
        # K[:, nu in B] = sum_i sum_a [X_i(aux B) | X_i(aux C_i)] . [ZA_i(B) | Zc_i(B)]: both halves of each
        # two-centre fitted density share one inner index, so their (large, opposite) parts cancel before
        # rounding instead of in two separately rounded FP32 products.
        for s, n, ao_off, aux_off in batch.layout:
            e = self.rt.element(s)
            inner = e.n_aux + a_c
            xb = torch.empty(n_ch, n, m, n_no, n_ao, inner, dtype=x.dtype, device=self.device)
            xb[..., :e.n_aux] = xv[..., aux_off:aux_off + n * e.n_aux].view(n_ch, m, n_ao, n_no, n, e.n_aux).permute(
                0, 4, 1, 3, 2, 5)
            xb[..., e.n_aux:] = xc.permute(0, 1, 3, 2, 4)[:, None]
            zb = torch.empty(n, m, n_no, inner, e.n_ao, dtype=x.dtype, device=self.device)
            zb[..., :e.n_aux, :] = za[s].permute(1, 0, 3, 4, 2)
            zb[..., e.n_aux:, :] = zc_atoms[:, ao_off:ao_off + n * e.n_ao].reshape(m, n, e.n_ao, n_no, a_c).permute(
                1, 0, 3, 4, 2)
            kb = torch.matmul(xb, zb).sum((2, 3))                                       # (n_ch, n, n_ao, n_ao_e)
            k[:, :, ao_off:ao_off + n * e.n_ao].view(n_ch, n_ao, n, e.n_ao).copy_(kb.permute(0, 2, 1, 3))
        return k

    def _batch_backward(self, batch, za, zc, ml, g, dml):
        """Given symmetric dE/dK_L (n_ch, n_ao, n_ao): dE/dZA, dE/dZc; dE/dM_L is added to ``dml``."""
        ec = self.rt.element(batch.symbol)
        m, n_no, a_c, n_ao, n_aux, n_ch = batch.m, ec.n_no, ec.n_aux, batch.n_ao, batch.n_aux, ml.shape[0]
        _, n_c, _, aux_c = batch.entry(batch.symbol)
        ar = torch.arange(m, device=self.device)
        y = torch.empty(n_ch, m, n_ao, n_no, n_aux, dtype=ml.dtype, device=self.device)        # Y = G F (= dE/dX)
        for s, n, ao_off, aux_off in batch.layout:
            e = self.rt.element(s)
            ge = g[:, :, ao_off:ao_off + n * e.n_ao].reshape(n_ch, n_ao, n, e.n_ao).permute(0, 2, 1, 3)
            yb = torch.matmul(ge, za[s].permute(1, 2, 0, 3, 4).reshape(n, e.n_ao, m * n_no * e.n_aux))
            y[..., aux_off:aux_off + n * e.n_aux].view(n_ch, m, n_ao, n_no, n, e.n_aux).copy_(
                yb.view(n_ch, n, n_ao, m, n_no, e.n_aux).permute(0, 3, 2, 4, 1, 5))
        yc = _mm(g[:, None], zc.view(m, n_ao, n_no * a_c))                                     # (n_ch, m, n_ao, n_no a_c)
        ys = y[..., aux_c:aux_c + n_c * a_c].view(n_ch, m, n_ao, n_no, n_c, a_c)
        ys[:, ar, :, :, batch.slot] += yc.view(n_ch, m, n_ao, n_no, a_c).transpose(0, 1)
        yr = y.view(n_ch, m, n_ao * n_no, n_aux)
        mc = ml[:, aux_c:aux_c + n_c * a_c].view(n_ch, n_c, a_c, n_aux)[:, batch.slot]
        dzc = 2.0 * _mm(yr, mc.transpose(-1, -2)).sum(0)                                       # (m, rows, a_c)
        dza = {}
        for s, n, ao_off, aux_off in batch.layout:
            e = self.rt.element(s)
            r = e.n_ao * n_no
            ye = yr[:, :, ao_off * n_no:(ao_off + n * e.n_ao) * n_no].view(n_ch, m, n, r, n_aux)
            me = ml[:, aux_off:aux_off + n * e.n_aux].view(n_ch, 1, n, e.n_aux, n_aux)
            dza[s] = 2.0 * _mm(ye, me.transpose(-1, -2)).sum(0)                                 # (m, n, r, a_e)
            zt = za[s].view(m, n, r, e.n_aux).permute(1, 3, 0, 2).reshape(n, e.n_aux, m * r)
            dml[:, aux_off:aux_off + n * e.n_aux] += _mm(
                zt, ye.permute(0, 2, 1, 3, 4).reshape(n_ch, n, m * r, n_aux)).view(n_ch, n * e.n_aux, n_aux)
        dmc = _mm(zc.view(m, n_ao * n_no, a_c).transpose(1, 2), yr)                              # (n_ch, m, a_c, n_aux)
        dml[:, aux_c:aux_c + n_c * a_c].view(n_ch, n_c, a_c, n_aux)[:, batch.slot] += dmc
        return dza, dzc

    def _retain_tables(self, plan, n_channels):
        """MLES_PAIR_RI_RETAIN_GB: keep the forward's fit / metric tables with their geometry graph for the force
        backward when they fit this budget (x4 for the graph), instead of evaluating every table twice more in the
        backward (no-grad for the contraction adjoint, then with grad for the pull-back); the same tables, so the same
        force.  "auto" (default): on data-centre GPUs (compute capability 8.0 / 9.0 / 10.0) 4, or 10 % of the card on
        cards of >= 64 GiB (without it 768 water atoms re-evaluate their tables twice more in the backward,
        K0 force 15 s on an H200); 0 elsewhere."""
        value = os.environ.get("MLES_PAIR_RI_RETAIN_GB", "auto").strip().lower()
        if value == "auto":
            dev = self.device
            value = "0"
            if (dev.type == "cuda" and torch.cuda.is_available()
                    and torch.cuda.get_device_capability(dev) in ((8, 0), (9, 0), (10, 0))):
                total = torch.cuda.get_device_properties(dev).total_memory / 2 ** 30
                value = str(max(4.0, 0.10 * total) if total >= 64 else 4.0)
        budget = float(value or 0) * 2 ** 30
        if budget <= 0:
            return False
        size = torch.finfo(self.gemm_dtype).bits // 8
        total = 0
        for sup in plan.supers:
            for (sa, sc), rows in sup.fit_groups:
                ea, ec = self.rt.element(sa), self.rt.element(sc)
                total += int(rows.shape[0]) * ea.n_ao * ec.n_no * (ea.n_aux + ec.n_aux) * size
            for (sx, sy), rows in sup.pool_groups:
                total += int(rows.shape[0]) * n_channels * self.rt.element(sx).n_aux * self.rt.element(sy).n_aux * size
        return 4 * total <= budget

    def _forward(self, positions, plan, channels, retain=False):
        """(K, retained): ``retain`` keeps the tables of every super-block with their graph from a leaf copy of the
        positions (_retain_tables) for _backward_retained; retained is None otherwise."""
        weights = torch.as_tensor(channels, dtype=self.dtype, device=self.device).T            # (2, n_ch)
        k = torch.zeros(weights.shape[1], self.n_ao, self.n_ao, dtype=self.gemm_dtype, device=self.device)
        leaf = positions.detach().requires_grad_(True) if retain else None
        phase = _PhaseTimer()
        with phase("wigner"), (torch.enable_grad() if retain else torch.no_grad()):
            wigner = self._wigner(leaf if retain else positions, plan)
        stored = [] if retain else None
        for sup in plan.supers:
            with phase("tables"):
                if retain:
                    with torch.enable_grad():
                        live_fits, live_pool = self._tables(leaf, plan, sup, weights, wigner)
                    fits = {key: v.detach() for key, v in live_fits.items()}
                    pool = {key: v.detach() for key, v in live_pool.items()}
                    stored.append((live_fits, live_pool, fits, pool))
                else:
                    fits, pool = self._tables(positions, plan, sup, weights, wigner)
            for block in sup.blocks:
                with phase("union"):
                    metric = self._metric_union(block, pool, weights)
                for batch in block.batches:
                    with phase("assemble"):
                        za, zc, ml = self._assemble(batch, fits, metric)
                    with phase("contract"):
                        kb = self._batch_forward(batch, za, zc, ml)
                    with phase("scatter"):
                        ao = batch.ao_index
                        # each batch term F_i M F_i^T is symmetrised locally: K is exactly symmetric with no
                        # nao^2 temporaries
                        k[:, ao[:, None], ao[None, :]] += 0.5 * (kb + kb.transpose(-1, -2))
                del metric
            del fits, pool
        self.last_profile = dict(forward=phase.times)
        return k.to(self.dtype), (None if stored is None else (leaf, stored))

    def _backward_retained(self, plan, channels, grad, retained, keep=True):
        """_backward on the tables kept by the forward: the contraction adjoints from the stored values, then one
        backward through their kept graph, kept for further force requests of the same context if ``keep``.

        Compiled tables (MLES_PAIR_RI_COMPILE) are backpropagated once (``keep`` False; _PairRIFunction then drops
        them).  A compiled backward may reuse ("donate") its saved buffers, which a second backward through the same
        graph then reads overwritten, and inductor's FX graph cache does not key the compiled backward on donation
        (torch 2.11 / 2.12): a process with torch._functorch.config.donated_buffer=False can load the donating
        backward of another process from the cache.  From 144eabff (23 Oct) until this was changed (12 Nov), every
        force request after the first of one context (test 0: M1 S2 after S1) took a wrong K0 gradient on
        data-centre GPUs, where the tables are retained (226.8 vs 24.3 meV/A).  Repeated backwards of the eager
        tables are exact and stay kept."""
        leaf, stored = retained
        weights = torch.as_tensor(channels, dtype=self.dtype, device=self.device).T
        grad = grad.to(self.gemm_dtype)
        outputs, cotangents = [], []
        for sup, (live_fits, live_pool, fits, pool) in zip(plan.supers, stored):
            with torch.no_grad():
                dfits, dpool = self._super_adjoints(sup, fits, pool, weights, grad)
            for key in fits:
                outputs.append(live_fits[key])
                cotangents.append(dfits[key].to(live_fits[key].dtype))
            for key in pool:
                outputs.append(live_pool[key])
                cotangents.append(dpool[key].to(live_pool[key].dtype))
            del dfits, dpool
        leaf.grad = None
        with torch.enable_grad():
            torch.autograd.backward(outputs, cotangents, retain_graph=keep)
        g = leaf.grad if leaf.grad is not None else torch.zeros_like(leaf)
        leaf.grad = None
        return g

    def _super_adjoints(self, sup, fits, pool, weights, grad):
        """dE/dfit and dE/dmetric-pool of one super-block for the symmetric dE/dK ``grad``."""
        dfits = {key: torch.zeros_like(v) for key, v in fits.items()}
        dpool = {key: torch.zeros_like(v) for key, v in pool.items()}
        for block in sup.blocks:
            metric = self._metric_union(block, pool, weights)
            dmetric = torch.zeros_like(metric)
            for batch in block.batches:
                za, zc, ml = self._assemble(batch, fits, metric)
                ao = batch.ao_index
                g = grad[:, ao[:, None], ao[None, :]]
                g = 0.5 * (g + g.transpose(-1, -2))
                idx = batch.metric_index
                dml = dmetric if idx is None else torch.zeros_like(ml)
                dza, dzc = self._batch_backward(batch, za, zc, ml, g, dml)
                if idx is not None:
                    dmetric[:, idx[:, None], idx[None, :]] += dml
                del ml, dml, g
                n_no = self.rt.element(batch.symbol).n_no
                dzc = dzc.view(batch.m, batch.n_ao, n_no, -1)
                for key, start, stop, ii, kk in batch.pieces:
                    e = self.rt.element(key[0])
                    target = dfits[key][start:stop]
                    target[..., :e.n_aux] = dza[key[0]][ii, kk].view(-1, e.n_ao, n_no, e.n_aux)
                    target[..., e.n_aux:] = self._zc_slab(dzc, batch, key[0])[ii, kk]
            self._extract_pool(block, dmetric, dpool)
            del metric, dmetric
        return dfits, dpool

    def _backward(self, positions, plan, channels, grad):
        weights = torch.as_tensor(channels, dtype=self.dtype, device=self.device).T
        grad = grad.to(self.gemm_dtype)
        phase = _PhaseTimer()
        with phase("wigner"), torch.no_grad():
            wigner = self._wigner(positions, plan)
        p = positions.detach().requires_grad_(True)
        leaves = {l: v.clone().requires_grad_(True) for l, v in wigner.items()}
        for sup in plan.supers:
            with torch.no_grad():
                with phase("tables"):
                    fits, pool = self._tables(positions, plan, sup, weights, wigner)
                    dfits = {key: torch.zeros_like(v) for key, v in fits.items()}
                    dpool = {key: torch.zeros_like(v) for key, v in pool.items()}
                for block in sup.blocks:
                    with phase("union"):
                        metric = self._metric_union(block, pool, weights)
                        dmetric = torch.zeros_like(metric)
                    for batch in block.batches:
                        with phase("assemble"):
                            za, zc, ml = self._assemble(batch, fits, metric)
                        ao = batch.ao_index
                        g = grad[:, ao[:, None], ao[None, :]]
                        g = 0.5 * (g + g.transpose(-1, -2))
                        idx = batch.metric_index
                        dml = dmetric if idx is None else torch.zeros_like(ml)
                        dza, dzc = self._batch_backward(batch, za, zc, ml, g, dml)
                        if idx is not None:
                            dmetric[:, idx[:, None], idx[None, :]] += dml
                        del ml, dml, g
                        n_no = self.rt.element(batch.symbol).n_no
                        dzc = dzc.view(batch.m, batch.n_ao, n_no, -1)
                        for key, start, stop, ii, kk in batch.pieces:
                            e = self.rt.element(key[0])
                            target = dfits[key][start:stop]
                            target[..., :e.n_aux] = dza[key[0]][ii, kk].view(-1, e.n_ao, n_no, e.n_aux)
                            target[..., e.n_aux:] = self._zc_slab(dzc, batch, key[0])[ii, kk]
                    with phase("extract"):
                        self._extract_pool(block, dmetric, dpool)
                    del metric, dmetric
                del fits, pool
            with phase("pull_back"):
                self._pull_back(p, plan, sup, dfits, dpool, weights, leaves)
            del dfits, dpool
        # Wigner matrices: one chunked pass over the plan pair list with the accumulated leaf gradients.
        with phase("wigner_backward"), torch.enable_grad():
            n = int(plan.pair_src.shape[0])
            for q in range(0, n, 8 * self.chunk_pairs):
                rows = slice(q, min(n, q + 8 * self.chunk_pairs))
                w = self._wigner(p, plan, rows)
                pending = [(w[l], leaves[l].grad[rows]) for l in w if leaves[l].grad is not None]
                if pending:
                    torch.autograd.backward([v for v, _ in pending], [gv for _, gv in pending])
        profile = getattr(self, "last_profile", None)
        if profile is not None:
            profile["backward"] = phase.times
        return p.grad if p.grad is not None else torch.zeros_like(p)

    def _pull_back(self, p, plan, sup, dfits, dpool, weights, leaves):
        """Chain dE/dfit and dE/dmetric of one super-block to positions (into ``p.grad``) and to the
        Wigner leaves, through chunked recomputation of the tables."""
        with torch.enable_grad():
            for key, rows in sup.fit_groups:
                for q in range(0, int(rows.shape[0]), self.chunk_pairs):
                    out = self._fit_chunk(key, plan, rows[q:q + self.chunk_pairs], p, leaves)
                    torch.autograd.backward(out, dfits[key][q:q + self.chunk_pairs].to(out.dtype))
            for key, rows in sup.pool_groups:
                for q in range(0, int(rows.shape[0]), self.chunk_pairs):
                    out = self._metric_chunk(key, plan, rows[q:q + self.chunk_pairs], p, weights, leaves)
                    torch.autograd.backward(out, dpool[key][q:q + self.chunk_pairs].to(out.dtype))
