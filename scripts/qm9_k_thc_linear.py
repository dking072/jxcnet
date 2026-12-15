"""Linear-scaling THC deformation exchange (Delta K) of the accepted QM9 ML-B97K+J model.

Reproduces ``ColdComponentBoundary.k_points`` / ``k_context`` (scripts/qm9_cs_boundary.py,
T = I) and the THC contractions of ``AtomLocalDualTHCContext`` with memory and time linear
in the number of atoms.  The represented functional is unchanged:

  E = -1/2 sum_s sum_AB sum_pq H_AB,pq [C_A dP_s C_B^T]_pq^2,
  H_AB = f(R_AB) diag(a_A) G_AB diag(a_B),

with the same 300-point chart, the same C2 tapers, the same analytic cell kernel and the
same 64-step Richardson polynomial for the product-Gram duals a.

Design (see the final report in runs/audits/qm9_cs_20261007/scaling/):

* Local AO support.  Every atom A owns a padded AO list ``loc[A]``: all AOs of the atoms
  inside the 6 A THC chart cutoff first, then, up to 12 A, the AOs of every shell that can
  still reach A's chart points: owner distance < extent_A + sqrt(16 / alpha_min(shell)) bohr
  (tight shells stop near 7 A, the most diffuse s/p near 11.7 A).  The dual-weight chart
  (normalised AO values, uncut in the dense code) is stored only on this support,
  ``chart[A] = [300, L]``; every evaluated AO enters the row norm.  The THC chart is its
  first ``L6`` columns times the production C2 owner taper (exactly zero for every later
  column).  Owner-distance cuts alone fail in 3D: chart points facing an intermolecular
  void have small norms, so diffuse AOs of neighbouring molecules 8-11 A from the owner
  carry real weight (aspirin lattice audit).  With the per-shell support the duals agree
  with an untruncated chart to ~1e-8 (3D) and ~1e-12 (1D), forces to <1e-5 meV/A, with
  fewer columns than a uniform 8 A cut.
* Gram duals.  The fixed map a_{t+1} = a_t + (b - M a_t) / (M 1) with
  M = (C C^T)o(C C^T) + ridge I is executed exactly (64 steps) with local AO-moment
  actions: Mom(v) = sum_A C_A^T diag(v_A) C_A is scattered into one AO matrix, and
  (M v)_p = c_p^T Mom c_p is read back on each atom's support.  Its backward is an exact
  adjoint sweep (custom autograd), storing only the 64 iterates and residuals (O(points)),
  never a per-iteration tape.
* THC contraction.  Pair blocks H_AB are recomputed on the fly (or cached when they fit a
  byte budget and no geometry gradient is needed) and contracted in pair chunks against
  local density blocks D[loc_A, loc_B].  Energy, Fock operator, the oriented one-sided
  (TDA) operator and its quadratic form share one streamed kernel whose backward recomputes
  each chunk (chunk-level checkpointing): O(chunk) temporary memory.
* Live overlap.  The right-hand side b_p = c_p^T S c_p reads only the local overlap
  blocks S[loc_A, loc_A] through an ``overlap_blocks`` provider; a dense live S is the
  default (``DenseLiveOverlap``), a block-sparse provider can be swapped in.

Densities, Fock matrices and MO coefficients stay dense AO/MO matrices (allowed by the plan).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import torch
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint

from model.grids.ao import eval_ao_values, extract_basis
from model.grids.becke import becke_partition_weights_radius
from scripts.qm9_cs_contract import BOHR_ANG
from model.functional_spec import current as _functional_spec

# Exchange-kernel coefficients of the selected functional (MLES_FUNCTIONAL, read once: the coupling is compiled).
_X_FULL, _X_LR, _X_OMEGA = (_functional_spec().exchange_full, _functional_spec().exchange_long_range,
                            _functional_spec().omega)

__all__ = [
    "DenseLiveOverlap", "LinearKOptions", "LinearKTopology", "LinearTHCContext",
    "linear_k", "linear_k_context", "linear_k_points", "richardson_duals",
]

_MIB = 2 ** 20
# Padded support entries are spread over a zero "trash" tail of every flat AO buffer, so that
# scatters never pile many atomics (or a sort-based run) onto one padding address.
_TRASH = 1 << 16
# Zero rows appended to the point-space buffers of the half-transformed contraction: pad columns of the
# pair row blocks read (and scatter into) these, spread so that no single row collects the padding atomics.
_HALF_TRASH = 64


def _flat_index(rows: torch.Tensor, cols: torch.Tensor, n: int) -> torch.Tensor:
    """AO lists [..., Lr], [..., Lc] (pad = n) -> flat indices into an n*n + _TRASH buffer."""
    flat = rows[..., :, None] * n + cols[..., None, :]
    pad = (rows[..., :, None] >= n) | (cols[..., None, :] >= n)
    spread = n * n + torch.arange(flat.numel(), device=flat.device).reshape(flat.shape) % _TRASH
    return torch.where(pad, spread, flat)


def _gather_dense(matrix: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """[nb, n, n] dense AO matrices -> [nb, ..., Lr, Lc] local blocks (pad entries 0), no padded copy."""
    n = matrix.shape[-1]
    valid = (rows < n)[..., :, None] & (cols < n)[..., None, :]
    index = torch.where(valid, rows[..., :, None] * n + cols[..., None, :], 0)
    return matrix.reshape(matrix.shape[0], -1)[:, index] * valid


def _new_flat(nb: int, n: int, dtype, device) -> torch.Tensor:
    return torch.zeros(nb, n * n + _TRASH, dtype=dtype, device=device)


def _shrink(flat: torch.Tensor, n: int) -> torch.Tensor:
    return flat[:, :n * n].reshape(flat.shape[0], n, n)


def _gemm_mode(device):
    """MLES_K_GEMM: precision of the half-transformed THC contraction's GEMMs: "fp32" (IEEE FP32, default), "3xtf32"
    (three TF32 tensor-core products of the hi / lo splits, FP32 accumulation: ~FP32 accuracy at the tensor-core rate
    of data-centre GPUs), or "auto" (3xtf32 on compute capability 8.0 / 9.0 / 10.0, fp32 elsewhere)."""
    import os
    mode = os.environ.get("MLES_K_GEMM", "fp32")
    if mode == "auto":
        device = torch.device(device)
        cap = torch.cuda.get_device_capability(device) if device.type == "cuda" else (0, 0)
        mode = "3xtf32" if cap in ((8, 0), (9, 0), (10, 0)) else "fp32"
    if mode not in ("fp32", "3xtf32"):
        raise ValueError(f"MLES_K_GEMM={mode!r}")
    return mode


def _split_tf32(x):
    """(hi, lo): hi = x with its mantissa cut to the 10 TF32 bits (exact in TF32), lo = x - hi (exact in FP32)."""
    hi = (x.contiguous().view(torch.int32) & -8192).view(torch.float32)
    return hi, x - hi


class _TF32:
    """TF32 tensor-core matmuls inside the block (restores the previous setting)."""

    def __enter__(self):
        self.saved = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True

    def __exit__(self, *exc):
        torch.backends.cuda.matmul.allow_tf32 = self.saved


def _mm(a, b, mode):
    """a @ b in the THC GEMM precision ``mode`` (_gemm_mode); FP32 operands (other dtypes: plain matmul)."""
    if mode != "3xtf32" or a.dtype != torch.float32 or b.dtype != torch.float32:
        return a @ b
    a_hi, a_lo = _split_tf32(a)
    b_hi, b_lo = _split_tf32(b)
    with _TF32():
        return a_hi @ b_hi + (a_hi @ b_lo + a_lo @ b_hi)


def _work_scale():
    from scripts.qm9_b97_tiled import work_scale          # (MLES_WORK_SCALE, "auto" included)
    return work_scale("thc")


@dataclass(frozen=True)
class LinearKOptions:
    support_radius_ang: float = 12.0      # dual-chart AO support: outer owner-atom distance
    norm_radius_ang: float = 0.0          # chart-row normalisation AOs (0: = support radius)
    # Per-shell screening beyond the THC chart cutoff: an AO of an atom at owner distance d is
    # kept if d < extent_A + sqrt(shell_reach_log / alpha_min(shell)) (bohr), extent_A the
    # largest chart-point radius of atom A (point_extent_ang if unknown); 0 disables it.
    # 10: AO tails below e^-10 at the chart points are dropped (vs e^-16: forces <= 0.011 meV/A, energy 2e-7 Ha on
    # 192-atom water, where it trims the dual support 1619 -> 1417 columns and the Richardson duals by ~20%)
    shell_reach_log: float = 10.0
    point_extent_ang: float = 3.5
    # chunk budgets scale with MLES_WORK_SCALE (scripts.qm9_b97_tiled.work_scale): fewer launches, more memory
    work_bytes: int = field(default_factory=lambda: int(192 * _MIB * _work_scale()))  # temporary bytes per chunk
    # cache H blocks (no-grad contexts) below this size: recomputing them is most of a cached-chart Fock build
    cache_blocks_bytes: int = field(default_factory=lambda: int(
        float(__import__("os").environ.get("MLES_K_CACHE_GB", "2")) * 1024 * _MIB))
    maximum_pair_chunk: int = field(default_factory=lambda: max(32, int(128 * _work_scale())))
    maximum_atom_chunk: int = field(default_factory=lambda: max(16, int(64 * _work_scale())))
    index_cache_bytes: int = 2 * 1024 * _MIB  # memoized int32 support-block indices (Richardson scatter/gather)
    dtype: torch.dtype = torch.float32    # production precision; float64 = audit reference
    # Scatter accumulators.  The Fock/TDA AO operator sums many pair blocks per entry: FP64
    # accumulation puts it below the FP32 rounding of the dense GEMM path (FP32 atomics were
    # 3-4x noisier in low-virtual MOs).  The Gram AO moment is insensitive (duals unchanged).
    gram_accumulate: torch.dtype = torch.float32
    operator_accumulate: torch.dtype = torch.float64
    # Energy / Fock-operator contraction: "half" (per-atom half transform, _half_contract) or "block"
    # (per-pair [L6, L6] density blocks, _THCStream; the TDA modes always use it).  Env MLES_K_CONTRACTION.
    contraction: str = field(default_factory=lambda: __import__("os").environ.get("MLES_K_CONTRACTION", "half"))


# --------------------------------------------------------------------------------------
# Topology (integer, geometry-detached)
# --------------------------------------------------------------------------------------

def _neighbor_pairs(positions: torch.Tensor, radius: float, rows: int = 2048):
    """(i, j, d) for all ordered atom pairs (i == j included) closer than ``radius``.

    Row-chunked distances: O(N) memory.  (The integer pre-pass is O(N^2) arithmetic with a
    tiny constant; a cell list would make it O(N) as well.)
    """
    out_i, out_j, out_d = [], [], []
    for start in range(0, positions.shape[0], rows):
        stop = min(start + rows, positions.shape[0])
        d = torch.cdist(positions[start:stop], positions)
        i, j = torch.nonzero(d < radius, as_tuple=True)
        out_i.append(i + start)
        out_j.append(j)
        out_d.append(d[i, j])
    return torch.cat(out_i), torch.cat(out_j), torch.cat(out_d)


class LinearKTopology:
    """Neighbour lists, padded local AO supports and THC pair list of one geometry."""

    def __init__(self, numbers, positions_bohr: torch.Tensor, ao_atom: torch.Tensor, *,
                 points_per_atom: int, chart_cutoff_bohr: float, pair_cutoff_bohr: float,
                 support_radius_bohr: float, options: LinearKOptions, norm_radius_bohr: float = 0.0,
                 point_extent_bohr=None, basis_name: str = "def2-svpd"):
        device = positions_bohr.device
        positions = positions_bohr.detach().double()
        numbers = np.asarray([int(z) for z in numbers])
        self.natm, self.points = len(numbers), int(points_per_atom)
        self.numbers = numbers
        self.device, self.options = device, options
        ao_atom_np = ao_atom.detach().cpu().numpy()
        self.nao = len(ao_atom_np)
        counts = np.bincount(ao_atom_np, minlength=self.natm)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        if not np.array_equal(ao_atom_np, np.repeat(np.arange(self.natm), counts)):
            raise ValueError("AOs must be contiguous by atom")
        self.ao_start, self.ao_count = starts, counts
        if support_radius_bohr < chart_cutoff_bohr:
            raise ValueError("the dual support must contain the THC chart support")

        i, j, d = _neighbor_pairs(positions, float(support_radius_bohr))
        i, j, d = i.cpu().numpy(), j.cpu().numpy(), d.cpu().numpy()
        near = d < float(chart_cutoff_bohr)
        # Near atoms first (by index), then the outer shell (by index).
        order = np.lexsort((j, ~near, i))
        i, j, d, near = i[order], j[order], d[order], near[order]
        self._near_i, self._near_j = i[near], j[near]          # THC chart atoms of every atom (sorted)
        # Per pair, the kept AOs of atom j: all inside the chart cutoff, screened by shell reach beyond.
        maximum_nao = int(counts.max())
        keep = np.arange(maximum_nao)[None, :] < counts[j][:, None]               # [pairs, max nao]
        if options.shell_reach_log > 0:
            reach = np.zeros((self.natm, maximum_nao))
            for z in np.unique(numbers):
                alpha = _element_ao_alpha(int(z), basis_name)       # the model's basis (def2-TZVP for TM)
                reach[numbers == z, :len(alpha)] = np.sqrt(options.shell_reach_log / alpha)
            extent = (np.full(self.natm, options.point_extent_ang / BOHR_ANG) if point_extent_bohr is None
                      else np.asarray(point_extent_bohr, dtype=np.float64))
            keep &= near[:, None] | (d[:, None] < extent[i][:, None] + reach[j])
        width = keep.sum(1)
        first = np.searchsorted(i, np.arange(self.natm))
        last = np.searchsorted(i, np.arange(self.natm), side="right")
        cum = np.cumsum(width)
        base = np.concatenate([[0], cum])
        column = base[:-1] - base[first[i]]                    # start column of (i, j) in loc[i]
        self.L = int((base[last] - base[first]).max())
        near_width = np.where(near, width, 0)
        near_cum = np.concatenate([[0], np.cumsum(near_width)])
        self.L6 = int((near_cum[last] - near_cum[first]).max())
        loc = np.full((self.natm, self.L), self.nao, dtype=np.int64)
        rank = np.cumsum(keep, axis=1) - 1                                         # column offset of kept AOs
        colmap = np.where(keep, column[:, None] + rank, -1)                        # [pairs, max nao], -1 dropped
        pair_rows, pair_aos = np.nonzero(keep)
        loc[i[pair_rows], colmap[pair_rows, pair_aos]] = starts[j[pair_rows]] + pair_aos
        self.loc = torch.as_tensor(loc, device=device)                  # [natm, L], pad = nao
        self.loc6 = self.loc[:, :self.L6].contiguous()
        # Owner atom of each THC column: the production taper c2(|R_A - R_owner|) is then
        # exactly zero for columns of atoms beyond the chart cutoff; pad columns -> A itself.
        ao_owner_pad = np.concatenate([ao_atom_np, [-1]])
        owner = ao_owner_pad[loc[:, :self.L6]]
        owner = np.where(owner < 0, np.arange(self.natm)[:, None], owner)
        self.column_owner6 = torch.as_tensor(owner, device=device)       # [natm, L6]
        # AO evaluation groups: (point atom, AO atom, column of each AO or -1) per AO-atom element.
        self._eval_np = {int(z): (i[numbers[j] == z], j[numbers[j] == z], colmap[numbers[j] == z][:, :counts[
                             np.nonzero(numbers == z)[0][0]]]) for z in np.unique(numbers)}
        self.support_pairs = int(len(i))
        # Atoms that enter only the chart-row normalisation (support <= d < norm radius).
        self._norm_np = {}
        if norm_radius_bohr > support_radius_bohr:
            ni, nj, nd = _neighbor_pairs(positions, float(norm_radius_bohr))
            keep = (nd >= float(support_radius_bohr)).cpu().numpy()
            ni, nj = ni.cpu().numpy()[keep], nj.cpu().numpy()[keep]
            self._norm_np = {int(z): (ni[numbers[nj] == z], nj[numbers[nj] == z]) for z in np.unique(numbers)
                             if np.any(numbers[nj] == z)}
            self.norm_pairs = int(len(ni))
        else:
            self.norm_pairs = 0
        self._positions = positions
        self._set_pairs(pair_cutoff_bohr)

    def _set_pairs(self, pair_cutoff_bohr):
        """THC pairs: unordered (A <= B) within the pair cutoff, production order (triu)."""
        pi, pj, _ = _neighbor_pairs(self._positions, float(pair_cutoff_bohr))
        keep = pi <= pj
        pi, pj = pi[keep], pj[keep]
        order = torch.argsort(pi * self.natm + pj)
        self.left, self.right = pi[order].contiguous(), pj[order].contiguous()
        self._left_np, self._right_np = self.left.cpu().numpy(), self.right.cpu().numpy()
        self.npairs = int(self.left.numel())
        self._plans = {}
        self._index_cache, self._index_cache_bytes = {}, 0
        self._order_pairs_by_width()

    def _order_pairs_by_width(self):
        """With per-atom THC widths (compressed chart, with_thc_columns): the pairs of every left atom ordered by the
        width of their right atom, so that consecutive pair sub-chunks run on narrow column slices (half_plan
        widths).  The pairs stay sorted by left atom (the half plan's chunks).

        MLES_K_PAIR_ORIENT ("narrow" default, "index" = A <= B): an unordered pair is evaluated
        with its narrower atom (fewer THC columns) on the right, since a pair's GEMMs run over the right atom's columns
        (gamma = C_B Y_A[pos_B], update C_B^T action) and the ragged fused kernels stop there; E_AB = E_BA and
        H_BA = H_AB^T, so only the FP32 summation order changes."""
        if self.npairs == 0:
            return
        thc = getattr(self, "thc_width", None)
        width = thc if thc is not None else (self.loc6 < self.nao).sum(1).cpu().numpy()
        oriented = False
        if os.environ.get("MLES_K_PAIR_ORIENT", "narrow") == "narrow":
            swap = width[self._right_np] > width[self._left_np]
            if swap.any():
                left = np.where(swap, self._right_np, self._left_np)
                right = np.where(swap, self._left_np, self._right_np)
                self._left_np, self._right_np = left, right
                oriented = True
        if thc is None:
            if not oriented:
                return
            order = np.lexsort((self._right_np, self._left_np))
        else:
            order = np.lexsort((self._right_np, width[self._right_np], self._left_np))
        if oriented:
            self._left_np, self._right_np = self._left_np[order], self._right_np[order]
            self.left = torch.as_tensor(self._left_np, device=self.left.device, dtype=self.left.dtype).contiguous()
            self.right = torch.as_tensor(self._right_np, device=self.right.device, dtype=self.right.dtype).contiguous()
            return
        if np.array_equal(order, np.arange(self.npairs)):
            return
        index = torch.as_tensor(order, device=self.left.device)
        self.left, self.right = self.left[index].contiguous(), self.right[index].contiguous()
        self._left_np, self._right_np = self._left_np[order], self._right_np[order]

    def with_pair_cutoff(self, pair_cutoff_bohr):
        """A copy with another THC pair range; neighbour lists, AO supports and the chart layout are shared."""
        out = object.__new__(LinearKTopology)
        out.__dict__.update(self.__dict__)
        out._set_pairs(pair_cutoff_bohr)
        return out

    def with_pair_subset(self, index):
        """A copy restricted to the THC pairs ``index`` (ascending positions in the pair list, so the pairs stay sorted
        by left atom); supports, layouts and evaluation plans are shared, the contraction plans rebuilt."""
        out = object.__new__(LinearKTopology)
        out.__dict__.update(self.__dict__)
        index = torch.as_tensor(index, device=self.left.device, dtype=torch.long)
        out.left, out.right = self.left[index].contiguous(), self.right[index].contiguous()
        out._left_np, out._right_np = out.left.cpu().numpy(), out.right.cpu().numpy()
        out.npairs = int(out.left.numel())
        out._plans = {k: v for k, v in self._plans.items() if isinstance(k, tuple) and k[0] == "chart"}
        return out

    def with_thc_columns(self, loc6, owner6=None):
        """A copy whose THC chart support is ``loc6`` [natm, L6c] (pad = nao), e.g. the columns kept by
        compress_columns; pairs, the dual support and the evaluation plans are shared, the contraction plans rebuilt."""
        out = object.__new__(LinearKTopology)
        out.__dict__.update(self.__dict__)
        out.loc6, out.L6 = loc6.contiguous(), int(loc6.shape[1])
        if owner6 is not None:
            out.column_owner6 = owner6
        out._plans = {k: v for k, v in self._plans.items() if isinstance(k, tuple) and k[0] == "chart"}
        # per-atom kept widths (the compressed columns are packed first): ragged pair GEMMs (half_plan widths)
        out.thc_width = (loc6 < self.nao).sum(1).cpu().numpy().astype(np.int64)
        out._order_pairs_by_width()
        return out

    def with_support_columns(self, loc):
        """A copy whose dual-chart support is ``loc`` [natm, Lc] (the overlap right-hand side and the Richardson map);
        the evaluation plan and the THC layout are shared, the support-block index cache is new."""
        out = object.__new__(LinearKTopology)
        out.__dict__.update(self.__dict__)
        out.loc, out.L = loc.contiguous(), int(loc.shape[1])
        out._index_cache, out._index_cache_bytes = {}, 0
        # per-atom kept widths of the compressed dual chart: every atom chunk's moments on its own width
        out.support_width = (loc < self.nao).sum(1).cpu().numpy().astype(np.int64)
        out._plans = {k: v for k, v in self._plans.items() if isinstance(k, tuple) and k[0] == "chart"}
        return out

    # chunk plans (host-side, so the hot loops never synchronize) ------------------------
    def atom_chunks(self, bytes_per_atom: int):
        size = max(1, min(self.options.maximum_atom_chunk, self.options.work_bytes // max(1, bytes_per_atom)))
        return [(s, min(s + size, self.natm)) for s in range(0, self.natm, size)]

    def chart_plan(self, bytes_per_atom: int):
        """[(start, stop, column groups, norm-only groups), ...].

        Column groups (z, local point atom, AO atom, [n, nao_z] AO columns, -1 = screened) fill
        the stored chart; norm groups (z, local point atom, AO atom) only add to the row norm.
        """
        chunks = self.atom_chunks(bytes_per_atom)
        key = ("chart", chunks[0][1] - chunks[0][0])
        if key not in self._plans:
            plan = []
            for start, stop in chunks:
                groups, norm_groups = [], []
                for z, (pi, pj, col) in self._eval_np.items():
                    m = (pi >= start) & (pi < stop)
                    if m.any():
                        groups.append((z, *(torch.as_tensor(v, device=self.device)
                                            for v in (pi[m] - start, pj[m], col[m]))))
                for z, (pi, pj) in self._norm_np.items():
                    m = (pi >= start) & (pi < stop)
                    if m.any():
                        norm_groups.append((z, *(torch.as_tensor(v, device=self.device)
                                                 for v in (pi[m] - start, pj[m]))))
                plan.append((start, stop, groups, norm_groups))
            self._plans[key] = plan
        return self._plans[key]

    def pair_chunks(self, bytes_per_pair: int):
        """[(start, stop, off-diagonal rows within the chunk, count), ...]."""
        size = max(1, min(self.options.maximum_pair_chunk, self.options.work_bytes // max(1, bytes_per_pair)))
        key = ("pairs", size)
        if key not in self._plans:
            plan = []
            for start in range(0, self.npairs, size):
                stop = min(start + size, self.npairs)
                rows = np.nonzero(self._left_np[start:stop] != self._right_np[start:stop])[0]
                plan.append((start, stop, torch.as_tensor(rows, device=self.device), int(len(rows))))
            self._plans[key] = plan
        return self._plans[key]

    def chunk_width(self, start: int, stop: int):
        """Dual-support columns that atoms start:stop actually carry: their largest kept count (compressed dual
        chart, with_support_columns; the columns beyond an atom's count are zero) or L (MLES_K_RAGGED=0: L)."""
        width = getattr(self, "support_width", None)
        if width is None or os.environ.get("MLES_K_RAGGED", "1") == "0":
            return self.L
        return max(1, int(width[start:stop].max()))

    def flat_support_index(self, start: int, stop: int):
        """Flat nao^2 + _TRASH indices of the [c, L, L] local support blocks of atoms start:stop.

        The 64-step Richardson map scatters/gathers these blocks twice per step; rebuilding the index
        was ~2/3 of a Gram action.  Indices are memoized as int32 while they fit
        options.index_cache_bytes (int64 beyond 2^31 entries or beyond the budget: rebuilt per call)."""
        key = (start, stop)
        cached = self._index_cache.get(key)
        if cached is not None:
            return cached
        loc = self.loc[start:stop, :self.chunk_width(start, stop)]
        index = _flat_index(loc, loc, self.nao)
        if self.nao * self.nao + _TRASH < 2**31 and \
                self._index_cache_bytes + 4 * index.numel() <= self.options.index_cache_bytes:
            index = index.to(torch.int32)
            self._index_cache[key] = index
            self._index_cache_bytes += 4 * index.numel()
        return index

    def half_plan(self):
        """Index plan of the half-transformed contraction (_half_contract), built once per topology.

        U_A is the union of the THC chart supports loc6[B] of the pair partners B >= A of atom A (whole
        atoms, so U_A covers every column a pair (A, B) reads).  ``uloc`` [natm, LU] is its ascending AO list
        (pad = nao); ``pos`` [npairs, L6] the row of each THC column of the right atom inside uloc[left], pad
        columns spread over _HALF_TRASH zero rows LU, LU+1, ...; ``chunks`` [(a0, a1, [(p0, p1), ...])] the
        left-atom chunks with their pair sub-chunks (pairs are sorted by left atom)."""
        if "half" in self._plans:
            return self._plans["half"]
        natm, nao, L6, points = self.natm, self.nao, self.L6, self.points
        near_count = np.bincount(self._near_i, minlength=natm)
        near_start = np.concatenate([[0], np.cumsum(near_count)[:-1]])
        left, right = self._left_np, self._right_np
        counts = near_count[right]
        offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        member = self._near_j[np.repeat(near_start[right], counts) + offsets]
        key = np.unique(np.repeat(left, counts).astype(np.int64) * natm + member)
        u_atom, u_member = key // natm, key % natm                    # sorted by atom, then member atom
        width = self.ao_count[u_member]
        per_atom = np.bincount(u_atom, weights=width, minlength=natm).astype(np.int64)
        LU = int(per_atom.max())
        total = int(width.sum())
        owner = np.repeat(u_atom, width)
        rank = np.arange(total) - np.repeat(np.cumsum(width) - width, width)
        column = np.arange(total) - (np.cumsum(per_atom) - per_atom)[owner]
        uloc = np.full((natm, LU), nao, dtype=np.int64)
        uloc[owner, column] = self.ao_start[np.repeat(u_member, width)] + rank
        uloc = torch.as_tensor(uloc, device=self.device)
        pos = torch.empty(self.npairs, L6, dtype=torch.int32, device=self.device)
        trash = LU + torch.arange(L6, device=self.device) % _HALF_TRASH
        step = max(1, (64 * _MIB) // (8 * (LU + 2 * L6)))
        for start in range(0, self.npairs, step):
            stop = min(self.npairs, start + step)
            values = self.loc6.index_select(0, self.right[start:stop])
            found = torch.searchsorted(uloc.index_select(0, self.left[start:stop]), values)
            pos[start:stop] = torch.where(values < nao, found, trash[None]).to(torch.int32)
        # Chunks: per left atom the point-space buffers [LU + trash, 300] (Y, W) and the [LU, L6] D block /
        # operator block with its scatter index; per pair the [L6, 300] row block, chart and update and a
        # few [300, 300] point blocks.
        budget = 4 * self.options.work_bytes
        atom_bytes = 8 * (LU + _HALF_TRASH) * points + 32 * LU * L6
        pair_bytes = 12 * L6 * points + 32 * points * points
        pair_start = np.searchsorted(left, np.arange(natm + 1))
        atoms_per_chunk = max(1, min(self.options.maximum_atom_chunk, budget // atom_bytes))
        pairs_per_chunk = max(1, min(self.options.maximum_pair_chunk, budget // pair_bytes))
        chunks = []
        for a0 in range(0, natm, atoms_per_chunk):
            a1 = min(natm, a0 + atoms_per_chunk)
            p0, p1 = int(pair_start[a0]), int(pair_start[a1])
            chunks.append((a0, a1, [(s, min(p1, s + pairs_per_chunk)) for s in range(p0, p1, pairs_per_chunk)]))
        # ragged widths (compressed chart): the THC columns a pair sub-chunk / an atom chunk actually reads (the
        # largest kept count of its right / left atoms); columns beyond an atom's count are exact zeros (pad AOs)
        widths, left_widths = {}, {}
        width = getattr(self, "thc_width", None)
        if width is not None and os.environ.get("MLES_K_RAGGED", "1") != "0":
            for a0, a1, subs in chunks:
                left_widths[(a0, a1)] = max(1, int(width[a0:a1].max()))
                for s0, s1 in subs:
                    widths[(s0, s1)] = max(1, int(width[right[s0:s1]].max()))
        plan = SimpleNamespace(uloc=uloc, LU=LU, pos=pos, chunks=chunks, widths=widths, left_widths=left_widths)
        self._plans["half"] = plan
        return plan

    def as_dict(self):
        return dict(atoms=self.natm, nao=self.nao, points_per_atom=self.points, support_columns=self.L,
                    thc_columns=self.L6, support_atom_pairs=self.support_pairs, norm_only_atom_pairs=self.norm_pairs,
                    thc_pairs=self.npairs)


# --------------------------------------------------------------------------------------
# Local AO chart
# --------------------------------------------------------------------------------------

_ELEMENT_BASIS: dict = {}


def _element_ao_alpha(z: int, basis: str = "def2-svpd"):
    """Smallest primitive exponent of the shell of every AO of element z (PySCF AO order)."""
    data = _element_basis(z, basis, "cpu")
    return np.concatenate([np.full((2 * shell.angular + 1) * shell.coeffs.shape[1], float(shell.exps.min()))
                           for shell in data.shells])


def _element_basis(z: int, basis: str, device):
    key = (int(z), basis, str(device))
    if key not in _ELEMENT_BASIS:
        from pyscf import gto
        mol = gto.M(atom=[(int(z), (0.0, 0.0, 0.0))], unit="Bohr", basis=basis, spin=int(z) % 2, verbose=0)
        _ELEMENT_BASIS[key] = extract_basis(mol, dtype=torch.float64, device=device)
    return _ELEMENT_BASIS[key]


def _chart_chunk(coords64, positions64, start, stop, groups, norm_groups, topology, basis_name):
    """Normalised AO chart of atoms start:stop on their local support: ([c,300,L] FP32, norm).

    ``coords64`` holds the chunk's points only ([c, 300, 3]); ``positions64`` all atoms.  Every
    evaluated AO (kept, shell-screened or norm-only) enters the row normalisation.
    """
    c, points, L = stop - start, topology.points, topology.L
    dtype = topology.options.dtype
    origin = positions64.new_zeros(1, 3)
    buffer = coords64.new_zeros(c * (L + 1), points)          # column L collects screened AOs
    norm = coords64.new_zeros(c, points, dtype=dtype)
    for z, a, x, colmap in groups:
        displacement = coords64.index_select(0, a) - positions64.index_select(0, x)[:, None, :]
        basis = _element_basis(z, basis_name, coords64.device)
        values = eval_ao_values(basis, origin, displacement.reshape(-1, 3))      # [n*300, nao_z]
        nz = values.shape[-1]
        norm = norm.index_add(0, a, values.to(dtype).square().sum(-1).reshape(len(a), points))
        values = values.reshape(len(a), points, nz).transpose(1, 2).reshape(-1, points)
        rows = a[:, None] * (L + 1) + torch.where(colmap >= 0, colmap, L)
        buffer = buffer.index_add(0, rows.reshape(-1), values)
    ao = buffer.reshape(c, L + 1, points)[:, :L].transpose(1, 2).to(dtype)
    for z, a, x in norm_groups:
        displacement = coords64.index_select(0, a) - positions64.index_select(0, x)[:, None, :]
        values = eval_ao_values(_element_basis(z, basis_name, coords64.device), origin, displacement.reshape(-1, 3))
        squares = values.to(norm.dtype).square().sum(-1).reshape(len(a), points)
        norm = norm.index_add(0, a, squares)
    norm = norm.clamp_min(1e-24)
    return ao / norm.sqrt()[..., None], norm


class DenseLiveOverlap:
    """Overlap-block provider from a dense live S (``overlap_of_positions``).

    Provider protocol used by the K path (a block-sparse one-electron provider implements the
    same five members; the K path reads only the blocks S[loc_A, loc_A]):

      tensor                      differentiable storage (here the dense live S)
      gather(storage, rows, cols) [c, Lr, Lc] blocks in the K working precision
      new_gradient(storage)       zero accumulator for dE/d(storage)
      scatter(acc, rows, cols, g) acc[rows, cols] += g
      finish(acc, storage)        accumulator -> gradient shaped like storage
    """

    def __init__(self, live_overlap: torch.Tensor, dtype=torch.float32):
        self.tensor, self.dtype = live_overlap, dtype
        self.n = live_overlap.shape[-1]

    def __call__(self, rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
        return self.gather(self.tensor, rows, cols)

    def gather(self, storage, rows, cols):
        return _gather_dense(storage[None], rows, cols)[0].to(self.dtype)

    def new_gradient(self, storage):
        return _new_flat(1, self.n, storage.dtype, storage.device)

    def scatter(self, accumulator, rows, cols, blocks):
        _scatter_blocks(accumulator, rows, cols, blocks[None], self.n)

    def finish(self, accumulator, storage):
        return _shrink(accumulator, self.n)[0]


class _OverlapRHS(torch.autograd.Function):
    """b_p = c_p^T S_A c_p on local overlap blocks; one gradient accumulator for S (O(N) work)."""

    @staticmethod
    def forward(ctx, chart, storage, provider, topology, chunks):
        right = chart.new_empty(chart.shape[:2])
        for start, stop in chunks:
            w = topology.chunk_width(start, stop)
            loc = topology.loc[start:stop, :w]
            c = chart[start:stop, :, :w]
            right[start:stop] = ((c @ provider.gather(storage, loc, loc)) * c).sum(-1)
        ctx.save_for_backward(chart, storage)
        ctx.provider, ctx.topology, ctx.chunks = provider, topology, chunks
        return right

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise NotImplementedError("the linear K provides first derivatives only (no create_graph)")
        chart, storage = ctx.saved_tensors
        provider, topology = ctx.provider, ctx.topology
        grad_chart = torch.zeros_like(chart) if ctx.needs_input_grad[0] else None
        accumulator = provider.new_gradient(storage) if ctx.needs_input_grad[1] else None
        for start, stop in ctx.chunks:
            w = topology.chunk_width(start, stop)
            loc = topology.loc[start:stop, :w]
            c, g = chart[start:stop, :, :w], grad[start:stop]
            blocks = provider.gather(storage, loc, loc)
            if grad_chart is not None:
                grad_chart[start:stop, :, :w] = g[..., None] * (c @ (blocks + blocks.mT))
            if accumulator is not None:
                provider.scatter(accumulator, loc, loc, c.mT @ (g[..., None] * c))
        grad_storage = None if accumulator is None else provider.finish(accumulator, storage)
        return grad_chart, grad_storage, None, None, None


# --------------------------------------------------------------------------------------
# Product-Gram duals: exact 64-step Richardson map, adjoint backward
# --------------------------------------------------------------------------------------

def _gram_moments(chart, vectors, topology, chunks):
    """Mom_k = sum_A C_A^T diag(v_k,A) C_A as flat (nao+1)^2 AO matrices, [k, (nao+1)^2]."""
    k = vectors.shape[0]
    size = topology.nao ** 2 + _TRASH
    accumulate = topology.options.gram_accumulate
    moments = torch.zeros(k, size, dtype=accumulate, device=chart.device)
    for start, stop in chunks:
        c = chart[start:stop, :, :topology.chunk_width(start, stop)]
        weighted = c[None] * vectors[:, start:stop, :, None]                  # [k, c, 300, L]
        local = _mm(weighted.mT, c[None].expand_as(weighted), _gemm_mode(c.device))   # [k, c, L, L]
        index = topology.flat_support_index(start, stop).reshape(-1)
        moments.index_add_(1, index, local.reshape(k, -1).to(accumulate))
    return moments.to(chart.dtype)


def _gram_action(chart, vectors, topology, chunks, ridge):
    moments = _gram_moments(chart, vectors, topology, chunks)
    k = moments.shape[0]
    out = chart.new_empty(k, topology.natm, topology.points)
    for start, stop in chunks:
        c = chart[start:stop, :, :topology.chunk_width(start, stop)]
        local = moments[:, topology.flat_support_index(start, stop)]
        out[:, start:stop] = ((_mm(c[None].expand(local.shape[0], -1, -1, -1), local, _gemm_mode(c.device)))
                              * c[None]).sum(-1)
    return out + float(ridge) * vectors


def _dense_gram(topology):
    """True when the Gram actions run on the dense point x AO chart X [natm*300, nao] instead of per-atom local blocks:
    the local supports already span almost every AO (L >= MLES_K_GRAM_DENSE x nao, default 0.75; compact molecules at
    def2-TZVP: L / nao = 0.91-1.0 for 40-97-atom TM complexes), so X is at most 1/0.75 the size of the local chart
    (no O(N^2) term the local path does not already hold) and within MLES_K_GRAM_DENSE_GB (default 1).  The same
    moments and actions as plain GEMMs, without the per-atom [L, L] block scatter-adds and gathers (FP32 throughout,
    per-atom 300-point inner sums as the local path; summation order differs).  0 disables it."""
    import os
    fraction = float(os.environ.get("MLES_K_GRAM_DENSE", "0.75") or 0)
    if fraction <= 0 or topology.L < fraction * topology.nao:
        return False
    nbytes = 4 * topology.natm * topology.points * topology.nao
    return nbytes <= float(os.environ.get("MLES_K_GRAM_DENSE_GB", "1")) * 2 ** 30


def _dense_chart(chart, topology):
    """X [natm*300, nao]: each atom's chart rows on their AO columns (pad columns, zero in the chart, dropped)."""
    natm, points, L = chart.shape
    nao = topology.nao
    x = chart.new_zeros(natm, points, nao + 1)
    x.scatter_(2, topology.loc[:, None, :].expand(natm, points, L), chart)
    return x[..., :nao].reshape(natm * points, nao)


_DENSE_GROUP_BYTES = 256 * _MIB      # per-atom moment blocks [g, nao, nao] summed per group of atoms


def _dense_moments(x, vectors):
    """Mom_k = X^T diag(v_k) X [k, nao, nao] for vectors [k, natm, 300].

    The point sum runs per atom (batched [nao, 300] x [300, nao] GEMMs over a group of atoms, then summed): the
    local path's 300-point FP32 inner sums.  One GEMM over all natm*300 points (MLES_K_GRAM_DENSE_BLOCKS=0) is ~20%
    faster, but its ~100x longer FP32 inner sum shifts the THC exchange energy by -1 to -5 uHa at the 40-97-atom TM
    complexes against FP64 duals (per-atom blocks and the local path: -0.3 to -0.9 uHa)."""
    import os
    k, natm, points = vectors.shape
    nao = x.shape[1]
    if os.environ.get("MLES_K_GRAM_DENSE_BLOCKS", "1") == "0":
        return torch.stack([x.mT @ (v * x) for v in vectors.reshape(k, -1, 1)])
    x3 = x.reshape(natm, points, nao)
    group = max(1, int(_DENSE_GROUP_BYTES // (x.element_size() * nao * nao)))
    out = x.new_zeros(k, nao, nao)
    for s in range(0, natm, group):
        xs = x3[s:s + group]
        for i in range(k):
            out[i] += torch.bmm(xs.mT, vectors[i, s:s + group, :, None] * xs).sum(0)
    return out


def _dense_action(x, vectors, ridge):
    """(M v)_p = x_p^T Mom(v) x_p + ridge v_p for vectors [k, natm, 300]."""
    moments = _dense_moments(x, vectors)
    out = torch.stack([((x @ m) * x).sum(-1) for m in moments]).reshape(vectors.shape)
    return out + float(ridge) * vectors


def _gather_chart(gx, topology):
    """Chart-layout [natm, 300, L] gradient of the dense chart's [natm*300, nao] one (pad columns 0)."""
    natm, points, L = topology.natm, topology.points, topology.L
    padded = torch.cat((gx.reshape(natm, points, -1), gx.new_zeros(natm, points, 1)), -1)
    return padded.gather(2, topology.loc[:, None, :].expand(natm, points, L))


# ---- explicit product Gram (dense chart, compact molecules) -------------------------------------------------------
# M = (X X^T) o (X X^T) as one [N, N] FP32 matrix (N = natm * 300 points): each Richardson action is then a matrix-
# vector product (2 N^2 flops) instead of the moment form's two N nao^2 GEMMs (2 N nao^2 flops each; 180x more at 97
# atoms / 1627 AOs).  Size-gated O(N^2) memory: 3.4 GiB at 97 atoms, held only inside the dual map's forward and
# backward (never across the SCF).  The accuracy of G = X X^T decides that of the duals: against FP64 duals, the THC
# exchange energy at 97 atoms (DACHEY) moved by -2.5 uHa with one FP32 GEMM per row block (1627-term inner sums), by
# -0.4 uHa with FP32 partial products over 128-AO blocks accumulated in FP32 ("split"), by -0.03 uHa with an FP64 GEMM
# ("fp64"); the moment form: -0.9 uHa (RTX 5090; 40 / 71 atoms: -0.18 / -0.29 split, -0.21 / -0.69 moment form).
_EXPLICIT_BLOCK_BYTES = 512 * _MIB    # row-block temporaries of the Gram formation and the chart gradient
_EXPLICIT_SPLIT_K = 128               # AO block of the FP32 partial Gram products (split mode)


def _explicit_gram(topology, device=None):
    """True when the Richardson actions run on the explicit product Gram: the dense-chart path applies, the [N, N]
    FP32 matrix fits MLES_K_GRAM_EXPLICIT_GB (default 4: up to ~109 atoms) and, at the time of the call, 2.5 times it
    is free on the device (else the moment form, the same map).  MLES_K_GRAM_EXPLICIT=0 disables it."""
    import os
    if os.environ.get("MLES_K_GRAM_EXPLICIT", "1") == "0" or not _dense_gram(topology):
        return False
    n = topology.natm * topology.points
    nbytes = 4 * n * n
    if nbytes > float(os.environ.get("MLES_K_GRAM_EXPLICIT_GB", "4")) * 2 ** 30:
        return False
    if device is not None and torch.device(device).type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        free += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        if free < 2.5 * nbytes:
            return False
    return True


def _explicit_g_mode(device):
    """MLES_K_GRAM_EXPLICIT_G: "fp64" (FP64 GEMM: data-centre GPUs, where it runs at the FP32 rate), "split" (FP32
    partial products over 128-AO blocks: GPUs with slow FP64) or "auto" (default: fp64 on compute capability 8.0 /
    9.0 / 10.0, else split)."""
    import os
    mode = os.environ.get("MLES_K_GRAM_EXPLICIT_G", "auto")
    if mode == "auto":
        device = torch.device(device)
        capability = torch.cuda.get_device_capability(device) if device.type == "cuda" else (0, 0)
        mode = "fp64" if capability in ((8, 0), (9, 0), (10, 0)) else "split"
    if mode not in ("fp64", "split"):
        raise ValueError(f"MLES_K_GRAM_EXPLICIT_G={mode!r}")
    return mode


class _GramRows:
    """Row blocks G[s:e] = X[s:e] X^T [b, N] (see _explicit_g_mode): FP64 GEMM, or FP32 GEMMs over 128-AO column
    blocks accumulated into one FP32 block (the GEMM epilogue adds each partial product: inner sums of 128 terms)."""

    def __init__(self, x):
        self.x, (self.n, self.nao) = x, x.shape
        self.mode = _explicit_g_mode(x.device)
        if self.mode == "fp64":
            self.x64 = x.double()
            self.rows = max(1, int(_EXPLICIT_BLOCK_BYTES // (16 * self.n)))
        else:
            self.rows = max(1, int(_EXPLICIT_BLOCK_BYTES // (8 * self.n)))

    def __call__(self, start, stop):
        if self.mode == "fp64":
            return self.x64[start:stop] @ self.x64.mT
        x, kb = self.x, _EXPLICIT_SPLIT_K
        out = x.new_zeros(stop - start, self.n)
        for k in range(0, self.nao, kb):
            out.addmm_(x[start:stop, k:k + kb], x[:, k:k + kb].mT)
        return out


def _explicit_matrix(x, keep=False):
    """M = G o G [N, N] FP32 (no ridge), formed in row blocks; ``keep``: also return G itself rounded to FP32 (else
    None), for a backward that then forms neither G nor M from the chart again."""
    n = x.shape[0]
    m = torch.empty(n, n, dtype=x.dtype, device=x.device)
    g32 = torch.empty(n, n, dtype=x.dtype, device=x.device) if keep else None
    gram = _GramRows(x)
    for s in range(0, n, gram.rows):
        e = min(n, s + gram.rows)
        g = gram(s, e)
        if keep:
            g32[s:e] = g
        m[s:e] = g.square_()
    return m, g32


def _keep_gram(topology, device):
    """Keep G (FP32 [N, N]) from the dual map's forward to its backward (MLES_K_GRAM_KEEP, default 1) on cards of
    >= 30 GiB with 3.5 x its size free: the backward then squares it for M and reads its rows for the chart cotangent
    instead of forming G twice more (two FP64 GEMMs of 2 N^2 nao flops at 97 atoms).  A memory-for-compute trade held
    through the SCF (and TDA) of a force-graph context: 3.4 GiB at 97 atoms (S1 MD step peak 18.5 -> 21.7 GiB on the
    H200); 24 GB cards keep the recomputation."""
    import os
    if os.environ.get("MLES_K_GRAM_KEEP", "1") == "0":
        return False
    nbytes = 4 * (topology.natm * topology.points) ** 2
    if torch.device(device).type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        free += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        if total < 30 * 2 ** 30 or free < 3.5 * nbytes:
            return False
    return True


def _explicit_action(m, vectors, ridge):
    """(M v)_p + ridge v_p for vectors [k, natm, 300]: per-atom 300-point FP32 inner sums (one batched GEMM over the
    atom blocks of M's columns, no copy of M), summed over the atoms in FP64."""
    k, natm, points = vectors.shape
    n = m.shape[0]
    blocks = m.view(n, natm, points).transpose(0, 1)                                    # [natm, N, 300] view
    partial = torch.bmm(blocks, vectors.permute(1, 2, 0))                                # [natm, N, k]
    out = partial.sum(0, dtype=torch.float64).to(vectors.dtype).mT.reshape(k, natm, points)
    return out + float(ridge) * vectors


def _richardson_step(m, weights, right, row_sum, ridge: float):
    """One explicit Richardson step: (residual, next weights) of a_{t+1} = a_t + (b - M a_t) / (M 1)."""
    residual = right - _explicit_action(m, weights[None], ridge)[0]
    return residual, weights + residual / row_sum


def _richardson_adjoint_step(m, adjoint, row_sum, residual, grad_right, grad_row, ridge: float):
    """One step of the explicit Richardson adjoint recursion: (u, adjoint, grad_right, grad_row)."""
    u = adjoint / row_sum
    return (u, adjoint - _explicit_action(m, u[None], ridge)[0], grad_right + u,
            grad_row - u * residual / row_sum)


_DUAL_STEPS = {}


def _richardson_loop(m, initial, right, row_sum, ridge: float, iterations: int):
    """All explicit Richardson steps: (a_T, stacked iterates a_0..a_{T-1}, stacked residuals)."""
    weights = initial
    iterates, residuals = [], []
    for _ in range(iterations):
        iterates.append(weights)
        residual, weights = _richardson_step(m, weights, right, row_sum, ridge)
        residuals.append(residual)
    return weights, torch.stack(iterates), torch.stack(residuals)


def _richardson_adjoint_loop(m, grad, row_sum, residuals, grad_right, grad_row, ridge: float):
    """All adjoint steps (t = T-1 .. 0): (adjoint, grad_right, grad_row, stacked u_t in that order)."""
    adjoint = grad
    lefts = []
    for t in range(residuals.shape[0] - 1, -1, -1):
        u, adjoint, grad_right, grad_row = _richardson_adjoint_step(m, adjoint, row_sum, residuals[t], grad_right,
                                                                    grad_row, ridge)
        lefts.append(u)
    return adjoint, grad_right, grad_row, torch.stack(lefts)


def _dual_loop(name):
    """MLES_K_DUALS_LOOP (default 1, with MLES_K_DUALS_COMPILE): the 64 Richardson steps of the context (and the 64
    adjoint steps of the force backward) as one compiled function each instead of 64 compiled step calls (one call's
    guard / wrapper overhead instead of 64); the same step arithmetic.  None: the per-step path."""
    import os
    if (os.environ.get("MLES_K_DUALS_LOOP", "1") != "1" or os.environ.get("MLES_K_DUALS_COMPILE", "1") != "1"
            or not torch.cuda.is_available()):
        return None
    key = "loop_" + name
    if key not in _DUAL_STEPS:
        from model.grids.becke import persistent_compile_cache
        from scripts.qm9_b97_tiled import _raise_recompile_limit, _with_recompile_limit
        persistent_compile_cache()
        _raise_recompile_limit()
        _DUAL_STEPS[key] = _with_recompile_limit(torch.compile(
            {"forward": _richardson_loop, "adjoint": _richardson_adjoint_loop}[name], dynamic=True))
    return _DUAL_STEPS[key]


def _dual_step(name):
    """The explicit Richardson steps compiled (MLES_K_DUALS_COMPILE=1, default, CUDA): the batched block GEMM and
    one fused kernel per step instead of ~9 launches (64 steps in the context, 64 in the force backward)."""
    import os
    if os.environ.get("MLES_K_DUALS_COMPILE", "1") != "1" or not torch.cuda.is_available():
        return {"forward": _richardson_step, "adjoint": _richardson_adjoint_step}[name]
    if name not in _DUAL_STEPS:
        from model.grids.becke import persistent_compile_cache
        persistent_compile_cache()
        _DUAL_STEPS[name] = torch.compile({"forward": _richardson_step, "adjoint": _richardson_adjoint_step}[name],
                                          dynamic=True)
    return _DUAL_STEPS[name]


def _explicit_chart_gradient(x, left, right, natm, points, kept=None):
    """dL/dX of L = sum_t left_t^T M right_t (M = G o G): 2 [(A B^T + B A^T) o G] X with A, B = [N, T] stacks.

    Row blocks of G are recomputed (never all of G) unless ``kept`` holds G; the long point sum of each block's
    product with X runs over column groups of 16 atoms accumulated in FP64."""
    n, nao = x.shape
    out = torch.empty_like(x)
    gram = _GramRows(x) if kept is None else None
    rows = gram.rows if gram is not None else max(1, int(_EXPLICIT_BLOCK_BYTES // (8 * n)))
    group = 16 * points
    for s in range(0, n, rows):
        e = min(n, s + rows)
        g = kept[s:e].clone() if kept is not None else gram(s, e).to(x.dtype)            # [b, N]
        t = left[s:e] @ right.mT
        t.addmm_(right[s:e], left.mT)
        g.mul_(t)
        del t
        acc = torch.zeros(e - s, nao, dtype=torch.float64, device=x.device)
        for q in range(0, n, group):
            acc += (g[:, q:q + group] @ x[q:q + group]).double()
        out[s:e] = (2.0 * acc).to(x.dtype)
        del g, acc
    return out


class _RichardsonDuals(torch.autograd.Function):
    """a_T of a_{t+1} = a_t + (b - M a_t)/(M 1), M = (C C^T)o(C C^T) + ridge I."""

    @staticmethod
    def forward(ctx, chart, right, initial, topology, iterations, ridge):
        dense = _dense_gram(topology)
        chunks = topology.atom_chunks(8 * topology.points * topology.L + 16 * topology.L ** 2)
        m = kept = None
        if dense:
            x = _dense_chart(chart, topology)
            if _explicit_gram(topology, chart.device):
                m, kept = _explicit_matrix(x, keep=chart.requires_grad and _keep_gram(topology, chart.device))
                del x
                action = lambda v: _explicit_action(m, v, ridge)               # noqa: E731
            else:
                action = lambda v: _dense_action(x, v, ridge)                  # noqa: E731
        else:
            action = lambda v: _gram_action(chart, v, topology, chunks, ridge)  # noqa: E731
        ones = torch.ones_like(right)[None]
        row_sum = action(ones)[0].clamp_min(torch.finfo(chart.dtype).tiny)
        weights = initial
        iterates, residuals = [], []
        step = _dual_step("forward") if m is not None and chart.is_cuda else None
        loop = _dual_loop("forward") if step is not None and int(iterations) > 0 else None
        if loop is not None:
            weights, stacked_iterates, stacked_residuals = loop(m, weights, right, row_sum, float(ridge),
                                                                int(iterations))
            del m, action
            ctx.save_for_backward(chart, row_sum, stacked_iterates, stacked_residuals)
            ctx.topology, ctx.chunks, ctx.ridge, ctx.dense = topology, chunks, float(ridge), dense
            ctx.gram = kept
            return weights
        for _ in range(int(iterations)):
            iterates.append(weights)
            if step is not None:
                residual, weights = step(m, weights, right, row_sum, float(ridge))
                residuals.append(residual)
                continue
            residual = right - action(weights[None])[0]
            residuals.append(residual)
            weights = weights + residual / row_sum
        del m, action
        ctx.save_for_backward(chart, row_sum, torch.stack(iterates), torch.stack(residuals))
        ctx.topology, ctx.chunks, ctx.ridge, ctx.dense = topology, chunks, float(ridge), dense
        ctx.gram = kept                         # G (FP32) for the explicit backward, or None
        return weights

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise NotImplementedError("the linear K provides first derivatives only (no create_graph)")
        if ctx.dense and _explicit_gram(ctx.topology, grad.device):
            return _RichardsonDuals._explicit_backward(ctx, grad)
        if ctx.dense:
            return _RichardsonDuals._dense_backward(ctx, grad)
        chart, row_sum, iterates, residuals = ctx.saved_tensors
        topology, chunks, ridge = ctx.topology, ctx.chunks, ctx.ridge
        need_chart = ctx.needs_input_grad[0]
        adjoint = grad.contiguous()
        grad_right = torch.zeros_like(row_sum)
        grad_row = torch.zeros_like(row_sum)
        grad_chart = torch.zeros_like(chart) if need_chart else None
        for t in range(iterates.shape[0] - 1, -1, -1):
            u = adjoint / row_sum
            grad_right = grad_right + u
            grad_row = grad_row - u * residuals[t] / row_sum
            w = iterates[t]
            vectors = torch.stack((u, w)) if need_chart else u[None]
            moments = _gram_moments(chart, vectors, topology, chunks)
            action = chart.new_empty(topology.natm, topology.points)
            for start, stop in chunks:
                width = topology.chunk_width(start, stop)
                c = chart[start:stop, :, :width]
                local = moments[:, topology.flat_support_index(start, stop)]
                z = _mm(c[None].expand(local.shape[0], -1, -1, -1), local, _gemm_mode(c.device))   # C Mom(u), C Mom(w)
                action[start:stop] = (z[0] * c).sum(-1)
                if need_chart:
                    # dL/dc_p += 2 [x_p Mom(y) + y_p Mom(x)] c_p for dM = x y^T, x = -u, y = w.
                    grad_chart[start:stop, :, :width] -= 2.0 * (u[start:stop, :, None] * z[1]
                                                                + w[start:stop, :, None] * z[0])
            adjoint = adjoint - action - ridge * u
        if need_chart:
            # row_sum = M 1: dM = grad_row 1^T.
            vectors = torch.stack((grad_row, torch.ones_like(grad_row)))
            moments = _gram_moments(chart, vectors, topology, chunks)
            for start, stop in chunks:
                width = topology.chunk_width(start, stop)
                c = chart[start:stop, :, :width]
                z = c[None] @ moments[:, topology.flat_support_index(start, stop)]
                grad_chart[start:stop, :, :width] += 2.0 * (grad_row[start:stop, :, None] * z[1] + z[0])
        return grad_chart, grad_right, adjoint, None, None, None

    @staticmethod
    def _explicit_backward(ctx, grad):
        """backward on the explicit product Gram: the adjoint recursion with matrix-vector actions, then the chart
        cotangent of all 65 bilinear terms in one pass (_explicit_chart_gradient)."""
        chart, row_sum, iterates, residuals = ctx.saved_tensors
        topology, ridge = ctx.topology, ctx.ridge
        need_chart = ctx.needs_input_grad[0]
        x = _dense_chart(chart, topology)
        kept = getattr(ctx, "gram", None)
        m = kept.square() if kept is not None else _explicit_matrix(x)[0]
        adjoint = grad.contiguous()
        grad_right = torch.zeros_like(row_sum)
        grad_row = torch.zeros_like(row_sum)
        lefts = []
        step = _dual_step("adjoint") if grad.is_cuda else None
        loop = _dual_loop("adjoint") if step is not None and iterates.shape[0] > 0 else None
        if loop is not None:
            adjoint, grad_right, grad_row, stacked = loop(m, adjoint, row_sum, residuals, grad_right, grad_row,
                                                          float(ridge))
            lefts = list(stacked.unbind(0))
        for t in (range(iterates.shape[0] - 1, -1, -1) if loop is None else ()):
            if step is not None:
                u, adjoint, grad_right, grad_row = step(m, adjoint, row_sum, residuals[t], grad_right, grad_row,
                                                        float(ridge))
                lefts.append(u)
                continue
            u = adjoint / row_sum
            grad_right = grad_right + u
            grad_row = grad_row - u * residuals[t] / row_sum
            lefts.append(u)
            adjoint = adjoint - _explicit_action(m, u[None], ridge)[0]       # (M + ridge) u
        del m
        grad_chart = None
        if need_chart:
            # dM = x y^T per step (x = -u_t, y = w_t) and the row sum's dM = grad_row 1^T
            count = iterates.shape[0]
            left = torch.stack([-v for v in lefts] + [grad_row]).reshape(count + 1, -1).mT.contiguous()
            right = torch.cat((iterates.flip(0).reshape(count, -1), torch.ones_like(grad_row).reshape(1, -1))
                              ).mT.contiguous()
            del lefts
            grad_x = _explicit_chart_gradient(x, left, right, topology.natm, topology.points, kept=kept)
            grad_chart = _gather_chart(grad_x, topology)
        return grad_chart, grad_right, adjoint, None, None, None

    @staticmethod
    def _dense_backward(ctx, grad):
        """backward on the dense chart: the same adjoint recursion and chart cotangent as the local path."""
        chart, row_sum, iterates, residuals = ctx.saved_tensors
        topology, ridge = ctx.topology, ctx.ridge
        need_chart = ctx.needs_input_grad[0]
        x = _dense_chart(chart, topology)
        adjoint = grad.contiguous()
        grad_right = torch.zeros_like(row_sum)
        grad_row = torch.zeros_like(row_sum)
        grad_x = torch.zeros_like(x) if need_chart else None
        for t in range(iterates.shape[0] - 1, -1, -1):
            u = adjoint / row_sum
            grad_right = grad_right + u
            grad_row = grad_row - u * residuals[t] / row_sum
            w = iterates[t]
            moments = _dense_moments(x, torch.stack((u, w)) if need_chart else u[None])
            z0 = x @ moments[0]                                                # C Mom(u)
            action = (z0 * x).sum(-1).reshape(u.shape)
            if need_chart:
                # dL/dc_p += 2 [x_p Mom(y) + y_p Mom(x)] c_p for dM = x y^T, x = -u, y = w.
                z1 = x @ moments[1]                                            # C Mom(w)
                grad_x -= 2.0 * (u.reshape(-1, 1) * z1 + w.reshape(-1, 1) * z0)
                del z1
            del z0, moments
            adjoint = adjoint - action - ridge * u
        grad_chart = None
        if need_chart:
            # row_sum = M 1: dM = grad_row 1^T.
            moments = _dense_moments(x, torch.stack((grad_row, torch.ones_like(grad_row))))
            grad_x += 2.0 * (grad_row.reshape(-1, 1) * (x @ moments[1]) + x @ moments[0])
            grad_chart = _gather_chart(grad_x, topology)
        return grad_chart, grad_right, adjoint, None, None, None


def richardson_duals(chart, right, initial, topology, *, iterations, ridge):
    """Exact fixed polynomial dual map on a local chart ([natm,300,L] FP32); right/initial [natm,300]."""
    return _RichardsonDuals.apply(chart, right, initial, topology, int(iterations), float(ridge))


# --------------------------------------------------------------------------------------
# Streamed THC contraction
# --------------------------------------------------------------------------------------

def _cell_coulomb(squared_distance, distance, denominator):
    """model.hybrid.analytic_grid_exchange.finite_cell_coulomb from shared pieces
    (same algebra, without its host-synchronizing positivity check; widths are clamped > 0)."""
    kappa = denominator.rsqrt()
    x_squared = kappa.square() * squared_distance
    series = (2.0 / math.sqrt(math.pi)) * kappa * (
        1.0 + x_squared * (-1.0 / 3.0 + x_squared * (1.0 / 10.0 - x_squared / 42.0)))
    regular = torch.special.erf(kappa * distance) / distance
    return torch.where(x_squared < 1.0e-6, series, regular)


_COMPILED = {}


def _pair_coupling(x_l, x_r, raw_l, raw_r, dual_l, dual_r, taper, width_scale):
    """Production H_AB = taper * diag(a_A) G_AB diag(a_B), elementwise over [pairs, 300, 300]: fused by
    torch.compile (forward and its autograd backward); MLES_K_COMPILE=0 keeps it eager."""
    import os
    if os.environ.get("MLES_K_COMPILE", "1") == "0":
        return _pair_coupling_eager(x_l, x_r, raw_l, raw_r, dual_l, dual_r, taper, width_scale)
    if "coupling" not in _COMPILED:
        _COMPILED["coupling"] = torch.compile(_pair_coupling_eager, dynamic=True)
    return _COMPILED["coupling"](x_l, x_r, raw_l, raw_r, dual_l, dual_r, taper, float(width_scale))


def _pair_coupling_eager(x_l, x_r, raw_l, raw_r, dual_l, dual_r, taper, width_scale):
    """Production H_AB = taper * diag(a_A) G_AB diag(a_B) (scripts/qm9_cs_thc_kernel._analytic_blocks)."""
    width_l = raw_l.abs().clamp_min(1.0e-18).pow(1.0 / 3.0) * float(width_scale)
    width_r = raw_r.abs().clamp_min(1.0e-18).pow(1.0 / 3.0) * float(width_scale)
    squared_distance = sum((x_l[:, :, None, k] - x_r[:, None, :, k]).square() for k in range(3))
    distance = squared_distance.clamp_min(torch.finfo(squared_distance.dtype).tiny).sqrt()
    denominator = 2.0 * (width_l.square()[..., :, None] + width_r.square()[..., None, :])
    full = _cell_coulomb(squared_distance, distance, denominator)
    base = _X_FULL * full
    if _X_LR:
        base = base + _X_LR * _cell_coulomb(squared_distance, distance, denominator + _X_OMEGA ** -2)
    blocks = dual_l[:, :, None] * base * dual_r[:, None, :]
    return blocks * taper[:, None, None]


def _scatter_blocks(flat, rows, cols, values, n):
    """flat[:, (rows, cols)] += values (atomic index_add on spread indices)."""
    flat.index_add_(1, _flat_index(rows, cols, n).reshape(-1), values.reshape(values.shape[0], -1).to(flat.dtype))


_MODES = ("energy", "operator", "energy_operator", "oriented", "quadratic")


def _chunk_terms(mode, c_l, c_r, coupling, d_lr, d_rl, off):
    """Local THC terms of one pair chunk.

    energy:    -sum_b w_b sum_pq H g^2,  g = C_l D C_r^T, w = 1 (A != B) or 1/2      [nb]
    operator:  X_b = C_l^T (H o g) C_r   (scattered as -X at (l,r), -X^T at (r,l) off-diag)
    oriented:  X_lr = C_l^T (H o g_lr) C_r and X_rl = C_r^T (H^T o g_rl) C_l (off-diag)
    quadratic: -sum_b [H o g_lr^2 + off H^T o g_rl^2]                                  [nb]
    """
    gamma = (c_l[None] @ d_lr) @ c_r.mT[None]                                  # [nb, b, 300, 300]
    action = gamma * coupling[None]
    if mode in ("energy", "energy_operator"):
        weight = (1.0 - 0.5 * (~off).to(torch.float64))
        block = (gamma * action).to(torch.float64).sum((-2, -1))
        energy = -(block * weight).sum(-1)
        if mode == "energy":
            return energy
        return energy, c_l.mT[None] @ (action @ c_r[None])
    if mode == "operator":
        return c_l.mT[None] @ (action @ c_r[None])
    if mode == "quadratic":
        value = -(gamma * action).to(torch.float64).sum((-3, -2, -1))
        if d_rl is not None:
            gamma_rl = (c_r[None] @ d_rl) @ c_l.mT[None]
            value = value - (gamma_rl.square() * coupling.mT[None] * off.to(gamma_rl)[None, :, None, None]
                             ).to(torch.float64).sum((-3, -2, -1))
        return value
    x_lr = c_l.mT[None] @ (action @ c_r[None])
    x_rl = None
    if d_rl is not None:
        gamma_rl = (c_r[None] @ d_rl) @ c_l.mT[None]
        x_rl = c_r.mT[None] @ ((gamma_rl * coupling.mT[None]) @ c_l[None])
    return x_lr, x_rl


def _scoped_needs(needs):
    """(density, chart, dual, coords, raw, taper) gradient flags; inside scripts.adjoint_scope.density_adjoints_only()
    only the density cotangent is formed (orbital-only derivatives such as the excited-state right-hand side)."""
    from scripts.adjoint_scope import geometry_adjoints
    return tuple(needs) if geometry_adjoints() else (needs[0],) + (False,) * (len(needs) - 1)


class _THCStream(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mode, context, density, chart, dual, coords, raw, taper):
        topology = context.topology
        nb, n = density.shape[0], density.shape[-1]
        oriented = mode in ("oriented", "quadratic")
        if mode in ("energy", "quadratic"):
            out = torch.zeros(nb, dtype=torch.float64, device=density.device)
        else:
            out = _new_flat(nb, n, topology.options.operator_accumulate, density.device)
        for start, stop, o, n_off in context.chunks(nb):
            left, right = topology.left[start:stop], topology.right[start:stop]
            rows, cols = topology.loc6.index_select(0, left), topology.loc6.index_select(0, right)
            off = left != right
            coupling = context.coupling(start, stop, coords, raw, dual, taper)
            c_l, c_r = chart.index_select(0, left), chart.index_select(0, right)
            d_lr = _gather_dense(density, rows, cols)
            d_rl = _gather_dense(density, cols, rows) if oriented else None
            terms = _chunk_terms(mode, c_l, c_r, coupling, d_lr, d_rl, off)
            if mode in ("energy", "quadratic"):
                out += terms
            elif mode == "operator":
                _scatter_blocks(out, rows, cols, -terms, n)
                if n_off:
                    _scatter_blocks(out, cols.index_select(0, o), rows.index_select(0, o),
                                    -terms.index_select(1, o).mT, n)
            else:
                x_lr, x_rl = terms
                _scatter_blocks(out, rows, cols, -x_lr, n)
                if n_off:
                    _scatter_blocks(out, cols.index_select(0, o), rows.index_select(0, o),
                                    -x_rl.index_select(1, o), n)
        if mode == "operator":
            out = _shrink(out, n).to(density.dtype)        # FP64 sums, then symmetrize in working precision
            out = 0.5 * (out + out.mT)
        elif mode == "oriented":
            out = _shrink(out, n).to(density.dtype).contiguous()
        ctx.save_for_backward(density, chart, dual, coords, raw, taper)
        ctx.mode, ctx.context = mode, context
        return out

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise NotImplementedError("the linear K provides first derivatives only (no create_graph)")
        density, chart, dual, coords, raw, taper = ctx.saved_tensors
        mode, context = ctx.mode, ctx.context
        topology = context.topology
        needs = _scoped_needs(ctx.needs_input_grad[2:])
        nb, n = density.shape[0], density.shape[-1]
        oriented = mode in ("oriented", "quadratic")
        if mode == "operator":
            cot = 0.5 * (grad + grad.mT)
        else:
            cot = grad
        g_density = _new_flat(nb, n, topology.options.operator_accumulate, density.device) if needs[0] else None
        g_chart = torch.zeros_like(chart) if needs[1] else None
        g_dual = torch.zeros_like(dual) if needs[2] else None
        g_coords = torch.zeros_like(coords) if needs[3] else None
        g_raw = torch.zeros_like(raw) if needs[4] else None
        g_taper = torch.zeros_like(taper) if needs[5] else None
        for start, stop, o, n_off in context.chunks(nb, backward=True):
            left, right = topology.left[start:stop], topology.right[start:stop]
            rows, cols = topology.loc6.index_select(0, left), topology.loc6.index_select(0, right)
            off = left != right
            with torch.enable_grad():
                leaves = dict(
                    d_lr=_gather_dense(density, rows, cols),
                    d_rl=_gather_dense(density, cols, rows) if oriented else None,
                    c_l=chart.index_select(0, left), c_r=chart.index_select(0, right),
                    a_l=dual.index_select(0, left), a_r=dual.index_select(0, right),
                    x_l=coords.index_select(0, left), x_r=coords.index_select(0, right),
                    w_l=raw.index_select(0, left), w_r=raw.index_select(0, right),
                    t=taper[start:stop])
                flags = dict(d_lr=needs[0], d_rl=needs[0] and oriented, c_l=needs[1], c_r=needs[1],
                             a_l=needs[2], a_r=needs[2], x_l=needs[3], x_r=needs[3], w_l=needs[4],
                             w_r=needs[4], t=needs[5])
                for key, value in leaves.items():
                    if value is not None:
                        leaves[key] = value.detach().requires_grad_(flags[key])
                coupling = _pair_coupling(leaves["x_l"], leaves["x_r"], leaves["w_l"], leaves["w_r"],
                                          leaves["a_l"], leaves["a_r"], leaves["t"], context.width_scale)
                terms = _chunk_terms(mode, leaves["c_l"], leaves["c_r"], coupling, leaves["d_lr"],
                                     leaves["d_rl"], off)
                if mode in ("energy", "quadratic"):
                    scalar = (terms * cot.to(terms)).sum()
                elif mode == "operator":
                    w_lr = _gather_dense(cot, rows, cols)
                    weight = (1.0 + off.to(w_lr))[None, :, None, None]
                    scalar = -(w_lr * weight * terms).sum()
                else:
                    x_lr, x_rl = terms
                    scalar = -(_gather_dense(cot, rows, cols) * x_lr).sum()
                    if n_off:
                        scalar = scalar - (_gather_dense(cot, cols.index_select(0, o), rows.index_select(0, o))
                                           * x_rl.index_select(1, o)).sum()
                keys = [k for k, v in leaves.items() if v is not None and v.requires_grad]
                grads = dict(zip(keys, torch.autograd.grad(scalar, [leaves[k] for k in keys], allow_unused=True)))
            if g_density is not None:
                if grads.get("d_lr") is not None:
                    _scatter_blocks(g_density, rows, cols, grads["d_lr"], n)
                if grads.get("d_rl") is not None:
                    _scatter_blocks(g_density, cols, rows, grads["d_rl"], n)
            for name, target, l_key, r_key in (("chart", g_chart, "c_l", "c_r"), ("dual", g_dual, "a_l", "a_r"),
                                               ("coords", g_coords, "x_l", "x_r"), ("raw", g_raw, "w_l", "w_r")):
                if target is None:
                    continue
                if grads.get(l_key) is not None:
                    target.index_add_(0, left, grads[l_key])
                if grads.get(r_key) is not None:
                    target.index_add_(0, right, grads[r_key])
            if g_taper is not None and grads.get("t") is not None:
                g_taper[start:stop] += grads["t"]
        if g_density is not None:
            g_density = _shrink(g_density, n).to(density.dtype)
        return None, None, g_density, g_chart, g_dual, g_coords, g_raw, g_taper


# --------------------------------------------------------------------------------------
# Half-transformed THC contraction (energy, Fock operator, energy backward)
# --------------------------------------------------------------------------------------
# gamma_AB = C_A D_AB C_B^T is formed from the left atom's half transform Y_A = C_A D[loc6_A, U_A]
# ([300, |U_A|], once per atom) and one [300, L6] x [L6, 300] product per pair, instead of an
# [L6, L6] density block and two [300, L6] x [L6, L6] products per pair (L6 >> 300 points).  The
# operator is accumulated in point space, W_A = sum_B 2 w_AB (H o gamma_AB) C_B on U_A, and transformed
# once per atom: O'[U_A, loc6_A] -= (C_A^T W_A)^T, then F = (O' + O'^T) / 2 as in the block kernel.  The
# energy backward reuses the buffers with G = dE/dgamma: dE/dY_A = sum_B G_AB C_B (= W_A),
# dC_A = W_A D[U_A, loc6_A], dC_B = G_AB^T Y_A[:, loc6_B].

def _half_rows(density, topology, plan, chart, a0, a1):
    """D[U_A, loc6_A] [c, LU, wl] and Y_A^T = D[U_A, loc6_A] C_A^T with zero trash rows [c, LU + T, 300] (wl: the atom
    chunk's ragged width, plan.left_widths; the full L6 without a compressed chart)."""
    wl = _left_width(plan, topology, a0, a1)
    block = _gather_dense(density[None], plan.uloc[a0:a1], topology.loc6[a0:a1, :wl])[0]
    y = _mm(block, chart[a0:a1, :, :wl].mT, _gemm_mode(block.device))
    return block, torch.cat((y, y.new_zeros(a1 - a0, _HALF_TRASH, y.shape[-1])), 1)


def _left_width(plan, topology, a0, a1):
    return getattr(plan, "left_widths", {}).get((a0, a1), topology.L6)


def _pair_width(plan, topology, p0, p1):
    return getattr(plan, "widths", {}).get((p0, p1), topology.L6)


def _half_pair_rows(plan, topology, a0, p0, p1, width=None):
    """Flat rows of the pairs' right-atom THC columns (the first ``width``) in the chunk's [c * (LU + T), 300]
    buffers."""
    stride = plan.LU + _HALF_TRASH
    pos = plan.pos[p0:p1] if width is None else plan.pos[p0:p1, :width]
    return ((topology.left[p0:p1] - a0)[:, None] * stride + pos).reshape(-1)


def _half_directions(mode, left, right, dtype):
    """Pair-chunk directions [(transposed, value weight, operator weight)].

    Symmetric modes read gamma_BA(D) = gamma_AB^T from Y(D) once per unordered pair (w = 1/2 on the diagonal,
    the operator weight 2w gives dE/dD after the final symmetrisation).  General (TDA) modes read both ordered
    pairs: gamma_AB(D)^T from Y(D^T) and gamma_BA(D) from Y(D) (off-diagonal pairs only)."""
    diagonal = (left == right).to(dtype)
    if mode in ("energy", "energy_operator"):
        weight = 1.0 - 0.5 * diagonal
        return [(False, weight, 2.0 * weight)]
    off = 1.0 - diagonal
    ones = torch.ones_like(diagonal)
    return [(True, ones, ones), (False, off, off)]


def lowrank_symmetric(a, rank_bound, *, oversample=16, tolerance=1e-12, seed=0, probes=4):
    """(W [n, r], lam [r]) with a = W diag(lam) W^T for a symmetric FP64 matrix of rank <= rank_bound (randomized
    range finder, FP64; eigenvalues below tolerance x max dropped), or None when the factor misses a on ``probes``
    independent random vectors by more than 1e-11 relative (rank above the bound)."""
    n = a.shape[0]
    k = min(n, int(rank_bound) + int(oversample))
    generator = torch.Generator(device=a.device).manual_seed(seed)
    omega = torch.randn(n, k + int(probes), generator=generator, device=a.device, dtype=a.dtype)
    sketch = a @ omega
    test = sketch[:, k:]                                         # A g for the probe vectors g
    q, _ = torch.linalg.qr(sketch[:, :k])
    core = q.mT @ (a @ q)
    lam, v = torch.linalg.eigh(0.5 * (core + core.mT))
    keep = lam.abs() > tolerance * lam.abs().max().clamp_min(torch.finfo(a.dtype).tiny)
    w, lam = q @ v[:, keep], lam[keep]
    probe = omega[:, k:]
    missed = test - (w * lam) @ (w.mT @ probe)
    if float(missed.norm()) > 1e-11 * float(test.norm()):
        return None
    return w, lam


def _lowrank_charts(context, factor):
    """Q_A = C_A (W |lam|^1/2)[loc6_A] [natm, 300, r] (FP32, chart precision) and the eigenvalue signs [r]: then
    C_B D[loc6_B, loc6_A] C_A^T = Q_B diag(sign) Q_A^T for D = W diag(lam) W^T."""
    w, lam = factor
    topology, chart = context.topology, context.chart
    scaled = (w * lam.abs().sqrt()).to(chart.dtype)
    padded = torch.cat((scaled, scaled.new_zeros(1, scaled.shape[1])))                  # pad AO (nao) -> 0
    natm, points = topology.natm, topology.points
    out = chart.new_empty(natm, points, scaled.shape[1])
    step = max(1, int(topology.options.work_bytes // max(1, 4 * topology.L6 * scaled.shape[1])))
    for a0 in range(0, natm, step):
        a1 = min(natm, a0 + step)
        out[a0:a1] = chart[a0:a1] @ padded[topology.loc6[a0:a1]]
    return out, lam.sign().to(chart.dtype)


def lowrank_k(context):
    """True when the SCF THC build may take the low-rank deformation density: a linear half-contraction context whose
    dense chart path applies (compact molecules; the factor's rows span all AOs).  MLES_K_LOWRANK: "auto" (default:
    GPUs with full-rate FP64, where the FP64 factorization costs a few ms; elsewhere it eats the gain), 1, 0."""
    import os
    mode = os.environ.get("MLES_K_LOWRANK", "auto")
    if mode == "0" or not is_linear_context(context):
        return False
    if mode == "auto" and _explicit_g_mode(context.chart.device) != "fp64":
        return False
    return context.topology.options.contraction == "half" and _dense_gram(context.topology)


@torch.no_grad()
def operator_only(context, density):
    """The symmetric operator dE/dD of ``context`` without its energy where the context supports it (LinearTHCContext:
    the fused AO pair kernels then skip the energy), else context._single_operator_energy(..., operator=True)[1]."""
    if isinstance(context, LinearTHCContext):
        return context._single_operator_energy(density, operator=True, need_energy=False)[1]
    return context._single_operator_energy(density, operator=True)[1]


def _ao_triton_backward(chart):
    """MLES_K_AO_TRITON_BACKWARD: the bilinear backward of the half-transformed THC terms (_half_bilinear_backward: the
    force's THC geometry derivative) on the fused pair kernels (gamma, chart cotangent and buffer updates without
    gathered copies; "1"), or None ("0", default; also when MLES_K_AO_TRITON=0).  Off by default: on the H200 it
    buys nothing at 33-74 atoms and costs 69 ms of atorvastatin's force (4.805 -> 4.874 s)."""
    import os
    value = os.environ.get("MLES_K_AO_TRITON_BACKWARD", "0").strip().lower()
    if value == "0" or os.environ.get("MLES_K_AO_TRITON", "auto").strip().lower() == "0":
        return None
    from scripts import qm9_k_thc_ao_triton as ao
    if not ao.available(chart) or not chart.is_contiguous():
        return None
    return ao, ao.precision_of(chart.device)


def _ao_triton(context, chart, mode, lowrank, need_energy):
    """MLES_K_AO_TRITON: the fused Triton pair kernels (scripts/qm9_k_thc_ao_triton.py) for the operator of the
    half-transformed contraction ("oriented" TDA maps; "energy_operator" when the energy is not needed: the CPHF action),
    or None.  "auto" (default): CUDA FP32 charts; "1" the same; "0" the batched torch GEMMs."""
    import os
    value = os.environ.get("MLES_K_AO_TRITON", "auto").strip().lower()
    if value == "0" or lowrank or mode not in ("oriented", "energy_operator"):
        return None
    from scripts import qm9_k_thc_ao_triton as ao
    if not ao.available(chart):
        return None
    return ao, ao.precision_of(chart.device)


def _half_contract(context, density, mode, factor=None, pair_energy=None, need_energy=True):
    """THC values on the half-transformed contraction for densities [nb, n, n]:

      energy           symmetric D: E = -sum_{A<=B} w_AB sum_pq H o gamma_AB^2     -> (E [nb], None)
      energy_operator  symmetric D: (E, dE/dD symmetric)                            (SCF Fock builds)
      oriented         general D:   K1(D) = -sum_{ordered A,B} C_A^T (H_AB o C_A D_AB C_B^T) C_B  -> (None, K1)
      quadratic        general D:   <D, K1(D)>                                       -> (q [nb], None)

    The same values as the block kernel (_fused_energy_operator / _THCStream).  ``factor`` = (W, lam) with
    D = W diag(lam) W^T (one symmetric density, modes energy / energy_operator): the pair blocks gamma_BA =
    Q_B diag(sign) Q_A^T from the [natm, 300, r] low-rank charts (_lowrank_charts) instead of C_B D[loc6_B, loc6_A] C_A^T
    (r = rank(P - P0) ~ nocc + the free-atom occupied count, below L6 for def2-TZVP metal complexes)."""
    topology, chart = context.topology, context.chart
    plan = topology.half_plan()
    nb, n = density.shape[0], density.shape[-1]
    points, L6 = topology.points, topology.L6
    values = mode in ("energy", "energy_operator", "quadratic")
    operator = mode in ("energy_operator", "oriented")
    transposes = (False,) if mode in ("energy", "energy_operator") else (True, False)
    energy = torch.zeros(nb, dtype=torch.float64, device=density.device) if values else None
    out = _new_flat(nb, n, topology.options.operator_accumulate, density.device) if operator else None
    lowrank = factor is not None and nb == 1 and mode in ("energy", "energy_operator")
    gm = _gemm_mode(density.device)
    fused_ao = None if pair_energy is not None else _ao_triton(context, chart, mode, lowrank, need_energy)
    if fused_ao is not None and mode == "energy_operator" and not need_energy:
        values = False                              # (CPHF: the operator only; the energy is not read)
    q, sign = _lowrank_charts(context, factor) if lowrank else (None, None)
    q_signed = q * sign if lowrank else None
    for b in range(nb):
        sources = {t: (density[b].mT.contiguous() if t else density[b]) for t in transposes}
        for a0, a1, subs in plan.chunks:
            if lowrank:
                ys = None
                ws = ({False: chart.new_zeros(a1 - a0, plan.LU + _HALF_TRASH, points)} if operator else None)
            else:
                ys = {t: _half_rows(sources[t], topology, plan, chart, a0, a1)[1] for t in transposes}
                ws = {t: torch.zeros_like(y) for t, y in ys.items()} if operator else None
            for p0, p1 in subs:
                width = _pair_width(plan, topology, p0, p1)
                rows = _half_pair_rows(plan, topology, a0, p0, p1, width)
                left, right = topology.left[p0:p1], topology.right[p0:p1]
                c_r = chart[:, :, :width].index_select(0, right)
                h = context.coupling(p0, p1, context.coords, context.raw, context.dual, context.taper)
                if fused_ao is not None:
                    ao, precision = fused_ao
                    hc = h.contiguous().float()
                    chart32 = ao.padded_chart(chart, context)
                    # MLES_K_AO_RAGGED (default 1): per-pair K-loop / row bounds at the right atom's own columns
                    col_widths = ao.column_widths(topology, n) if hasattr(ao, "column_widths") else None
                    for transposed, w_value, w_operator in _half_directions(mode, left, right, torch.float32):
                        pair_e = (torch.zeros(p1 - p0, dtype=torch.float64, device=chart.device) if values
                                  else None)
                        action = ao.pair_action(chart32, right, ys[transposed].view(-1, points), rows, hc,
                                                w_operator.contiguous(), width, precision, energy=pair_e,
                                                widths=col_widths)
                        if pair_e is not None:
                            energy[b] -= (pair_e * w_value.double()).sum()
                        ao.pair_update(chart32, right, action, rows, ws[transposed].view(-1, points), width,
                                       precision, widths=col_widths)
                        del action
                    del hc
                    continue
                h_t = h.mT
                if mode == "oriented" and not lowrank and os.environ.get("MLES_K_ORIENTED_FUSED", "1") != "0":
                    # both ordered directions of the one-sided (TDA) map in one GEMM pair: [Y(D^T) | Y(D)] rows of the
                    # pairs side by side ([np, w, 600]), the same products as the two direction passes
                    y2 = torch.cat([ys[t].view(-1, points).index_select(0, rows).view(p1 - p0, width, points)
                                    for t in (True, False)], -1)
                    gamma2 = _mm(c_r, y2, gm)                                    # [np, 300_B, 2 x 300_A]
                    off = (left != right).to(gamma2.dtype)[:, None, None]
                    action2 = gamma2 * torch.cat((h_t, h_t * off), -1)
                    update2 = _mm(c_r.mT, action2, gm)                          # [np, w, 2 x 300_A]
                    for i, t in enumerate((True, False)):
                        ws[t].view(-1, points).index_add_(
                            0, rows, update2[..., i * points:(i + 1) * points].reshape(-1, points))
                    continue
                for transposed, w_value, w_operator in _half_directions(mode, left, right, torch.float64):
                    if lowrank:
                        gamma = q_signed.index_select(0, right) @ q.index_select(0, left).mT
                    else:
                        ypair = ys[transposed].view(-1, points).index_select(0, rows).view(p1 - p0, width, points)
                        gamma = _mm(c_r, ypair, gm)                         # [np, 300_B, 300_A]
                    action = gamma * h_t
                    if values:
                        per_pair = (gamma * action).to(torch.float64).sum((-2, -1)) * w_value
                        energy[b] -= per_pair.sum()
                        if pair_energy is not None and b == 0:
                            pair_energy[p0:p1] -= per_pair
                    if operator:
                        # the operator weights are 1 or 2 (exact in floating point): scaling the [np, 300, 300] action
                        # instead of the [np, L6, 300] update is bit-identical and one large pass cheaper
                        update = _mm(c_r.mT, action * w_operator.to(action.dtype)[:, None, None], gm)  # [np, L6, 300_A]
                        ws[transposed].view(-1, points).index_add_(0, rows, update.view(-1, points))
            if operator:
                wl = _left_width(plan, topology, a0, a1)
                for transposed, w in ws.items():
                    x = _mm(w[:, :plan.LU], chart[a0:a1, :, :wl], gm)      # [c, LU, wl]
                    if transposed:          # (C_A^T (H o gamma_AB) C_B)^T: place at (loc6_A, U_A)
                        _scatter_blocks(out[b:b + 1], topology.loc6[a0:a1, :wl], plan.uloc[a0:a1], -x.mT[None], n)
                    else:
                        _scatter_blocks(out[b:b + 1], plan.uloc[a0:a1], topology.loc6[a0:a1, :wl], -x[None], n)
    if not operator:
        return energy, None
    out = _shrink(out, n).to(density.dtype)
    if mode == "energy_operator":
        out = 0.5 * (out + out.mT)
    return energy, out.contiguous()


def _half_bilinear_backward(context, mode, first, second, scales, needs, tensors):
    """Gradients of L = sum_b scales[b] sum_pairs sum_dirs w_dir sum H^T o gamma_dir(first_b) o gamma_dir(second_b)
    (``second`` None: second = first, the THC scalar itself) with respect to ``first`` (raw, unsymmetrised; the
    derivative through ``second`` is not formed when it is a distinct cotangent), the chart and the pair-coupling
    inputs.  needs = (first, chart, dual, coords, raw, taper); tensors = (chart, dual, coords, raw, taper)."""
    if not any(needs):
        return (None,) * 6
    chart, dual, coords, raw, taper = tensors
    topology = context.topology
    plan = topology.half_plan()
    nb, n = first.shape[0], first.shape[-1]
    points, L6 = topology.points, topology.L6
    same = second is None
    transposes = (False,) if mode in ("energy", "energy_operator") else (True, False)
    g_first = _new_flat(nb, n, topology.options.operator_accumulate, first.device) if needs[0] else None
    g_chart = torch.zeros_like(chart) if needs[1] else None
    targets = dict(a=torch.zeros_like(dual) if needs[2] else None, x=torch.zeros_like(coords) if needs[3] else None,
                   w=torch.zeros_like(raw) if needs[4] else None)
    g_taper = torch.zeros_like(taper) if needs[5] else None
    flags = dict(x_l=needs[3], x_r=needs[3], w_l=needs[4], w_r=needs[4], a_l=needs[2], a_r=needs[2], t=needs[5])
    need_coupling = any(flags.values())
    operands = (0,) if same else (0, 1)
    gm = _gemm_mode(chart.device)
    fused = _ao_triton_backward(chart)
    for b in range(nb):
        scale = scales[b].to(chart.dtype)
        dens = (first[b],) if same else (first[b], second[b])
        sources = {(i, t): (dens[i].mT.contiguous() if t else dens[i]) for i in operands for t in transposes}
        for a0, a1, subs in plan.chunks:
            blocks, ys = {}, {}
            for key, source in sources.items():
                blocks[key], ys[key] = _half_rows(source, topology, plan, chart, a0, a1)
            ws = {key: torch.zeros_like(y) for key, y in ys.items()}
            for p0, p1 in subs:
                width = _pair_width(plan, topology, p0, p1)
                rows = _half_pair_rows(plan, topology, a0, p0, p1, width)
                left, right = topology.left[p0:p1], topology.right[p0:p1]
                directions = _half_directions(mode, left, right, chart.dtype)
                if fused is not None:
                    ao, precision = fused
                    chart32 = ao.padded_chart(chart, context)
                    c_r = ypairs = None
                    gammas = {(i, t): ao.pair_gamma(chart32, right, ys[(i, t)].view(-1, points), rows, width,
                                                    precision)
                              for i in operands for t, _, _ in directions}
                else:
                    c_r = chart[:, :, :width].index_select(0, right)
                    ypairs = {(i, t): ys[(i, t)].view(-1, points).index_select(0, rows).view(p1 - p0, width, points)
                              for i in operands for t, _, _ in directions}
                    gammas = {key: _mm(c_r, ypair, gm) for key, ypair in ypairs.items()}
                if need_coupling:
                    with torch.enable_grad():
                        leaves = dict(x_l=coords.index_select(0, left), x_r=coords.index_select(0, right),
                                      w_l=raw.index_select(0, left), w_r=raw.index_select(0, right),
                                      a_l=dual.index_select(0, left), a_r=dual.index_select(0, right),
                                      t=taper[p0:p1])
                        leaves = {k: v.detach().requires_grad_(flags[k]) for k, v in leaves.items()}
                        h = _pair_coupling(leaves["x_l"], leaves["x_r"], leaves["w_l"], leaves["w_r"],
                                           leaves["a_l"], leaves["a_r"], leaves["t"], context.width_scale)
                        keys = [k for k in leaves if flags[k]]
                        # dL/dH^T = scale sum_dirs w gamma(first) o gamma(second)
                        h_bar = sum((w * scale)[:, None, None] * gammas[(0, t)] * gammas[(0 if same else 1, t)]
                                    for t, w, _ in directions)
                        grads = torch.autograd.grad(h, [leaves[k] for k in keys], h_bar.mT)
                    h = h.detach()
                    for key, grad in zip(keys, grads):
                        if key == "t":
                            g_taper[p0:p1] += grad
                        else:
                            targets[key[0]].index_add_(0, left if key.endswith("_l") else right, grad)
                else:
                    h = context.coupling(p0, p1, coords, raw, dual, taper)
                h_t = h.mT
                for t, w, _ in directions:
                    factor = (w * scale)[:, None, None]
                    for i in operands:
                        other = gammas[(0 if same else 1 - i, t)]
                        g = h_t * other * (factor * (2.0 if same else 1.0))      # dL/dgamma(operand i)
                        if fused is not None:
                            g = g.contiguous()
                            if g_chart is not None:
                                ao.pair_chart_grad(g, ys[(i, t)].view(-1, points), rows, right, g_chart, width,
                                                   precision)                                       # C_B
                            if i == 0 or g_chart is not None:
                                ao.pair_update(chart32, right, g, rows, ws[(i, t)].view(-1, points), width,
                                               precision)
                            continue
                        if g_chart is not None:
                            g_chart[:, :, :width].index_add_(0, right, _mm(g, ypairs[(i, t)].mT, gm))  # C_B
                        if i == 0 or g_chart is not None:
                            ws[(i, t)].view(-1, points).index_add_(0, rows, _mm(c_r.mT, g, gm).view(-1, points))
            wl = _left_width(plan, topology, a0, a1)
            for (i, t), w in ws.items():
                dy = w[:, :plan.LU]
                if g_chart is not None:
                    g_chart[a0:a1, :, :wl] += _mm(dy.mT, blocks[(i, t)], gm)   # through C_A
                if g_first is not None and i == 0:
                    x = _mm(dy, chart[a0:a1, :, :wl], gm)                      # dL/d first[U_A, loc6_A]
                    if t:
                        _scatter_blocks(g_first[b:b + 1], topology.loc6[a0:a1, :wl], plan.uloc[a0:a1], x.mT[None], n)
                    else:
                        _scatter_blocks(g_first[b:b + 1], plan.uloc[a0:a1], topology.loc6[a0:a1, :wl], x[None], n)
    if g_first is not None:
        g_first = _shrink(g_first, n).to(first.dtype)
    return g_first, g_chart, targets["a"], targets["x"], targets["w"], g_taper


class _HalfTHCScalar(torch.autograd.Function):
    """The 'energy' (symmetric D) and 'quadratic' (general D) modes of _THCStream on the half-transformed
    contraction, with exact first derivatives in D, the chart and the pair-coupling inputs."""

    @staticmethod
    def forward(ctx, mode, context, density, chart, dual, coords, raw, taper):
        energy, _ = _half_contract(context, density, mode)
        ctx.save_for_backward(density, chart, dual, coords, raw, taper)
        ctx.context, ctx.mode = context, mode
        return energy

    @staticmethod
    def backward(ctx, cot):
        if torch.is_grad_enabled():
            raise NotImplementedError("the linear K provides first derivatives only (no create_graph)")
        density, *tensors = ctx.saved_tensors
        # E = -sum w H o gamma^2 is the bilinear form with first = second = D and scale -cot
        grads = _half_bilinear_backward(ctx.context, ctx.mode, density, None, -cot,
                                        _scoped_needs(ctx.needs_input_grad[2:]), tensors)
        return (None, None) + grads


class _HalfTHCOperator(torch.autograd.Function):
    """The symmetric Fock operator dE/dD (the 'operator' mode of _THCStream) on the half-transformed contraction.

    E is quadratic in D, so for a cotangent G: dL/dD = dE/dD[sym G] (the same map) and the geometry derivative is
    that of the bilinear form <G, dE/dD> = -2 sum w H o gamma(D) o gamma(sym G)."""

    @staticmethod
    def forward(ctx, context, density, chart, dual, coords, raw, taper):
        _, operator = _half_contract(context, density, "energy_operator")
        ctx.save_for_backward(density, chart, dual, coords, raw, taper)
        ctx.context = context
        return operator

    @staticmethod
    def backward(ctx, cot):
        if torch.is_grad_enabled():
            raise NotImplementedError("the linear K provides first derivatives only (no create_graph)")
        density, *tensors = ctx.saved_tensors
        needs = _scoped_needs(ctx.needs_input_grad[1:])
        g = 0.5 * (cot + cot.mT)
        scales = torch.full((density.shape[0],), -2.0, dtype=torch.float64, device=density.device)
        grads = list(_half_bilinear_backward(ctx.context, "energy_operator", density, g.to(density.dtype), scales,
                                             (False,) + tuple(needs[1:]), tensors))
        if needs[0]:
            grads[0] = _half_contract(ctx.context, g.to(density.dtype), "energy_operator")[1]
        return (None,) + tuple(grads)


class _HalfTHCGroundOperator(torch.autograd.Function):
    """(E(D), dE/dD) of symmetric D in one half-contracted pass, for a Lagrangian that reads the THC energy at the
    frozen density and the operator at the live one (qm9_cs_excited_force: the ground term plus <F, D_x + D_z>).

    The energy output's cotangent reaches the chart and pair-coupling inputs only (the frozen-density energy: no D
    cotangent); the operator's reaches D (dE/dD[sym G], as _HalfTHCOperator) and the geometry.  The geometry
    derivative of cot_E E + <G, dE/dD> is one bilinear pass, -sum w H o gamma(D) o gamma(cot_E D + 2 sym G), instead
    of the scalar's and the operator's separate passes (and the forward is one pass instead of two)."""

    @staticmethod
    def forward(ctx, context, density, chart, dual, coords, raw, taper):
        energy, operator = _half_contract(context, density, "energy_operator")
        ctx.save_for_backward(density, chart, dual, coords, raw, taper)
        ctx.context = context
        ctx.set_materialize_grads(False)          # an unused output's cotangent is None (no operator build for it)
        return energy, operator

    @staticmethod
    def backward(ctx, cot_energy, cot_operator):
        if torch.is_grad_enabled():
            raise NotImplementedError("the linear K provides first derivatives only (no create_graph)")
        density, *tensors = ctx.saved_tensors
        needs = _scoped_needs(ctx.needs_input_grad[1:])
        g, second = None, None
        if cot_operator is not None:
            g = (0.5 * (cot_operator + cot_operator.mT)).to(density.dtype)
            second = 2.0 * g
        if cot_energy is not None and any(needs[1:]):
            part = cot_energy.to(density.dtype)[:, None, None] * density
            second = part if second is None else second + part
        grads = [None] * 6
        if second is not None and any(needs[1:]):
            scales = torch.full((density.shape[0],), -1.0, dtype=torch.float64, device=density.device)
            grads = list(_half_bilinear_backward(ctx.context, "energy", density, second, scales,
                                                 (False,) + tuple(needs[1:]), tensors))
        if needs[0] and g is not None:
            grads[0] = _half_contract(ctx.context, g, "energy_operator")[1]
        return (None,) + tuple(grads)


@torch.no_grad()
def pair_energies(context, delta):
    """Per-pair THC energies e_AB (FP64 [npairs]) of one symmetric per-spin deformation density delta [n, n] (the
    terms of LinearTHCContext.energy: their sum is the energy)."""
    flat = delta.to(context.chart.dtype)[None]
    flat = 0.5 * (flat + flat.mT)
    out = torch.zeros(context.topology.npairs, dtype=torch.float64, device=flat.device)
    _half_contract(context, flat, "energy", pair_energy=out)
    return out


def pair_screen_settings(natm):
    """(threshold Ha, always-kept distance bohr) of the density-bounded THC pair screening of the ground-state
    exchange, or None.  MLES_K_PAIR_SCREEN = per-pair energy threshold (|e_AB| of the per-spin deformation density at
    the SCF's screening build; default 0 = off), MLES_K_PAIR_SCREEN_KEEP_ANG = pairs closer than this are always kept
    (default 6, the training range), from MLES_K_PAIR_SCREEN_MIN_ATOMS atoms (default 64)."""
    import os
    threshold = float(os.environ.get("MLES_K_PAIR_SCREEN", "0") or 0)
    if threshold <= 0 or natm < int(os.environ.get("MLES_K_PAIR_SCREEN_MIN_ATOMS", "64")):
        return None
    return threshold, float(os.environ.get("MLES_K_PAIR_SCREEN_KEEP_ANG", "6")) / BOHR_ANG


@torch.no_grad()
def pair_screen_index(context, delta, positions, threshold, keep_bohr):
    """Ascending indices of the THC pairs kept by the screening: |e_AB(delta)| >= threshold or R_AB < keep_bohr."""
    e = pair_energies(context, delta)
    top = context.topology
    r = (positions.detach().index_select(0, top.left) - positions.detach().index_select(0, top.right)).norm(dim=-1)
    keep = (e.abs() >= threshold) | (r.to(e.dtype) < keep_bohr)
    return torch.nonzero(keep).flatten(), e


def k_ground_and_operator(context, delta):
    """(per-spin E(delta) whose derivative reaches the geometry only, per-spin operator dE/d(delta)) in one THC pass
    (_HalfTHCGroundOperator) for a linear half-contraction context and one [n, n] delta; None otherwise (the caller
    keeps the separate energy and operator).  H200 A/B, 3 repeats: S1 force 7.23 -> 6.96 s at 97 atoms, 1.85 ->
    1.81 s at 40, forces within the run-to-run scatter; MLES_K_GROUND_OPERATOR=0 keeps the separate passes."""
    import os
    if (not is_linear_context(context) or context.topology.options.contraction != "half" or delta.ndim != 2
            or os.environ.get("MLES_K_GROUND_OPERATOR", "1") == "0"):
        return None
    flat = delta.to(context.chart.dtype)[None]
    flat = 0.5 * (flat + flat.mT)
    energy, operator = _HalfTHCGroundOperator.apply(context, flat, context.chart, context.dual, context.coords,
                                                    context.raw, context.taper)
    if context.far is not None:
        from scripts.qm9_k_thc_farfield import far_ground_operator
        e_far, f_far = far_ground_operator(context.far, flat, context.chart, context.dual)
        energy, operator = energy + e_far, operator + f_far.to(operator.dtype)
    return energy[0], operator[0]


@torch.no_grad()
def _fused_energy_operator(context, density, factor=None, need_energy=True):
    """Value-only energy and symmetric operator in one streamed pass (SCF Fock builds); ``factor``: the low-rank form
    of the one density (_half_contract); ``need_energy=False``: the operator only (the returned energy may then be 0)."""
    if context.topology.options.contraction == "half":
        return _half_contract(context, density, "energy_operator", factor=factor, need_energy=need_energy)
    topology = context.topology
    nb, n = density.shape[0], density.shape[-1]
    energy = torch.zeros(nb, dtype=torch.float64, device=density.device)
    out = _new_flat(nb, n, topology.options.operator_accumulate, density.device)
    for start, stop, o, n_off in context.chunks(nb):
        left, right = topology.left[start:stop], topology.right[start:stop]
        rows, cols = topology.loc6.index_select(0, left), topology.loc6.index_select(0, right)
        coupling = context.coupling(start, stop, context.coords, context.raw, context.dual, context.taper)
        e, x = _chunk_terms("energy_operator", context.chart.index_select(0, left),
                            context.chart.index_select(0, right), coupling,
                            _gather_dense(density, rows, cols), None, left != right)
        energy += e
        _scatter_blocks(out, rows, cols, -x, n)
        if n_off:
            _scatter_blocks(out, cols.index_select(0, o), rows.index_select(0, o), -x.index_select(1, o).mT, n)
    out = _shrink(out, n).to(density.dtype)
    return energy, 0.5 * (out + out.mT)


class LinearTHCContext:
    """Geometry context of the linear THC exchange (drop-in for AtomLocalDualTHCContext).

    ``chart`` [natm, 300, L6] (tapered THC chart on local supports), ``dual`` [natm, 300],
    ``coords`` [natm, 300, 3] and ``raw`` [natm, 300] (FP32 chart points and raw cell
    weights), ``taper`` [npairs].  They may carry a geometry graph; every contraction is then
    differentiable through a streamed custom autograd function with O(chunk) memory.
    """

    def __init__(self, topology, chart, dual, coords, raw, taper, *, width_scale, cache_blocks=None):
        self.topology, self.chart, self.dual = topology, chart, dual
        self.coords, self.raw, self.taper = coords, raw, taper
        self.width_scale = float(width_scale)
        # monopole far field of the distant pairs (scripts/qm9_k_thc_farfield.py; attached by linear_k_context):
        # every public contraction adds its term, the near pairs above carry the switched tapers
        self.far = None
        live = any(t.requires_grad for t in (chart, dual, coords, raw, taper))
        nbytes = topology.npairs * topology.points ** 2 * 4
        if cache_blocks is None:
            cache_blocks = (not live) and nbytes <= topology.options.cache_blocks_bytes
        self._cache = None
        if cache_blocks:
            with torch.no_grad():
                size = max(1, topology.options.work_bytes // (24 * topology.points ** 2))
                # preallocated (torch.cat of the chunks held the chunk list and the result at once: 2x the cache)
                self._cache = None
                for s in range(0, topology.npairs, size):
                    block = self._coupling(s, min(s + size, topology.npairs), coords, raw, dual, taper)
                    if self._cache is None:
                        self._cache = block.new_empty((topology.npairs,) + tuple(block.shape[1:]))
                    self._cache[s:s + block.shape[0]] = block
                    del block

    # internals --------------------------------------------------------------------------
    @property
    def natm(self):
        return self.topology.natm

    @property
    def nao(self):
        return self.topology.nao

    def _coupling(self, start, stop, coords, raw, dual, taper):
        left, right = self.topology.left[start:stop], self.topology.right[start:stop]
        return _pair_coupling(coords.index_select(0, left), coords.index_select(0, right),
                              raw.index_select(0, left), raw.index_select(0, right),
                              dual.index_select(0, left), dual.index_select(0, right),
                              taper[start:stop], self.width_scale)

    def coupling(self, start, stop, coords, raw, dual, taper):
        if self._cache is not None:
            return self._cache[start:stop]
        values = getattr(self, "_value_cache", None)
        if values is not None and not torch.is_grad_enabled():
            return values[start:stop]        # value-only passes of a live context (share_coupling_values)
        return self._coupling(start, stop, coords, raw, dual, taper)

    def chunks(self, nb, backward=False):
        p, l6 = self.topology.points, self.topology.L6
        per_pair = 4 * (p * p * (4 + 3 * nb) + 3 * p * l6 * (1 + nb) + 3 * nb * l6 * l6)
        if backward:
            per_pair *= 3
        return self.topology.pair_chunks(per_pair)

    def _apply(self, mode, density):
        squeeze = density.ndim == 2
        density = density.to(self.chart.dtype)
        density = density[None] if squeeze else density
        lead = density.shape[:-2]
        flat = density.reshape(-1, *density.shape[-2:])
        if mode in ("energy", "operator"):
            flat = 0.5 * (flat + flat.mT)
        half = self.topology.options.contraction == "half"
        tensors = (flat, self.chart, self.dual, self.coords, self.raw, self.taper)
        if half and mode in ("energy", "quadratic"):
            out = _HalfTHCScalar.apply(mode, self, flat, self.chart, self.dual, self.coords, self.raw, self.taper)
        elif half and mode == "operator":
            out = _HalfTHCOperator.apply(self, flat, self.chart, self.dual, self.coords, self.raw, self.taper)
        elif half and mode == "oriented" and not (torch.is_grad_enabled() and any(t.requires_grad for t in tensors)):
            out = _half_contract(self, flat, "oriented")[1]
        else:
            out = _THCStream.apply(mode, self, flat, self.chart, self.dual, self.coords, self.raw, self.taper)
        if self.far is not None:
            from scripts.qm9_k_thc_farfield import far_apply
            out = out + far_apply(self.far, mode, flat, self.chart, self.dual).to(out.dtype)
        out = out.reshape(*lead, *out.shape[1:])
        return out[0] if squeeze else out

    # public API -------------------------------------------------------------------------
    def energy(self, delta):
        """Per-spin THC energy of a (symmetrized) spin deformation density (FP64 reduction)."""
        return self._apply("energy", delta)

    def operator(self, delta):
        """Symmetric per-spin operator dE/d(delta) (production sign, V_x = -K)."""
        return self._apply("operator", delta)

    def _single_operator_energy(self, density, *, operator, factor=None, need_energy=True):
        """Compatibility with AtomLocalDualTHCContext._single_operator_energy.  ``factor``: (W, lam) of the one
        density, D = W diag(lam) W^T, for the value-only energy + operator pass (the SCF builds)."""
        tensors = (density, self.chart, self.dual, self.coords, self.raw, self.taper)
        if operator and not (torch.is_grad_enabled() and any(t.requires_grad for t in tensors)):
            flat = density.to(self.chart.dtype).reshape(-1, *density.shape[-2:])
            flat = 0.5 * (flat + flat.mT)
            energy, fock = _fused_energy_operator(self, flat, factor=factor if flat.shape[0] == 1 else None,
                                                  need_energy=need_energy)
            if self.far is not None:
                from scripts.qm9_k_thc_farfield import far_energy_operator
                e_far, f_far = far_energy_operator(self.far, flat)
                energy, fock = energy + e_far, fock + f_far.to(fock.dtype)
            lead = density.shape[:-2]
            energy, fock = energy.reshape(lead), fock.reshape(*lead, *fock.shape[-2:])
            return energy, fock
        energy = self.energy(density)
        return energy, (self.operator(density) if operator else None)

    def oriented_operator(self, transition):
        """One-sided (non-Hermitian) map K1(D) of AtomLocalDualTHCContext._one_sided_operator."""
        return self._apply("oriented", transition)

    def oriented_quadratic(self, transition):
        """<D, K1(D)>: the TDA exchange quadratic form of qm9_cs_excited_force.k_rayleigh."""
        return self._apply("quadratic", transition)

    def tda_action(self, occupied, virtual):
        """X [..., nocc, nvir] -> C_o^T K1(C_o X C_v^T) C_v (the TDA exchange action)."""
        occupied, virtual = occupied.to(self.chart.dtype), virtual.to(self.chart.dtype)

        def action(amplitude):
            x = amplitude.to(occupied)
            transition = occupied @ (x @ virtual.mT)
            return occupied.mT @ self.oriented_operator(transition) @ virtual
        return action

    def detached(self):
        out = LinearTHCContext(self.topology, self.chart.detach(), self.dual.detach(), self.coords.detach(),
                               self.raw.detach(), self.taper.detach(), width_scale=self.width_scale)
        out.points = getattr(self, "points", None)
        out.far = None if self.far is None else self.far.detached()
        return out

    def pair_subset(self, index, topology=None):
        """The same chart, duals and points (shared tensors: a live context's graph is shared) on the THC pairs
        ``index`` (pair_screen_index); the pair tapers and a coupling cache are sliced.  ``topology``: the already
        restricted topology of another context of this geometry (shared, so that their coupling caches are too)."""
        index = torch.as_tensor(index, device=self.taper.device, dtype=torch.long)
        out = object.__new__(LinearTHCContext)
        out.__dict__.update(self.__dict__)
        out.topology = self.topology.with_pair_subset(index) if topology is None else topology
        out.taper = self.taper.index_select(0, index)
        if self._cache is not None:
            out._cache = self._cache.index_select(0, index)
        values = getattr(self, "_value_cache", None)
        if values is not None:
            out._value_cache = values.index_select(0, index)
        out.full_pairs = getattr(self, "full_pairs", self.topology.npairs)
        return out

    def to_dtype(self, dtype):
        out = LinearTHCContext(self.topology, self.chart.to(dtype), self.dual.to(dtype), self.coords.to(dtype),
                               self.raw.to(dtype), self.taper.to(dtype), width_scale=self.width_scale,
                               cache_blocks=False if self._cache is None else None)
        out.far = None if self.far is None else self.far.to_dtype(dtype)
        return out


# --------------------------------------------------------------------------------------
# Boundary-level entry points (mirror ColdComponentBoundary.k_points / k_context / k)
# --------------------------------------------------------------------------------------

def k_evaluation(model, row, positions, shared, *, detach_parameters=False):
    """The learned K-CDF chart placement of ColdComponentBoundary.k_points (unchanged)."""
    from scripts.qm9_b97_tiled import TiledOptions, chunked_spoke_head, neighbour_grid_kernels
    template, z, (_, k) = model.topology(row)
    parameters = {n: (v.detach() if detach_parameters else v) for n, v in model.k_master.named_parameters()}
    # The direct-CDF spoke head keeps every atom's generated parameter matrix per spoke on the tape: checkpoint
    # it in spoke chunks; cell saturation / Becke use the neighbour-list kernels of the tiled B97 grid (the
    # dense kernels hold point x atom tapes, O(N^2) memory).
    grid = getattr(model, "b97_execution", None) or TiledOptions()
    with neighbour_grid_kernels(row["numbers"], becke_cutoff_bohr=grid.becke_cutoff_bohr,
                                saturation_cutoff_bohr=grid.saturation_cutoff_bohr,
                                becke_taper_bohr=grid.becke_taper_bohr,
                                saturation_taper_bohr=grid.saturation_taper_bohr, becke_rows=grid.becke_rows), \
            chunked_spoke_head(k.portable.source_controller):
        evaluation = functional_call(k, parameters, (positions.float(), z, [value[0] for value in shared[0]]),
                                     strict=False)
    return template, z, evaluation


def chart_tape_atoms():
    """MLES_K_CHART_TAPE_ATOMS: up to this many atoms a live chart keeps its AO-evaluation tape instead of the
    checkpoint (recomputed in the force backward); memory for compute.  "auto" (default): 128 on data-centre GPUs
    (compute capability 8.0 / 9.0 / 10.0, >= 80 GB), 0 elsewhere (always checkpointed, as before)."""
    import os
    value = os.environ.get("MLES_K_CHART_TAPE_ATOMS", "auto").strip().lower()
    if value == "auto":
        from scripts.cuda_graph_replay import datacentre_gpu
        return 128 if datacentre_gpu() else 0
    return int(float(value or 0))


def column_screen(kind, natm):
    """Threshold of the per-atom chart-column compression (compress_columns), or None (off).

    ``kind`` "thc" (the THC chart support L6: every pair GEMM of the SCF / TDA / CPHF exchange and its backward) or
    "dual" (the dual-chart support L: overlap right-hand side and the 64-step Richardson moments, ~L^2 per atom).
    MLES_K_COLUMN_SCREEN (THC, default "exact") / MLES_K_DUAL_COLUMN_SCREEN (duals, default "1e-7"): "exact" drops only
    the exactly-zero columns (THC: the owner taper is 0 beyond the chart cutoff, pad AOs; duals: pad AOs), a number
    the columns whose max_p |c_p,mu| (rows normalised to 1) is at most that, "off" keeps the full layout.  With the
    ragged widths of the half plan / the dual chunks every pair and atom chunk then runs on the columns it has.
    Applied from MLES_K_COLUMN_SCREEN_MIN_ATOMS atoms on (default 64): QM9-size systems keep the exact layout.
    Measured: S1 forces 0.04-0.10 meV/A RMS (the
    run-to-run scatter of identical runs: 0.05-0.11), roots <= 0.005 meV, energies <= 0.75 uHa."""
    import os
    if natm < int(os.environ.get("MLES_K_COLUMN_SCREEN_MIN_ATOMS", "64")):
        return None
    name = "MLES_K_COLUMN_SCREEN" if kind == "thc" else "MLES_K_DUAL_COLUMN_SCREEN"
    value = (os.environ.get(name, "exact" if kind == "thc" else "1e-7") or "off").strip().lower()
    if value in ("off", "none", "0"):
        return None
    if value == "exact":
        return 0.0                  # only the exactly-zero columns (owner taper 0 beyond the chart cutoff, pad AOs)
    return float(value)


def compress_columns(chart, loc, nao, threshold):
    """Per-atom compression of a chart [natm, 300, L] on its AO support loc [natm, L] (pad = nao): the columns whose
    largest |value| over the atom's points exceeds ``threshold`` are packed first (in their original order), the rest
    dropped; the width becomes the largest kept count.  Returns (chart [natm, 300, Lc] (a differentiable gather),
    loc [natm, Lc], index [natm, Lc]) or None when nothing would be dropped.  The discrete column choice is frozen per
    geometry (derivatives at fixed support, as the AO screening of the tiled grids)."""
    with torch.no_grad():
        keep = (chart.detach().abs().amax(1) > threshold) & (loc < nao)
        width = int(keep.sum(1).max())
        if width >= loc.shape[1]:
            return None
        order = torch.argsort((~keep).to(torch.int8), dim=1, stable=True)[:, :max(1, width)]
        kept = torch.gather(keep, 1, order)
        new_loc = torch.where(kept, torch.gather(loc, 1, order), torch.full_like(order, nao))
    natm, points = chart.shape[:2]
    gathered = torch.gather(chart, 2, order[:, None, :].expand(natm, points, order.shape[1]))
    return gathered * kept[:, None, :].to(gathered.dtype), new_loc, order


def linear_k_points(model, row, positions, overlap_blocks, shared=None, *, evaluation=None,
                    options: LinearKOptions | None = None, topology=None, basis_name=None):
    """Local chart, product-Gram duals and THC inputs of one geometry.

    ``overlap_blocks(rows, cols) -> [c, L, L]`` returns live (position-differentiable) overlap
    blocks S[loc_A, loc_A]; ``DenseLiveOverlap(overlap_of_positions(...))`` reproduces the
    dense path.  ``evaluation`` = (template, z, XCQuantileKGridEvaluation) may be passed to
    reuse a K-CDF placement.
    """
    options = options or LinearKOptions()
    from scripts.qm9_b97_tiled import small_system_factor
    factor = small_system_factor("thc")              # (work_scale's small-system rule: the options predate the size)
    if factor != 1.0:
        from dataclasses import replace
        options = replace(options, work_bytes=int(options.work_bytes * factor),
                          maximum_pair_chunk=int(options.maximum_pair_chunk * factor),
                          maximum_atom_chunk=int(options.maximum_atom_chunk * factor))
    config = model.config
    basis_name = basis_name or getattr(model, "basis", "def2-svpd")
    if evaluation is None:
        evaluation = k_evaluation(model, row, positions, shared)
    template, z, ev = evaluation
    atoms, points = len(z), model.k_angular * model.k_shells
    if topology is None:
        extent = (ev.coordinates.detach().double().reshape(atoms, points, 3) - positions.detach()[:, None]
                  ).norm(dim=-1).amax(1).cpu().numpy()
        topology = LinearKTopology(
            z.tolist(), positions, template.basis.ao_atom, points_per_atom=points,
            chart_cutoff_bohr=config["thc_chart_cutoff_angstrom"] / BOHR_ANG,
            pair_cutoff_bohr=config["thc_pair_cutoff_angstrom"] / BOHR_ANG,
            support_radius_bohr=options.support_radius_ang / BOHR_ANG, options=options,
            norm_radius_bohr=options.norm_radius_ang / BOHR_ANG, point_extent_bohr=extent, basis_name=basis_name)
    dtype = options.dtype
    coords32 = ev.coordinates.reshape(atoms, points, 3).to(dtype)     # FP32 chart points (production)
    raw32 = ev.raw_weights.reshape(atoms, points).to(dtype)
    coords64 = ev.coordinates.reshape(atoms, points, 3).double()
    owners = ev.point_owners.reshape(atoms, points)
    a_matrix = template.a_matrix.double()
    plan = topology.chart_plan(4 * points * topology.L * 6 + 8 * points * 64)
    grad_mode = torch.is_grad_enabled()
    keep_tape = grad_mode and atoms <= chart_tape_atoms()
    charts, initials = [], []
    for start, stop, groups, norm_groups in plan:
        if grad_mode and not keep_tape:
            chart_c, norm_c = checkpoint(_chart_chunk, coords64[start:stop], positions, start, stop, groups,
                                         norm_groups, topology, basis_name, use_reentrant=False)
        else:
            chart_c, norm_c = _chart_chunk(coords64[start:stop], positions, start, stop, groups, norm_groups,
                                           topology, basis_name)
        becke = becke_partition_weights_radius(
            coords64[start:stop].reshape(-1, 3), positions, owners[start:stop].reshape(-1), a_matrix,
            cutoff_bohr=config["becke_cutoff_ang"] / BOHR_ANG).reshape(stop - start, points)
        weights = raw32[start:stop].double() * becke
        initials.append(weights.to(dtype) * norm_c)
        charts.append(chart_c)
    # cat (backward = split) rather than slice assignment, whose backward clones the full tensor per chunk.
    chart = torch.cat(charts) if len(charts) > 1 else charts[0]
    initial = torch.cat(initials) if len(initials) > 1 else initials[0]
    del charts, initials
    if getattr(model, "k_weight_mode", "dual") == "quadrature":
        # the chart's own quadrature weights a_p = w_p |phi(p)|^2 (the Richardson initial iterate): no overlap
        # right-hand side, no product-Gram map (ColdComponentBoundary.k_weights)
        right, dual = None, initial
    else:
        # dual-chart column compression (MLES_K_DUAL_COLUMN_SCREEN, column_screen): the right-hand side and the
        # Richardson moments on the columns that carry chart weight (~L^2 per atom per step); never where the dense /
        # explicit Gram paths apply (compact molecules: their exact layout and summation order stay)
        dual_chart, dual_topology = chart, topology
        threshold = column_screen("dual", atoms)
        if threshold is not None and not _dense_gram(topology):
            packed = compress_columns(chart, topology.loc, topology.nao, threshold)
            if packed is not None:
                dual_chart, loc_c, _ = packed
                dual_topology = topology.with_support_columns(loc_c)
        rhs_chunks = dual_topology.atom_chunks(4 * points * dual_topology.L * 3 + 12 * dual_topology.L ** 2)
        right = _OverlapRHS.apply(dual_chart, overlap_blocks.tensor, overlap_blocks, dual_topology, rhs_chunks)
        if model.k_gram_iterations <= 0:
            raise NotImplementedError("the linear K reproduces the fixed Richardson dual map only")
        dual = richardson_duals(dual_chart, right, initial, dual_topology,
                                iterations=model.k_gram_iterations, ridge=config["overlap_ridge"])
        del dual_chart
    return SimpleNamespace(evaluation=ev, template=template, z=z, topology=topology, chart=chart,
                           dual=dual, initial=initial, right=right,
                           coords=coords32, raw=raw32)


def linear_k_context(model, row, positions, overlap_blocks, shared=None, *, evaluation=None,
                     options: LinearKOptions | None = None, topology=None, cache_blocks=None):
    """Linear-scaling counterpart of ColdComponentBoundary.k_context (T = I only)."""
    if model.adapter is not None or not model._identity_dualizer():
        raise NotImplementedError("the linear THC K implements the accepted T = I scheme only")
    config = model.config
    pts = linear_k_points(model, row, positions, overlap_blocks, shared, evaluation=evaluation,
                          options=options, topology=topology)
    topology = pts.topology
    owner6 = topology.column_owner6
    distance = (positions[:, None] - positions.index_select(0, owner6.reshape(-1)).reshape(*owner6.shape, 3))
    distance = distance.norm(dim=-1)
    from scripts.qm9_cs_thc_kernel import _c2_cutoff
    dtype = pts.chart.dtype
    taper6 = _c2_cutoff(distance.to(dtype), config["thc_chart_cutoff_angstrom"] / BOHR_ANG,
                        config["thc_chart_onset_fraction"])
    chart6 = pts.chart[:, :, :topology.L6] * taper6[:, None, :]
    # THC column compression (MLES_K_COLUMN_SCREEN, column_screen): every pair GEMM runs on the kept columns
    threshold = column_screen("thc", topology.natm)
    if threshold is not None:
        packed = compress_columns(chart6, topology.loc6, topology.nao, threshold)
        if packed is not None:
            chart6, loc6_c, order = packed
            topology = topology.with_thc_columns(loc6_c, torch.gather(topology.column_owner6, 1, order))
    pair_distance = (positions.index_select(0, topology.left) - positions.index_select(0, topology.right)).norm(dim=-1)
    cutoff = config["thc_pair_cutoff_angstrom"] / BOHR_ANG
    pair_taper = _c2_cutoff(pair_distance, cutoff, config["thc_pair_onset_fraction"]).to(dtype)
    # THC far field (MLES_K_FAR_FIELD, scripts/qm9_k_thc_farfield.py): the distant pairs as low-rank monopoles
    from scripts.qm9_k_thc_farfield import attach_far_field
    topology, pair_taper, far = attach_far_field(topology, positions, pair_taper, chart6, pts.dual, topology.natm)
    context = LinearTHCContext(topology, chart6, pts.dual, pts.coords, pts.raw, pair_taper,
                               width_scale=config["width_scale"], cache_blocks=cache_blocks)
    context.far = far
    # Keep the point metadata only: the full dual chart [natm, 300, L] (4 GB at 1536 water atoms) and the Richardson
    # right-hand side are not needed once the duals exist (a live context's graph holds what its backward needs).
    context.points = SimpleNamespace(**{k: v for k, v in vars(pts).items() if k not in ("chart", "right", "initial")})
    return context


def linear_k_context_with_pair_range(context, positions, cutoff_ang, config, cache_blocks=None):
    """The same THC context (chart, duals, points: shared tensors, so a live context's graph is shared too) with
    another atom-pair range: only the pair list and its C2 tapers change, the pair couplings being analytic.
    The excitation kernel's long-range electron-hole exchange (scripts.qm9_cs_runtime.tda_pair_cutoff)."""
    from scripts.qm9_cs_thc_kernel import _c2_cutoff
    cutoff = float(cutoff_ang) / BOHR_ANG
    topology = context.topology.with_pair_cutoff(cutoff)
    distance = (positions.index_select(0, topology.left) - positions.index_select(0, topology.right)).norm(dim=-1)
    taper = _c2_cutoff(distance, cutoff, config["thc_pair_onset_fraction"]).to(context.chart.dtype)
    far = None
    if context.far is not None:          # the same far field rule on the longer pair list (the factors are shared)
        from scripts.qm9_k_thc_farfield import FarField, split_far_pairs
        split = split_far_pairs(topology, positions, taper, context.far.settings)
        if split is not None:
            near, taper, index, scale = split
            far = FarField(topology.with_pair_subset(index), context.chart, context.dual, scale, context.far.settings,
                           factors=(context.far.u, context.far.lam, context.far.rank))
            topology = topology.with_pair_subset(near)
    out = LinearTHCContext(topology, context.chart, context.dual, context.coords, context.raw, taper,
                           width_scale=context.width_scale, cache_blocks=cache_blocks)
    out.points = getattr(context, "points", None)
    out.far = far
    return out


def linear_k_context_with_far_field(context, positions, config, settings, cache_blocks=None):
    """The same THC context (chart, duals, points: shared tensors, so a live context's graph is shared too) on the ground
    pair range with the far-field rule ``settings`` (scripts/qm9_k_thc_farfield.far_field_settings; None: every pair
    near): the full pair list split again, the eigen-factors shared when the context has them."""
    from scripts.qm9_cs_thc_kernel import _c2_cutoff
    from scripts.qm9_k_thc_farfield import FarField, split_far_pairs
    cutoff = float(config["thc_pair_cutoff_angstrom"]) / BOHR_ANG
    topology = context.topology.with_pair_cutoff(cutoff)
    distance = (positions.index_select(0, topology.left) - positions.index_select(0, topology.right)).norm(dim=-1)
    taper = _c2_cutoff(distance, cutoff, config["thc_pair_onset_fraction"]).to(context.chart.dtype)
    far = None
    if settings is not None:
        split = split_far_pairs(topology, positions, taper, settings)
        if split is not None:
            near, taper, index, scale = split
            base = context.far
            factors = None if base is None or base.settings.tol != settings.tol else (base.u, base.lam, base.rank)
            far = FarField(topology.with_pair_subset(index), context.chart, context.dual, scale, settings,
                           factors=factors)
            topology = topology.with_pair_subset(near)
    out = LinearTHCContext(topology, context.chart, context.dual, context.coords, context.raw, taper,
                           width_scale=context.width_scale, cache_blocks=cache_blocks)
    out.points = getattr(context, "points", None)
    out.far = far
    return out


def tda_far_field_context(context, positions, config):
    """The TDA excitation kernel's THC context: ``context`` itself unless MLES_K_FAR_FIELD_TDA sets another far-field
    rule than the ground functional's (then the same chart and duals with that rule)."""
    from scripts.qm9_k_thc_farfield import far_field_settings, same_settings
    if not is_linear_context(context):
        return context
    natm = context.topology.natm
    ground, tda = far_field_settings(natm, "ground"), far_field_settings(natm, "tda")
    current = None if context.far is None else context.far.settings
    if same_settings(current, tda) or same_settings(ground, tda):
        return context
    return linear_k_context_with_far_field(context, positions, config, tda)


def live_overlap_provider(model, positions, overlap, ip_s, ao_owner, natm, dtype=torch.float32):
    """Dense live S (value S, derivative from int1e_ipovlp) as a block provider.

    The K path reads only S[loc_A, loc_A] for every atom A: the AO pairs whose atoms both lie
    within ``support_radius`` (8 A) of a common atom.  A block-sparse one-electron provider
    with the same call signature can replace this dense bridge.
    """
    from model.integrals.one_electron import overlap_of_positions
    owner = torch.as_tensor(ao_owner, device=positions.device, dtype=torch.long)
    return DenseLiveOverlap(overlap_of_positions(positions[None], overlap[None], ip_s[None], owner, natm)[0],
                            dtype=dtype)


def linear_k(model, row, positions, density, reference, overlap, ip_s, ao_owner, shared, *, options=None):
    """Drop-in for ColdComponentBoundary.k: (2 E_spin, per-spin operator)."""
    options = options or LinearKOptions()
    provider = live_overlap_provider(model, positions, overlap, ip_s, ao_owner, len(row["numbers"]),
                                     dtype=options.dtype)
    context = linear_k_context(model, row, positions, provider, shared, options=options)
    delta = ((density - reference) * 0.5).to(options.dtype)
    energy, operator = context._single_operator_energy(delta, operator=True)
    return 2.0 * energy, operator


# --------------------------------------------------------------------------------------
# Dense/linear dispatch for the runtime consumers (TDA, excited-state Lagrangian)
# --------------------------------------------------------------------------------------

def share_coupling_values(live, cached):
    """Give the live (geometry-differentiable) context ``live`` the coupling blocks of ``cached``, the detached SCF
    context of the same geometry (LinearTHCContext._cache: the same values), for its value-only passes (forward
    contractions under no_grad, density-only backward terms); geometry derivatives still evaluate the couplings with
    their graph.  MLES_THC_SHARE_COUPLING=0: every pass recomputes them."""
    import os
    if (os.environ.get("MLES_THC_SHARE_COUPLING", "1") == "0" or not is_linear_context(live)
            or not is_linear_context(cached) or cached is live or getattr(cached, "_cache", None) is None):
        return
    if cached.topology is not live.topology or cached._cache.dtype != live.chart.dtype:
        return
    live._value_cache = cached._cache


def is_linear_context(context) -> bool:
    return isinstance(context, LinearTHCContext)


def k_context_dtype(context):
    return context.chart.dtype if is_linear_context(context) else context.chart_by_atom.dtype


def k_context_to(context, dtype):
    """The same THC context in another floating precision (the graph is kept)."""
    if is_linear_context(context):
        return context.to_dtype(dtype)
    from dataclasses import replace
    return replace(context, chart_by_atom=context.chart_by_atom.to(dtype),
                   coupling_blocks=context.coupling_blocks.to(dtype))


def k_tda_action(context, occupied, virtual):
    """X [..., nocc, nvir] -> C_o^T K1(C_o X C_v^T) C_v (singlet TDA exchange action, value only)."""
    if is_linear_context(context):
        detached = context if not any(t.requires_grad for t in (context.chart, context.dual)) else context.detached()
        import os
        # The same action in the MO chart (scripts/qm9_k_thc_mo_tda): 3-4x faster per vector at 19-162 atoms and
        # 4-7x closer to the FP64 action than this AO path (1.6-3.9e-6 vs 0.9-2.7e-5 relative); MLES_K_TDA_MO=0
        # restores the AO path.
        if os.environ.get("MLES_K_TDA_MO", "1") == "1":
            # MO chart or AO form by size (qm9_k_thc_mo_tda.action_form, MLES_K_TDA_FORM): the MO chart's pair work
            # grows as N^2 per vector (and its tables as N^3), the AO form's is linear
            from scripts.qm9_k_thc_mo_tda import AOTDAExchange, MOChartTDAExchange, action_form, with_far_field
            if action_form(detached, occupied.shape[-1], virtual.shape[-1]) == "mo":
                return with_far_field(MOChartTDAExchange(detached, occupied.detach(), virtual.detach()), detached,
                                      occupied.detach(), virtual.detach())
            return AOTDAExchange(detached, occupied.detach(), virtual.detach())
        return detached.tda_action(occupied.detach(), virtual.detach())
    chart = context.chart_by_atom
    k_occupied = (chart @ occupied.to(chart)).detach()
    k_virtual = (chart @ virtual.to(chart)).detach()
    return lambda amplitude: context._projected_orbital_one_sided(amplitude.to(chart), k_occupied, k_virtual)


def k_tda_quadratic(context, occupied, virtual, amplitude, *, tables=None):
    """TDA exchange quadratic form <D, K1(D)>, D = C_o X C_v^T (differentiable in C, X and R).

    ``amplitude=None`` returns per-geometry tables to reuse across roots (dense: the
    chart-projected orbitals; linear: nothing, it contracts AO transition densities).
    """
    if is_linear_context(context):
        if amplitude is None:
            return None
        dtype = context.chart.dtype
        transition = occupied.to(dtype) @ (amplitude.to(dtype) @ virtual.to(dtype).mT)
        return context.oriented_quadratic(transition)
    from scripts.qm9_cs_excited_force import k_rayleigh
    chart = context.chart_by_atom
    if tables is None:
        tables = (chart @ occupied.to(chart), chart @ virtual.to(chart))
    if amplitude is None:
        return tables
    return k_rayleigh(context, tables[0], tables[1], amplitude)


def k_spin_operator(context, delta):
    """Per-spin operator dE/d(delta) only (the linear context then skips the energy pass)."""
    if is_linear_context(context):
        return context.operator(delta)
    return context._single_operator_energy(delta, operator=True)[1]
