#!/usr/bin/env python3
"""Faster occupied-orbital application of the truncated-Coulomb exchange (scripts/periodic_truncated_exx).

``FastTruncatedExchange.apply_occupied`` returns the same ExchangeState as the reference implementation (same
pairs, same FFT convolution, same accumulation order up to floating-point summation order) with three changes:

* the orbital set is padded with zero orbitals to a multiple of the block size, so every pair batch has the same
  shape and the batched cuFFT plans are created once (the reference loop alternates between full and remainder
  block shapes, which evicts plans from the 4-entry plan cache: ~3.8 ms per pair instead of ~1.0 ms on a V100 for
  W64 at 150 Ha);
* the kernel multiplication is done in place;
* the two accumulations U_I += sum_j v_IJ w_j psi_j and U_J += sum_i v_IJ w_i psi_i are one fused CUDA kernel that
  reads the convolved pair block once, instead of two broadcast-multiply-reduce temporaries;
* the pair loop allocates through the CuPy memory pool.  gpu4pyscf's import installs an allocator that sends every
  request above 100 MB to cudaMalloc/cudaFree directly (``set_conditional_mempool_malloc``), so each pair block's
  GB-sized temporaries were raw device allocations and synchronizing frees.

The energy, the ACE matrix and the fixed-P force use the inherited code.
"""
from __future__ import annotations

import time

import numpy as np

from scripts.periodic_truncated_exx import ExchangeState, TruncatedExchange

_ACCUMULATE_SRC = r"""
extern "C" __global__
void accumulate_pairs(const double* __restrict__ v, const double* __restrict__ a, const double* __restrict__ b,
                      const double* __restrict__ wa, const double* __restrict__ wb,
                      double* __restrict__ ua, double* __restrict__ ub, const int ni, const int nj,
                      const long long npts, const int diagonal)
{
    // v[(i*nj + j)*npts + r]; a[i*npts + r] = psi_i(r) (block I), b[j*npts + r] = psi_j(r) (block J), weights wa, wb
    // ua[i] += sum_j v_ij wb_j b_j ; ub[j] += sum_i v_ij wa_i a_i (skipped on diagonal blocks: both orderings)
    for (long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x; r < npts;
         r += (long long)gridDim.x * blockDim.x) {
        for (int i = 0; i < ni; ++i) {
            double s = 0.0;
            for (int j = 0; j < nj; ++j) s += v[((long long)i * nj + j) * npts + r] * wb[j] * b[(long long)j * npts + r];
            ua[(long long)i * npts + r] += s;
        }
        if (!diagonal) {
            for (int j = 0; j < nj; ++j) {
                double t = 0.0;
                for (int i = 0; i < ni; ++i) t += v[((long long)i * nj + j) * npts + r] * wa[i] * a[(long long)i * npts + r];
                ub[(long long)j * npts + r] += t;
            }
        }
    }
}
"""
_KERNEL = None


def _accumulate_kernel():
    global _KERNEL
    if _KERNEL is None:
        import cupy as cp
        _KERNEL = cp.RawKernel(_ACCUMULATE_SRC, "accumulate_pairs")
    return _KERNEL


class FastTruncatedExchange(TruncatedExchange):
    """TruncatedExchange with padded uniform pair batches, in-place kernel product and fused accumulation."""

    def __init__(self, *args, block: int | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.fixed_block = block

    def apply_occupied(self, coeff, weights):
        xp = self.xp
        if xp is np:
            return super().apply_occupied(coeff, weights)
        import cupy as cp
        t0 = time.perf_counter()
        coeff = cp.asarray(coeff)
        weights = np.asarray(weights, dtype=np.float64)
        psi = self.ao.orbitals(coeff)
        n = psi.shape[0]
        b = int(self.fixed_block or self.block_size(n))
        b = max(1, min(b, n))
        npad = -(-n // b) * b
        npts = psi.shape[1]
        if npad != n:
            psi_p = cp.zeros((npad, npts))
            psi_p[:n] = psi
        else:
            psi_p = psi
        w = cp.zeros(npad)
        w[:n] = cp.asarray(weights)
        u = cp.zeros_like(psi_p)
        kern = _accumulate_kernel()
        threads = 256
        grid = int(min(65535 * 4, -(-npts // threads)))
        nfft = 0
        pool = cp.get_default_memory_pool()
        with cp.cuda.using_allocator(pool.malloc):
            nfft = self._pair_loop(psi_p, w, u, b, npad, npts, kern, grid, threads)
        pool.free_all_blocks()
        cp.cuda.get_current_stream().synchronize()
        u = u[:n]
        m_diag = cp.empty(n)
        for r0 in range(0, n, 16):                     # <psi_k|U_k> without an (n, npts) temporary
            m_diag[r0:r0 + 16] = (psi[r0:r0 + 16] * u[r0:r0 + 16]).sum(axis=1)
        m_diag *= self.dvol
        e_unit = -0.25 * float((cp.asarray(weights) * m_diag).sum())
        return ExchangeState(e_unit, u, psi, weights, coeff, nfft, time.perf_counter() - t0)

    def _pair_loop(self, psi_p, w, u, b, npad, npts, kern, grid, threads):
        import cupy as cp
        nfft = 0
        for i0 in range(0, npad, b):
            for j0 in range(i0, npad, b):
                pairs = (psi_p[i0:i0 + b, None, :] * psi_p[None, j0:j0 + b, :]).reshape((b * b,) + self.mesh)
                spec = cp.fft.rfftn(pairs, axes=(1, 2, 3))
                del pairs
                spec *= self.kernel
                v = cp.fft.irfftn(spec, s=self.mesh, axes=(1, 2, 3))
                del spec
                v = cp.ascontiguousarray(v.reshape(b * b, npts))
                ua = u[i0:i0 + b]
                ub = u[j0:j0 + b]
                kern((grid,), (threads,), (v, psi_p[i0:i0 + b], psi_p[j0:j0 + b], w[i0:i0 + b], w[j0:j0 + b], ua, ub,
                                           np.int32(b), np.int32(b), np.int64(npts), np.int32(1 if i0 == j0 else 0)))
                del v
                nfft += b * b
        return nfft

    def ace_matrix(self, state, drop_weight: float = 1.0e-10):
        """As TruncatedExchange.ace_matrix without copying U and psi when every orbital is kept (2 x 5 GB for W64 at
        150 Ha)."""
        xp = self.xp
        keep = np.nonzero(state.weights > drop_weight)[0]
        if keep.size == len(state.weights):
            u, psi = state.u, state.psi
        else:
            u, psi = state.u[keep], state.psi[keep]
        x = self.ao.project(u, self.dvol)
        m = (psi @ u.T) * self.dvol
        m = 0.5 * (m + m.T)
        chol = xp.linalg.cholesky(m)
        y = xp.linalg.solve(chol, x.T)
        return y.T @ y
