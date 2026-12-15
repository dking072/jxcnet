#!/usr/bin/env python3
"""Gamma-point exact exchange with the CP2K truncated Coulomb operator on a uniform mesh.

Operator (CP2K ``&HF &INTERACTION_POTENTIAL POTENTIAL_TYPE TRUNCATED``):
``v(r) = 1/r`` for ``r < R_c`` and 0 otherwise, periodically summed over images
with Gamma-point (cell-periodic) orbitals.  Its Fourier coefficients are
``v(G) = 4 pi (1 - cos(G R_c)) / G^2`` and ``v(0) = 2 pi R_c^2``; they are
non-negative, so the exchange operator is positive semidefinite.

The discrete functional evaluates orbitals at the points of a uniform mesh,
forms pair densities in real space and convolves them by FFT:

    (kl|kl)_h = (V / N^2) sum_G |FFT(psi_k psi_l)(G)|^2 v(G)

For a density matrix ``P = sum_k w_k c_k c_k^T`` (closed shell: ``w_k = 2``) the
exchange energy with fraction ``alpha`` is
``E_x = -(alpha/4) sum_kl w_k w_l (kl|kl)``; the AO exchange matrix is
``K = <phi|K_w|phi>`` with ``K_w = sum_l w_l |psi_l> v <psi_l|``; the Fock
contribution is ``dE_x/dP = -(alpha/2) K``; and the fixed-P nuclear force is
``F_A = -alpha sum_{mu in A} sum_k w_k C_{mu k} <grad phi_mu | U_k>``
with ``U_k = K_w psi_k``.  All of these are exact derivatives of the discrete
energy (the mesh is fixed in space).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

ANGSTROM_TO_BOHR = 1.0 / 0.529177210903
CP2K_TRUNCATION_RADIUS_ANGSTROM = 6.0


def smooth_size(n: int, primes=(2, 3, 5, 7), odd: bool = False) -> int:
    """Smallest m >= n whose prime factors are in ``primes`` (cuFFT-friendly), optionally odd."""
    m = int(n)
    while True:
        if not (odd and m % 2 == 0):
            r = m
            for p in primes:
                while r % p == 0:
                    r //= p
            if r == 1:
                return m
        m += 1


def mesh_for_cutoff(lattice_bohr, ke_cutoff_ha: float, smooth: bool = True) -> np.ndarray:
    """Mesh containing all G with |G|^2/2 <= ke_cutoff, rounded up to a 7-smooth FFT size."""
    lat = np.asarray(lattice_bohr, dtype=np.float64)
    gmax = math.sqrt(2.0 * ke_cutoff_ha)
    nmax = np.ceil(gmax * np.linalg.norm(lat, axis=1) / (2.0 * np.pi)).astype(int)
    mesh = 2 * nmax + 1
    if smooth:
        mesh = np.array([smooth_size(int(m)) for m in mesh])
    return mesh.astype(np.int32)


def truncated_kernel_rfft(lattice_bohr, mesh, rcut_bohr: float, xp=np):
    b = 2.0 * np.pi * np.linalg.inv(np.asarray(lattice_bohr, dtype=np.float64)).T
    n0, n1, n2 = (int(v) for v in mesh)
    f0 = np.fft.fftfreq(n0, 1.0 / n0)
    f1 = np.fft.fftfreq(n1, 1.0 / n1)
    f2 = np.fft.rfftfreq(n2, 1.0 / n2)
    g = f0[:, None, None, None] * b[0] + f1[None, :, None, None] * b[1] + f2[None, None, :, None] * b[2]
    g2 = (g**2).sum(-1)
    gn = np.sqrt(g2)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = 4.0 * np.pi * (1.0 - np.cos(gn * rcut_bohr)) / g2
    v[0, 0, 0] = 2.0 * np.pi * rcut_bohr**2
    return xp.asarray(v)


def uniform_coords(lattice_bohr, mesh):
    lat = np.asarray(lattice_bohr, dtype=np.float64)
    grids = [np.arange(int(n)) / int(n) for n in mesh]
    frac = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1).reshape(-1, 3)
    return frac @ lat


class AOEvaluator:
    """Blockwise periodic AO values (and gradients) on the uniform mesh."""

    def __init__(self, cell, coords, xp, block: int = 32768):
        self.cell = cell
        self.coords = coords
        self.xp = xp
        self.block = int(block)
        self.npoints = coords.shape[0]
        self._gpu_opt = {}

    def blocks(self):
        for start in range(0, self.npoints, self.block):
            yield start, min(start + self.block, self.npoints)

    def values(self, start, stop, deriv=0):
        """AO values (npts, nao) or (4, npts, nao) for deriv=1."""
        xp = self.xp
        if xp is np:
            name = "GTOval_sph_deriv1" if deriv else "GTOval_sph"
            out = self.cell.pbc_eval_gto(name, self.coords[start:stop])
            return np.asarray(out)
        from gpu4pyscf.pbc.dft import numint as gnumint

        if deriv not in self._gpu_opt:
            self._gpu_opt[deriv] = gnumint._GTOvalOpt(self.cell, np.zeros((1, 3)), deriv=deriv)
        opt = self._gpu_opt[deriv]
        ao = gnumint.eval_ao_kpts(
            self.cell, xp.asarray(self.coords[start:stop]), opt.kpts, deriv=deriv, opt=opt
        )[0]
        return ao

    def orbitals(self, coeff):
        """psi (n, npoints) for AO coefficients coeff (nao, n)."""
        xp = self.xp
        coeff = xp.asarray(coeff)
        out = xp.empty((coeff.shape[1], self.npoints))
        for s, e in self.blocks():
            out[:, s:e] = (self.values(s, e) @ coeff).T
        return out

    def project(self, fields, dvol):
        """<phi_mu|f_k> = dV sum_r phi_mu(r) f_k(r) for fields (n, npoints) -> (nao, n)."""
        xp = self.xp
        out = None
        for s, e in self.blocks():
            part = self.values(s, e).T @ fields[:, s:e].T
            out = part if out is None else out + part
        return out * dvol

    def gradient_project(self, fields, dvol):
        """dV sum_r grad phi_mu(r) f_k(r) -> (3, nao, n)."""
        out = None
        for s, e in self.blocks():
            ao = self.values(s, e, deriv=1)
            part = self.xp.stack([ao[1 + d].T @ fields[:, s:e].T for d in range(3)])
            out = part if out is None else out + part
        return out * dvol


@dataclass
class ExchangeState:
    energy_unit_fraction: float  # -(1/4) sum_kl w_k w_l (kl|kl)  (alpha = 1)
    u: object  # (n, npoints) K_w psi_k
    psi: object  # (n, npoints)
    weights: np.ndarray
    coeff: object  # (nao, n)
    pair_ffts: int
    seconds: float


class TruncatedExchange:
    def __init__(self, cell, mesh, rcut_bohr: float, xp=np, ao_block: int = 32768, pair_batch: int = 32,
                 pair_budget_gb: float = 4.0):
        self.cell = cell
        self.xp = xp
        self.mesh = tuple(int(v) for v in mesh)
        lattice = np.asarray(cell.lattice_vectors(), dtype=np.float64)
        self.lattice = lattice
        self.ngrid = int(np.prod(self.mesh))
        self.vol = float(abs(np.linalg.det(lattice)))
        self.dvol = self.vol / self.ngrid
        self.rcut = float(rcut_bohr)
        self.kernel = truncated_kernel_rfft(lattice, self.mesh, self.rcut, xp)
        self.coords = uniform_coords(lattice, self.mesh)
        self.ao = AOEvaluator(cell, self.coords, xp, ao_block)
        self.pair_batch = int(pair_batch)
        self.pair_budget_bytes = float(pair_budget_gb) * 1e9
        if xp is not np:
            # cuFFT plans for large batches carry GB-sized work areas; bound the plan cache.
            cache = xp.fft.config.get_plan_cache()
            cache.set_size(4)
            cache.set_memsize(int(1.5 * self.pair_budget_bytes))

    # -- core convolution -------------------------------------------------
    def _convolve(self, pairs):
        xp = self.xp
        shaped = pairs.reshape((-1,) + self.mesh)
        out = xp.fft.irfftn(xp.fft.rfftn(shaped, axes=(1, 2, 3)) * self.kernel, s=self.mesh, axes=(1, 2, 3))
        return out.reshape(pairs.shape)

    def apply_occupied(self, coeff, weights):
        """U_k = K_w psi_k for the orbitals themselves.

        Pairs are processed in (I, J) orbital blocks with I <= J; an off-diagonal block feeds
        both U_I and U_J, a diagonal block contains both orderings and feeds U_I only.
        """
        import time

        xp = self.xp
        t0 = time.perf_counter()
        coeff = xp.asarray(coeff)
        weights = np.asarray(weights, dtype=np.float64)
        psi = self.ao.orbitals(coeff)
        n = psi.shape[0]
        u = xp.zeros_like(psi)
        wx = xp.asarray(weights)
        b = self.block_size(n)
        nfft = 0
        for i0 in range(0, n, b):
            i1 = min(n, i0 + b)
            for j0 in range(i0, n, b):
                j1 = min(n, j0 + b)
                pairs = psi[i0:i1, None, :] * psi[None, j0:j1, :]
                ni, nj = i1 - i0, j1 - j0
                v = self._convolve(pairs.reshape(ni * nj, -1)).reshape(ni, nj, -1)
                del pairs
                nfft += ni * nj
                u[i0:i1] += (v * (wx[j0:j1, None] * psi[j0:j1])[None]).sum(axis=1)
                if j0 != i0:
                    u[j0:j1] += (v * (wx[i0:i1, None] * psi[i0:i1])[:, None]).sum(axis=0)
                del v
        if xp is not np:
            xp.cuda.get_current_stream().synchronize()
        m_diag = (psi * u).sum(axis=1) * self.dvol
        e_unit = -0.25 * float((wx * m_diag).sum())
        return ExchangeState(e_unit, u, psi, weights, coeff, nfft, time.perf_counter() - t0)

    def block_size(self, n, budget_bytes: float | None = None):
        """Orbital block b such that b*b pair fields (+ FFT workspace) fit the memory budget."""
        if budget_bytes is None:
            budget_bytes = self.pair_budget_bytes
        per_pair = self.ngrid * 8 * 4  # real pair, complex half spectrum (~2x), product temporaries
        b = int(max(1, min(n, np.floor(np.sqrt(budget_bytes / per_pair)))))
        return b

    def ace_matrix(self, state: ExchangeState, drop_weight: float = 1.0e-10):
        """Exact-on-span AO exchange matrix K_ACE = X M^-1 X^T (unit fraction, K not -K/2)."""
        xp = self.xp
        keep = np.nonzero(state.weights > drop_weight)[0]
        if keep.size == len(state.weights):  # indexing copies u and psi: 16 B * N_occ * N_exx more on the GPU
            u, psi = state.u, state.psi
        else:
            u, psi = state.u[keep], state.psi[keep]
        x = self.ao.project(u, self.dvol)  # (nao, n)
        m = (psi @ u.T) * self.dvol
        m = 0.5 * (m + m.T)
        chol = xp.linalg.cholesky(m)
        y = xp.linalg.solve(chol, x.T)  # L^-1 X^T
        return y.T @ y

    def full_matrix(self, mo_coeff_full, state: ExchangeState, overlap, batch: int = 128, reuse_columns=None):
        """Complete AO exchange matrix K_{mu nu} = <phi_mu|K_w|phi_nu> via a complete MO set.

        ``reuse_columns`` lists MO columns identical to the state's orbitals (in order); their
        K_w psi is already ``state.u`` and is not recomputed.
        """
        import time

        xp = self.xp
        t0 = time.perf_counter()
        cfull = xp.asarray(mo_coeff_full)
        nmo = cfull.shape[1]
        wx = xp.asarray(state.weights)
        nw = state.psi.shape[0]
        xfull = xp.zeros((cfull.shape[0], nmo))
        todo = np.arange(nmo)
        if reuse_columns is not None:
            reuse_columns = np.asarray(reuse_columns)
            xfull[:, xp.asarray(reuse_columns)] = self.ao.project(state.u, self.dvol)
            todo = np.setdiff1d(todo, reuse_columns)
        nfft = 0
        for b0 in range(0, todo.size, batch):
            cols = todo[b0:b0 + batch]
            psi_p = self.ao.orbitals(cfull[:, xp.asarray(cols)])
            y = xp.zeros_like(psi_p)
            bj = max(1, int(self.pair_budget_bytes // (self.ngrid * 32 * cols.size)))
            for j0 in range(0, nw, bj):
                j1 = min(nw, j0 + bj)
                pairs = psi_p[:, None, :] * state.psi[None, j0:j1, :]
                v = self._convolve(pairs.reshape(cols.size * (j1 - j0), -1)).reshape(cols.size, j1 - j0, -1)
                del pairs
                nfft += cols.size * (j1 - j0)
                y += (v * (wx[j0:j1, None] * state.psi[j0:j1])[None]).sum(axis=1)
                del v
            xfull[:, xp.asarray(cols)] = self.ao.project(y, self.dvol)
            del psi_p, y
        # <phi|K|phi> = X C^-1 with C^-1 = C^T S
        kao = xfull @ (cfull.T @ xp.asarray(overlap))
        kao = 0.5 * (kao + kao.T)
        if xp is not np:
            xp.cuda.get_current_stream().synchronize()
        return kao, nfft, time.perf_counter() - t0

    def fixed_p_force(self, state: ExchangeState, alpha: float = 1.0):
        """-dE_x/dR_A at fixed density matrix, (natm, 3), for exchange fraction alpha."""
        xp = self.xp
        g = self.ao.gradient_project(state.u, self.dvol)  # (3, nao, n): dV sum grad phi_mu U_k
        wx = xp.asarray(state.weights)
        per_ao = (g * (state.coeff * wx[None, :])[None]).sum(axis=2)  # (3, nao)
        per_ao = per_ao.T
        if xp is not np:
            per_ao = per_ao.get()
        aoslices = self.cell.aoslice_by_atom()
        force = np.zeros((self.cell.natm, 3))
        for atom, (_, _, p0, p1) in enumerate(aoslices):
            force[atom] = per_ao[p0:p1].sum(axis=0)
        return -alpha * force


def orbitals_from_density(dm, overlap, threshold: float = 1.0e-10, keep_negative: bool = False):
    """Natural orbitals C and weights w with dm = C diag(w) C^T (weights > threshold, or |w| if keep_negative)."""
    dm = np.asarray(dm)
    s = np.asarray(overlap)
    evals, evecs = np.linalg.eigh(s)
    s_half = (evecs * np.sqrt(evals)) @ evecs.T
    s_mhalf = (evecs / np.sqrt(evals)) @ evecs.T
    w, v = np.linalg.eigh(s_half @ dm @ s_half)
    keep = (np.abs(w) > threshold) if keep_negative else (w > threshold)
    return s_mhalf @ v[:, keep], w[keep]
