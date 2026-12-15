#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
#
# This file is a port to Python (NumPy/CuPy), made in 2026, of the rVV10 branch of
# src/qs_dispersion_nonloc.F of CP2K (https://www.cp2k.org), which carries these notices:
#
#     CP2K: A general program to perform molecular dynamics simulations
#     Copyright 2000-2026 CP2K developers group <https://cp2k.org>
#     SPDX-License-Identifier: GPL-2.0-or-later
#
#     Some routines adapted from:
#     Copyright (C) 2001-2009 Quantum ESPRESSO group
#     Copyright (C) 2009 Brian Kolb, Timo Thonhauser - Wake Forest University
#     This file is distributed under the terms of the GNU General Public License.
#
# This file is free software; you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation; either version 2 of
# the License, or (at your option) any later version. It is distributed in the hope that it
# will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
# (LICENSES/GPL-2.0-or-later.txt) for more details.
"""CP2K-compatible rVV10 nonlocal correlation on a periodic uniform mesh.

This is a line-by-line port of the rVV10 branch of CP2K ``qs_dispersion_nonloc.F``
(Roman-Perez/Soler interpolation with the tabulated ``rVV10_kernel_table.dat``),
written for NumPy or CuPy arrays.  It is the functional used by the
PBEh(40)-rVV10 inputs of Diaz Miron et al. (Zenodo 17714130,
``&NON_LOCAL TYPE RVV10, PARAMETERS 5.3 0.0093``).

Conventions (identical to CP2K):

* ``q = w0/k`` with the Rydberg-unit VV10 ingredients ``wp2 = 16 pi n``,
  ``wg2 = 4 C |grad n / n|^4``, ``k = 3 pi b (n / 9 pi)^(1/6)``; ``q`` is saturated
  as ``q0 = q_cut (1 - exp(-sum_{m<=12} (q/q_cut)^m / m))`` and floored at ``q_min``.
* ``theta_a(r) = n^(3/4) p_a(q0) / (3 sqrt(pi) b^(3/2) pi^(3/4))`` with the natural
  cubic-spline Kronecker basis ``p_a`` on the table's q mesh.
* ``E[Ha] = scale * (0.5 * (0.5 vol sum_G theta*(G) phi(|G|) theta(G)) + beta sum_r n dV)``
  where the factor 0.5 converts the Rydberg kernel table and
  ``beta = (3/b^2)^(3/4) / 32``.
* The density gradient is the spectral derivative of the mesh density, so the
  functional depends only on the sampled density values.  ``v`` returned by
  :func:`rvv10_energy_potential` is the exact derivative ``dE/d n(r_g) / dV``
  of this discrete energy (gradient term folded in by a spectral divergence),
  i.e. an LDA-like potential that can be integrated against AO products.

Odd meshes are required so that the spectral derivative has no Nyquist
ambiguity.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import os
import numpy as np

EPSR = 1.0e-12
M_CUT = 12
CP2K_DEFAULT_B = 6.3
PAPER_B = 5.3
PAPER_C = 0.0093
# sha256 of CP2K data/rVV10_kernel_table.dat (identical in CP2K 8.1 and v2024.2)
RVV10_KERNEL_SHA256 = "7468a396e8f4dd3ff6492db92f200f174df73305c7a3baa85c2117c4122dddb4"
# rVV10 kernel table as distributed with CP2K (data/rVV10_kernel_table.dat); RVV10_KERNEL names its location
CP2K_KERNEL = os.environ.get("RVV10_KERNEL", "rVV10_kernel_table.dat")


@dataclass(frozen=True)
class RVV10Kernel:
    q_mesh: np.ndarray  # (nqs,)
    r_max: float
    nr_points: int
    table: np.ndarray  # (2, nqs, nqs, nr_points + 1): values, second k-derivatives
    d2y_dx2: np.ndarray  # (nqs, nqs) indexed [P_i, knot]
    sha256: str

    @property
    def nqs(self) -> int:
        return int(self.q_mesh.size)

    @property
    def dk(self) -> float:
        return 2.0 * np.pi / self.r_max

    @property
    def q_cut(self) -> float:
        return float(self.q_mesh[-1])

    @property
    def q_min(self) -> float:
        return float(self.q_mesh[0])

    @property
    def k_max(self) -> float:
        return self.nr_points * self.dk


def _spline_second_derivatives(x: np.ndarray) -> np.ndarray:
    """CP2K ``initialize_spline_interpolation`` (natural spline of each Kronecker delta)."""
    nx = x.size
    d2 = np.zeros((nx, nx))
    for p in range(nx):
        y = np.zeros(nx)
        y[p] = 1.0
        tmp = np.zeros(nx)
        d2[p, 0] = 0.0
        for i in range(1, nx - 1):
            t1 = (x[i] - x[i - 1]) / (x[i + 1] - x[i - 1])
            t2 = t1 * d2[p, i - 1] + 2.0
            d2[p, i] = (t1 - 1.0) / t2
            tmp[i] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]) - (y[i] - y[i - 1]) / (x[i] - x[i - 1])
            tmp[i] = (6.0 * tmp[i] / (x[i + 1] - x[i - 1]) - t1 * tmp[i - 1]) / t2
        d2[p, nx - 1] = 0.0
        for i in range(nx - 2, -1, -1):
            d2[p, i] = d2[p, i] * d2[p, i + 1] + tmp[i]
    return d2


def load_kernel(path: str | Path) -> RVV10Kernel:
    """Read CP2K ``rVV10_kernel_table.dat`` (records start on new lines; values are in order)."""
    import hashlib

    raw = Path(path).read_bytes()
    lines = raw.decode().split("\n")
    nqs, nr_points = (int(v) for v in lines[0].split())
    r_max = float(lines[1].split()[0])
    values = np.asarray([float(v) for line in lines[2:] for v in line.split()], dtype=np.float64)
    npair = nqs * (nqs + 1) // 2
    expected = nqs + 2 * npair * (nr_points + 1)
    if values.size != expected:
        raise ValueError(f"kernel table has {values.size} values, expected {expected}")
    q_mesh = values[:nqs].copy()
    packed = values[nqs:].reshape(2, npair, nr_points + 1)
    table = np.empty((2, nqs, nqs, nr_points + 1))
    for q1 in range(1, nqs + 1):
        for q2 in range(1, q1 + 1):
            ipair = q1 * (q1 - 1) // 2 + q2 - 1
            table[:, q1 - 1, q2 - 1] = packed[:, ipair]
            table[:, q2 - 1, q1 - 1] = packed[:, ipair]
    return RVV10Kernel(
        q_mesh=q_mesh,
        r_max=r_max,
        nr_points=nr_points,
        table=table,
        d2y_dx2=_spline_second_derivatives(q_mesh),
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def _reciprocal_rfft(lattice_bohr: np.ndarray, mesh, xp):
    """Cartesian G vectors of the rfft half grid, shape (3, n0, n1, n2//2+1)."""
    b = 2.0 * np.pi * np.linalg.inv(np.asarray(lattice_bohr, dtype=np.float64)).T  # rows: b_i
    n0, n1, n2 = (int(v) for v in mesh)
    f0 = xp.asarray(np.fft.fftfreq(n0, 1.0 / n0))
    f1 = xp.asarray(np.fft.fftfreq(n1, 1.0 / n1))
    f2 = xp.asarray(np.fft.rfftfreq(n2, 1.0 / n2))
    bb = xp.asarray(b)
    g = (
        f0[:, None, None, None] * bb[0][None, None, None, :]
        + f1[None, :, None, None] * bb[1][None, None, None, :]
        + f2[None, None, :, None] * bb[2][None, None, None, :]
    )
    return xp.moveaxis(g, -1, 0)


def _rfft_weights(mesh, xp):
    """Multiplicity of each rfft coefficient in the full-space sum (odd last axis)."""
    n2 = int(mesh[2])
    if n2 % 2 == 0:
        raise ValueError("odd meshes are required")
    w = xp.full(n2 // 2 + 1, 2.0)
    w[0] = 1.0
    return w


@dataclass
class RVV10Result:
    energy: float
    potential: object  # (n0, n1, n2) exact dE/dn / dV (None if energy_only)
    integrated_electrons: float
    saturated_fraction: float
    q0_max: float


def rvv10_energy_potential(
    rho,
    lattice_bohr,
    kernel: RVV10Kernel,
    b_value: float = PAPER_B,
    c_value: float = PAPER_C,
    scale: float = 1.0,
    energy_only: bool = False,
    xp=np,
) -> RVV10Result:
    """rVV10 energy (Ha) and LDA-like potential for a real density on an odd periodic mesh."""
    rho = xp.asarray(rho, dtype=xp.float64)
    mesh = rho.shape
    if any(int(n) % 2 == 0 for n in mesh):
        raise ValueError(f"odd mesh required, got {mesh}")
    ngrid = int(np.prod(mesh))
    vol = float(abs(np.linalg.det(np.asarray(lattice_bohr, dtype=np.float64))))
    dvol = vol / ngrid
    nqs = kernel.nqs
    q_mesh = xp.asarray(kernel.q_mesh)
    d2y = xp.asarray(kernel.d2y_dx2)
    q_cut, q_min = kernel.q_cut, kernel.q_min
    beta = 0.03125 * (3.0 / b_value**2) ** 0.75
    const = 1.0 / (3.0 * np.sqrt(np.pi) * b_value**1.5) / (np.pi**0.75)

    gvec = _reciprocal_rfft(lattice_bohr, mesh, xp)
    gnorm = xp.sqrt((gvec**2).sum(axis=0))
    # Kernel table covers |G| < k_max (64.3 bohr^-1); beyond it the tabulated kernel is ~0 and is
    # set to exactly zero (only reached by the corners of meshes finer than ~600 Ha).
    beyond = gnorm >= kernel.k_max * (1.0 - 1e-12)
    gnorm = xp.where(beyond, 0.0, gnorm)
    rho_g = xp.fft.rfftn(rho)
    grad = xp.stack([xp.fft.irfftn(1j * gvec[d] * rho_g, s=mesh) for d in range(3)])

    active = rho > EPSR
    safe_rho = xp.where(active, rho, 1.0)
    gmod2 = (grad**2).sum(axis=0)
    wp2 = 16.0 * np.pi * safe_rho
    wg2 = 4.0 * c_value * (gmod2 / safe_rho**2) ** 2
    kk = b_value * 3.0 * np.pi * (safe_rho / (9.0 * np.pi)) ** (1.0 / 6.0)
    w0 = xp.sqrt(wg2 + wp2 / 3.0)
    q = w0 / kk
    x = q / q_cut
    exponent = xp.zeros_like(x)
    dexp = xp.zeros_like(x)
    mult = xp.ones_like(x)
    for m in range(1, M_CUT + 1):
        dexp += mult
        mult = mult * x
        exponent += mult / m
    damp = xp.exp(-exponent)
    q0 = q_cut * (1.0 - damp)
    dq0_dq = dexp * damp
    clamped = q0 < q_min
    q0 = xp.where(clamped, q_min, q0)
    dq0_dq = xp.where(clamped, 0.0, dq0_dq)
    q0 = xp.where(active, q0, q_cut)
    dw0_dn = (16.0 / 3.0 * np.pi - 4.0 * wg2 / safe_rho) / (2.0 * w0)
    dk_dn = kk / (6.0 * safe_rho)
    dq0_drho = xp.where(active, dq0_dq * (dw0_dn * kk - dk_dn * w0) / kk**2, 0.0)
    safe_g = xp.where(gmod2 > 0.0, gmod2, 1.0)
    dq0_dgrad = xp.where(active & (gmod2 > 0.0), dq0_dq * 4.0 * wg2 / (2.0 * kk * w0 * safe_g), 0.0)

    # Spline interval (CP2K binary search: q0 equal to a knot uses the lower interval).
    lower = xp.clip(xp.searchsorted(q_mesh, q0, side="left") - 1, 0, nqs - 2)
    upper = lower + 1
    dx = q_mesh[upper] - q_mesh[lower]
    a = (q_mesh[upper] - q0) / dx
    bcoef = (q0 - q_mesh[lower]) / dx
    c = (a**3 - a) * dx * dx / 6.0
    d = (bcoef**3 - bcoef) * dx * dx / 6.0
    e = (3.0 * a**2 - 1.0) * dx / 6.0
    f = (3.0 * bcoef**2 - 1.0) * dx / 6.0
    theta_scale = xp.where(active, const * safe_rho**0.75, 0.0)

    def p_alpha(alpha):
        return (
            a * (lower == alpha)
            + bcoef * (upper == alpha)
            + c * d2y[alpha][lower]
            + d * d2y[alpha][upper]
        )

    def dp_alpha(alpha):
        return (
            ((upper == alpha).astype(xp.float64) - (lower == alpha).astype(xp.float64)) / dx
            - e * d2y[alpha][lower]
            + f * d2y[alpha][upper]
        )

    theta_g = xp.stack([xp.fft.rfftn(theta_scale * p_alpha(al)) / ngrid for al in range(nqs)])

    # Kernel interpolation in |G| (CP2K interpolate_kernel).
    dk = kernel.dk
    k_i = xp.floor(gnorm / dk).astype(xp.int64)
    ka = (dk * (k_i + 1.0) - gnorm) / dk
    kb = (gnorm - dk * k_i) / dk
    kc = (ka**3 - ka) * dk * dk / 6.0
    kd = (kb**3 - kb) * dk * dk / 6.0
    inside = (~beyond).astype(xp.float64)
    ka, kb, kc, kd = ka * inside, kb * inside, kc * inside, kd * inside
    t0 = xp.asarray(kernel.table[0])
    t1 = xp.asarray(kernel.table[1])
    u_g = xp.zeros_like(theta_g)
    for al in range(nqs):
        for be in range(al + 1):
            phi = (
                ka * t0[al, be][k_i]
                + kb * t0[al, be][k_i + 1]
                + kc * t1[al, be][k_i]
                + kd * t1[al, be][k_i + 1]
            )
            u_g[al] += phi * theta_g[be]
            if be != al:
                u_g[be] += phi * theta_g[al]
    weights = _rfft_weights(mesh, xp)
    e_kernel = 0.5 * vol * float(
        (weights * (theta_g.real * u_g.real + theta_g.imag * u_g.imag)).sum()
    )
    n_electrons = float(rho.sum()) * dvol
    energy = scale * (0.5 * e_kernel + beta * n_electrons)
    saturated = float((active & (q > q_cut)).sum()) / max(1, int(active.sum()))
    q0_max = float(xp.where(active, q0, 0.0).max())
    if energy_only:
        return RVV10Result(energy, None, n_electrons, saturated, q0_max)

    u_p = xp.zeros(mesh)
    u_dp = xp.zeros(mesh)
    for al in range(nqs):
        u_r = xp.fft.irfftn(u_g[al], s=mesh) * ngrid
        u_p += u_r * p_alpha(al)
        u_dp += u_r * dp_alpha(al)
    rho34 = xp.where(active, safe_rho**0.75, 0.0)
    rho_m14 = xp.where(active, safe_rho**-0.25, 0.0)
    pot = xp.where(active, const * 0.75 * rho_m14 * u_p + const * rho34 * u_dp * dq0_drho, 0.0)
    hpre = xp.where(active & (q0 != q_cut), const * rho34 * u_dp * dq0_dgrad, 0.0)
    v = (0.5 * pot + beta) * scale
    hpre = 0.5 * scale * hpre
    div_g = sum(1j * gvec[dd] * xp.fft.rfftn(hpre * grad[dd]) for dd in range(3))
    v = v - xp.fft.irfftn(div_g, s=mesh)
    return RVV10Result(energy, v, n_electrons, saturated, q0_max)


def vdw_mesh_for_cutoff(lattice_bohr, ke_cutoff_ha: float, smooth: bool = True) -> np.ndarray:
    """Smallest odd (3,5,7,11-smooth) mesh containing all G with |G|^2/2 <= ke_cutoff (CP2K CUTOFF[Ry] = 2 ke_cutoff)."""
    b = 2.0 * np.pi * np.linalg.inv(np.asarray(lattice_bohr, dtype=np.float64)).T
    gmax = np.sqrt(2.0 * ke_cutoff_ha)
    # Number of planes needed along each reciprocal direction for a sphere of radius gmax.
    heights = 2.0 * np.pi / np.linalg.norm(np.asarray(lattice_bohr, dtype=np.float64), axis=1)
    del b
    nmax = np.ceil(gmax / heights).astype(int)
    mesh = 2 * nmax + 1
    if smooth:
        from scripts.periodic_truncated_exx import smooth_size

        mesh = np.array([smooth_size(int(m), primes=(3, 5, 7, 11), odd=True) for m in mesh])
    return mesh.astype(np.int32)


def truncate_to_mesh(field_g_full, full_mesh, small_mesh, xp):
    """Fourier-truncate a full complex G grid (fftn layout) to an odd smaller mesh."""
    idx = []
    for nf, ns in zip(full_mesh, small_mesh):
        if ns > nf or ns % 2 == 0:
            raise ValueError("small mesh must be odd and not larger than the full mesh")
        freq = np.fft.fftfreq(ns, 1.0 / ns).astype(int)
        idx.append(xp.asarray(np.mod(freq, nf)))
    return field_g_full[..., idx[0][:, None, None], idx[1][None, :, None], idx[2][None, None, :]]


def pad_to_mesh(field_g_small, small_mesh, full_mesh, xp):
    """Zero-pad an odd small fftn-layout G grid into a larger fftn-layout G grid."""
    out = xp.zeros(field_g_small.shape[:-3] + tuple(int(n) for n in full_mesh), dtype=field_g_small.dtype)
    idx = []
    for nf, ns in zip(full_mesh, small_mesh):
        freq = np.fft.fftfreq(ns, 1.0 / ns).astype(int)
        idx.append(xp.asarray(np.mod(freq, nf)))
    out[..., idx[0][:, None, None], idx[1][None, :, None], idx[2][None, None, :]] = field_g_small
    return out
