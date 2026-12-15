#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
#
# This file is derived (2026) from scripts/periodic_rvv10_cp2k.py, a port of the rVV10 branch of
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
"""Fused FP64 rVV10 on torch CUDA tensors: the CP2K port of scripts/periodic_rvv10_cp2k.py in a few kernels.

The reference (``rvv10_energy_potential`` with ``xp=cupy``) evaluates the Roman-Perez-Soler interpolation as some
10^4 small FP64 array operations per call (the 210 kernel pairs alone are ~3000 gathers and multiply-adds over the
half spectrum): 0.16 s for the W64 161^3 mesh on an RTX 5090.  Here the same FP64 formulas run as

* one Triton kernel over the mesh for q0(n, |grad n|), its spline interval and the 20 theta_a(r) = n^(3/4) p_a(q0)
  (written per alpha chunk) and one batched rfftn of them;
* one Triton kernel over the half spectrum for the kernel interpolation phi_ab(|G|) of all pairs and
  u_a(G) = sum_b phi_ab(|G|) theta_b(G) (with the energy partials), and one batched irfftn of u;
* one Triton kernel over the mesh for sum_a u_a p_a, sum_a u_a dp_a / dq0 and the LDA-like part of the potential
  and the gradient field, then the spectral divergence (batched rfftn, one irfftn).

Same arithmetic in FP64 (up to FFT batching, FMA contraction and the order of the pair sums).  W64 S0 density on
the 161^3 mesh (RTX 5090): energy equal to the reference to 4e-16 Ha, potential rms difference 4e-11 (max 2e-8 of
|v| <= 3, at points of density ~1e-11 where both are dominated by the FFT roundoff of the spectral gradient), 0.143
-> 0.042 s per evaluation (FFTs ~22 ms of it).  The density gradient is spectral, the mesh must be odd (as the
reference).  The cell's G-vector tables and kernel interpolation weights are cached per (mesh, lattice).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from scripts.periodic_rvv10_cp2k import EPSR, M_CUT, PAPER_B, PAPER_C, RVV10Kernel

__all__ = ["rvv10_energy_potential_fused"]


@triton.jit
def _q0_terms(RHO, GX, GY, GZ, QM, PAR, idx, mask, NQ: tl.constexpr, MCUT: tl.constexpr, EPS: tl.constexpr):
    """Per point: active, safe rho, q0, dq0/drho, dq0/d|grad|^2 / 2-type factor, the spline interval (lower) and the
    cubic-spline weights a, b, c, d, e, f, dx (exactly the reference's FP64 expressions).  PAR (FP64): b, C, q_cut,
    q_min, const, beta, scale (Triton passes Python floats as FP32)."""
    B_VALUE = tl.load(PAR + 0)
    C_VALUE = tl.load(PAR + 1)
    Q_CUT = tl.load(PAR + 2)
    Q_MIN = tl.load(PAR + 3)
    CONST = tl.load(PAR + 4)
    C16PI = tl.load(PAR + 7)          # 16 pi
    C163PI = tl.load(PAR + 8)         # 16 / 3 pi
    C9PI = tl.load(PAR + 9)           # 9 pi
    B3PI = tl.load(PAR + 10)          # b 3 pi
    SIXTH = tl.load(PAR + 11)         # 1 / 6
    EPSR = tl.load(PAR + 12)
    rho = tl.load(RHO + idx, mask=mask, other=0.0)
    gx = tl.load(GX + idx, mask=mask, other=0.0)
    gy = tl.load(GY + idx, mask=mask, other=0.0)
    gz = tl.load(GZ + idx, mask=mask, other=0.0)
    active = rho > EPSR
    safe = tl.where(active, rho, 1.0)
    gmod2 = gx * gx + gy * gy + gz * gz
    # FP64 constants from PAR: a Python float literal in a Triton expression is an FP32 constant
    wp2 = C16PI * safe
    r2 = gmod2 / (safe * safe)
    wg2 = (4.0 * C_VALUE) * (r2 * r2)
    kk = B3PI * libdevice.pow(safe / C9PI, tl.zeros_like(safe) + SIXTH)
    w0 = libdevice.sqrt(wg2 + wp2 / 3.0)
    q = w0 / kk
    x = q / Q_CUT
    exponent = tl.zeros_like(x)
    dexp = tl.zeros_like(x)
    mult = tl.full(x.shape, 1.0, x.dtype)
    for m in tl.static_range(1, MCUT + 1):
        dexp += mult
        mult = mult * x
        exponent += mult / m
    damp = libdevice.exp(-exponent)
    q0 = Q_CUT * (1.0 - damp)
    dq0_dq = dexp * damp
    clamped = q0 < Q_MIN
    q0 = tl.where(clamped, Q_MIN, q0)
    dq0_dq = tl.where(clamped, 0.0, dq0_dq)
    q0 = tl.where(active, q0, Q_CUT)
    dw0_dn = (C163PI - 4.0 * wg2 / safe) / (2.0 * w0)
    dk_dn = kk / (6.0 * safe)
    dq0_drho = tl.where(active, dq0_dq * (dw0_dn * kk - dk_dn * w0) / (kk * kk), 0.0)
    safe_g = tl.where(gmod2 > 0.0, gmod2, 1.0)
    dq0_dgrad = tl.where(active & (gmod2 > 0.0), dq0_dq * 4.0 * wg2 / (2.0 * kk * w0 * safe_g), 0.0)
    # CP2K's binary search (searchsorted side="left" - 1, clipped to [0, nqs - 2])
    lower = tl.zeros(x.shape, tl.int32) - 1
    for k in tl.static_range(NQ):
        lower += (tl.load(QM + k) < q0).to(tl.int32)
    lower = tl.minimum(tl.maximum(lower, 0), NQ - 2)
    upper = lower + 1
    q_lo = tl.load(QM + lower, mask=mask, other=0.0)
    q_hi = tl.load(QM + upper, mask=mask, other=1.0)
    dx = q_hi - q_lo
    a = (q_hi - q0) / dx
    b = (q0 - q_lo) / dx
    c = (a * a * a - a) * dx * dx / 6.0
    d = (b * b * b - b) * dx * dx / 6.0
    e = (3.0 * a * a - 1.0) * dx / 6.0
    f = (3.0 * b * b - 1.0) * dx / 6.0
    theta_scale = tl.where(active, CONST * libdevice.pow(safe, tl.zeros_like(safe) + 0.75), 0.0)
    return active, safe, q0, dq0_drho, dq0_dgrad, gx, gy, gz, lower, upper, a, b, c, d, e, f, dx, theta_scale


@triton.jit
def _theta_kernel(RHO, GX, GY, GZ, QM, D2Y, THETA, N, A0, PAR, NQ: tl.constexpr, CHUNK: tl.constexpr, MCUT: tl.constexpr, EPS: tl.constexpr,
                  BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    (active, safe, q0, dq0_drho, dq0_dgrad, gx, gy, gz, lower, upper, a, b, c, d, e, f, dx,
     theta_scale) = _q0_terms(RHO, GX, GY, GZ, QM, PAR, idx, mask, NQ, MCUT, EPS)
    for j in tl.static_range(CHUNK):
        al = A0 + j
        p = (a * (lower == al).to(tl.float64) + b * (upper == al).to(tl.float64)
             + c * tl.load(D2Y + al * NQ + lower, mask=mask, other=0.0)
             + d * tl.load(D2Y + al * NQ + upper, mask=mask, other=0.0))
        tl.store(THETA + j * N + idx, theta_scale * p, mask=mask)


@triton.jit
def _convolve_kernel(TH, U, KI, KA, KB, KC, KD, TAB, EPART, NG, NZ, NQ: tl.constexpr, BLOCK: tl.constexpr):
    """u_a(G) = sum_b phi_ab(|G|) theta_b(G), phi from the tabulated kernel (cubic interpolation in |G|) for the
    pairs b <= a (phi is symmetric), one G per lane; TH / U are [NQ, NG] complex128 viewed as [NQ, NG, 2] FP64; TAB
    [nk, NQ, NQ, 2] (value, second derivative); EPART [programs] the energy partials sum_G w(G) sum_a
    Re(conj(theta_a) u_a) (w: rfft multiplicity of the kz plane).  (Sorting G by k_i, so that a warp's table reads
    coincide, was slower: 5.7 against 4.4 ms at 161^3 on the RTX 5090.)"""
    pid = tl.program_id(0)
    g = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    gm = g < NG
    ki = tl.load(KI + g, mask=gm, other=0).to(tl.int64)
    ka = tl.load(KA + g, mask=gm, other=0.0)
    kb = tl.load(KB + g, mask=gm, other=0.0)
    kc = tl.load(KC + g, mask=gm, other=0.0)
    kd = tl.load(KD + g, mask=gm, other=0.0)
    row0 = TAB + ki * (NQ * NQ * 2)
    row1 = row0 + NQ * NQ * 2
    tr = ()
    ti = ()
    for b in tl.static_range(NQ):
        tr = tr + (tl.load(TH + (b * NG + g) * 2, mask=gm, other=0.0),)
        ti = ti + (tl.load(TH + (b * NG + g) * 2 + 1, mask=gm, other=0.0),)
    ur = ()
    ui = ()
    for a in tl.static_range(NQ):
        ur = ur + (tl.zeros([BLOCK], tl.float64),)
        ui = ui + (tl.zeros([BLOCK], tl.float64),)
    for a in tl.static_range(NQ):
        for b in tl.static_range(a + 1):
            off = (a * NQ + b) * 2
            phi = (ka * tl.load(row0 + off, mask=gm, other=0.0) + kb * tl.load(row1 + off, mask=gm, other=0.0)
                   + kc * tl.load(row0 + off + 1, mask=gm, other=0.0) + kd * tl.load(row1 + off + 1, mask=gm, other=0.0))
            ur = ur[:a] + (ur[a] + phi * tr[b],) + ur[a + 1:]
            ui = ui[:a] + (ui[a] + phi * ti[b],) + ui[a + 1:]
            if b != a:
                ur = ur[:b] + (ur[b] + phi * tr[a],) + ur[b + 1:]
                ui = ui[:b] + (ui[b] + phi * ti[a],) + ui[b + 1:]
    energy = tl.zeros([BLOCK], dtype=tl.float64)
    for a in tl.static_range(NQ):
        tl.store(U + (a * NG + g) * 2, ur[a], mask=gm)
        tl.store(U + (a * NG + g) * 2 + 1, ui[a], mask=gm)
        energy += tr[a] * ur[a] + ti[a] * ui[a]
    wz = tl.where((g % NZ) == 0, 1.0, 2.0)
    tl.store(EPART + pid, tl.sum(tl.where(gm, wz * energy, 0.0), axis=0))


@triton.jit
def _potential_kernel(RHO, GX, GY, GZ, QM, D2Y, UR, UP, UDP, V0, HG, N, A0, PAR, NQ: tl.constexpr, CHUNK: tl.constexpr, FIRST: tl.constexpr, LAST: tl.constexpr,
                      MCUT: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    (active, safe, q0, dq0_drho, dq0_dgrad, gx, gy, gz, lower, upper, a, b, c, d, e, f, dx,
     theta_scale) = _q0_terms(RHO, GX, GY, GZ, QM, PAR, idx, mask, NQ, MCUT, EPS)
    if FIRST:
        u_p = tl.zeros_like(a)
        u_dp = tl.zeros_like(a)
    else:
        u_p = tl.load(UP + idx, mask=mask, other=0.0)
        u_dp = tl.load(UDP + idx, mask=mask, other=0.0)
    for j in tl.static_range(CHUNK):
        al = A0 + j
        lo = (lower == al).to(tl.float64)
        up = (upper == al).to(tl.float64)
        d2l = tl.load(D2Y + al * NQ + lower, mask=mask, other=0.0)
        d2u = tl.load(D2Y + al * NQ + upper, mask=mask, other=0.0)
        p = a * lo + b * up + c * d2l + d * d2u
        dp = (up - lo) / dx - e * d2l + f * d2u
        u = tl.load(UR + j * N + idx, mask=mask, other=0.0)
        u_p += u * p
        u_dp += u * dp
    if LAST:
        CONST = tl.load(PAR + 4)
        BETA = tl.load(PAR + 5)
        SCALE = tl.load(PAR + 6)
        Q_CUT = tl.load(PAR + 2)
        rho34 = tl.where(active, libdevice.pow(safe, tl.zeros_like(safe) + 0.75), 0.0)
        rho_m14 = tl.where(active, libdevice.pow(safe, tl.zeros_like(safe) - 0.25), 0.0)
        pot = tl.where(active, CONST * 0.75 * rho_m14 * u_p + CONST * rho34 * u_dp * dq0_drho, 0.0)
        hpre = tl.where(active & (q0 != Q_CUT), CONST * rho34 * u_dp * dq0_dgrad, 0.0)
        tl.store(V0 + idx, (0.5 * pot + BETA) * SCALE, mask=mask)
        hpre = 0.5 * SCALE * hpre
        tl.store(HG + idx, hpre * gx, mask=mask)
        tl.store(HG + N + idx, hpre * gy, mask=mask)
        tl.store(HG + 2 * N + idx, hpre * gz, mask=mask)
    else:
        tl.store(UP + idx, u_p, mask=mask)
        tl.store(UDP + idx, u_dp, mask=mask)


_SETUP = {}


def _setup(mesh, lattice_bohr, kernel: RVV10Kernel, device):
    """Per (mesh, lattice, kernel): G vectors [3, n0, n1, n2'], the kernel interpolation index / weights in |G|
    (the reference's interpolate_kernel expressions), the device table [nk, nq, nq, 2], q mesh and spline table."""
    lat = np.asarray(lattice_bohr, dtype=np.float64)
    key = (tuple(int(n) for n in mesh), lat.tobytes(), kernel.sha256, str(device))
    if key in _SETUP:
        return _SETUP[key]
    if len(_SETUP) > 4:
        _SETUP.clear()
    f64 = dict(dtype=torch.float64, device=device)
    bvec = torch.as_tensor(2.0 * np.pi * np.linalg.inv(lat).T, **f64)
    n0, n1, n2 = (int(v) for v in mesh)
    f0 = torch.as_tensor(np.fft.fftfreq(n0, 1.0 / n0), **f64)
    f1 = torch.as_tensor(np.fft.fftfreq(n1, 1.0 / n1), **f64)
    f2 = torch.as_tensor(np.fft.rfftfreq(n2, 1.0 / n2), **f64)
    g = (f0[:, None, None, None] * bvec[0][None, None, None, :] + f1[None, :, None, None] * bvec[1][None, None, None, :]
         + f2[None, None, :, None] * bvec[2][None, None, None, :])
    gvec = g.movedim(-1, 0).contiguous()                                              # [3, n0, n1, n2']
    gnorm = torch.sqrt((gvec ** 2).sum(0))
    beyond = gnorm >= kernel.k_max * (1.0 - 1e-12)
    gnorm = torch.where(beyond, torch.zeros_like(gnorm), gnorm)
    dk = kernel.dk
    k_i = torch.floor(gnorm / dk).to(torch.int64)
    k_f = k_i.to(torch.float64)                 # (an int64 tensor times a Python float would be FP32 in torch)
    ka = (dk * (k_f + 1.0) - gnorm) / dk
    kb = (gnorm - dk * k_f) / dk
    kc = (ka ** 3 - ka) * dk * dk / 6.0
    kd = (kb ** 3 - kb) * dk * dk / 6.0
    inside = (~beyond).to(torch.float64)
    ka, kb, kc, kd = ka * inside, kb * inside, kc * inside, kd * inside
    tab = torch.as_tensor(np.ascontiguousarray(np.transpose(kernel.table, (3, 1, 2, 0))), **f64)   # [nk, a, b, 2]
    out = dict(gvec=gvec, ki=k_i.reshape(-1).to(torch.int32).contiguous(),
               k=[v.reshape(-1).contiguous() for v in (ka, kb, kc, kd)], tab=tab,
               qm=torch.as_tensor(kernel.q_mesh, **f64), d2y=torch.as_tensor(kernel.d2y_dx2, **f64).contiguous(),
               volume=float(abs(np.linalg.det(lat))))
    _SETUP[key] = out
    return out


def rvv10_energy_potential_fused(rho, lattice_bohr, kernel: RVV10Kernel, b_value: float = PAPER_B,
                                 c_value: float = PAPER_C, scale: float = 1.0, chunk_bytes: float = 2e9, debug=None):
    """(energy [Ha], potential [n0, n1, n2] FP64 = dE/dn(r_g) / dV) of a real density ``rho`` [n0, n1, n2] (torch,
    CUDA) on an odd periodic mesh: scripts.periodic_rvv10_cp2k.rvv10_energy_potential in fused FP64 kernels.
    ``chunk_bytes`` bounds the real-space theta / u work arrays of one alpha chunk."""
    rho = rho.to(torch.float64).contiguous()
    mesh = tuple(int(n) for n in rho.shape)
    if any(n % 2 == 0 for n in mesh):
        raise ValueError(f"odd mesh required, got {mesh}")
    dev = rho.device
    st = _setup(mesh, lattice_bohr, kernel, dev)
    nq = kernel.nqs
    npts = int(np.prod(mesh))
    half = (mesh[0], mesh[1], mesh[2] // 2 + 1)
    ng = int(np.prod(half))
    dvol = st["volume"] / npts
    beta = 0.03125 * (3.0 / b_value ** 2) ** 0.75
    const = 1.0 / (3.0 * math.sqrt(math.pi) * b_value ** 1.5) / (math.pi ** 0.75)
    q_cut, q_min = kernel.q_cut, kernel.q_min
    gvec = st["gvec"]
    rho_g = torch.fft.rfftn(rho)
    grad = torch.fft.irfftn(1j * gvec * rho_g[None], s=mesh, dim=(1, 2, 3)).contiguous()     # [3, mesh]
    del rho_g
    gx, gy, gz = grad[0], grad[1], grad[2]
    par = torch.tensor([b_value, c_value, q_cut, q_min, const, beta, scale, 16.0 * np.pi, 16.0 / 3.0 * np.pi,
                        9.0 * np.pi, b_value * 3.0 * np.pi, 1.0 / 6.0, EPSR], dtype=torch.float64, device=dev)
    chunk = int(max(1, min(nq, chunk_bytes // (8 * npts))))
    block = 256
    grid_r = (triton.cdiv(npts, block),)
    theta_g = torch.empty((nq,) + half, dtype=torch.complex128, device=dev)
    for a0 in range(0, nq, chunk):
        c = min(chunk, nq - a0)
        theta = torch.empty((c,) + mesh, dtype=torch.float64, device=dev)
        _theta_kernel[grid_r](rho, gx, gy, gz, st["qm"], st["d2y"], theta, npts, a0, par, NQ=nq, CHUNK=c,
                              MCUT=M_CUT, EPS=EPSR, BLOCK=block, num_warps=4)
        torch.fft.rfftn(theta, dim=(1, 2, 3), out=theta_g[a0:a0 + c])
        del theta
    theta_g /= npts
    if debug is not None:
        debug.update(grad=grad.clone(), theta_g=theta_g.clone())
    u_g = torch.empty_like(theta_g)
    gblock = 128
    grid_g = (triton.cdiv(ng, gblock),)
    epart = torch.empty(grid_g[0], dtype=torch.float64, device=dev)
    ka, kb, kc, kd = st["k"]
    _convolve_kernel[grid_g](torch.view_as_real(theta_g), torch.view_as_real(u_g), st["ki"], ka, kb, kc, kd, st["tab"],
                             epart, ng, half[2], NQ=nq, BLOCK=gblock, num_warps=4)
    e_kernel = 0.5 * st["volume"] * float(epart.sum())
    if debug is not None:
        debug.update(u_g=u_g.clone(), e_kernel=e_kernel)
    n_electrons = float(rho.sum()) * dvol
    energy = scale * (0.5 * e_kernel + beta * n_electrons)
    del theta_g
    up = udp = None
    v0 = torch.empty(mesh, dtype=torch.float64, device=dev)
    hg = torch.empty((3,) + mesh, dtype=torch.float64, device=dev)
    if chunk < nq:
        up = torch.empty(mesh, dtype=torch.float64, device=dev)
        udp = torch.empty_like(up)
    for a0 in range(0, nq, chunk):
        c = min(chunk, nq - a0)
        u_r = torch.fft.irfftn(u_g[a0:a0 + c], s=mesh, dim=(1, 2, 3)) * npts
        _potential_kernel[grid_r](rho, gx, gy, gz, st["qm"], st["d2y"], u_r.contiguous(),
                                  up if up is not None else v0, udp if udp is not None else v0, v0, hg, npts, a0, par, NQ=nq, CHUNK=c, FIRST=a0 == 0,
                                  LAST=a0 + c >= nq, MCUT=M_CUT, EPS=EPSR, BLOCK=block, num_warps=4)
        del u_r
    del u_g, grad
    if debug is not None:
        debug.update(v0=v0.clone(), hg=hg.clone())
    div_g = (1j * gvec * torch.fft.rfftn(hg, dim=(1, 2, 3))).sum(0)
    del hg
    v = v0 - torch.fft.irfftn(div_g, s=mesh)
    return energy, v
