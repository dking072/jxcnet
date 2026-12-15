"""FP64 tiled Fourier potential and explicit first/second reverse on CUDA.

The second reverse includes the incoming potential cotangent's derivative.
No point-by-wave autograd tape or derivative matrix escapes the operator.
Fixed wave vectors/kernel/cell only; the source structure factors remain live.
Partial reductions (not global floating atomics) give deterministic ownership.
"""
from __future__ import annotations

import math
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _fourier_jet_kernel(P, K, REAL, IMAG, WEIGHT, VOLUME, SEED, HP, HR, HI,
                        POUT, SOUT, G: tl.constexpr, W: tl.constexpr,
                        MODE: tl.constexpr, BP: tl.constexpr, BK: tl.constexpr):
    ip, ik, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    p = ip*BP + tl.arange(0, BP)
    k = ik*BK + tl.arange(0, BK)
    px = tl.load(P+(batch*G+p)*3, p<G, 0)
    py = tl.load(P+(batch*G+p)*3+1, p<G, 0)
    pz = tl.load(P+(batch*G+p)*3+2, p<G, 0)
    kx = tl.load(K+k*3, k<W, 0)
    ky = tl.load(K+k*3+1, k<W, 0)
    kz = tl.load(K+k*3+2, k<W, 0)
    phase = px[:, None]*kx[None, :] + py[:, None]*ky[None, :] + pz[:, None]*kz[None, :]
    cosine, sine = libdevice.cos(phase), libdevice.sin(phase)
    re = tl.load(REAL+batch*W+k, k<W, 0)
    im = tl.load(IMAG+batch*W+k, k<W, 0)
    weight = tl.load(WEIGHT+k, k<W, 0)*(4*3.141592653589793/tl.load(VOLUME))
    u = re[None, :]*cosine + im[None, :]*sine
    nparts: tl.constexpr = triton.cdiv(W, BK)
    pparts: tl.constexpr = triton.cdiv(G, BP)
    if MODE == 0:
        out = tl.sum(u*weight[None, :], 1)
        tl.store(POUT+(batch*G+p)*nparts+ik, out, p<G)
    else:
        seed = tl.load(SEED+batch*G+p, p<G, 0)
        d = -re[None, :]*sine + im[None, :]*cosine
        if MODE == 1:
            h = seed[:, None]*weight[None, :]*d
            re_bar = tl.sum(seed[:, None]*cosine, 0)*weight
            im_bar = tl.sum(seed[:, None]*sine, 0)*weight
        else:
            hx = tl.load(HP+(batch*G+p)*3, p<G, 0)
            hy = tl.load(HP+(batch*G+p)*3+1, p<G, 0)
            hz = tl.load(HP+(batch*G+p)*3+2, p<G, 0)
            hr = tl.load(HR+batch*W+k, k<W, 0)
            hi = tl.load(HI+batch*W+k, k<W, 0)
            t = hx[:, None]*kx[None, :] + hy[:, None]*ky[None, :] + hz[:, None]*kz[None, :]
            h = seed[:, None]*weight[None, :]*(-u*t-sine*hr[None, :]+cosine*hi[None, :])
            re_bar = -tl.sum(seed[:, None]*sine*t, 0)*weight
            im_bar = tl.sum(seed[:, None]*cosine*t, 0)*weight
            seed_bar = tl.sum(weight[None, :]*(d*t+cosine*hr[None, :]+sine*hi[None, :]), 1)
            tl.store(POUT+((batch*G+p)*nparts+ik)*4+3, seed_bar, p<G)
        channels: tl.constexpr = 3 if MODE == 1 else 4
        tl.store(POUT+((batch*G+p)*nparts+ik)*channels, tl.sum(h*kx[None, :], 1), p<G)
        tl.store(POUT+((batch*G+p)*nparts+ik)*channels+1, tl.sum(h*ky[None, :], 1), p<G)
        tl.store(POUT+((batch*G+p)*nparts+ik)*channels+2, tl.sum(h*kz[None, :], 1), p<G)
        tl.store(SOUT+((batch*pparts+ip)*W+k)*2, re_bar, k<W)
        tl.store(SOUT+((batch*pparts+ip)*W+k)*2+1, im_bar, k<W)


def _launch(points, wave, real, imag, kernel, volume, seed=None, bars=None):
    batch, count, _ = points.shape
    waves = wave.shape[0]
    mode = 0 if seed is None else 1 if bars is None else 2
    bp, bk = 32, 128
    point_parts, wave_parts = triton.cdiv(count, bp), triton.cdiv(waves, bk)
    shape = (batch, count, wave_parts)
    if mode:
        shape += (3 if mode == 1 else 4,)
    out = points.new_empty(shape)
    source = points.new_empty(batch, point_parts, waves, 2) if mode else out
    if bars is None:
        bars = (points, real, imag)
    _fourier_jet_kernel[(point_parts, wave_parts, batch)](
        points, wave, real, imag, kernel, volume, points if seed is None else seed,
        *bars, out, source, count, waves, mode, bp, bk, num_warps=8,
        enable_fp_fusion=False)
    if mode == 0:
        return out.sum(2)
    point_result, source_result = out.sum(2), source.sum(1)
    result = (point_result[..., :3].contiguous(), source_result[..., 0].contiguous(),
              source_result[..., 1].contiguous())
    return result if mode == 1 else (*result, point_result[..., 3].contiguous())


class _PotentialVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points, wave, real, imag, kernel, volume, seed):
        values = tuple(v.contiguous() for v in (points, wave, real, imag, kernel, volume, seed))
        ctx.save_for_backward(*values)
        return _launch(*values)

    @staticmethod
    def backward(ctx, hp, hr, hi):
        if torch.is_grad_enabled():
            raise RuntimeError('Fourier mixed kernel certifies second derivatives only')
        values = ctx.saved_tensors
        hp, hr, hi = tuple(torch.zeros_like(v) if g is None else g.contiguous()
                          for v, g in zip((values[0], values[2], values[3]), (hp, hr, hi), strict=True))
        p, r, i, seed = _launch(*values, bars=(hp, hr, hi))
        return p, None, r, i, None, None, seed


class _Potential(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *values):
        # Inputs are made contiguous OUTSIDE this custom boundary. A copy
        # made inside forward runs under no_grad and severs the geometry
        # edge used by the nested VJP during the second reverse. B1 slices
        # happened to be contiguous; B2 point tiles exposed the lost edge.
        ctx.save_for_backward(*values)
        return _launch(*values)

    @staticmethod
    def backward(ctx, seed):
        p, r, i = _PotentialVJP.apply(*ctx.saved_tensors, seed)
        return p, None, r, i, None, None


def spherical_reference_potential_cuda(points, wave, real, imag, kernel, volume):
    values = (points, wave, real, imag, kernel, volume)
    if any(not v.is_cuda or v.dtype != torch.float64 for v in values):
        raise ValueError('Spherical reference mixed CUDA requires FP64 CUDA tensors')
    if any(v.requires_grad for v in (wave, kernel, volume)):
        raise ValueError('Spherical reference mixed CUDA requires a fixed cell and kernel')
    if not points.shape[1] or not wave.shape[0]:
        raise ValueError('Spherical reference mixed CUDA requires nonempty point/wave lists')
    return _Potential.apply(*(v.contiguous() for v in values))
