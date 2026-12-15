"""Linear-scaling one-electron and free-atom J0 references for the QM9 runtime (GPU).

Replaces the dense pieces of scripts/qm9_cs_runtime.py (CPU int1e_ovlp / get_hcore / int1e_ipovlp,
GPU4PySCF all-pairs J0 of scripts/atomic_gaussian_hartree_reference.py, and the CPU hcore_generator /
grad_nuc / ipovlp force terms of scripts/qm9_cold_scf_authority.py) by screened GPU integrals:

  S, T and h + V_J0 = T + V_NA, with the neutral-atom potential
      V_NA = V_nuc + V_J0 = -sum_A sum_k q_Ak erfc(sqrt(c_Ak) |r - R_A|) / |r - R_A|,
  valid because the Gaussian J0 charges of each element sum to Z (checked at construction).

  Forces at fixed AO-basis P and P0 (P0: atom-block-diagonal spherical free-atom density):
      core  = -d/dR [Tr(P T) + Tr((P - P0/2) V_NA) + 1/2 Tr(P0 V_nuc) + E_nn]
            = dense one_electron + nuclear + j0
      pulay = +d/dR Tr(W S) = -2 sum_{mu on A} <grad mu|nu> W
  where 1/2 Tr(P0 V_nuc) + E_nn = const + sum_{A<B} [Z_A Z_B/R - Z_B phi_A(R)/2 - Z_A phi_B(R)/2]
  is a short-ranged pair sum (phi_A: closed-form potential of the spherical rho_A).

  Block-sparse <grad mu|nu> (int1e_ipovlp) entries and a live overlap S(R) for the K path.

Integrals are McMurchie-Davidson.  E coefficients, S, T, <grad mu|nu> and the Hermite products are
formed in torch per primitive pair (autograd gives the E-coefficient position derivatives of T and
V_NA; the Pulay term uses <grad mu|nu> directly).  The three-centre part runs in one CUDA kernel
per angular class.  Each primitive pair loops over the source atoms within its screening radius.
It accumulates sum_C R_tuv(P - C), where the Hermite recursion starts from the summed radial
function of the source atom
    S_n(p, x = R^2) = -Z (-2p)^n F_n(p x) + sum_k q_k sqrt(c_k/(p+c_k)) (-2 a_k)^n F_n(a_k x),
    a_k = p c_k / (p + c_k).
S_n obeys dS_n/dx = S_{n+1}/2, as the Boys function does.  It is therefore tabulated once per
(primitive-pair exponent p, element) on a geometric grid in x (ratio 1.083, plus x = 0) and
evaluated by a 16-term Taylor series from the nearest node: one table row per pair x source,
whatever the number of Gaussian charges.  The table nodes are exact term sums.  Where
a_min x >= 1 they use the complementary form G_n = F_n^asym - F_n, in which every term is short
ranged and the 1/r tails cancel; the charge residual sum q - Z ~ 1e-14 is dropped.  A direct
per-term kernel (``direct=True``) is kept for validation.

One-electron integrals only: no ERI and no density fitting.  Geometry-independent tables (basis
templates, envelopes, S_n tables) are cached per process and element set.

Usage (bohr, Hartree):
    p0, sources = free_atom_reference(mol)            # dense block-diagonal P0 (GPU), element J0 sources
    local = LocalOneElectron(mol, sources=sources)
    m = local.matrices()                              # ShellPairMatrix S, T, V (= V_nuc + V_J0), LocalOverlap
    S, h_plus_vj0 = m["S"].to_dense(), m["T"].to_dense() + m["V"].to_dense()
    f = local.forces(P, W, reference=p0)              # f["core"] = one_electron + nuclear + j0, f["pulay"]
    live_s = m["live_overlap"].overlap_of_positions(positions, S)   # K path, replaces overlap_of_positions

Screening (defaults): primitive-pair overlap/kinetic bound 1e-15, primitive-pair x
source-atom potential bound 1e-14, nuclear / P0-nuclear pair term 1e-16.
"""
from __future__ import annotations

import hashlib
import math
import os
import time

import numpy as np
import torch

_BOYS_TMAX = 48.0
_BOYS_ORDERS = 32            # F_0..F_31 on a 0.1 grid: 8-term Taylor from F_LM (LM <= 24), ~1e-15 relative
_T_SWITCH = 1.0              # complementary (erfc) form of the term sums when a_min x >= 1
_T_BREAK = 60.0              # erfc-form terms beyond a x = 60 are below 1e-19 (x >= 4 there)
_ENV_RMAX, _ENV_STEP = 48.0, 0.1
_LEVEL0, _LEVEL_STEP, _NLEVEL = -34.0, 0.25, 192
_TAYLOR = 16                 # Taylor terms of the S_n tables
_LMAX = 5                    # lowest "highest Hermite level" (d-d force); ElementTables raises it for f shells
_NQ = _LMAX + _TAYLOR        # table orders 0..20 (def2-SVPD); f shells (def2-TZVP): ElementTables.nq = 23
_RATIO = 1.083               # geometric node ratio in x (nearest node: |dx/x| <= 0.041)
_X0 = 0.25                   # first non-zero node at x = 0.25/p (node 0 is x = 0)
_XMAX = 49.0 ** 2
_PROFILE = {} if os.environ.get("QM9_LOCAL_1E_PROFILE") else None
_COUNT = bool(os.environ.get("QM9_LOCAL_1E_COUNT"))


def _batch_cache_enabled(device):
    """MLES_LOCAL_BATCH_CACHE: auto (default) = data-centre GPUs (compute capability 8.0 / 9.0 / 10.0), 1, 0."""
    mode = os.environ.get("MLES_LOCAL_BATCH_CACHE", "auto")
    if mode != "auto":
        return mode == "1"
    from scripts.cuda_graph_replay import datacentre_gpu
    return torch.device(device).type == "cuda" and datacentre_gpu(device)


def _timing_sync():
    from scripts.cuda_graph_replay import timing_sync      # (MLES_TIMING_SYNC)
    timing_sync()


def _cart(l):
    """libcint Cartesian order: xx, xy, xz, yy, yz, zz."""
    return [(lx, ly, l - lx - ly) for lx in range(l, -1, -1) for ly in range(l - lx, -1, -1)]


def _tuv(L):
    return [(t, u, s - t - u) for s in range(L + 1) for t in range(s, -1, -1) for u in range(s - t, -1, -1)]


def _boys_table():
    """F_m(T) on T = g/10, g = 0..480, m = 0..31 (long-double series + downward recursion)."""
    n = int(round(_BOYS_TMAX * 10)) + 1
    t = np.arange(n, dtype=np.longdouble) / np.longdouble(10)
    m = _BOYS_ORDERS - 1
    term = np.full(n, 1 / np.longdouble(2 * m + 1))
    total = term.copy()
    for i in range(1, 800):
        term = term * 2 * t / (2 * m + 2 * i + 1)
        total += term
    e = np.exp(-t)
    table = np.empty((n, _BOYS_ORDERS), dtype=np.longdouble)
    table[:, m] = e * total
    for k in range(m - 1, -1, -1):
        table[:, k] = (2 * t * table[:, k + 1] + e) / (2 * k + 1)
    return table.astype(np.float64)


# ----------------------------------------------------------------------------- CUDA source
_DEVICE = r"""
#define TTAB 48.0
#define TSW %(tsw).17g
#define TBRK %(tbrk).17g
#define NM %(nm)d
#define SQRTPI_2 0.88622692545275801365
#ifndef COUNT
#define COUNT 0
#endif
__device__ unsigned long long counter[4];

__device__ __forceinline__ void add_f(const double w, const double alpha, const double R2, double* S,
                                      const double* __restrict__ boys) {
  const double T = alpha * R2;
  const double e = exp(-T);
  double F[LM + 1];
  if (T < TTAB) {
    const int g = (int)(T * 10.0 + 0.5);
    const double dT = g / 10.0 - T;
    const double* row = boys + g * NM + LM;
    double f = row[7];
    f = row[6] + f * dT * (1.0 / 7.0);
    f = row[5] + f * dT * (1.0 / 6.0);
    f = row[4] + f * dT * 0.2;
    f = row[3] + f * dT * 0.25;
    f = row[2] + f * dT * (1.0 / 3.0);
    f = row[1] + f * dT * 0.5;
    f = row[0] + f * dT;
    F[LM] = f;
#pragma unroll
    for (int m = LM - 1; m >= 0; --m) F[m] = (2.0 * T * F[m + 1] + e) * (1.0 / (2 * m + 1));
  } else {
    const double st = sqrt(T);
    F[0] = SQRTPI_2 * erf(st) / st;
    const double h = 0.5 / T;
#pragma unroll
    for (int m = 0; m < LM; ++m) F[m + 1] = ((2 * m + 1) * F[m] - e) * h;
  }
  double fac = w;
#pragma unroll
  for (int n = 0; n <= LM; ++n) { S[n] += fac * F[n]; fac *= -2.0 * alpha; }
}

__device__ __forceinline__ void add_g(const double w, const double alpha, const double R2, double* S) {
  const double T = alpha * R2;
  const double st = sqrt(T);
  const double e = exp(-T);
  const double h = 0.5 / T;
  double G = SQRTPI_2 * erfc(st) / st;
  double fac = -w;
#pragma unroll
  for (int n = 0; n <= LM; ++n) { S[n] += fac * G; fac *= -2.0 * alpha; G = ((2 * n + 1) * G + e) * h; }
}

// S_n = -Z (-2p)^n F_n(p x) + sum_k q_k sqrt(c_k/(p+c_k)) (-2 a_k)^n F_n(a_k x), a_k = p c_k/(p+c_k)
__device__ __forceinline__ void summed(const double p, const double R2, const double zeff,
                                       const double* __restrict__ cc, const double* __restrict__ qq, const int nk,
                                       const double* __restrict__ boys, double* S) {
#pragma unroll
  for (int n = 0; n <= LM; ++n) S[n] = 0.0;
  const double amin = p * cc[0] / (p + cc[0]);
#if COUNT
  atomicAdd(counter, 1ULL);
#endif
  if (amin * R2 >= TSW) {
    if (p * R2 < TBRK) add_g(-zeff, p, R2, S);
    for (int k = 0; k < nk; ++k) {
      const double c = cc[k], s = 1.0 / (p + c), alpha = p * c * s;
      if (alpha * R2 > TBRK) break;
      add_g(qq[k] * sqrt(c * s), alpha, R2, S);
#if COUNT
      atomicAdd(counter + 1, 1ULL);
#endif
    }
  } else {
#if COUNT
    atomicAdd(counter + 2, 1ULL);
#endif
    add_f(-zeff, p, R2, S, boys);
    for (int k = 0; k < nk; ++k) {
      const double c = cc[k], s = 1.0 / (p + c), alpha = p * c * s;
      add_f(qq[k] * sqrt(c * s), alpha, R2, S, boys);
    }
  }
}
"""

_SN_KERNEL = r"""
extern "C" __global__ void sn_eval(const int n, const double* __restrict__ pexp, const int* __restrict__ el,
    const double* __restrict__ r2, const double* __restrict__ zeff, const double* __restrict__ cc,
    const double* __restrict__ qq, const int* __restrict__ nk, const int kmax,
    const double* __restrict__ boys, double* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int e = el[i];
  double S[LM + 1];
  summed(pexp[i], r2[i], zeff[e], cc + e * kmax, qq + e * kmax, nk[e], boys, S);
#pragma unroll
  for (int k = 0; k <= LM; ++k) out[(long)i * (LM + 1) + k] = S[k];
}
"""

_VNA_KERNEL = r"""
#define NQ %(nq)d
#define KT %(kt)d
#define INVLNR %(invlnr).9ff
extern "C" __global__ void vna(const int npp, const double* __restrict__ P3, const double* __restrict__ pexp,
    const int* __restrict__ pid, const int* __restrict__ lev, const int* __restrict__ home,
    const double* __restrict__ lim, const float* __restrict__ rcut, const int nlev, const int ne,
    const int* __restrict__ nbs, const int* __restrict__ nba, const double* __restrict__ nbd,
    const double* __restrict__ xyz, const int* __restrict__ el,
    const double* __restrict__ zeff, const double* __restrict__ cc, const double* __restrict__ qq,
    const int* __restrict__ nk, const int kmax, const double* __restrict__ boys,
    const int* __restrict__ noff, const int* __restrict__ ncnt, const double* __restrict__ xmin,
    const double* __restrict__ xnode, const double* __restrict__ stab, const int ntot,
    const double* __restrict__ D, double* __restrict__ Gout, double* __restrict__ gP, double* __restrict__ gC) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= npp) return;
  const double px = P3[3 * i], py = P3[3 * i + 1], pz = P3[3 * i + 2], p = pexp[i], reach = lim[i];
  const int h = home[i], q = pid[i];
  const int rb = q * ne * nlev + lev[i];
  const int toff = noff[q], nn = ncnt[q];
  const double xm = xmin[q], ixm = 1.0 / xm;
  double acc[NT];
#pragma unroll
  for (int k = 0; k < NT; ++k) acc[k] = 0.0;
#if FORCE
  double d[NT];
#pragma unroll
  for (int k = 0; k < NT; ++k) d[k] = D[(long)i * NT + k];
  double gx = 0.0, gy = 0.0, gz = 0.0;
#endif
  const int end = nbs[h + 1];
  for (int j = nbs[h]; j < end; ++j) {
    if (nbd[j] > reach) break;
    const int c = nba[j];
    const int e = el[c];
    const double X = px - xyz[3 * c], Y = py - xyz[3 * c + 1], Z = pz - xyz[3 * c + 2];
    const double R2 = X * X + Y * Y + Z * Z;
    const double rc = (double)rcut[rb + e * nlev];
    if (R2 >= rc * rc) continue;
    double S[LM + 1];
#if DIRECT
    summed(p, R2, zeff[e], cc + e * kmax, qq + e * kmax, nk[e], boys, S);
#else
    int g = 0;
    if (R2 >= xm) g = 1 + __float2int_rn(__logf((float)(R2 * ixm)) * INVLNR);
    if (g >= nn) continue;
    const double hd = 0.5 * (R2 - xnode[toff + g]);
    const double* row = stab + ((long)e * ntot + toff + g) * NQ;
    double cf[KT];
    cf[0] = 1.0;
#pragma unroll
    for (int k = 1; k < KT; ++k) cf[k] = cf[k - 1] * hd * (1.0 / k);
#pragma unroll
    for (int n = 0; n <= LM; ++n) {
      double s = 0.0;
#pragma unroll
      for (int k = KT - 1; k >= 0; --k) s += row[n + k] * cf[k];
      S[n] = s;
    }
#if COUNT
    atomicAdd(counter, 1ULL);
#endif
#endif
%(hermite)s
%(accumulate)s
  }
#pragma unroll
  for (int k = 0; k < NT; ++k) Gout[(long)i * NT + k] = acc[k];
#if FORCE
  gP[3 * i] = gx; gP[3 * i + 1] = gy; gP[3 * i + 2] = gz;
#endif
}
"""


def _hermite_lines(lm):
    lines = []
    for n in range(lm, -1, -1):
        for (t, u, v) in _tuv(lm - n):
            if t == u == v == 0:
                expr = f"S[{n}]"
            elif t > 0:
                expr = f"X * r{n + 1}_{t - 1}_{u}_{v}" + (f" + {t - 1}.0 * r{n + 1}_{t - 2}_{u}_{v}" if t > 1 else "")
            elif u > 0:
                expr = f"Y * r{n + 1}_{t}_{u - 1}_{v}" + (f" + {u - 1}.0 * r{n + 1}_{t}_{u - 2}_{v}" if u > 1 else "")
            else:
                expr = f"Z * r{n + 1}_{t}_{u}_{v - 1}" + (f" + {v - 1}.0 * r{n + 1}_{t}_{u}_{v - 2}" if v > 1 else "")
            lines.append(f"    const double r{n}_{t}_{u}_{v} = {expr};")
    return "\n".join(lines)


def _accumulate_lines(L, force):
    lines = []
    if force:
        lines.append("    double cx = 0.0, cy = 0.0, cz = 0.0;")
    for k, (t, u, v) in enumerate(_tuv(L)):
        lines.append(f"    acc[{k}] += r0_{t}_{u}_{v};")
        if force:
            lines.append(f"    cx += d[{k}] * r0_{t + 1}_{u}_{v}; cy += d[{k}] * r0_{t}_{u + 1}_{v};"
                         f" cz += d[{k}] * r0_{t}_{u}_{v + 1};")
    if force:
        lines.append("    gx += cx; gy += cy; gz += cz;")
        lines.append("    atomicAdd(gC + 3 * c, -cx); atomicAdd(gC + 3 * c + 1, -cy); atomicAdd(gC + 3 * c + 2, -cz);")
    return "\n".join(lines)


_KERNELS, _MODULES = {}, {}


def _kernel(kind, L=0, force=False, direct=False, nq=_NQ):
    key = (kind, L, force, direct, nq)
    if key not in _KERNELS:
        import cupy
        device = _DEVICE % dict(tsw=_T_SWITCH, tbrk=_T_BREAK, nm=_BOYS_ORDERS)
        if kind == "sn":
            source = f"#define LM {L}\n" + device + _SN_KERNEL
            name = "sn_eval"
        else:
            lm = L + 1 if force else L
            source = (f"#define LM {lm}\n#define NT {len(_tuv(L))}\n#define FORCE {int(force)}\n"
                      f"#define DIRECT {int(direct)}\n" + device
                      + _VNA_KERNEL % dict(hermite=_hermite_lines(lm), accumulate=_accumulate_lines(L, force),
                                           nq=nq, kt=_TAYLOR, invlnr=1.0 / math.log(_RATIO)))
            name = "vna"
        if _COUNT:
            source = "#define COUNT 1\n" + source
        module = cupy.RawModule(code=source, options=("-std=c++17",))
        _KERNELS[key] = module.get_function(name)
        _MODULES[key] = module
    return _KERNELS[key]


def kernel_counters(reset=True):
    """Counters of a QM9_LOCAL_1E_COUNT=1 build: [pair x source evaluations, erfc terms, Boys-form evaluations]."""
    import cupy
    total = np.zeros(4, dtype=np.uint64)
    for module in _MODULES.values():
        arr = cupy.ndarray((4,), dtype=cupy.uint64, memptr=module.get_global("counter"))
        total += cupy.asnumpy(arr)
        if reset:
            arr[...] = 0
    return total


def _launch(kernel, n, args, block=128):
    import cupy
    if n == 0:
        return
    kernel(((n + block - 1) // block,), (block,), tuple(
        cupy.asarray(a.contiguous()) if torch.is_tensor(a) else a for a in args))


# ----------------------------------------------------------------------------- neighbour search
def neighbor_pairs(x, cutoff):
    """Pairs i < j with |x_i - x_j| < cutoff via a uniform cell list (linear at fixed density)."""
    n, dev = x.shape[0], x.device
    lo = x.min(0).values
    cell = torch.floor((x - lo) / cutoff).long()
    dims = cell.max(0).values + 1
    key = (cell[:, 0] * dims[1] + cell[:, 1]) * dims[2] + cell[:, 2]
    order = torch.argsort(key)
    skey = key[order]
    offs = torch.stack(torch.meshgrid(*(torch.arange(-1, 2, device=dev),) * 3, indexing="ij"), -1).view(-1, 3)
    nc = cell[:, None, :] + offs[None]                                   # [n, 27, 3]
    valid = ((nc >= 0) & (nc < dims)).all(-1)
    nkey = ((nc[..., 0] * dims[1] + nc[..., 1]) * dims[2] + nc[..., 2]).reshape(-1)
    start = torch.searchsorted(skey, nkey)
    cnt = torch.where(valid.reshape(-1), torch.searchsorted(skey, nkey, right=True) - start, 0)
    total = int(cnt.sum())
    i = torch.repeat_interleave(torch.arange(n, device=dev).repeat_interleave(27), cnt, output_size=total)
    off = torch.arange(total, device=dev) - torch.repeat_interleave(cnt.cumsum(0) - cnt, cnt, output_size=total)
    j = order[torch.repeat_interleave(start, cnt, output_size=total) + off]
    keep = i < j
    i, j = i[keep], j[keep]
    r = (x[i] - x[j]).norm(dim=-1)
    keep = r < cutoff
    return i[keep], j[keep], r[keep]


# ----------------------------------------------------------------------------- MD integrals (torch)
_E_COMPILED = {}


def _e_coefficients_fn(device):
    """_e_coefficients compiled per (imax, jmax) into fused kernels (MLES_E_COMPILE=1, default, CUDA): the recursion
    is ~5 elementwise launches per step and as many in its backward (the force pass differentiates it), ~40-80 per
    angular class and pass.  dynamic=True: one graph per class for any number of primitive pairs."""
    if os.environ.get("MLES_E_COMPILE", "1") != "1" or torch.device(device).type != "cuda":
        return _e_coefficients
    if "fn" not in _E_COMPILED:
        # (imax, jmax) variants: ~12 for s-d shells, more with f.  The raised recompile limit applies to this
        # function's calls only (dynamo reads it at each cache miss): the process-wide default (8) stays for every
        # other compiled function, which then falls back to eager after 8 variants instead of compiling per new
        # composition of an evaluation stream
        limit = int(os.environ.get("MLES_RECOMPILE_LIMIT", "64") or 0)
        config = torch._dynamo.config
        names = {name: limit for name in ("recompile_limit", "cache_size_limit")
                 if limit > 0 and hasattr(config, name) and getattr(config, name) < limit}
        from model.grids.becke import persistent_compile_cache
        persistent_compile_cache()
        compiled = torch.compile(_e_coefficients, dynamic=True)
        import torch.fx.experimental._config as fx_config      # duck shaping off (model.grids.becke)

        def compiled_with_limit(*args):          # plain attribute toggles: ~2 us per call (config.patch ~11 us)
            saved = [(name, getattr(config, name)) for name in names]
            previous = fx_config.use_duck_shape
            for name in names:
                setattr(config, name, limit)
            fx_config.use_duck_shape = False
            try:
                return compiled(*args)
            finally:
                for name, value in saved:
                    setattr(config, name, value)
                fx_config.use_duck_shape = previous
        _E_COMPILED["fn"] = compiled_with_limit
    return _E_COMPILED["fn"]


def _overlap_kinetic_terms(flat, a, b, p, s_idx, jm2, jp2, jj, ii, im1, ip1, ip: bool):
    """_Class.overlap_kinetic's algebra on stacked [3, ncomp] index tensors (the compiled form)."""
    root = torch.sqrt(math.pi / p)[:, None]
    bb = b[:, None]
    sd, kd, dd = [], [], []
    for d in range(3):
        s0 = flat.index_select(1, s_idx[d]) * root
        j = jj[d]
        k = -0.5 * (j * (j - 1) * flat.index_select(1, jm2[d]) * root
                    - 2.0 * bb * (2 * j + 1) * s0 + 4.0 * bb * bb * flat.index_select(1, jp2[d]) * root)
        sd.append(s0)
        kd.append(k)
        if ip:
            i = ii[d]
            dd.append((i * flat.index_select(1, im1[d]) - 2.0 * a[:, None] * flat.index_select(1, ip1[d])) * root)
    sx, sy, sz = sd
    kx, ky, kz = kd
    out = (sx * sy * sz, kx * sy * sz + sx * ky * sz + sx * sy * kz)
    if ip:
        out = out + (torch.stack([dd[0] * sy * sz, sx * dd[1] * sz, sx * sy * dd[2]]),)
    return out


_OK_COMPILED = {}


def _overlap_kinetic_fn(device):
    """_overlap_kinetic_terms compiled (MLES_OK_COMPILE=1, default, CUDA): S, T and <grad a|b> of one angular class
    batch in one fused kernel (and its backward in the force pass) instead of ~100 gathers and elementwise products;
    dynamic=True: one graph per (ip, grad) mode for every class and pair count.  None: the eager method body."""
    if os.environ.get("MLES_OK_COMPILE", "1") != "1" or torch.device(device).type != "cuda":
        return None
    if "fn" not in _OK_COMPILED:
        limit = int(os.environ.get("MLES_RECOMPILE_LIMIT", "64") or 0)
        config = torch._dynamo.config
        names = {name: limit for name in ("recompile_limit", "cache_size_limit")
                 if limit > 0 and hasattr(config, name) and getattr(config, name) < limit}
        from model.grids.becke import persistent_compile_cache
        persistent_compile_cache()
        compiled = torch.compile(_overlap_kinetic_terms, dynamic=True)
        import torch.fx.experimental._config as fx_config      # duck shaping off (model.grids.becke)

        def compiled_with_limit(*args):
            saved = [(name, getattr(config, name)) for name in names]
            previous = fx_config.use_duck_shape
            for name in names:
                setattr(config, name, limit)
            fx_config.use_duck_shape = False
            try:
                return compiled(*args)
            finally:
                for name, value in saved:
                    setattr(config, name, value)
                fx_config.use_duck_shape = previous
        _OK_COMPILED["fn"] = compiled_with_limit
    return _OK_COMPILED["fn"]


def _e_coefficients(a, b, xab, imax, jmax):
    """McMurchie-Davidson E^{ij}_t for all three directions: [n, 3, imax+1, jmax+1, imax+jmax+1]
    (E^{ij}_t = 0 for t > i + j)."""
    p = a + b
    tm = imax + jmax + 1
    tvec = torch.arange(1, tm + 1, device=a.device, dtype=a.dtype)
    xpa = (-(b / p)[:, None] * xab)[..., None]
    xpb = ((a / p)[:, None] * xab)[..., None, None]
    e00 = torch.exp(-(a * b / p)[:, None] * xab * xab)
    pad = torch.nn.functional.pad

    def step(prev, x, half):   # E^{+1}_t = E_{t-1}/(2p) + X E_t + (t+1) E_{t+1}
        return half * pad(prev[..., :-1], (1, 0)) + x * prev + pad(prev[..., 1:], (0, 1)) * tvec

    rows = [pad(e00[..., None], (0, tm - 1))]
    half = (0.5 / p)[:, None, None]
    for _ in range(imax):
        rows.append(step(rows[-1], xpa, half))
    cols = [torch.stack(rows, 2)]
    half = half[..., None]
    for _ in range(jmax):
        cols.append(step(cols[-1], xpb, half))
    return torch.stack(cols, 3)


class _Class:
    """Static index data and primitive integral algebra of one angular class (la, lb).

    All per-pair gathers are flat ``index_select`` (backward = index_add); the Hermite product
    H[n, c, k] = E^x_t E^y_u E^z_v is formed in the kernel's tuv order k, so no tuv cubes and no
    batched tiny GEMMs; Cartesian <-> spherical is one GEMM with kron(c2s_a, c2s_b).
    """

    def __init__(self, la, lb, device):
        from pyscf import gto
        self.la, self.lb, self.L = la, lb, la + lb
        self.comps = [(x, y) for x in _cart(la) for y in _cart(lb)]
        self.ncomp = len(self.comps)
        self.nca, self.ncb = len(_cart(la)), len(_cart(lb))
        self.tuv = _tuv(self.L)
        kron = np.kron(np.asarray(gto.cart2sph(la), dtype=np.float64), np.asarray(gto.cart2sph(lb), dtype=np.float64))
        self.kron = torch.as_tensor(np.ascontiguousarray(kron), device=device)          # [nca*ncb, nsa*nsb]
        self.nsa, self.nsb = 2 * la + 1, 2 * lb + 1
        self.device = device
        self._index = {}

    def _flat(self, I, J, Tm):
        """Flat index tensors into E[n, 3, I, J, Tm] for one (imax, jmax)."""
        key = (I, J, Tm)
        if key not in self._index:
            dev, nij = self.device, I * J * Tm
            idx = {}
            for d in range(3):
                ij = [(a[d] * J + b[d]) for a, b in self.comps]
                idx[("s", d)] = torch.as_tensor([d * nij + v * Tm for v in ij], device=dev)
                # kinetic: j-2, j, j+2 of the ket; ip: i-1, i+1 of the bra (clamped; masked by coefficients)
                idx[("jm2", d)] = torch.as_tensor([d * nij + (a[d] * J + max(b[d] - 2, 0)) * Tm for a, b in self.comps],
                                                  device=dev)
                idx[("jp2", d)] = torch.as_tensor([d * nij + (a[d] * J + b[d] + 2) * Tm for a, b in self.comps], device=dev)
                if I >= self.la + 2:
                    idx[("ip1", d)] = torch.as_tensor([d * nij + ((a[d] + 1) * J + b[d]) * Tm for a, b in self.comps],
                                                      device=dev)
                    idx[("im1", d)] = torch.as_tensor([d * nij + (max(a[d] - 1, 0) * J + b[d]) * Tm for a, b in self.comps],
                                                      device=dev)
                    # kinetic at bra powers i +- 1 (analytic dT/dA of OverlapKineticClass)
                    for name, di in (("ip1", 1), ("im1", -1)):
                        idx[("jm2_" + name, d)] = torch.as_tensor(
                            [d * nij + (max(a[d] + di, 0) * J + max(b[d] - 2, 0)) * Tm for a, b in self.comps], device=dev)
                        idx[("jp2_" + name, d)] = torch.as_tensor(
                            [d * nij + (max(a[d] + di, 0) * J + b[d] + 2) * Tm for a, b in self.comps], device=dev)
                tt = [(t, u, v)[d] for (t, u, v) in self.tuv]
                idx[("h", d)] = torch.as_tensor([d * nij + v * Tm + t for v in ij for t in tt], device=dev)
            dt = torch.float64
            idx["jj"] = torch.as_tensor([[b[d] for _, b in self.comps] for d in range(3)], device=dev, dtype=dt)
            idx["ii"] = torch.as_tensor([[a[d] for a, _ in self.comps] for d in range(3)], device=dev, dtype=dt)
            self._index[key] = idx
        return self._index[key]

    def overlap_kinetic(self, E, a, b, p, *, ip=False):
        """Primitive Cartesian S and T (and <grad a|b>) as [n, ncomp]; E needs i <= la (+1), j <= lb + 2."""
        n, _, I, J, Tm = E.shape
        idx = self._flat(I, J, Tm)
        compiled = _overlap_kinetic_fn(E.device)
        if compiled is not None:
            # one fused kernel per pass instead of ~100 gathers and products (MLES_OK_COMPILE)
            stacked = idx.get("stacked")
            if stacked is None:
                keys = ("s", "jm2", "jp2") + (("im1", "ip1") if ("ip1", 0) in idx else ())
                stacked = idx["stacked"] = {k: torch.stack([idx[(k, d)] for d in range(3)]) for k in keys}
            terms = compiled(E.reshape(n, -1), a, b, p, stacked["s"], stacked["jm2"], stacked["jp2"], idx["jj"],
                             idx["ii"], stacked.get("im1", stacked["s"]), stacked.get("ip1", stacked["s"]), ip)
            out = dict(S=terms[0], T=terms[1])
            if ip:
                out["ip"] = terms[2]
            return out
        flat = E.reshape(n, -1)
        root = torch.sqrt(math.pi / p)[:, None]
        bb = b[:, None]
        sd, kd, dd = [], [], []
        for d in range(3):
            s0 = flat.index_select(1, idx[("s", d)]) * root
            jj = idx["jj"][d]
            k = -0.5 * (jj * (jj - 1) * flat.index_select(1, idx[("jm2", d)]) * root
                        - 2.0 * bb * (2 * jj + 1) * s0 + 4.0 * bb * bb * flat.index_select(1, idx[("jp2", d)]) * root)
            sd.append(s0); kd.append(k)
            if ip:   # d/dx x^i e^{-a x^2} = i x^{i-1} - 2a x^{i+1}
                ii = idx["ii"][d]
                dd.append((ii * flat.index_select(1, idx[("im1", d)]) - 2.0 * a[:, None] * flat.index_select(
                    1, idx[("ip1", d)])) * root)
        sx, sy, sz = sd
        kx, ky, kz = kd
        out = dict(S=sx * sy * sz, T=kx * sy * sz + sx * ky * sz + sx * sy * kz)
        if ip:
            out["ip"] = torch.stack([dd[0] * sy * sz, sx * dd[1] * sz, sx * sy * dd[2]])
        return out

    def hermite(self, E):
        """H[n, ncomp, NT] = E^x_t E^y_u E^z_v in the kernel's tuv order."""
        n, _, I, J, Tm = E.shape
        idx = self._flat(I, J, Tm)
        flat = E.reshape(n, -1)
        nt = len(self.tuv)
        g = [flat.index_select(1, idx[("h", d)]).reshape(n, self.ncomp, nt) for d in range(3)]
        return g[0] * g[1] * g[2]

    @staticmethod
    def potential(H, G, p):
        """(2 pi / p) sum_k H[n, c, k] G[n, k] -> [n, ncomp]."""
        return torch.einsum("nck,nk->nc", H, G) * (2 * math.pi / p)[:, None]

    @staticmethod
    def hermite_density(H, weight, p):
        """D[n, k] = (2 pi / p) sum_c w[n, c] H[n, c, k] (kernel tuv order)."""
        return torch.einsum("nck,nc->nk", H, weight) * (2 * math.pi / p)[:, None]

    def to_spherical(self, cart):
        """[..., nca*ncb] Cartesian -> [..., 2la+1, 2lb+1]."""
        return (cart @ self.kron).reshape(*cart.shape[:-1], self.nsa, self.nsb)

    def to_cartesian(self, sph):
        """Spherical block of an AO weight matrix -> its Cartesian contraction weight [n, nca*ncb]."""
        return sph.reshape(sph.shape[0], -1) @ self.kron.T


def _overlap_kinetic_derivative_terms(flat, a, b, p, s_idx, jm2, jp2, ip1, im1, jm2p, jp2p, jm2m, jp2m, jj, ii):
    """Cartesian S, T [n, ncomp] and their bra-centre derivatives dS/dA, dT/dA [n, 3, ncomp] of one angular class from
    the flat McMurchie-Davidson E coefficients (t = 0 entries: the 1D overlaps up to sqrt(pi / p))."""
    root = torch.sqrt(math.pi / p)[:, None]
    aa = 2.0 * a[:, None]
    bb = b[:, None]

    def kin(j, m2, s0, p2):
        return -0.5 * (j * (j - 1) * m2 - 2.0 * bb * (2 * j + 1) * s0 + 4.0 * bb * bb * p2)
    s, k, ds, dk = [], [], [], []
    for d in range(3):
        j, i = jj[d], ii[d]
        s0 = flat.index_select(1, s_idx[d]) * root
        sp = flat.index_select(1, ip1[d]) * root
        sm = flat.index_select(1, im1[d]) * root
        k0 = kin(j, flat.index_select(1, jm2[d]) * root, s0, flat.index_select(1, jp2[d]) * root)
        kp = kin(j, flat.index_select(1, jm2p[d]) * root, sp, flat.index_select(1, jp2p[d]) * root)
        km = kin(j, flat.index_select(1, jm2m[d]) * root, sm, flat.index_select(1, jp2m[d]) * root)
        s.append(s0)
        k.append(k0)
        ds.append(aa * sp - i * sm)
        dk.append(aa * kp - i * km)
    sx, sy, sz = s
    kx, ky, kz = k
    S = sx * sy * sz
    T = kx * sy * sz + sx * ky * sz + sx * sy * kz
    dS = torch.stack([ds[0] * sy * sz, sx * ds[1] * sz, sx * sy * ds[2]], 1)
    dT = torch.stack([dk[0] * sy * sz + ds[0] * (ky * sz + sy * kz),
                      dk[1] * sx * sz + ds[1] * (kx * sz + sx * kz),
                      dk[2] * sx * sy + ds[2] * (kx * sy + sx * ky)], 1)
    return S, T, dS, dT


_OKD_COMPILED = {}


def _overlap_kinetic_derivative_fn(device):
    """_overlap_kinetic_derivative_terms compiled as the molecular runtime's S / T kernel (MLES_OK_COMPILE)."""
    if os.environ.get("MLES_OK_COMPILE", "1") != "1" or torch.device(device).type != "cuda":
        return _overlap_kinetic_derivative_terms
    if "fn" not in _OKD_COMPILED:
        from model.grids.becke import persistent_compile_cache
        persistent_compile_cache()
        _OKD_COMPILED["fn"] = torch.compile(_overlap_kinetic_derivative_terms, dynamic=True)
    return _OKD_COMPILED["fn"]


class OverlapKineticClass:
    """The one Gaussian S / T kernel of the molecular (M1 / M3, this module) and periodic (M2,
    scripts/periodic_one_electron.py) one-electron terms: Cartesian S, T and (``derivative``) their bra-centre
    derivatives dS/dA, dT/dA [n, 3, ncomp] of one angular class (la, lb) per primitive pair from the McMurchie-Davidson
    E coefficients (_e_coefficients_fn, compiled on CUDA) and the overlap / kinetic algebra of _Class.  Interface of
    periodic_one_electron._OverlapClass (``I``, ``J`` size the caller's chunks; ``kron`` Cartesian -> spherical)."""

    def __init__(self, la, lb, device):
        self.cls = _Class(la, lb, device)
        self.la, self.lb = la, lb
        self.kron, self.nsa, self.nsb = self.cls.kron, self.cls.nsa, self.cls.nsb
        tm = la + lb + 4                                    # E's t extent per primitive pair (memory sizing)
        self.I, self.J = la + 2, (lb + 3) * tm

    def terms(self, a, b, x, *, derivative):
        la, lb = self.la, self.lb
        p = a + b
        E = _e_coefficients_fn(a.device)(a, b, x, la + 1 if derivative else la, lb + 2)
        if not derivative:
            out = self.cls.overlap_kinetic(E, a, b, p)
            return out["S"], out["T"]
        n, _, I, J, Tm = E.shape
        idx = self.cls._flat(I, J, Tm)
        st = idx.get("stacked_d")
        if st is None:
            keys = ("s", "jm2", "jp2", "ip1", "im1", "jm2_ip1", "jp2_ip1", "jm2_im1", "jp2_im1")
            st = idx["stacked_d"] = [torch.stack([idx[(k, d)] for d in range(3)]) for k in keys]
        return _overlap_kinetic_derivative_fn(a.device)(E.reshape(n, -1), a, b, p, *st, idx["jj"], idx["ii"])


# ----------------------------------------------------------------------------- block-sparse matrices
def _cat_free(parts):
    """torch.cat of a list of same-dtype tensors that releases each part as it is copied (peak ~1x output)."""
    total = sum(p.shape[0] for p in parts)
    out = parts[0].new_empty((total,) + tuple(parts[0].shape[1:]))
    start = 0
    while parts:
        p = parts.pop(0)
        out[start:start + p.shape[0]] = p
        start += p.shape[0]
        del p
    return out


class ShellPairMatrix:
    """Symmetric AO matrix as unique shell-pair blocks (one block per unordered shell pair)."""

    def __init__(self, nao, device):
        self.nao, self.device = nao, device
        self.blocks = {}   # (la, lb) -> (row AO offsets, col AO offsets, values [n, 2la+1, 2lb+1])

    def add(self, key, rows, cols, values):
        self.blocks.setdefault(key, []).append((rows, cols, values))

    def finalize(self):
        out = {}
        for k in list(self.blocks):
            v = self.blocks.pop(k)
            fields = [list(x) for x in zip(*v)]
            del v
            out[k] = tuple(_cat_free(fields[i]) for i in range(3))
        self.blocks = out
        return self

    def nnz(self):
        return sum(int(v[2].numel()) for v in self.blocks.values())

    def scale_add(self, other, alpha):
        """self + alpha * other on the same structure."""
        out = ShellPairMatrix(self.nao, self.device)
        out.blocks = {k: (r, c, v + alpha * other.blocks[k][2]) for k, (r, c, v) in self.blocks.items()}
        return out

    def to_dense(self, dtype=torch.float64):
        out = torch.zeros(self.nao, self.nao, dtype=dtype, device=self.device)
        for (la, lb), (rows, cols, vals) in self.blocks.items():
            r = (rows[:, None, None] + torch.arange(2 * la + 1, device=self.device)[None, :, None]).expand_as(vals)
            c = (cols[:, None, None] + torch.arange(2 * lb + 1, device=self.device)[None, None, :]).expand_as(vals)
            out[r, c] = vals.to(dtype)
            out[c, r] = vals.to(dtype)
        return out


class _BlockReader:
    """Spherical shell-pair blocks of a weight matrix in batch order (dense tensor or aligned ShellPairMatrix)."""

    def __init__(self, mat, device):
        self.mat, self.offset = mat, {}
        if torch.is_tensor(mat):
            self.mat = mat.to(device, torch.float64)

    def take(self, key, r, c, n_sp):
        if torch.is_tensor(self.mat):
            return self.mat[r, c]
        start = self.offset.get(key, 0)
        self.offset[key] = start + n_sp
        return self.mat.blocks[key][2][start:start + n_sp]


class _LiveOverlapFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, positions, value, live):
        ctx.live = live
        ctx.batched = positions.dim() == 3
        return value

    @staticmethod
    def backward(ctx, grad):
        g = grad[0] if grad.dim() == 3 else grad
        gpos = ctx.live.tangent(g if g.dim() == 2 else None, values=g if g.dim() == 1 else None)
        if ctx.batched:
            gpos = gpos[None]
        return gpos.to(grad.dtype), None, None


class LocalOverlap:
    """Block-sparse first-order live overlap: S0 plus its position tangent from <grad mu|nu>.

    Stores the unique off-atom shell-pair blocks (an atom's own block is rigid), per angular class:
    row/col AO offsets, row/col atoms, S block and ip block [n, 3, 2la+1, 2lb+1] with
    ip = <d/dr mu_row | nu_col> (int1e_ipovlp), so dS/dR_row = -ip and dS/dR_col = +ip.
    Memory is linear in the number of atoms (blocks above the overlap screening tolerance).
    """

    def __init__(self, nao, natm, blocks, chunk=1 << 21):
        self.nao, self.natm, self.blocks, self.chunk = nao, natm, blocks, chunk
        self.device = next(iter(blocks.values()))[4].device if blocks else torch.device("cuda")

    def nnz(self):
        return sum(int(v[4].numel()) for v in self.blocks.values())

    def _pieces(self):
        for (la, lb), (rows, cols, ar, ac, sv, ip) in self.blocks.items():
            na, nb = 2 * la + 1, 2 * lb + 1
            step = max(1, self.chunk // (na * nb))
            ra = torch.arange(na, device=rows.device)[None, :, None]
            cb = torch.arange(nb, device=rows.device)[None, None, :]
            for k in range(0, rows.numel(), step):
                sl = slice(k, k + step)
                r = (rows[sl].long()[:, None, None] + ra).expand(-1, na, nb)
                c = (cols[sl].long()[:, None, None] + cb).expand(-1, na, nb)
                yield (la, lb), sl, r, c, ar[sl].long(), ac[sl].long(), sv[sl], ip[sl]

    def tangent(self, dense=None, values=None):
        """dL/dR for dL/dS given densely (nao x nao) or as flat off-atom block values (``flat_values`` order)."""
        gpos = torch.zeros(self.natm, 3, dtype=torch.float64, device=self.device)
        offset = 0
        for _, _, r, c, ar, ac, sv, ip in self._pieces():
            if dense is not None:
                w = (dense[r, c] + dense[c, r]).to(ip.dtype)
            else:
                w = values[offset:offset + sv.numel()].view_as(sv).to(ip.dtype)
                offset += sv.numel()
            contrib = torch.einsum("nab,nxab->nx", w, ip)
            gpos.index_add_(0, ac, contrib)
            gpos.index_add_(0, ar, -contrib)
        return gpos

    def overlap_of_positions(self, positions_bohr, S0, *_unused):
        """Drop-in for model.integrals.one_electron.overlap_of_positions(positions, S0, ip_s, owner, natm):
        returns the dense S0 (with or without a leading batch axis of one) carrying the exact first-order
        position tangent, from the block-sparse ip instead of a dense (3, nao, nao) ip_s."""
        return _LiveOverlapFn.apply(positions_bohr, S0, self)

    def flat_values(self):
        return torch.cat([v[4].reshape(-1) for v in self.blocks.values()])

    def values_of_positions(self, positions_bohr):
        """Differentiable flat values of the off-atom S blocks (class order, then block, row, col)."""
        return _LiveOverlapFn.apply(positions_bohr, self.flat_values(), self)

    def pulay(self, weight):
        """-2 sum_{mu on A} <grad mu|nu> W_{mu nu} (Ha/bohr) = d/dR Tr(W S) from the block-sparse ip."""
        return self.tangent(weight.to(self.device, torch.float64))

    def dense_ip(self):
        """Dense (3, nao, nao) off-atom int1e_ipovlp (transitional only: O(N^2) memory)."""
        out = torch.zeros(3, self.nao, self.nao, dtype=torch.float64, device=self.device)
        for _, _, r, c, _, _, _, ip in self._pieces():
            out[:, r, c] = ip.permute(1, 0, 2, 3).to(out.dtype)
            out[:, c, r] = -ip.permute(1, 0, 2, 3).to(out.dtype)
        return out


# ----------------------------------------------------------------------------- geometry-independent tables
def _source_fingerprint(sources, elements, relative_step):
    h = hashlib.sha1(repr(relative_step).encode())
    for z in elements:
        s = sources[z]
        for arr in (s.exponents, s.radial_powers, s.coefficients):
            h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
    return h.hexdigest()


class ElementTables:
    """Everything that depends only on the element set, basis, J0 sources and tolerances."""

    def __init__(self, mol, sources, elements, *, relative_step, tol_s, tol_v, tol_x, device):
        from pyscf import gto
        dev, f64 = device, torch.float64
        self.device, self.elements = device, elements
        self.tol_s, self.tol_v, self.tol_x = tol_s, tol_v, tol_x
        charges = mol.atom_charges()
        bas_atom = mol._bas[:, gto.ATOM_OF]
        shell_off = np.searchsorted(bas_atom, np.arange(mol.natm))
        self.basis = {}
        for z in elements:
            atom = int(np.where(charges == z)[0][0])
            shells = []
            for i in range(shell_off[atom], shell_off[atom] + int((bas_atom == atom).sum())):
                if mol.bas_nctr(i) != 1:
                    raise NotImplementedError("general contractions")
                shells.append((mol.bas_angular(i), mol.bas_exp(i).copy(), mol._libcint_ctr_coeff(i)[:, 0].copy()))
            self.basis[z] = shells
        # highest shell l of the element set: the Hermite level of the force kernels is 2 lmax + 1 (d-d force 5,
        # f-f force 7 for def2-TZVP), never below _LMAX so def2-SVPD tables and screening are unchanged
        self.lmax = max(l for shells in self.basis.values() for l, _, _ in shells)
        self.lm_h = max(_LMAX, 2 * self.lmax + 1)
        self.nq = self.lm_h + _TAYLOR
        # J0 Gaussian charges, exactly as molecular_charges() builds them for the dense reference
        self.sources = sources
        charged = {z: sources[z].gaussian_charges(relative_step) for z in elements}
        kmax = max(len(a) for a, _ in charged.values())
        cc = np.full((len(elements), kmax), 1.0)
        qq = np.zeros((len(elements), kmax))
        nk = np.zeros(len(elements), dtype=np.int32)
        self.charge_residual = {}
        for k, z in enumerate(elements):
            a, q = charged[z]
            if np.any(np.diff(a) < 0):
                raise ValueError("source exponents must be ascending")
            cc[k, :len(a)], qq[k, :len(a)], nk[k] = a, q, len(a)
            self.charge_residual[z] = float(q.sum() - z)
            if abs(q.sum() - z) > 1e-10:
                raise ValueError(f"J0 source charge of Z={z} is {q.sum()!r}: not a neutral atom")
        self.kmax = kmax
        self.src_c = torch.as_tensor(cc, device=dev, dtype=f64)
        self.src_q = torch.as_tensor(qq, device=dev, dtype=f64)
        self.src_n = torch.as_tensor(nk, device=dev, dtype=torch.int32)
        self.zeff = torch.as_tensor(elements, device=dev, dtype=f64)
        self.boys = torch.as_tensor(_boys_table(), device=dev)
        timings = {}
        tick = time.perf_counter()
        self._templates()
        self._envelopes()
        _timing_sync(); timings["envelopes_ms"] = 1000 * (time.perf_counter() - tick)
        tick = time.perf_counter()
        self._source_tables()
        _timing_sync(); timings["source_tables_ms"] = 1000 * (time.perf_counter() - tick)
        self._template_ranges()
        self._pair_term_tables()
        self.timings = timings
        self.classes = {(la, lb): _Class(la, lb, dev) for la in range(self.lmax + 1) for lb in range(self.lmax + 1)}

    def _templates(self):
        rows = []   # (ea, eb, same, i_loc, j_loc, la, lb, a, b, ca, cb)
        for ea, za in enumerate(self.elements):
            for eb, zb in enumerate(self.elements):
                for same in ((False, True) if ea == eb else (False,)):
                    for i, (la, ea_, ca_) in enumerate(self.basis[za]):
                        for j, (lb, eb_, cb_) in enumerate(self.basis[zb]):
                            if same and j < i:
                                continue
                            for a, ca in zip(ea_, ca_):
                                for b, cb in zip(eb_, cb_):
                                    rows.append((ea, eb, int(same), i, j, la, lb, a, b, ca, cb))
        t = np.asarray(rows, dtype=np.float64)
        dev = self.device
        self.t_group = torch.as_tensor((t[:, 0] * len(self.elements) + t[:, 1]) * 2 + t[:, 2], device=dev).long()
        self.t_i, self.t_j = (torch.as_tensor(t[:, k], device=dev).long() for k in (3, 4))
        self.t_la, self.t_lb = (torch.as_tensor(t[:, k], device=dev).long() for k in (5, 6))
        self.t_a, self.t_b, self.t_ca, self.t_cb = (torch.as_tensor(t[:, k], device=dev) for k in (7, 8, 9, 10))
        self.p_values, pid = np.unique(t[:, 7] + t[:, 8], return_inverse=True)
        self.t_pid = torch.as_tensor(pid, device=dev).long()

    def sn(self, p, el, r2, lm=None):
        """Direct term sums S_0..S_lm of the source atoms of element index el at x = r2 (lm: the Hermite level)."""
        lm = self.lm_h if lm is None else lm
        n = p.numel()
        out = torch.empty(n, lm + 1, dtype=torch.float64, device=self.device)
        _launch(_kernel("sn", lm), n, (np.int32(n), p.double(), el.int(), r2.double(), self.zeff, self.src_c,
                                       self.src_q, self.src_n, np.int32(self.kmax), self.boys, out))
        return out

    def _envelopes(self):
        """rcut[pid, element, level]: radius beyond which max_n |S_n| (1+R)^n < 10^level (running max)."""
        dev = self.device
        ne, npid = len(self.elements), len(self.p_values)
        radii = torch.arange(0.0, _ENV_RMAX + 1e-9, _ENV_STEP, device=dev, dtype=torch.float64)
        nr = radii.numel()
        p = torch.as_tensor(self.p_values, device=dev)
        levels = _LEVEL0 + _LEVEL_STEP * torch.arange(_NLEVEL, device=dev, dtype=torch.float64)
        rcut = torch.empty(npid, ne, _NLEVEL, dtype=torch.float32, device=dev)
        env_max = torch.zeros(npid, dtype=torch.float64, device=dev)
        powers = (1.0 + radii)[:, None] ** torch.arange(self.lm_h + 1, device=dev, dtype=torch.float64)[None]
        for e in range(ne):
            pp = p[:, None].expand(npid, nr).reshape(-1)
            r2 = (radii * radii)[None].expand(npid, nr).reshape(-1)
            s = self.sn(pp, torch.full_like(pp, e, dtype=torch.int32), r2).view(npid, nr, self.lm_h + 1)
            env = (s.abs() * powers[None]).amax(-1)
            tail = torch.flip(torch.cummax(torch.flip(env, [1]), 1).values, [1])
            env_max = torch.maximum(env_max, tail[:, 0])
            neg = (-torch.log10(tail.clamp_min(1e-300))).contiguous()
            idx = torch.searchsorted(neg, (-levels)[None].expand(npid, -1).contiguous(), right=True)
            r = torch.where(idx >= nr, torch.full_like(idx, nr - 1), idx).double() * _ENV_STEP + _ENV_STEP
            rcut[:, e, :] = torch.where(idx == 0, torch.zeros_like(r), r).float()
        self.rcut, self.env_max, self.levels = rcut.contiguous(), env_max, levels

    def _source_tables(self):
        """S_0..S_{NQ-1} of every (pid, element) at x = 0 and x = (X0/p) * RATIO^g, g >= 0."""
        dev = self.device
        p = self.p_values
        xmin = _X0 / p
        counts = 1 + np.ceil(np.log(_XMAX / xmin) / math.log(_RATIO)).astype(np.int64) + 1
        offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
        ntot = int(counts.sum())
        pid = np.repeat(np.arange(p.size), counts)
        g = np.arange(ntot) - np.repeat(offsets, counts)
        x = np.where(g == 0, 0.0, xmin[pid] * _RATIO ** (g - 1).astype(np.float64))
        self.node_off = torch.as_tensor(offsets, device=dev, dtype=torch.int32)
        self.node_cnt = torch.as_tensor(counts, device=dev, dtype=torch.int32)
        self.xmin = torch.as_tensor(xmin, device=dev, dtype=torch.float64)
        self.xnode = torch.as_tensor(x, device=dev, dtype=torch.float64)
        self.ntot = ntot
        pp = torch.as_tensor(p[pid], device=dev)
        stab = torch.empty(len(self.elements), ntot, self.nq, dtype=torch.float64, device=dev)
        for e in range(len(self.elements)):
            stab[e] = self.sn(pp, torch.full((ntot,), e, dtype=torch.int32, device=dev), self.xnode, lm=self.nq - 1)
        self.stab = stab

    def bounds(self, tpl, r):
        """Screening magnitudes at atom distance r: overlap/kinetic/ip bound and the potential prefactor M."""
        a, b = self.t_a[tpl], self.t_b[tpl]
        p = a + b
        L = (self.t_la[tpl] + self.t_lb[tpl]).double()
        c = (self.t_ca[tpl] * self.t_cb[tpl]).abs()
        k = torch.exp(-(a * b / p) * r * r)
        bs = c * (math.pi / p) ** 1.5 * k * (1 + r) ** L * (1 + 2 * torch.maximum(a, b) * (1 + r * r))
        m = c * (2 * math.pi / p) * k * (1 + r + 1 / torch.sqrt(p)) ** L
        return bs, m

    def rcut_lookup(self, pid, lev):
        ne = len(self.elements)
        e = torch.arange(ne, device=self.device)
        return self.rcut.view(-1)[((pid[:, None] * ne + e[None]) * _NLEVEL + lev[:, None])]

    def level(self, m):
        lam = math.log10(self.tol_v) - torch.log10(m.clamp_min(1e-300))
        return ((lam - _LEVEL0) / _LEVEL_STEP).floor().clamp(0, _NLEVEL - 1).long()

    def _template_ranges(self):
        dev = self.device
        nt = self.t_a.numel()
        grid = torch.arange(0.0, 70.0, 0.05, device=dev, dtype=torch.float64)
        reach_max, rmax = 0.0, torch.full((nt,), -1.0, dtype=torch.float64, device=dev)
        for s in range(0, nt, 512):
            tpl = torch.arange(s, min(nt, s + 512), device=dev)[:, None].expand(-1, grid.numel()).reshape(-1)
            r = grid[None].expand(min(nt, s + 512) - s, -1).reshape(-1)
            bs, m = self.bounds(tpl, r)
            vkeep = m * self.env_max[self.t_pid[tpl]] > self.tol_v
            keep = ((bs > self.tol_s) | vkeep).view(-1, grid.numel())
            last = torch.where(keep, torch.arange(grid.numel(), device=dev)[None], -1).amax(1)
            rmax[s:s + keep.shape[0]] = torch.where(last >= 0, grid[last.clamp_min(0)] + 0.05, -1.0)
            # source-loop radius: rcut(level(M(R))) + |P - home|, with |P - home| <= R min(a, b)/p
            rc = self.rcut_lookup(self.t_pid[tpl], self.level(m)).amax(-1).double()
            a, b = self.t_a[tpl], self.t_b[tpl]
            reach = torch.where(vkeep, rc + r * torch.minimum(a, b) / (a + b), 0.0)
            reach_max = max(reach_max, float(reach.max()))
        self.t_rmax = rmax
        self.source_radius = reach_max + 0.5
        self.pair_radius = float(rmax.max())
        ng = len(self.elements) ** 2 * 2
        order = torch.argsort(self.t_group * 1000.0 - self.t_rmax.clamp_min(-1))   # group asc, rmax desc
        for name in ("t_group", "t_i", "t_j", "t_la", "t_lb", "t_a", "t_b", "t_ca", "t_cb", "t_pid", "t_rmax"):
            setattr(self, name, getattr(self, name)[order])
        counts = torch.bincount(self.t_group, minlength=ng)
        self.g_start = torch.cumsum(counts, 0) - counts
        self.g_count = counts
        self.g_neg_rmax = [(-self.t_rmax[int(s):int(s) + int(n)]).contiguous()
                           for s, n in zip(self.g_start.tolist(), counts.tolist())]
        self.g_self_count = torch.as_tensor([int((self.t_rmax[int(s):int(s) + int(n)] >= 0).sum())
                                             for s, n in zip(self.g_start.tolist(), counts.tolist())], device=dev)

    def _pair_term_tables(self):
        dev = self.device
        ne = len(self.elements)
        nt = max(len(self.sources[z].exponents) for z in self.elements)
        a = np.ones((ne, nt)); pw = np.zeros((ne, nt)); c = np.zeros((ne, nt))
        n_el = np.zeros(ne); phi0 = np.zeros(ne)
        for k, z in enumerate(self.elements):
            s = self.sources[z]
            m = len(s.exponents)
            a[k, :m], pw[k, :m], c[k, :m] = s.exponents, s.radial_powers, s.coefficients
            n_el[k] = s.charge
            if any(int(pp) not in (0, 2, 4) for pp in s.radial_powers):
                raise NotImplementedError("J0 sources: radial powers 0, 2, 4 (s, p, d shells) only")
            # phi(0) = 4 pi int r^(2k+1) exp(-a r^2) dr = 2 pi k! / a^(k+1) per source term r^(2k) exp(-a r^2)
            phi0[k] = sum(2 * math.pi * cc * math.factorial(int(pp) // 2) / aa ** (int(pp) // 2 + 1)
                          for aa, pp, cc in zip(s.exponents, s.radial_powers, s.coefficients))
        self.r_a, self.r_pow, self.r_c = (torch.as_tensor(v, device=dev, dtype=torch.float64) for v in (a, pw, c))
        self.r_n = torch.as_tensor(n_el, device=dev, dtype=torch.float64)
        self.phi0 = torch.as_tensor(phi0, device=dev, dtype=torch.float64)
        radii = torch.arange(0.5, 80.0, 0.05, device=dev, dtype=torch.float64)
        phi = self.phi_sr(torch.arange(ne, device=dev)[:, None].expand(ne, radii.numel()), radii[None].expand(ne, -1))
        big = (phi.abs() * max(self.elements) > self.tol_x).any(0)
        self.pair_term_radius = float(radii[big].max()) + 0.5 if bool(big.any()) else 1.0

    def phi_sr(self, el, r):
        """N/R - phi(R): short-range part of the potential of the spherical P0 block of element el."""
        a, pw, c = self.r_a[el], self.r_pow[el], self.r_c[el]
        rr = r[..., None]
        erfc = torch.special.erfc(torch.sqrt(a) * rr) / rr
        s_term = c * (math.pi / a) ** 1.5 * erfc
        gauss = torch.exp(-a * rr * rr)
        p_term = c * (1.5 * math.pi ** 1.5 * a ** -2.5 * erfc + math.pi / a ** 2 * gauss)
        # r^4 sources (occupied d shells): d^2/da^2 of the s-type unnormalized potential
        d_term = c * (3.75 * math.pi ** 1.5 * a ** -3.5 * erfc + 3.5 * math.pi / a ** 3 * gauss
                      + math.pi / a ** 2 * rr * rr * gauss)
        return torch.where(pw == 0, s_term, torch.where(pw == 2, p_term, d_term)).sum(-1)


_TABLES = {}


def element_tables(mol, sources, *, relative_step=0.005, tol_s=1e-15, tol_v=1e-14, tol_x=1e-16, device="cuda"):
    elements = sorted(set(int(z) for z in mol.atom_charges()))
    basis = mol.basis if isinstance(mol.basis, str) else repr(sorted(mol._basis.items()))
    key = (tuple(elements), basis, _source_fingerprint(sources, elements, relative_step), relative_step,
           tol_s, tol_v, tol_x, str(device))
    if key not in _TABLES:
        _TABLES[key] = ElementTables(mol, sources, elements, relative_step=relative_step, tol_s=tol_s,
                                     tol_v=tol_v, tol_x=tol_x, device=torch.device(device))
    return _TABLES[key]


# ----------------------------------------------------------------------------- the geometry
class LocalOneElectron:
    """Screened S, T, V_NA, their forces and the block-sparse ip for one geometry (bohr).

    ``sources``: element -> SphericalGaussianSource (as qm9_cs_runtime._element_sources), or ``p0``
    (dense atom-block-diagonal reference, used only to extract those sources).
    """

    def __init__(self, mol, p0=None, *, sources=None, positions=None, device="cuda",
                 overlap_tolerance=1e-15, potential_tolerance=1e-14, pair_tolerance=1e-16,
                 max_pairs_per_chunk=2_000_000, work_budget=4e7, relative_step=0.005, direct=False):
        from pyscf import gto
        self.device = torch.device(device)
        self.mol, self.direct = mol, direct
        self.max_chunk = int(max_pairs_per_chunk)
        self.budget = float(work_budget)       # doubles of per-batch work memory (forces use half)
        tick = time.perf_counter()
        dev, f64 = self.device, torch.float64
        if sources is None:
            if p0 is None:
                raise ValueError("p0 or sources required")
            sources = element_sources_from_p0(mol, np.asarray(p0, dtype=np.float64))
        self.tables = tab = element_tables(mol, sources, relative_step=relative_step, tol_s=overlap_tolerance,
                                           tol_v=potential_tolerance, tol_x=pair_tolerance, device=dev)
        _timing_sync()
        self.timings = dict(tables_ms=1000 * (time.perf_counter() - tick))
        tick = time.perf_counter()
        charges = mol.atom_charges()
        self.natm, self.nao, self.nbas = mol.natm, mol.nao_nr(), mol.nbas
        self.positions = torch.as_tensor(mol.atom_coords() if positions is None else positions,
                                         dtype=f64, device=dev).detach().contiguous()
        eidx = {z: k for k, z in enumerate(tab.elements)}
        self.atom_element = torch.as_tensor([eidx[int(z)] for z in charges], device=dev, dtype=torch.int32)
        self.charges = torch.as_tensor(charges, dtype=f64, device=dev)
        bas_atom = mol._bas[:, gto.ATOM_OF]
        for atom, z in enumerate(charges):
            if int((bas_atom == atom).sum()) != len(tab.basis[int(z)]):
                raise ValueError("atoms of one element must share one basis")
        self.shell_off = torch.as_tensor(np.searchsorted(bas_atom, np.arange(mol.natm)), device=dev)
        self.ao_loc = torch.as_tensor(mol.ao_loc_nr()[:-1], device=dev)
        self._pair_lists()
        _timing_sync(); self.timings["pair_lists_ms"] = 1000 * (time.perf_counter() - tick)

    # ------------------------------------------------------------------ neighbour lists
    def _pair_lists(self):
        tab, dev, x = self.tables, self.device, self.positions
        ne = len(tab.elements)
        i, j, r = neighbor_pairs(x, tab.pair_radius)
        el = self.atom_element.long()
        group = (el[i] * ne + el[j]) * 2
        counts = torch.zeros_like(i)
        for g in torch.unique(group).tolist():
            sel = group == g
            counts[sel] = torch.searchsorted(tab.g_neg_rmax[g], (-r[sel]).contiguous(), right=True)
        ar = torch.arange(self.natm, device=dev)
        self_group = (el * ne + el) * 2 + 1
        self_counts = tab.g_self_count[self_group]
        A = torch.cat([i, ar]); B = torch.cat([j, ar])
        G = torch.cat([group, self_group]); C = torch.cat([counts, self_counts])
        keep = C > 0
        A, B, G, C = A[keep], B[keep], G[keep], C[keep]
        order = torch.argsort(A * self.natm + B)
        self.ap_A, self.ap_B, self.ap_group, self.ap_count = A[order], B[order], G[order], C[order]
        # per-atom source neighbour lists (CSR), sorted by distance, including the atom itself
        si, sj, sr = neighbor_pairs(x, tab.source_radius)
        h = torch.cat([si, sj, ar]); c = torch.cat([sj, si, ar]); d = torch.cat([sr, sr, torch.zeros_like(x[:, 0])])
        o1 = torch.argsort(d, stable=True)
        o = o1[torch.argsort(h[o1], stable=True)]
        self.nb_atom = c[o].int().contiguous()
        self.nb_dist = d[o].double().contiguous()
        cnt = torch.bincount(h, minlength=self.natm)
        self.nb_start = torch.cat([cnt.new_zeros(1), torch.cumsum(cnt, 0)]).int().contiguous()
        self.x_i, self.x_j, _ = neighbor_pairs(x, tab.pair_term_radius)

    @property
    def n_candidate_pp(self):
        return int(self.ap_count.sum())

    # ------------------------------------------------------------------ primitive-pair batches
    def _chunks(self):
        csum = torch.cumsum(self.ap_count, 0)
        if csum.numel() == 0:
            return
        bounds = torch.searchsorted(csum, torch.arange(self.max_chunk, int(csum[-1]) + self.max_chunk,
                                                       self.max_chunk, device=self.device), right=True).tolist()
        start, n = 0, csum.numel()
        for stop in bounds:
            stop = min(max(stop, start + 1), n)
            if stop > start:
                yield start, stop
            start = stop
            if start >= n:
                break

    # per-primitive-pair working memory (doubles) of one class: E coefficients, S/T/ip, Hermite cubes
    @staticmethod
    def _class_cost(la, lb):
        nc, nt = (la + 1) * (la + 2) // 2 * (lb + 1) * (lb + 2) // 2, len(_tuv(la + lb))
        return 3 * (la + 2) * (lb + 3) * (la + lb + 4) + nc * (4 * nt + 24) + 4 * nt

    def _batches(self, positions, budget):
        """Class batches of screened primitive pairs: (la, lb), dict.  Batches are cut at shell-pair
        boundaries (a shell pair's primitives stay in one batch) with about ``budget`` doubles of work
        memory each; the order is deterministic (matrices() and forces() see the same batches)."""
        tab, dev = self.tables, self.device
        for start, stop in self._chunks():
            cnt = self.ap_count[start:stop]
            total = int(cnt.sum())
            ap = torch.repeat_interleave(torch.arange(start, stop, device=dev), cnt, output_size=total)
            first = torch.cumsum(cnt, 0) - cnt
            tpl = (tab.g_start[self.ap_group[ap]] + torch.arange(total, device=dev)
                   - torch.repeat_interleave(first, cnt, output_size=total))
            A, B = self.ap_A[ap], self.ap_B[ap]
            del ap, first
            r = (positions[A] - positions[B]).norm(dim=-1)
            bs, m = tab.bounds(tpl, r)
            vkeep = m * tab.env_max[tab.t_pid[tpl]] > tab.tol_v
            keep = (bs > tab.tol_s) | vkeep
            tpl, A, B, m, vkeep = tpl[keep], A[keep], B[keep], m[keep], vkeep[keep]
            del bs, r, keep
            key = (self.shell_off[A] + tab.t_i[tpl]) * self.nbas + self.shell_off[B] + tab.t_j[tpl]
            nl = tab.lmax + 1
            cls = tab.t_la[tpl] * nl + tab.t_lb[tpl]
            order = torch.argsort(cls * (self.nbas * self.nbas) + key)
            tpl, A, B, m, vkeep, key, cls = (v[order] for v in (tpl, A, B, m, vkeep, key, cls))
            ukey, ucount = torch.unique_consecutive(key, return_counts=True)
            ucls = cls[torch.cumsum(ucount, 0) - ucount]
            cls_count = torch.bincount(ucls, minlength=nl * nl).tolist()
            u0 = p_base = 0
            for c in range(nl * nl):
                nu = cls_count[c]
                if nu == 0:
                    continue
                la, lb = c // nl, c % nl
                # at least 4096 primitive pairs per batch (launch-bound below), except for the f-shell classes
                # (L > 4, def2-TZVP), whose per-pair work is up to ~6x a d-d pair's: the budget decides there
                size = max(4096 if la + lb <= 4 else 256, int(budget // self._class_cost(la, lb)))
                counts = ucount[u0:u0 + nu]
                csum = torch.cumsum(counts, 0)
                base = p_base
                n_cls = int(csum[-1])
                if n_cls > size:
                    cuts = torch.searchsorted(csum, torch.arange(size, n_cls, size, device=dev), right=True)
                    edges = [0] + sorted(set(cuts.tolist()) - {0, nu}) + [nu]
                else:
                    edges = [0, nu]
                for e0, e1 in zip(edges[:-1], edges[1:]):
                    p0 = base + (int(csum[e0 - 1]) if e0 > 0 else 0)
                    p1 = base + int(csum[e1 - 1])
                    uk, uc = ukey[u0 + e0:u0 + e1], counts[e0:e1]
                    sl = slice(p0, p1)
                    t = tpl[sl]
                    sp = torch.repeat_interleave(torch.arange(e1 - e0, device=dev), uc, output_size=p1 - p0)
                    rep = torch.cumsum(uc, 0) - uc
                    ugi, ugj = uk // self.nbas, uk % self.nbas
                    a_, b_ = A[sl], B[sl]
                    yield (la, lb), dict(
                        A=a_, B=b_, a=tab.t_a[t], b=tab.t_b[t], cab=tab.t_ca[t] * tab.t_cb[t],
                        pid=tab.t_pid[t], m=m[sl], vkeep=vkeep[sl], sp=sp, n_sp=e1 - e0,
                        rows=self.ao_loc[ugi], cols=self.ao_loc[ugj], factor=torch.where(ugi == ugj, 1.0, 2.0),
                        sp_A=a_[rep], sp_B=b_[rep])
                u0 += nu
                p_base += n_cls

    def _source_prep(self, batch, positions):
        """The geometry-only part of _source_pass for one batch (kept in the batch when it is cached): the selected
        and ordered primitive pairs with their centres and screening radii, or None when no pair has a source."""
        prep = batch.get("_source_prep", False)
        if prep is not False:
            return prep
        tab = self.tables
        sel = torch.nonzero(batch["vkeep"]).squeeze(1)
        prep = None
        if sel.numel() > 0:
            a, b = batch["a"][sel], batch["b"][sel]
            p = a + b
            A, B = batch["A"][sel], batch["B"][sel]
            xa, xb = positions[A], positions[B]
            P = (a[:, None] * xa + b[:, None] * xb) / p[:, None]
            da, db = (P - xa).norm(dim=-1), (P - xb).norm(dim=-1)
            home = torch.where(da <= db, A, B)
            hoff = torch.minimum(da, db)
            pid, lev = batch["pid"][sel], tab.level(batch["m"][sel])
            rc = tab.rcut_lookup(pid, lev).amax(-1).double()
            live = rc > 0
            order = torch.argsort(home * len(tab.p_values) + pid)
            order = order[live[order]]
            if order.numel() > 0:
                prep = dict(sel=sel, order=order, n=int(order.numel()), P=P[order].contiguous(), p=p[order].contiguous(),
                            pid=pid[order].int(), lev=lev[order].int(), home=home[order].int(),
                            reach=(rc + hoff + 1e-9)[order].contiguous(), idx=sel[order])
        if batch.get("_cached", False):
            batch["_source_prep"] = prep
        return prep

    def _source_pass(self, batch, la, lb, positions, weight_cube=None, gC=None):
        """Kernel: G_tuv = sum_C R_tuv(P - C) per primitive pair (+ the source-centre force if weighted)."""
        tab = self.tables
        cls = tab.classes[(la, lb)]
        nt = len(cls.tuv)
        n = batch["a"].numel()
        G = torch.zeros(n, nt, dtype=torch.float64, device=self.device)
        gP = torch.zeros(n, 3, dtype=torch.float64, device=self.device)
        prep = self._source_prep(batch, positions)
        if prep is None:
            return G, gP
        sel, order = prep["sel"], prep["order"]
        force = weight_cube is not None
        Gs = torch.empty(prep["n"], nt, dtype=torch.float64, device=self.device)
        gPs = torch.empty(prep["n"], 3, dtype=torch.float64, device=self.device)
        D = weight_cube[prep["idx"]].contiguous() if force else gPs
        args = (np.int32(prep["n"]), prep["P"], prep["p"], prep["pid"], prep["lev"], prep["home"],
                prep["reach"], tab.rcut, np.int32(_NLEVEL), np.int32(len(tab.elements)),
                self.nb_start, self.nb_atom, self.nb_dist, positions.contiguous(), self.atom_element,
                tab.zeff, tab.src_c, tab.src_q, tab.src_n, np.int32(tab.kmax), tab.boys,
                tab.node_off, tab.node_cnt, tab.xmin, tab.xnode, tab.stab, np.int32(tab.ntot),
                D, Gs, gPs, gC if force else gPs)
        kernel = _kernel("vna", la + lb, force, self.direct, tab.nq)
        if _PROFILE is not None:
            torch.cuda.synchronize(); tick = time.perf_counter()
        _launch(kernel, prep["n"], args)
        if _PROFILE is not None:
            torch.cuda.synchronize()
            key = f"kernel_L{la + lb}{'_force' if force else ''}"
            _PROFILE[key] = _PROFILE.get(key, 0.0) + 1000 * (time.perf_counter() - tick)
            _PROFILE[key + "_pp"] = _PROFILE.get(key + "_pp", 0) + prep["n"]
        idx = prep["idx"]
        G[idx] = Gs
        gP[idx] = gPs
        return G, gP

    def _batch_list(self, positions, budget):
        """_batches(positions, budget), materialized and kept for this object's own positions when
        MLES_LOCAL_BATCH_CACHE is on (auto: data-centre GPUs; 1; 0): matrices() and forces() then share one screening
        and source preparation per batch (forces() takes the full budget)."""
        if not _batch_cache_enabled(self.device) or positions is not self.positions:
            return self._batches(positions, budget)
        cache = self.__dict__.setdefault("_batch_cache", {})
        if budget not in cache:
            items = []
            for key, bt in self._batches(positions, budget):
                bt["_cached"] = True
                items.append((key, bt))
            cache[budget] = items
        return cache[budget]

    def _force_budget(self):
        return self.budget if _batch_cache_enabled(self.device) else self.budget // 2

    # ------------------------------------------------------------------ public API
    @torch.no_grad()
    def matrices(self, *, overlap_ip=True, potential=True, ip_dtype=torch.float64, keep=("S", "T", "V")):
        """S, T, V_NA (= V_nuc + V_J0) as ShellPairMatrix, and (optionally) the LocalOverlap.

        h + V_J0 = T + V_NA.  ``keep`` selects the matrices stored.  Timings and counts in the returned dict.
        """
        tab = self.tables
        S, T, V = (ShellPairMatrix(self.nao, self.device) for _ in range(3))
        live = {}
        x = self.positions
        timings = dict(two_centre_ms=0.0, source_ms=0.0, assemble_ms=0.0)
        n_pp = n_sp = 0
        sync = _PROFILE is not None
        for (la, lb), bt in self._batch_list(x, self.budget):
            cls = tab.classes[(la, lb)]
            if sync:
                torch.cuda.synchronize(); tick = time.perf_counter()
            n_pp += bt["a"].numel()
            n_sp += bt["n_sp"]
            a, b = bt["a"], bt["b"]
            p = a + b
            E = _e_coefficients_fn(a.device)(a, b, x[bt["A"]] - x[bt["B"]], la + 1 if overlap_ip else la, lb + 2)
            ints = cls.overlap_kinetic(E, a, b, p, ip=overlap_ip)
            if sync:
                torch.cuda.synchronize(); timings["two_centre_ms"] += 1000 * (time.perf_counter() - tick)
                tick = time.perf_counter()
            if potential:
                G, _ = self._source_pass(bt, la, lb, x)
                v = cls.potential(cls.hermite(E), G, p)
            if sync:
                torch.cuda.synchronize(); timings["source_ms"] += 1000 * (time.perf_counter() - tick)
                tick = time.perf_counter()
            parts = [ints["S"], ints["T"]] + ([v] if potential else []) + (list(ints["ip"]) if overlap_ip else [])
            vals = torch.stack(parts, 1) * bt["cab"][:, None, None]
            summed = vals.new_zeros(bt["n_sp"], vals.shape[1], vals.shape[2]).index_add_(0, bt["sp"], vals)
            sph = cls.to_spherical(summed)
            if "S" in keep:
                S.add((la, lb), bt["rows"], bt["cols"], sph[:, 0])
            if "T" in keep:
                T.add((la, lb), bt["rows"], bt["cols"], sph[:, 1])
            if potential and "V" in keep:
                V.add((la, lb), bt["rows"], bt["cols"], sph[:, 2])
            if overlap_ip:
                off = torch.nonzero(bt["sp_A"] != bt["sp_B"]).squeeze(1)
                if off.numel():
                    live.setdefault((la, lb), []).append((
                        bt["rows"][off].int(), bt["cols"][off].int(), bt["sp_A"][off].int(), bt["sp_B"][off].int(),
                        sph[off, 0].to(ip_dtype), sph[off, -3:].to(ip_dtype)))
            if sync:
                torch.cuda.synchronize(); timings["assemble_ms"] += 1000 * (time.perf_counter() - tick)
        out = dict(timings=timings, primitive_pairs=n_pp, shell_pairs=n_sp)
        for name, mat in (("S", S), ("T", T), ("V", V)):
            if name in keep and (potential or name != "V"):
                out[name] = mat.finalize()
        if overlap_ip:
            blocks = {}
            for k in list(live):
                v = live.pop(k)
                fields = [list(x) for x in zip(*v)]
                del v
                blocks[k] = tuple(_cat_free(fields[i]) for i in range(6))
            out["live_overlap"] = LocalOverlap(self.nao, self.natm, blocks)
        return out

    def forces(self, density, pulay_weight=None, *, reference=None, ground=True, host_energies=True):
        """Force terms (Ha/bohr, [natm, 3]) at fixed AO-basis P (and P0) with the Pulay weight W.

        ground=True:  core = -d/dR [Tr(P T) + Tr((P - P0/2) V_NA) + 1/2 Tr(P0 V_nuc) + E_nn]
                      (= dense one_electron + nuclear + j0); ``reference`` is P0.
        ground=False: core = -d/dR [Tr(P T) + Tr(P V_NA)] for a response density
                      (= dense one_electron + j0 contracted with that density; no nuclear term).
        pulay = +d/dR Tr(W S).
        Matrices may be dense (any device) or ShellPairMatrix outputs of this object's matrices().
        ``host_energies=False``: the diagnostic energies stay device scalars (no host synchronization).
        """
        tab = self.tables
        x, dev = self.positions, self.device
        if ground and reference is None:
            raise ValueError("ground-state forces need the reference P0")
        p_read = _BlockReader(density, dev)
        v_read = _BlockReader(density, dev)
        r_read = _BlockReader(reference, dev) if ground else None
        w_read = _BlockReader(pulay_weight, dev) if pulay_weight is not None else None
        grad_core = torch.zeros(self.natm, 3, dtype=torch.float64, device=dev)
        grad_pulay = torch.zeros_like(grad_core)
        gC = torch.zeros(self.natm, 3, dtype=torch.float64, device=dev)
        energy = dict(kinetic=torch.zeros((), dtype=torch.float64, device=dev))
        energy["neutral_atom"] = torch.zeros_like(energy["kinetic"])
        energy["overlap"] = torch.zeros_like(energy["kinetic"])
        timings = dict(two_centre_ms=0.0, source_ms=0.0)
        sync = _PROFILE is not None
        for (la, lb), bt in self._batch_list(x, self._force_budget()):
            cls = tab.classes[(la, lb)]
            if sync:
                torch.cuda.synchronize(); tick = time.perf_counter()
            r = bt["rows"][:, None, None] + torch.arange(2 * la + 1, device=dev)[None, :, None]
            c = bt["cols"][:, None, None] + torch.arange(2 * lb + 1, device=dev)[None, None, :]
            key, n_sp = (la, lb), bt["n_sp"]

            def cart(blk):
                return cls.to_cartesian(blk * bt["factor"][:, None, None])[bt["sp"]] * bt["cab"][:, None]
            pblk = p_read.take(key, r, c, n_sp)
            vblk = v_read.take(key, r, c, n_sp)
            if ground:
                vblk = vblk - 0.5 * r_read.take(key, r, c, n_sp)
            pc, vc = cart(pblk), cart(vblk)
            wc = cart(w_read.take(key, r, c, n_sp)) if w_read is not None else None
            a, b = bt["a"], bt["b"]
            p = a + b
            leaf = x.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                xa, xb = leaf.index_select(0, bt["A"]), leaf.index_select(0, bt["B"])
                E = _e_coefficients_fn(a.device)(a, b, xa - xb, la + (wc is not None), lb + 2)
                ints = cls.overlap_kinetic(E, a, b, p, ip=wc is not None)
                e_t = (pc * ints["T"]).sum()
                if wc is not None:
                    # Pulay: d/dR Tr(W S) = -<grad a|b> on the bra atom, +<grad a|b> on the ket atom
                    with torch.no_grad():
                        g = torch.einsum("nc,dnc->nd", wc, ints["ip"])
                        grad_pulay.index_add_(0, bt["A"], -g)
                        grad_pulay.index_add_(0, bt["B"], g)
                        energy["overlap"] += (wc * ints["S"]).sum()
                H = cls.hermite(E)
                if sync:
                    torch.cuda.synchronize(); timings["two_centre_ms"] += 1000 * (time.perf_counter() - tick)
                    tick = time.perf_counter()
                with torch.no_grad():
                    dcube = cls.hermite_density(H.detach(), vc, p)
                G, gP = self._source_pass(bt, la, lb, x, weight_cube=dcube, gC=gC)
                v = cls.potential(H, G, p)
                centre = (a[:, None] * xa + b[:, None] * xb) / p[:, None]
                e_v = (vc * v).sum()
                # surrogate with the exact first derivative: E coefficients live, sum_C R_tuv frozen,
                # its P-dependence through gP = sum_C D.dR/dP; the C-dependence is accumulated in gC
                surrogate = e_t + e_v + (gP * centre).sum()
                g_core, = torch.autograd.grad(surrogate, leaf)
                grad_core += g_core
            energy["kinetic"] += e_t.detach()
            energy["neutral_atom"] += e_v.detach()
            if sync:
                torch.cuda.synchronize(); timings["source_ms"] += 1000 * (time.perf_counter() - tick)
        grad_core += gC
        if host_energies:
            energy = {k: float(v) for k, v in energy.items()}
        if ground:
            e_pair, g_pair = self.pair_term(host=host_energies)
            grad_core = grad_core + g_pair
            energy["pair"] = e_pair
            energy["total_reference"] = energy["kinetic"] + energy["neutral_atom"] + e_pair
        return dict(core=-grad_core, pulay=grad_pulay, energy=energy, timings=timings)

    def pair_term(self, host=True):
        """(energy, dE/dR) of 1/2 Tr(P0 V_nuc) + E_nn = const + screened pair sum (host=False: the energy as a device
        scalar, no host synchronization)."""
        tab = self.tables
        leaf = self.positions.detach().clone().requires_grad_(True)
        el = self.atom_element.long()
        z = self.charges
        with torch.enable_grad():
            i, j = self.x_i, self.x_j
            r = (leaf[i] - leaf[j]).norm(dim=-1)
            zi, zj, ni, nj = z[i], z[j], tab.r_n[el[i]], tab.r_n[el[j]]
            e = ((zi * zj - 0.5 * zj * ni - 0.5 * zi * nj) / r
                 + 0.5 * zj * tab.phi_sr(el[i], r) + 0.5 * zi * tab.phi_sr(el[j], r)).sum()
            g, = torch.autograd.grad(e, leaf)
        if not host:
            return e.detach() + (-0.5 * (z * tab.phi0[el]).sum()), g
        constant = float(-0.5 * (z * tab.phi0[el]).sum())
        return float(e.detach()) + constant, g


# ----------------------------------------------------------------------------- free-atom reference
def element_sources_from_p0(mol, p0):
    """Spherical radial J0 source per element from the atom-diagonal P0 blocks (as qm9_cs_runtime)."""
    from pyscf import gto
    from scripts.atomic_gaussian_hartree_reference import spherical_source
    sources, blocks = {}, {}
    basis = _mol_basis(mol)
    for z, (_, _, lo, hi) in zip(mol.atom_charges(), mol.aoslice_by_atom()):
        z = int(z)
        block = p0[lo:hi, lo:hi]
        if z not in sources:
            atom = gto.M(atom=[(z, (0, 0, 0))], basis=basis, spin=z % 2, verbose=0)
            sources[z], blocks[z] = spherical_source(atom, block), block.copy()
        elif not np.allclose(block, blocks[z], atol=1e-12, rtol=0):
            raise ValueError("inequivalent P0 blocks for one element")
    return sources


_FREE_ATOM_BLOCKS = {}


# The M1 free-atom bank (also scripts/train_qm9_cs.FREE_ATOMS).  The runtime does not import the trainer module for it:
# that import sets the trainer's environment defaults (MLES_SH_COMPILE=0 / MLES_BECKE_COMPILE=0 since 21 Oct, for its
# double-backward losses), which turned the runtime's compiled spherical-harmonic and Becke kernels off in every M1
# frame: +10k kernel launches per 33-38-atom S1 frame (RTX 5090 ibuprofen 49.6k -> 59.6k, c12 44.7k -> 55.4k).
M1_FREE_ATOMS = "runs/audits/qm9_wb97xd_3000_20260925/free_atoms_hcnof_def2svpd_wb97xd_r2048.pt"


def free_atom_bank_path():
    """The free-atom bank of the model being run: MLES_FREE_ATOMS (set by scripts/runtime_model.py from the
    checkpoint's runtime settings, e.g. the TM model's B3LYP5/def2-TZVP bank), else the M1 bank."""
    from scripts.data_files import data_file
    return os.environ.get("MLES_FREE_ATOMS") or data_file(M1_FREE_ATOMS)


def _mol_basis(mol):
    return mol.basis if isinstance(mol.basis, str) else "def2-svpd"


def free_atom_blocks(elements, basis="def2-svpd", bank_path=None):
    """Per-element normalized free-atom P0 blocks, identical to qm9_cs_runtime._free_atom_reference
    (which only reads the atom-diagonal overlap blocks), without any molecular overlap matrix."""
    from pyscf import gto
    from model.nao.aims_hartree import FreeAtomReferenceBank
    path = bank_path or free_atom_bank_path()
    if ("bank", path) not in _FREE_ATOM_BLOCKS:
        _FREE_ATOM_BLOCKS[("bank", path)] = FreeAtomReferenceBank.load(path)
    bank = _FREE_ATOM_BLOCKS[("bank", path)]
    out = {}
    for z in elements:
        if (z, basis, path) not in _FREE_ATOM_BLOCKS:
            atom = gto.M(atom=[(z, (0, 0, 0))], basis=basis, spin=z % 2, verbose=0)
            overlap = torch.from_numpy(atom.intor_symmetric("int1e_ovlp"))
            block = bank.promolecular_density_matrix(torch.as_tensor([z]), torch.from_numpy(atom.aoslice_by_atom()),
                                                     torch.zeros_like(overlap), overlap=overlap).numpy()
            _FREE_ATOM_BLOCKS[(z, basis, path)] = block
        out[z] = _FREE_ATOM_BLOCKS[(z, basis, path)]
    return out


def _element_cache():
    """MLES_ELEMENT_CACHE (default 1): the per-element free-atom constants (J0 sources, P0 blocks on the device) kept
    across contexts, as the free-atom bank itself (they depend on the element, basis and bank only); 0 rebuilds them
    for every context."""
    return os.environ.get("MLES_ELEMENT_CACHE", "1") != "0"


def free_atom_sources(mol):
    """Element J0 sources of the free-atom P0 (as qm9_cs_runtime._element_sources), without a molecular P0."""
    from pyscf import gto
    from scripts.atomic_gaussian_hartree_reference import spherical_source
    elements = sorted(set(int(z) for z in mol.atom_charges()))
    basis = _mol_basis(mol)
    blocks = free_atom_blocks(elements, basis)
    path = free_atom_bank_path()
    out = {}
    for z in elements:
        key = ("source", z, basis, path)
        source = _FREE_ATOM_BLOCKS.get(key) if _element_cache() else None
        if source is None:
            source = spherical_source(gto.M(atom=[(z, (0, 0, 0))], basis=basis, spin=z % 2, verbose=0), blocks[z])
            _FREE_ATOM_BLOCKS[key] = source
        out[z] = source
    return out


def free_atom_reference(mol, device="cuda"):
    """Dense block-diagonal P0 on the device and the element sources, in O(N) work (O(N^2) output)."""
    charges = [int(z) for z in mol.atom_charges()]
    elements = sorted(set(charges))
    basis = _mol_basis(mol)
    blocks = free_atom_blocks(elements, basis)
    sources = free_atom_sources(mol)
    if _element_cache():
        # device blocks per element kept (no host-to-device copies, i.e. synchronizations, per context) and the
        # block-diagonal P0 in one call: the atoms' AO slices tile the basis in atom order
        path = free_atom_bank_path()
        device = torch.device(device)
        dev_blocks = {}
        for z in elements:
            key = ("device", z, basis, path, str(device))
            if key not in _FREE_ATOM_BLOCKS:
                _FREE_ATOM_BLOCKS[key] = torch.as_tensor(blocks[z], device=device)
            dev_blocks[z] = _FREE_ATOM_BLOCKS[key]
        slices = mol.aoslice_by_atom()
        if all(int(slices[a][2]) == (int(slices[a - 1][3]) if a else 0) for a in range(len(charges))) \
                and int(slices[-1][3]) == mol.nao_nr():
            return torch.block_diag(*[dev_blocks[z] for z in charges]), sources
    p0 = torch.zeros(mol.nao_nr(), mol.nao_nr(), dtype=torch.float64, device=device)
    dev_blocks = {z: torch.as_tensor(blocks[z], device=device) for z in elements}
    for z, (_, _, lo, hi) in zip(charges, mol.aoslice_by_atom()):
        p0[lo:hi, lo:hi] = dev_blocks[z]
    return p0, sources
