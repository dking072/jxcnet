#!/usr/bin/env python3
"""Linear-scaling Gaussian-cell point exchange of a deformation density in the AO basis.

  E[D] = -(alpha / 4) sum_{p,q} w_p w_q G(x_p - x_q; s_p, s_q) rho_pq^2,    rho_pq = Phi_p D Phi_q^T,
  dE/dD = -(alpha / 2) Phi^T (G o rho) Phi,

with D = P - P0 (AO deformation density matrix, formed in FP64), Phi the Gamma-point AO values on the learned points
and G the tapered truncated-Coulomb kernel between Gaussian cells (the same E as scripts/periodic_point_exchange.py,
which factors rho through occupied orbitals: that version is kept as the historical MO implementation).

Why the AO basis: the orbital form pays, per block of points, for every localized orbital whose tail reaches the
block (about 15 A at 1e-5 in liquid water), so its cost per point grows until the cell exceeds ~30 A.  Here every
quantity is local in the AOs and the pair cutoff only:
* points are cut into k-d tiles of T points; each tile keeps the AOs whose screening bound reaches its sphere
  (scripts.qm9_b97_tiled.build_plan, the exchange chart's AO threshold);
* tile pairs (r <= s) within the pair cutoff (exact nearest image of the tile centres, any lattice); row tiles are
  processed in spatially compact chunks (consecutive k-d labels).  Per chunk, with V / U the AOs of its row tiles / of all their column tiles:
    Z^T = D[U, V] Phi_chunk^T                      (one FP32 GEMM; D used as a dense block, no density screening)
    per tile pair: rho_rs = Z_r[:, U(s)] Phi_s^T,  M_rs = G_rs o rho_rs,  energy partials,
                   Q_r[:, U(s)] += c_rs M_rs Phi_s  (c = 1/2 on the diagonal tile pair, 1 off it)
    H[U, V] += Q^T Phi_chunk,                      and finally K = H + H^T = Phi^T (G o rho) Phi;
* tile pairs are batched by the column tile's AO-width class (padded batched GEMMs, one fused kernel for G o rho).
The work per point is (column points within the cutoff) x (local AOs per tile): constant in the cell size.  The
only dense objects are the nao x nao matrices the SCF already holds.

Exactness: equal to the orbital form with no orbital screening (up to FP32 summation order and the AO screening of
the chart's tiles, which the orbital form shares).  The operator is the full dE/dD (no ACE): virtual levels are
those of the model.

Forces: AOExchangeEnergy is differentiable in point coordinates, weights and AO centres at fixed D (recomputing
backward: kernel VJP and Phi-bars contracted with the AO gradients).  ROKS S1: ao_exchange_roks / AOExchangeROKS.

General cells: the point-pair kernel takes the rounding minimum image in the reduced basis
(model.periodic.periodic_lattice.minimum_image; ``lengths`` is then the [2, 3, 3] reduced lattice and its
inverse instead of the [3] box), the nearest image of every pair within the cutoff when the cutoff is at most the
cell's inscribed radius, which the plan checks (orthorhombic cells: box rounding, the nearest image of any pair).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import torch

from scripts.m2_tiled_plan import build_plan          # qm9_b97_tiled.build_plan's plan, fewer launches
from scripts.qm9_b97_tiled import eval_batch_ao, kd_tiles

__all__ = ["AOExchangePlan", "build_ao_exchange_plan", "ao_exchange", "ao_exchange_roks", "AOExchangeEnergy",
           "AOExchangeROKS", "ao_exchange_energy"]

_SQRT_PI = math.sqrt(math.pi)


# ----------------------------------------------------------------------------------------------------------------
# kernels (batched over tile pairs: x_r [n, T, 3], x_c [n, S, 3], w [n, T] -> [n, T, S])
# ----------------------------------------------------------------------------------------------------------------
def _min_image(d, lengths):
    """Rounding minimum image: box lengths [3] (orthorhombic) or the reduced lattice and its inverse [2, 3, 3]."""
    if lengths.dim() == 1:
        return d - lengths * torch.round(d / lengths)
    return d - torch.round(d @ lengths[1]) @ lengths[0]


def _g_truncated(r, k, rc):
    small = (k * r) < 1e-3
    rs = torch.where(small, torch.ones_like(r), r)
    value = (torch.special.erf(k * rs) + 0.5 * (torch.special.erf(k * (rc - rs)) - torch.special.erf(k * (rc + rs)))) / rs
    limit = (2.0 / _SQRT_PI) * k * (1.0 - torch.exp(-(k * rc).square()))
    return torch.where(small, limit, value)


def _wwg(x_r, x_c, w_r, w_c, lengths, width: float, rc: float, cutoff: float, taper: float):
    """w_p w_q G(|x_p - x_q|_min-image; s_p, s_q) taper(r) of every pair of the batched tile pairs."""
    d = _min_image(x_r[:, :, None, :] - x_c[:, None, :, :], lengths)
    r = d.square().sum(-1).clamp_min(1e-24).sqrt()
    s_r = width * w_r.abs().clamp_min(1e-18).pow(1.0 / 3.0)
    s_c = width * w_c.abs().clamp_min(1e-18).pow(1.0 / 3.0)
    k = (2.0 * (s_r[:, :, None].square() + s_c[:, None, :].square())).rsqrt()
    t = ((r - (cutoff - taper)) / taper).clamp(0.0, 1.0)
    cut = 1.0 - t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)
    return (w_r[:, :, None] * w_c[:, None, :]) * _g_truncated(r, k, rc) * cut


def _closed_m(x_r, x_c, w_r, w_c, rho, f, lengths, width: float, rc: float, cutoff: float, taper: float):
    """(M = G o rho scaled by the operator weight f / 2, f sum M rho per tile pair): one fused pass."""
    m = _wwg(x_r, x_c, w_r, w_c, lengths, width, rc, cutoff, taper) * rho
    return m * (0.5 * f)[:, None, None], (m * rho).sum((1, 2)) * f


def _wwg_vjp(x_r, x_c, w_r, w_c, h, lengths, width: float, rc: float, cutoff: float, taper: float):
    """(G, bar x_r [n,T,3], bar x_c [n,S,3], bar w_r [n,T], bar w_c [n,S]) for the cotangent h [n,T,S] of G."""
    d = _min_image(x_r[:, :, None, :] - x_c[:, None, :, :], lengths)
    r2 = d.square().sum(-1).clamp_min(1e-24)
    r = r2.sqrt()
    a_r, a_c = w_r.abs().clamp_min(1e-18), w_c.abs().clamp_min(1e-18)
    s_r, s_c = width * a_r.pow(1.0 / 3.0), width * a_c.pow(1.0 / 3.0)
    k = (2.0 * (s_r[:, :, None].square() + s_c[:, None, :].square())).rsqrt()
    c = 2.0 / _SQRT_PI
    small = (k * r) < 1e-3
    rs = torch.where(small, torch.ones_like(r), r)
    e0 = torch.exp(-(k * rs).square())
    em = torch.exp(-(k * (rc - rs)).square())
    ep = torch.exp(-(k * (rc + rs)).square())
    num = torch.special.erf(k * rs) + 0.5 * (torch.special.erf(k * (rc - rs)) - torch.special.erf(k * (rc + rs)))
    ec = torch.exp(-(k * rc).square())
    g = torch.where(small, c * k * (1.0 - ec), num / rs)
    dg_dr = torch.where(small, torch.zeros_like(r), (c * k * (e0 - 0.5 * em - 0.5 * ep)) / rs - num / (rs * rs))
    dg_dk = torch.where(small, c * (1.0 - ec) + c * k * 2.0 * k * rc * rc * ec,
                        c * (rs * e0 + 0.5 * (rc - rs) * em - 0.5 * (rc + rs) * ep) / rs)
    t = ((r - (cutoff - taper)) / taper).clamp(0.0, 1.0)
    inside = ((r - (cutoff - taper)) / taper > 0.0) & ((r - (cutoff - taper)) / taper < 1.0)
    cut = 1.0 - t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)
    dcut = torch.where(inside, -30.0 * t * t * (1.0 - t) * (1.0 - t) / taper, torch.zeros_like(t))
    ww = w_r[:, :, None] * w_c[:, None, :]
    hw = h * ww
    radial = hw * (dg_dr * cut + g * dcut) / r
    gx = radial[..., None] * d
    dk = hw * cut * dg_dk * (-2.0 * k * k * k)
    safe_r = torch.where(w_r == 0, torch.ones_like(w_r), w_r)
    safe_c = torch.where(w_c == 0, torch.ones_like(w_c), w_c)
    gw_r = (h * w_c[:, None, :] * g * cut).sum(2) + (dk * s_r[:, :, None]).sum(2) * s_r / (3.0 * safe_r)
    gw_c = (h * w_r[:, :, None] * g * cut).sum(1) + (dk * s_c[:, None, :]).sum(1) * s_c / (3.0 * safe_c)
    return ww * g * cut, gx.sum(2), -gx.sum(1), gw_r, gw_c


def _closed_bwd(x_r, x_c, w_r, w_c, rho, hf, lengths, width: float, rc: float, cutoff: float, taper: float):
    """Backward of one closed-shell batch: kernel bars for the cotangent hf rho^2 and M = G o rho."""
    g, gxr, gxc, gwr, gwc = _wwg_vjp(x_r, x_c, w_r, w_c, hf[:, None, None] * rho.square(), lengths, width, rc,
                                     cutoff, taper)
    return gxr, gxc, gwr, gwc, g * rho


def _roks_m(x_r, x_c, w_r, w_c, rho, e, f, lengths, width: float, rc: float, cutoff: float, taper: float):
    """ROKS S1 (open-open products excluded, as in the MO form): core operator weight M_c = G (2 rho + e) f / 2,
    open action weight M_o = G rho (both orders: no f), energy partials f sum G (2 rho^2 + 2 rho e)."""
    g = _wwg(x_r, x_c, w_r, w_c, lengths, width, rc, cutoff, taper)
    gr = g * rho
    return (2.0 * gr + g * e) * (0.5 * f)[:, None, None], gr, (gr * (2.0 * rho + 2.0 * e)).sum((1, 2)) * f


def _roks_bwd(x_r, x_c, w_r, w_c, rho, e, hf, lengths, width: float, rc: float, cutoff: float, taper: float):
    """ROKS backward batch: kernel bars for hf (2 rho^2 + 2 rho e), and G (2 rho + e), G rho (both unscaled)."""
    g, gxr, gxc, gwr, gwc = _wwg_vjp(x_r, x_c, w_r, w_c, hf[:, None, None] * (2.0 * rho * (rho + e)), lengths,
                                     width, rc, cutoff, taper)
    gr = g * rho
    return gxr, gxc, gwr, gwc, 2.0 * gr + g * e, gr


_COMPILED = {}


def _kernel(name):
    fn = {"m": _closed_m, "bwd": _closed_bwd, "wwg": _wwg, "roks": _roks_m, "roks_bwd": _roks_bwd}[name]
    if os.environ.get("MLES_AOX_COMPILE", "1") == "0":
        return fn
    if name not in _COMPILED:
        _COMPILED[name] = torch.compile(fn, dynamic=True)
    return _COMPILED[name]


class _Precision:
    """Context: FP32 GEMM precision ("ieee" or "tf32")."""

    def __init__(self, mode):
        self.mode = mode

    def __enter__(self):
        self.saved = torch.backends.cuda.matmul.fp32_precision
        torch.backends.cuda.matmul.fp32_precision = self.mode

    def __exit__(self, *exc):
        torch.backends.cuda.matmul.fp32_precision = self.saved


def _mm(a, b, precision):
    """a @ b of the chunk-level GEMMs (Z^T, H, the row-side force bars) in cuBLAS FP32, whatever the tile-pair
    precision.  cuBLAS's TF32 mode is not FP32-accurate even on TF32-exact inputs (RTX 5090: 3.9e-6 relative against
    5e-7 in FP32; a cuBLAS 3xTF32 split gave 1.3e-5 Ha at W64), and the Triton 3xTF32 GEMM
    (scripts.periodic_ao_exchange_triton.matmul, accurate) was slower than cuBLAS FP32 on an H200 for these shapes
    (W256 sweep 0.60-0.69 s against 0.50 s)."""
    with _Precision("ieee"):
        return a @ b


# ----------------------------------------------------------------------------------------------------------------
# plan
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class _Group:
    l0: int                    # chunk-local row tiles [l0, l1)
    l1: int
    v: torch.Tensor            # AOs of these row tiles (sorted, unique)
    phi: torch.Tensor          # [(l1 - l0) T, |v|] their AO values, dense on v (dtype)
    rows: list                 # per class: (class, chunk-local rows, class slots, positions in v [m, W_c] (|v|: none))


@dataclass
class _Chunk:
    t0: int                    # row tiles [t0, t1)
    t1: int
    u: torch.Tensor            # AOs of all their column tiles
    groups: list               # row-tile groups (_Group): Z^T and H are formed per group on its own AO set
    pairs: list                # per class: (class, local row index [n], class slot of s [n], tile s [n], factor [n])
    pairs32: list = None       # per class: int32 (local row, row tile, class slot of s, tile s) and factor (Triton)


@dataclass
class AOExchangePlan:
    tile_points: int
    tiles: int
    points: int
    nao: int
    lengths: torch.Tensor      # minimum-image metric (bohr): [3] box (orthorhombic) or [2, 3, 3] reduced lattice, inverse
    tile_index: torch.Tensor   # [tiles, T] point index (padding repeats a real point)
    tile_valid: torch.Tensor   # [tiles, T] 1 / 0
    x: torch.Tensor            # [tiles, T, 3] tile point coordinates (dtype)
    w: torch.Tensor            # [tiles, T] weights, zero on padding (dtype)
    aoplan: object             # scripts.qm9_b97_tiled.TiledPlan on the same tiles (AO evaluation, gradients)
    batch_tiles: list          # per aoplan batch: tile ids of its rows
    tile_class: torch.Tensor   # [tiles]
    tile_slot: torch.Tensor    # [tiles] row in its class tables
    cls_ao: list               # per class [n_c, W_c] cell AO index (padding: nao)
    cls_phi: list              # per class [n_c, T, W_c] AO values (dtype; zero in padding)
    cls_ao32: list             # cls_ao as int32 (Triton kernels)
    cls_width: list            # per class [n_c] int32: real AOs per tile (they lead each row of cls_ao / cls_phi)
    cls_perm: list             # per class [n_c, W_c]: batch-layout column of each compacted entry
    s2: torch.Tensor           # [tiles, T] squared cell widths (width |w|^(1/3))^2
    chunks: list
    options: dict
    stats: dict = field(default_factory=dict)
    batch_class: list = None   # per aoplan batch: its width class (every tile of a batch has the batch's class; host ints)


def _tile_spheres(xt, valid):
    big = torch.where(valid[..., None] > 0, xt, torch.full_like(xt, float("nan")))
    low = torch.where(valid[..., None] > 0, xt, torch.full_like(xt, float("inf"))).amin(1)
    high = torch.where(valid[..., None] > 0, xt, torch.full_like(xt, -float("inf"))).amax(1)
    centre = 0.5 * (low + high)
    radius = torch.nan_to_num((big - centre[:, None]).norm(dim=-1), nan=0.0).amax(1)
    return centre, radius


@torch.no_grad()
def build_ao_exchange_plan(coordinates, weights, extended, table, lattice, options, *, tile_points=64,
                           chunk_tiles=64, group_tiles=16, classes=4, dtype=torch.float32, width_round=16):
    """Tiles, AO lists and values, tile pairs within the pair cutoff and row chunks for one geometry.

    ``table``: the exchange chart's (extended) shell table with its AO threshold; ``chunk_tiles``: row tiles per
    chunk (one pair-kernel launch per chunk and width class; Z^T / Q^T span the chunk's column AO set U);
    ``group_tiles``: row tiles per group of a chunk, whose Z^T = D[U, V_g] Phi_g^T and H[U, V_g] += Q^T Phi_g
    run on the group's own AO set V_g (the chunk-wide V costs U x V per point and V grows with the chunk);
    ``classes``: AO-width classes of the pair kernels."""
    from model.periodic.periodic_lattice import (check_minimum_image, image_box, is_orthorhombic,
                                                           nearest_image)
    dev = coordinates.device
    x = coordinates.detach().double()
    lengths = image_box(lattice, device=dev)
    if not is_orthorhombic(lattice):        # box rounding is the nearest image of any vector; reduced rounding is not
        check_minimum_image(lattice, options["cutoff"], "point-exchange pair cutoff")
    nao = int(table.nao)
    label, tiles = kd_tiles(x, tile_points)
    aoplan = build_plan(x, extended.detach().double(), table, tile_points=tile_points, tiling=(label, tiles))
    T = tile_points
    tile_index = torch.zeros(tiles, T, dtype=torch.long, device=dev)
    tile_valid = torch.zeros(tiles, T, dtype=torch.float64, device=dev)
    batch_tiles, widths = [], torch.zeros(tiles, dtype=torch.long)
    for batch in aoplan.batches:
        ids = label[batch.points[:, 0]]
        batch_tiles.append(ids)
        tile_index[ids] = batch.points
        tile_valid[ids] = batch.weight
        widths[ids.cpu()] = batch.ao_index.shape[1]
    # AO-width classes: batches (width-sorted tiles) split into ~equal tile counts, padded to the class maximum
    order = sorted(range(len(aoplan.batches)), key=lambda b: aoplan.batches[b].ao_index.shape[1])
    counts = [aoplan.batches[b].points.shape[0] for b in order]
    total, acc, cls_of_batch, current = sum(counts), 0, {}, 0
    for b, n in zip(order, counts):
        if acc >= (current + 1) * total / classes and current < classes - 1:
            current += 1
        cls_of_batch[b] = current
        acc += n
    used = sorted(set(cls_of_batch.values()))
    remap = {c: i for i, c in enumerate(used)}
    cls_of_batch = {b: remap[c] for b, c in cls_of_batch.items()}
    ncls = len(used)
    cls_width = [0] * ncls
    cls_count = [0] * ncls
    for b, c in cls_of_batch.items():
        cls_width[c] = max(cls_width[c], aoplan.batches[b].ao_index.shape[1])
        cls_count[c] += aoplan.batches[b].points.shape[0]
    cls_width = [width_round * ((w + width_round - 1) // width_round) for w in cls_width]
    tile_class = torch.zeros(tiles, dtype=torch.long, device=dev)
    tile_slot = torch.zeros(tiles, dtype=torch.long, device=dev)
    cls_ao = [torch.full((n, w), nao, dtype=torch.long, device=dev) for n, w in zip(cls_count, cls_width)]
    cls_phi = [torch.zeros(n, T, w, dtype=dtype, device=dev) for n, w in zip(cls_count, cls_width)]
    fill = [0] * ncls
    x32, e32 = x.to(dtype), extended.detach().to(dtype)
    for b, batch in enumerate(aoplan.batches):
        c = cls_of_batch[b]
        ids = batch_tiles[b]
        nb, wb = batch.points.shape[0], batch.ao_index.shape[1]
        slots = torch.arange(fill[c], fill[c] + nb, device=dev)
        fill[c] += nb
        tile_class[ids], tile_slot[ids] = c, slots
        pad = batch.ao_atom == table.natm
        cls_ao[c][slots, :wb] = torch.where(pad, torch.full_like(batch.ao_index, nao), batch.ao_index)
        phi, _, _ = eval_batch_ao(batch, table, x32, e32, gradient=False)
        cls_phi[c][slots, :, :wb] = phi.to(dtype)
    # compact every tile's AO list (real AOs first): the kernels loop over a tile's own width, not its class width
    cls_perm, cls_wid = [], []
    for c in range(ncls):
        valid = cls_ao[c] < nao
        perm = torch.argsort((~valid).to(torch.int8), dim=1, stable=True)
        cls_ao[c] = torch.gather(cls_ao[c], 1, perm)
        cls_phi[c] = torch.gather(cls_phi[c], 2, perm[:, None, :].expand(-1, T, -1)).contiguous()
        cls_perm.append(perm)
        cls_wid.append(valid.sum(1).int().contiguous())
    xt = x[tile_index]
    wt = weights.detach().double()[tile_index] * tile_valid
    centre, radius = _tile_spheres(xt, tile_valid)
    # tile pairs r <= s with sphere distance below the pair cutoff (exact nearest image of the centres: a pair of
    # points within the cutoff has some image of its tile centres within the cutoff plus both radii)
    cutoff = float(options["cutoff"])
    rows, cols = [], []
    ar = torch.arange(tiles, device=dev)
    for t0 in range(0, tiles, 1024):
        d = nearest_image(centre[t0:t0 + 1024, None] - centre[None], lattice.detach().double())
        near = (d.norm(dim=-1) - radius[t0:t0 + 1024, None] - radius[None]) < cutoff
        near &= ar[None] >= ar[t0:t0 + 1024, None]
        r_, s_ = torch.nonzero(near, as_tuple=True)
        rows.append(r_ + t0)
        cols.append(s_)
    pr, ps = torch.cat(rows), torch.cat(cols)
    chunk_of = pr // chunk_tiles
    key = (chunk_of * ncls + tile_class[ps]) * tiles * tiles + pr * tiles + ps
    perm = torch.argsort(key)
    pr, ps, chunk_of = pr[perm], ps[perm], chunk_of[perm]
    pc = tile_class[ps]
    nchunks = (tiles + chunk_tiles - 1) // chunk_tiles
    group_counts = torch.bincount(chunk_of * ncls + pc, minlength=nchunks * ncls).cpu().tolist()
    tile_ao = torch.full((tiles, max(cls_width)), nao, dtype=torch.long, device=dev)
    for c in range(ncls):
        members = torch.nonzero(tile_class == c).flatten()
        tile_ao[members, :cls_width[c]] = cls_ao[c][tile_slot[members]]
    ar_t = torch.arange(T, device=dev)
    # every chunk's column AO set U and every group's row AO set V_g from presence tables (sorted, as torch.unique),
    # the groups' dense AO-value blocks filled per width class for all groups at once: a few host synchronizations
    # per plan instead of ~40 per chunk (torch.unique, boolean masks, any())
    width_ao = tile_ao.shape[1]
    per_chunk = (chunk_tiles + group_tiles - 1) // group_tiles             # groups of a chunk (the last one shorter)
    g_start, g_tiles = [], []
    for k in range(nchunks):
        t0, t1 = k * chunk_tiles, min(tiles, (k + 1) * chunk_tiles)
        for g0 in range(t0, t0 + per_chunk * group_tiles, group_tiles):
            g_start.append(g0)
            g_tiles.append(max(0, min(t1, g0 + group_tiles) - g0))
    ngroups = len(g_start)
    ar_tiles = torch.arange(tiles, device=dev)
    tile_group = (ar_tiles // chunk_tiles) * per_chunk + (ar_tiles % chunk_tiles) // group_tiles
    g_start_dev = torch.as_tensor(g_start, device=dev)
    pres_v = torch.zeros(ngroups, nao + 1, dtype=torch.bool, device=dev)
    pres_v[tile_group[:, None].expand(-1, width_ao), tile_ao] = True
    pres_v = pres_v[:, :nao]
    ct = torch.zeros(nchunks, tiles, dtype=torch.float32, device=dev)
    ct[chunk_of, ps] = 1.0
    onehot = torch.zeros(tiles, nao + 1, dtype=torch.float32, device=dev)
    onehot[torch.arange(tiles, device=dev)[:, None].expand(-1, width_ao), tile_ao] = 1.0
    pres_u = (ct @ onehot)[:, :nao] > 0
    v_rank = torch.cumsum(pres_v, 1) - 1
    v_count = pres_v.sum(1)
    lut_v = torch.cat([torch.where(pres_v, v_rank, v_count[:, None]), v_count[:, None]], 1)    # [G, nao + 1]
    v_all = torch.nonzero(pres_v)[:, 1]
    u_all = torch.nonzero(pres_u)[:, 1]
    tile_class_host = tile_class.cpu()
    gc_counts = torch.bincount(tile_group.cpu() * ncls + tile_class_host, minlength=ngroups * ncls).tolist()
    v_counts, u_counts = v_count.cpu().tolist(), pres_u.sum(1).cpu().tolist()
    v_off = [0]
    for n_ in v_counts:
        v_off.append(v_off[-1] + n_)
    u_off = [0]
    for n_ in u_counts:
        u_off.append(u_off[-1] + n_)
    d_off = [0]
    for g in range(ngroups):
        d_off.append(d_off[-1] + g_tiles[g] * T * (v_counts[g] + 1))
    dense_all = torch.zeros(d_off[-1], dtype=dtype, device=dev)
    d_off_dev = torch.as_tensor(d_off[:-1], device=dev)
    width_dev = torch.as_tensor(v_counts, device=dev) + 1
    class_members, class_vpos = [], []
    for c in range(ncls):
        members = torch.nonzero(tile_class == c).flatten()          # ascending tiles of class c
        slots = tile_slot[members]
        g = tile_group[members]
        vpos = torch.gather(lut_v[g], 1, cls_ao[c][slots])                            # [m, W_c]
        idx = (d_off_dev[g][:, None, None]
               + ((members - g_start_dev[g])[:, None, None] * T + ar_t[None, :, None]) * width_dev[g][:, None, None]
               + vpos[:, None, :])
        dense_all.index_add_(0, idx.reshape(-1), cls_phi[c][slots].reshape(-1))
        class_members.append((members, slots))
        class_vpos.append(vpos)
    # per group and class: the class members' rows (members are ascending, groups consecutive).  The per-chunk pair
    # lists and member rows are slices of tensors formed once for all chunks (chunk-local indices, int32 copies,
    # pair factors: the same values as per-slice ops, ~10 launches per (chunk, class) fewer)
    member_start = [0] * ncls
    pr_local = pr - chunk_of * chunk_tiles
    ps_slot = tile_slot[ps]
    pair_f = torch.where(pr == ps, 1.0, 2.0).to(dtype)
    pr_local32, pr32, ps_slot32, ps32, pair_f32 = pr_local.int(), pr.int(), ps_slot.int(), ps.int(), pair_f.float()
    members_local = [m_ - (m_ // chunk_tiles) * chunk_tiles for m_, _ in class_members]
    chunks, start = [], 0
    stats_v, stats_u, stats_pairs = [], [], []
    group_bytes = 0
    for k in range(nchunks):
        t0, t1 = k * chunk_tiles, min(tiles, (k + 1) * chunk_tiles)
        pairs, pairs32 = [], []
        for c in range(ncls):
            n = group_counts[k * ncls + c]
            if n == 0:
                continue
            sl = slice(start, start + n)
            start += n
            pairs.append((c, pr_local[sl], ps_slot[sl], ps[sl], pair_f[sl]))
            pairs32.append((c, pr_local32[sl], pr32[sl], ps_slot32[sl], ps32[sl], pair_f32[sl]))
        u = u_all[u_off[k]:u_off[k + 1]]
        groups = []
        for j, g0 in enumerate(range(t0, t1, group_tiles)):
            g = k * per_chunk + j
            g1 = g0 + g_tiles[g]
            nv = v_counts[g]
            v = v_all[v_off[g]:v_off[g + 1]]
            rows = []
            for c in range(ncls):
                m = gc_counts[g * ncls + c]
                if m == 0:
                    continue
                members, slots = class_members[c]
                a, b_ = member_start[c], member_start[c] + m
                member_start[c] = b_
                rows.append((c, members_local[c][a:b_], slots[a:b_], class_vpos[c][a:b_]))
            phi = dense_all[d_off[g]:d_off[g + 1]].view((g1 - g0) * T, nv + 1)[:, :nv].contiguous()
            group_bytes += phi.numel() * phi.element_size()
            groups.append(_Group(l0=g0 - t0, l1=g1 - t0, v=v, phi=phi, rows=rows))
            stats_v.append(nv)
        chunks.append(_Chunk(t0=t0, t1=t1, u=u, groups=groups, pairs=pairs, pairs32=pairs32))
        stats_u.append(len(u)); stats_pairs.append(sum(len(p[1]) for p in pairs))
    del dense_all
    local_ao = (tile_ao < nao).sum(1).double()
    stats = dict(points=len(x), tiles=tiles, tile_points=T, chunks=nchunks, chunk_tiles=chunk_tiles, classes=ncls,
                 class_widths=cls_width, class_tiles=cls_count, local_ao_mean=float(local_ao.mean()),
                 local_ao_max=int(local_ao.max()), tile_radius_mean_bohr=float(radius.mean()),
                 tile_pairs=int(len(pr)), column_points_per_point=float(len(pr)) * T / max(len(x), 1),
                 group_tiles=group_tiles, v_mean=sum(stats_v) / len(stats_v), u_mean=sum(stats_u) / nchunks,
                 u_max=max(stats_u), group_phi_gb=group_bytes / 1e9,
                 ao_threshold=float(table.threshold), nao=nao,
                 phi_gb=sum(p.numel() for p in cls_phi) * torch.finfo(dtype).bits / 8 / 1e9)
    s2 = (float(options["width"]) * wt.abs().clamp_min(1e-18).pow(1.0 / 3.0)).square()
    return AOExchangePlan(tile_points=T, tiles=tiles, points=len(x), nao=nao, lengths=lengths, tile_index=tile_index,
                          tile_valid=tile_valid, x=xt.to(dtype).contiguous(), w=wt.to(dtype).contiguous(),
                          aoplan=aoplan, batch_tiles=batch_tiles, tile_class=tile_class, tile_slot=tile_slot,
                          cls_ao=cls_ao, cls_phi=cls_phi, cls_ao32=[a.int().contiguous() for a in cls_ao],
                          cls_width=cls_wid, cls_perm=cls_perm,
                          s2=s2.to(dtype).contiguous(), chunks=chunks, options=dict(options), stats=stats,
                          batch_class=[cls_of_batch[b] for b in range(len(aoplan.batches))])


# ----------------------------------------------------------------------------------------------------------------
# sweeps
# ----------------------------------------------------------------------------------------------------------------
def _lut_u(plan, ch):
    """AO -> position in the chunk's column set U (|U|: absent); formed once per chunk and plan (every evaluation and
    force sweep of the geometry reuses it)."""
    lut = ch.__dict__.get("_lut_u")
    if lut is None:
        lut = torch.full((plan.nao + 1,), len(ch.u), dtype=torch.long, device=ch.u.device)
        lut[ch.u] = torch.arange(len(ch.u), device=ch.u.device)
        ch._lut_u = lut
    return lut


def _gather_index(plan, ch, lut_u, c, local, slots):
    """Rows of Z^T / Q^T viewed as [(|U| + 1) R, T] (row u R + r) for the column AOs of a batch of tile pairs."""
    pos = lut_u[plan.cls_ao[c][slots]]                                              # [n, W]
    return (pos * (ch.t1 - ch.t0) + local[:, None]).reshape(-1)


def _block(d, ch, gr, dtype):
    """D[U, V_g] (a 2D gather: no nao-wide intermediate), cast to the GEMM precision (a no-op for a density cast
    once per evaluation, _cast)."""
    return d[ch.u[:, None], gr.v[None, :]].to(dtype)


def _cast(d, dtype):
    """The density in the GEMM precision, once per evaluation (the same values as casting each gathered block)."""
    return d.to(dtype)


def _eout_buffers(plan, count):
    """``count`` zeroed FP32 per-pair energy buffers for one evaluation and the offset of every (chunk, class) pair
    list in them (the pair kernels add into their slice; one FP64 sum per evaluation instead of three launches per
    chunk and class)."""
    offs = plan.__dict__.get("_eout_offsets")
    if offs is None:
        offs, n = [], 0
        for ch in plan.chunks:
            row = []
            for item in ch.pairs32 or []:
                row.append(n)
                n += int(item[1].shape[0])
            offs.append(row)
        plan._eout_offsets = offs
        plan._eout_total = n
    buf = torch.zeros(count, max(plan._eout_total, 1), dtype=torch.float32, device=plan.x.device)
    return buf, offs


def _z_chunk(plan, ch, d, dtype, precision):
    """Z^T [(|U| + 1) R, T] of one density: Z^T[:, group] = D[U, V_g] Phi_g^T per row-tile group (zero last AO row)."""
    T, R = plan.tile_points, ch.t1 - ch.t0
    z = torch.zeros(len(ch.u) + 1, R * T, dtype=dtype, device=ch.u.device)
    for gr in ch.groups:
        z[:-1, gr.l0 * T:gr.l1 * T] = _mm(_block(d, ch, gr, dtype), gr.phi.mT, precision)
    return z.view(-1, T)


def _h_chunk(plan, ch, qt, h, precision):
    """H[U, V_g] += Q^T[:, group] Phi_g per row-tile group."""
    T, R = plan.tile_points, ch.t1 - ch.t0
    q = qt.view(len(ch.u) + 1, R * T)[:-1]
    for gr in ch.groups:
        huv = _mm(q[:, gr.l0 * T:gr.l1 * T], gr.phi, precision)
        idx = (ch.u[:, None], gr.v[None, :])
        h.index_put_(idx, h[idx] + huv)


def _rowbar_chunk(plan, ch, qt, d, phibar, precision):
    """Row-side dE/dPhi (unscaled): (Q D[U, V_g])[rows, own AOs] per row-tile group, into the class tables."""
    T, R = plan.tile_points, ch.t1 - ch.t0
    q = qt.view(len(ch.u) + 1, R * T)[:-1]
    dt = phibar[0].dtype
    for gr in ch.groups:
        rb = _mm(q[:, gr.l0 * T:gr.l1 * T].mT, _block(d, ch, gr, dt), precision)    # [G T, V_g]
        rb = torch.cat([rb, rb.new_zeros(rb.shape[0], 1)], 1).view(gr.l1 - gr.l0, T, -1)
        for c, local, slots, vpos in gr.rows:
            vals = torch.gather(rb[local - gr.l0], 2, vpos[:, None, :].expand(-1, T, -1))
            phibar[c].index_add_(0, slots, vals)


def _options(plan, o):
    """(options, minimum-image metric in the plan's dtype): the metric is converted once per plan, and a box keeps its
    lengths as host floats (scripts.periodic_ao_exchange_triton._metric read them back with three host
    synchronizations per kernel launch: 120 per W64 ROKS exchange evaluation)."""
    o = dict(plan.options, **(o or {}))
    lengths = plan.__dict__.get("_lengths_cast")
    if lengths is None:
        lengths = plan.lengths.to(plan.x.dtype)
        if lengths.dim() == 1:
            lengths._host_box = tuple(float(v) for v in lengths.tolist())
        plan._lengths_cast = lengths
    return o, lengths


def _triton_ready(o, plan):
    return o.get("backend", "triton") == "triton" and plan.x.is_cuda and plan.x.dtype == torch.float32


def _auto_precision():
    """FP32-accurate tile-pair GEMMs: 3xTF32 tensor cores on data-centre GPUs (A100, H100 / H200, B200: TF32 8-16x
    the FP32 FMA rate), FP32 FMA elsewhere (consumer GPUs: TF32 at the FP32 rate)."""
    major, minor = torch.cuda.get_device_capability()
    return "tf32x3" if (major, minor) == (8, 0) or major in (9, 10) else "ieee"


def _precisions(o):
    """(rho, action) tile-pair GEMM precisions ("ieee", "tf32x3", "tf32" or "auto").  Plain TF32 is not used by
    default: in the AO form it puts 1.5e-5 Ha into the OV block at W64 (FP32: 6e-8)."""
    rho, act = o.get("rho_precision", "auto"), o.get("action_precision", "auto")
    return (_auto_precision() if rho == "auto" else rho), (_auto_precision() if act == "auto" else act)


def _lut32(plan, ch):
    lut = ch.__dict__.get("_lut32")
    if lut is None:
        lut = torch.full((plan.nao + 1,), len(ch.u), dtype=torch.int32, device=ch.u.device)
        lut[ch.u] = torch.arange(len(ch.u), dtype=torch.int32, device=ch.u.device)
        ch._lut32 = lut
    return lut


@torch.no_grad()
def ao_exchange(plan, densities, options=None, *, operator=True, max_pairs=None):
    """Energies E_i = -(alpha/4) sum w w G rho_i^2 and operators F_i = dE/dD_i = -(alpha/2) Phi^T (G o rho_i) Phi
    (FP64 [nao, nao]) of AO deformation densities D_i (symmetric, [n, nao, nao] or a list) on one plan.  Several
    densities share the chunk set-up (linear response, spin channels)."""
    o, lengths = _options(plan, options)
    dt = plan.x.dtype
    dens = [d.double() for d in (densities if isinstance(densities, (list, tuple)) else densities.reshape(
        -1, plan.nao, plan.nao).unbind(0))]
    nd = len(dens)
    dev = plan.x.device
    T = plan.tile_points
    triton_path = _triton_ready(o, plan)
    if triton_path:
        from scripts.periodic_ao_exchange_triton import pair_forward
    fused, wwg = _kernel("m"), _kernel("wwg")
    energy = torch.zeros(nd, dtype=torch.float64, device=dev)
    h = [torch.zeros(plan.nao, plan.nao, dtype=dt, device=dev) for _ in range(nd)] if operator else None
    kw = dict(width=o["width"], rc=o["rc"], cutoff=o["cutoff"], taper=o["taper"])
    rho_prec, act_prec = _precisions(o)
    tf32 = "tf32" if act_prec == "tf32" else "ieee"
    max_pairs = max_pairs or int(o.get("max_pairs", 1024))
    dens_g = [_cast(d, dt) for d in dens]
    if triton_path:
        ebuf, eoffs = _eout_buffers(plan, nd)
    for k_ch, ch in enumerate(plan.chunks):
        R = ch.t1 - ch.t0
        lut_u = _lut_u(plan, ch)
        zt = [_z_chunk(plan, ch, d, dt, rho_prec) for d in dens_g]
        qt = [torch.zeros((len(ch.u) + 1) * R, T, dtype=dt, device=dev) for _ in range(nd)] if operator else None
        if triton_path:
            lut = _lut32(plan, ch)
            for (c, rl, rt, so, st, fo), e0 in zip(ch.pairs32, eoffs[k_ch]):
                for i in range(nd):
                    pair_forward(zt[i], qt[i] if operator else None, plan.cls_phi[c], plan.cls_ao32[c],
                                 plan.cls_width[c], lut, plan.x,
                                 plan.w, plan.s2, None, None, rl, rt, so, st, fo, ebuf[i, e0:e0 + len(rl)],
                                 rows_per_chunk=R,
                                 width=plan.cls_ao32[c].shape[1], u_count=len(ch.u), lengths=lengths,
                                 rc=o["rc"], cutoff=o["cutoff"], taper=o["taper"], tile_points=T,
                                 mode=1 if operator else 0, precision=rho_prec, action_precision=act_prec,
                                 **o.get("launch", {}))
        else:
            for c, local, slots, s_tiles, f in ch.pairs:
                for b0 in range(0, len(local), max_pairs):
                    sl = slice(b0, b0 + max_pairs)
                    lo, so, st, fo = local[sl], slots[sl], s_tiles[sl], f[sl]
                    n, wc = len(lo), plan.cls_ao[c].shape[1]
                    gidx = _gather_index(plan, ch, lut_u, c, lo, so)
                    phis = plan.cls_phi[c].index_select(0, so)                      # [n, T, W]
                    xr, xs = plan.x[ch.t0 + lo], plan.x[st]
                    wr, ws = plan.w[ch.t0 + lo], plan.w[st]
                    g = wwg(xr, xs, wr, ws, lengths, **kw) if nd > 1 else None
                    for i in range(nd):
                        zg = zt[i].index_select(0, gidx).view(n, wc, T)              # Z_r[:, U(s)]^T
                        with _Precision("ieee"):
                            rho = torch.bmm(zg.mT, phis.mT)                          # [n, T, T]
                        if g is None:
                            m, e = fused(xr, xs, wr, ws, rho, fo, lengths, **kw)
                        else:
                            m = g * rho
                            e = (m * rho).sum((1, 2)) * fo
                            m = m * (0.5 * fo)[:, None, None]
                        energy[i] += e.double().sum()
                        if operator:
                            with _Precision(tf32):
                                at = torch.bmm(phis.mT, m.mT)                        # (M Phi_s)^T [n, W, T]
                            qt[i].index_add_(0, gidx, at.reshape(-1, T))
        if operator:
            for i in range(nd):
                _h_chunk(plan, ch, qt[i], h[i], act_prec)
    if triton_path:
        energy = energy + ebuf.double().sum(1)
    energy = -0.25 * o["alpha"] * energy
    if not operator:
        return energy, None
    focks = []
    for hi in h:
        k = hi.double()
        focks.append(-0.5 * o["alpha"] * (k + k.mT))
    return energy, focks


@torch.no_grad()
def ao_exchange_roks(plan, core_density, y_open, options=None, *, max_pairs=None):
    """ROKS S1 deformation exchange (scripts.periodic_point_exchange.point_exchange_roks with open_open = 0) in the
    AO basis: core deformation per spin D_c = C_c C_c^T - P0 / 2 (AO), open orbitals as point values y_open [P, 2].
    Returns (sum_det w E [scalar], core operator G_c = dE/dD_c [nao, nao], open point actions [P, 2] whose AO
    adjoint (Phi^T, scripts.periodic_point_exchange.point_table_adjoint) times -(alpha/2) gives dE/d(a a^T) a and
    dE/d(b b^T) b).  Channel weights: E = -(alpha/4) sum w w G (2 rho_c^2 + 2 rho_c (e_a + e_b)), e_x = y_x y_x^T."""
    o, lengths = _options(plan, options)
    dt = plan.x.dtype
    dev = plan.x.device
    T = plan.tile_points
    triton_path = _triton_ready(o, plan)
    if triton_path:
        from scripts.periodic_ao_exchange_triton import pair_forward
    kern = _kernel("roks")
    kw = dict(width=o["width"], rc=o["rc"], cutoff=o["cutoff"], taper=o["taper"])
    rho_prec, act_prec = _precisions(o)
    yo = (y_open.to(dt)[plan.tile_index] * plan.tile_valid[..., None].to(dt)).contiguous()   # [tiles, T, 2]
    act_o = torch.zeros_like(yo)
    energy = torch.zeros((), dtype=torch.float64, device=dev)
    h = torch.zeros(plan.nao, plan.nao, dtype=dt, device=dev)
    max_pairs = max_pairs or int(o.get("max_pairs", 1024))
    d = core_density.double()
    d_g = _cast(d, dt)
    if triton_path:
        ebuf, eoffs = _eout_buffers(plan, 1)
    for k_ch, ch in enumerate(plan.chunks):
        R = ch.t1 - ch.t0
        lut_u = _lut_u(plan, ch)
        zt = _z_chunk(plan, ch, d_g, dt, rho_prec)
        qt = torch.zeros_like(zt)
        if triton_path:
            lut = _lut32(plan, ch)
            for (c, rl, rt, so, st, fo), e0 in zip(ch.pairs32, eoffs[k_ch]):
                pair_forward(zt, qt, plan.cls_phi[c], plan.cls_ao32[c], plan.cls_width[c], lut, plan.x, plan.w,
                             plan.s2, yo, act_o, rl,
                             rt, so, st, fo, ebuf[0, e0:e0 + len(rl)], rows_per_chunk=R,
                             width=plan.cls_ao32[c].shape[1],
                             u_count=len(ch.u), lengths=lengths, rc=o["rc"], cutoff=o["cutoff"],
                             taper=o["taper"], tile_points=T, mode=2, precision=rho_prec, action_precision=act_prec,
                             **o.get("launch", {}))
        else:
            for c, local, slots, s_tiles, f in ch.pairs:
                for b0 in range(0, len(local), max_pairs):
                    sl = slice(b0, b0 + max_pairs)
                    lo, so, st, fo = local[sl], slots[sl], s_tiles[sl], f[sl]
                    n, wc = len(lo), plan.cls_ao[c].shape[1]
                    gidx = _gather_index(plan, ch, lut_u, c, lo, so)
                    phis = plan.cls_phi[c].index_select(0, so)
                    rt = ch.t0 + lo
                    zg = zt.index_select(0, gidx).view(n, wc, T)
                    with _Precision("ieee"):
                        rho = torch.bmm(zg.mT, phis.mT)
                        e = torch.bmm(yo[rt], yo[st].mT)                            # e_a + e_b [n, T, T]
                    mc, mo, en = kern(plan.x[rt], plan.x[st], plan.w[rt], plan.w[st], rho, e, fo, lengths, **kw)
                    energy += en.double().sum()
                    with _Precision("ieee"):
                        at = torch.bmm(phis.mT, mc.mT)
                        qt.index_add_(0, gidx, at.reshape(-1, T))
                        act_o.index_add_(0, rt, torch.bmm(mo, yo[st]))
                        off = (fo > 1.5).to(dt)[:, None, None]
                        act_o.index_add_(0, st, torch.bmm((mo * off).mT, yo[rt]))
        _h_chunk(plan, ch, qt, h, act_prec)
    if triton_path:
        energy = energy + ebuf[0].double().sum()
    energy = -0.25 * o["alpha"] * energy
    k = h.double()
    g_core = -0.5 * o["alpha"] * (k + k.mT)
    out = torch.zeros(plan.points + 1, 2, dtype=torch.float64, device=dev)
    flat = torch.where(plan.tile_valid > 0, plan.tile_index, torch.full_like(plan.tile_index, plan.points))
    out.index_add_(0, flat.reshape(-1), act_o.reshape(-1, 2).double())
    return energy, g_core, out[:plan.points]


# ----------------------------------------------------------------------------------------------------------------
# forces
# ----------------------------------------------------------------------------------------------------------------
def _phi_bars_to_geometry(plan, phibar, coordinates, extended):
    """dE/dx (points) and dE/dR (extended AO centres) from dE/dPhi in the class layout."""
    dev = coordinates.device
    c_bar = torch.zeros(plan.points, 3, dtype=torch.float64, device=dev)
    a_bar = torch.zeros(plan.aoplan.table.natm + 1, 3, dtype=torch.float64, device=dev)
    x32, e32 = coordinates.detach().to(plan.x.dtype), extended.detach().to(plan.x.dtype)
    for b, (batch, ids) in enumerate(zip(plan.aoplan.batches, plan.batch_tiles)):
        _, dphi, _ = eval_batch_ao(batch, plan.aoplan.table, x32, e32, gradient=True)      # [B, 3, T, n]
        wb = dphi.shape[-1]
        slots = plan.tile_slot[ids]
        if plan.batch_class is not None:
            # every tile of an aoplan batch belongs to the batch's width class (build_ao_exchange_plan): no per-batch
            # torch.unique and class masks (three host synchronizations per batch)
            c = plan.batch_class[b]
            full = torch.zeros(len(ids), plan.tile_points, plan.cls_ao[c].shape[1], dtype=dphi.dtype, device=dev)
            full.scatter_(2, plan.cls_perm[c][slots][:, None, :].expand(-1, plan.tile_points, -1),
                          phibar[c][slots].to(dphi.dtype))
            z = full[:, :, :wb]
        else:
            cls = plan.tile_class[ids]
            z = torch.empty(len(ids), plan.tile_points, wb, dtype=dphi.dtype, device=dev)
            for c in torch.unique(cls).tolist():
                sel = cls == c
                full = torch.zeros(int(sel.sum()), plan.tile_points, plan.cls_ao[c].shape[1], dtype=dphi.dtype,
                                   device=dev)
                perm = plan.cls_perm[c][slots[sel]]
                full.scatter_(2, perm[:, None, :].expand(-1, plan.tile_points, -1),
                              phibar[c][slots[sel]].to(dphi.dtype))
                z[sel] = full[:, :, :wb]
        z = z * batch.weight[..., None].to(z.dtype)
        loc = z[:, None] * dphi                                                    # [B, 3, T, n]
        c_bar.index_add_(0, batch.points.reshape(-1), loc.sum(-1).permute(0, 2, 1).reshape(-1, 3).double())
        a_bar.index_add_(0, batch.ao_atom.reshape(-1), -loc.sum(2).permute(0, 2, 1).reshape(-1, 3).double())
    return c_bar, a_bar[:plan.aoplan.table.natm]


def _tile_bars_to_points(plan, bars):
    """Sum per-tile-slot bars [tiles, T, ...] onto the points (padding slots dropped)."""
    flat = torch.where(plan.tile_valid > 0, plan.tile_index, torch.full_like(plan.tile_index, plan.points))
    out = torch.zeros((plan.points + 1,) + bars.shape[2:], dtype=torch.float64, device=bars.device)
    out.index_add_(0, flat.reshape(-1), bars.reshape((-1,) + bars.shape[2:]).double())
    return out[:plan.points]


def _colbar_segments(plan):
    """Per chunk and width class: the off-diagonal tile pairs grouped by column-tile slot for the backward's column
    side (scripts/periodic_ao_exchange_triton._pair_colbar_owner): (perm [pairs] int32 pair indices of the launch,
    seg [segments + 1] int32 offsets into perm, seg_so [segments] int32 slots), formed once per plan for all launches
    (two host synchronizations)."""
    cached = getattr(plan, "_colbar_segments", None)
    if cached is not None:
        return cached
    dev = plan.x.device
    entries = [pr for ch in plan.chunks for pr in ch.pairs32]
    sizes = torch.tensor([len(pr[1]) for pr in entries], device=dev)
    so = torch.cat([pr[3].long() for pr in entries])
    f = torch.cat([pr[5] for pr in entries])
    eid = torch.repeat_interleave(torch.arange(len(entries), device=dev), sizes)
    local = torch.arange(len(so), device=dev) - (torch.cumsum(sizes, 0) - sizes)[eid]
    off = f > 1.5
    width = int(plan.tiles) + 1
    key = (eid * width + so)[off]
    order = torch.argsort(key, stable=True)
    key, local = key[order], local[off][order]
    uniq, counts = torch.unique_consecutive(key, return_counts=True)
    seg_start = torch.cumsum(counts, 0) - counts
    seg_entry = uniq // width
    seg_counts = torch.bincount(seg_entry, minlength=len(entries)).cpu().tolist()
    pair_counts = torch.bincount(eid[off], minlength=len(entries)).cpu().tolist()
    out, s0, p0 = [], 0, 0
    for nseg, npair in zip(seg_counts, pair_counts):
        seg = torch.cat([seg_start[s0:s0 + nseg] - p0, torch.tensor([npair], device=dev)]).int()
        out.append((local[p0:p0 + npair].int(), seg, (uniq[s0:s0 + nseg] % width).int()))
        s0 += nseg
        p0 += npair
    plan._colbar_segments = out
    return out


def _backward_sweep(plan, density, scale, o, lengths, *, roks_open=None):
    """Kernel bars (per tile slot) and dE/dPhi (class layout) of the closed-shell energy (``roks_open`` None) or the
    ROKS weighted energy (open point values [tiles, T, 2]; also returns their bars)."""
    dt = plan.x.dtype
    dev = plan.x.device
    T = plan.tile_points
    kw = dict(width=o["width"], rc=o["rc"], cutoff=o["cutoff"], taper=o["taper"])
    roks = roks_open is not None
    triton_path = _triton_ready(o, plan)
    mode = o.get("backward", "auto")
    if mode == "auto":
        # the split kernels were tuned with FP32 dots (RTX 5090: 140 -> 81 ms); data-centre GPUs run their dots in
        # 3xTF32, where the fused kernel is faster (H200 W64 S1 force_exchange_points 0.44 -> 0.20 s)
        cap = torch.cuda.get_device_capability(dev) if dev.type == "cuda" else (0, 0)
        mode = "fused" if cap in ((8, 0), (9, 0), (10, 0)) else "split"
    split = mode == "split"
    if triton_path:
        from scripts.periodic_ao_exchange_triton import pair_backward, pair_backward_split
        launch = dict(o.get("launch", {}))
        mbuf = None
        segments = iter(_colbar_segments(plan)) if split else None
    kern = _kernel("roks_bwd" if roks else "bwd")
    bx = torch.zeros_like(plan.x)
    bw = torch.zeros_like(plan.w)
    phibar = [torch.zeros_like(p) for p in plan.cls_phi]
    by = torch.zeros_like(roks_open) if roks else None
    max_pairs = int(o.get("max_pairs", 1024))
    hscale = -0.25 * o["alpha"] * scale
    rho_prec, _ = _precisions(o)
    d = density.double()
    d_g = _cast(d, dt)
    for ch in plan.chunks:
        R = ch.t1 - ch.t0
        lut_u = _lut_u(plan, ch)
        zt = _z_chunk(plan, ch, d_g, dt, rho_prec)
        qt = torch.zeros_like(zt)
        if triton_path:
            lut = _lut32(plan, ch)
            for c, rl, rt, so, st, fo in ch.pairs32:
                kw = dict(rows_per_chunk=R, width=plan.cls_ao32[c].shape[1], u_count=len(ch.u), lengths=lengths,
                          rc=o["rc"], cutoff=o["cutoff"], taper=o["taper"], hscale=hscale, tile_points=T, roks=roks,
                          precision=rho_prec)
                if split:
                    # (options "backward": "split", default) M of the pairs in a work buffer, the column side by a
                    # second kernel that reads it transposed, per column tile (no atomics)
                    need = len(rl) * T * T
                    if mbuf is None or mbuf.numel() < need:
                        mbuf = torch.empty(need, dtype=dt, device=dev)
                    pair_backward_split(zt, qt, plan.cls_phi[c], phibar[c], plan.cls_ao32[c], plan.cls_width[c], lut,
                                        plan.x, plan.w, plan.s2, roks_open, bx, bw, by, rl, rt, so, st, fo, mbuf,
                                        segments=next(segments), **kw, **launch)
                else:
                    pair_backward(zt, qt, plan.cls_phi[c], phibar[c], plan.cls_ao32[c], plan.cls_width[c], lut,
                                  plan.x, plan.w, plan.s2, roks_open, bx, bw, by, rl, rt, so, st, fo, **kw, **launch)
        else:
            for c, local, slots, s_tiles, f in ch.pairs:
                for b0 in range(0, len(local), max_pairs):
                    sl = slice(b0, b0 + max_pairs)
                    lo, so, st, fo = local[sl], slots[sl], s_tiles[sl], f[sl]
                    n, wc = len(lo), plan.cls_ao[c].shape[1]
                    gidx = _gather_index(plan, ch, lut_u, c, lo, so)
                    phis = plan.cls_phi[c].index_select(0, so)
                    rt = ch.t0 + lo
                    zg = zt.index_select(0, gidx).view(n, wc, T)
                    with _Precision("ieee"):
                        rho = torch.bmm(zg.mT, phis.mT)
                    if roks:
                        with _Precision("ieee"):
                            e = torch.bmm(roks_open[rt], roks_open[st].mT)
                        gxr, gxc, gwr, gwc, m, mo = kern(plan.x[rt], plan.x[st], plan.w[rt], plan.w[st], rho, e,
                                                         hscale * fo, lengths, **kw)
                    else:
                        gxr, gxc, gwr, gwc, m = kern(plan.x[rt], plan.x[st], plan.w[rt], plan.w[st], rho,
                                                     hscale * fo, lengths, **kw)
                    bx.index_add_(0, rt, gxr); bx.index_add_(0, st, gxc)
                    bw.index_add_(0, rt, gwr); bw.index_add_(0, st, gwc)
                    off = (fo > 1.5).to(dt)[:, None, None]
                    with _Precision("ieee"):
                        # dE/dPhi_p = 2 sum_q Gamma_pq Z_q: row side through Q (all pairs), column side here
                        qt.index_add_(0, gidx, torch.bmm(phis.mT, m.mT).reshape(-1, T))
                        phibar[c].index_add_(0, so, torch.bmm((m * off).mT, zg.mT))
                        if roks:
                            by.index_add_(0, rt, torch.bmm(mo, roks_open[st]))
                            by.index_add_(0, st, torch.bmm((mo * off).mT, roks_open[rt]))
        _rowbar_chunk(plan, ch, qt, d, phibar, rho_prec)
    return bx, bw, phibar, by


class AOExchangeEnergy(torch.autograd.Function):
    """E[D] (closed shell, D = P - P0 fixed) differentiable in point coordinates [P, 3], weights [P] and extended
    AO centres [N_ext, 3] (one recomputing backward sweep)."""

    @staticmethod
    def forward(ctx, coordinates, weights, extended, density, plan, options, value=None):
        ctx.save_for_backward(coordinates, weights, extended, density)
        ctx.plan, ctx.options = plan, options
        if value is None:
            value = float(ao_exchange(plan, [density], options, operator=False)[0][0])
        return torch.as_tensor(float(value), dtype=torch.float64, device=coordinates.device)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        coordinates, weights, extended, density = ctx.saved_tensors
        plan = ctx.plan
        o, lengths = _options(plan, ctx.options)
        scale = float(grad)
        bx, bw, phibar, _ = _backward_sweep(plan, density, scale, o, lengths)
        for p in phibar:
            p.mul_(-o["alpha"] * scale)
        c_bar, a_bar = _phi_bars_to_geometry(plan, phibar, coordinates, extended)
        c_bar = c_bar + _tile_bars_to_points(plan, bx * plan.tile_valid[..., None].to(bx.dtype))
        w_bar = _tile_bars_to_points(plan, bw * plan.tile_valid.to(bw.dtype))
        return (c_bar.to(coordinates.dtype), w_bar.to(weights.dtype), a_bar.to(extended.dtype), None, None, None,
                None)


def ao_exchange_energy(coordinates, weights, extended, density, plan, options=None, value=None):
    return AOExchangeEnergy.apply(coordinates, weights, extended, density, plan, options, value)


class AOExchangeROKS(torch.autograd.Function):
    """sum_det w E of the ROKS channels (ao_exchange_roks) at fixed core density and open orbitals, differentiable in
    point coordinates, weights, extended AO centres (through the core density's AO values) and the open point values
    y_open [P, 2] (to be chained through their point tables)."""

    @staticmethod
    def forward(ctx, coordinates, weights, extended, y_open, core_density, plan, options, value):
        ctx.save_for_backward(coordinates, weights, extended, y_open, core_density)
        ctx.plan, ctx.options = plan, options
        return torch.as_tensor(float(value), dtype=torch.float64, device=coordinates.device)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        coordinates, weights, extended, y_open, core_density = ctx.saved_tensors
        plan = ctx.plan
        o, lengths = _options(plan, ctx.options)
        scale = float(grad)
        dt = plan.x.dtype
        yo = y_open.detach().to(dt)[plan.tile_index] * plan.tile_valid[..., None].to(dt)
        bx, bw, phibar, by = _backward_sweep(plan, core_density, scale, o, lengths, roks_open=yo)
        # Gamma = -(alpha/4) G (4 rho + 2 e): dE/dPhi = 2 Gamma Z = -alpha G (2 rho + e) Z; dE/dy = -alpha G rho y
        for p in phibar:
            p.mul_(-o["alpha"] * scale)
        c_bar, a_bar = _phi_bars_to_geometry(plan, phibar, coordinates, extended)
        valid = plan.tile_valid.to(dt)
        c_bar = c_bar + _tile_bars_to_points(plan, bx * valid[..., None])
        w_bar = _tile_bars_to_points(plan, bw * valid)
        y_bar = _tile_bars_to_points(plan, (-o["alpha"] * scale) * by * valid[..., None])
        return (c_bar.to(coordinates.dtype), w_bar.to(weights.dtype), a_bar.to(extended.dtype),
                y_bar.to(y_open.dtype), None, None, None, None)
