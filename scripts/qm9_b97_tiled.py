"""Linear-memory, linear-time tiled execution of the learned B97 quadrature (QM9 ML-B97K+J).

The accepted B97 term is E = sum_g w_g e_wB97X-D(rho(r_g), grad rho(r_g)) on the learned
point set (ColdComponentBoundary.b97_grid).  The dense path collocates every AO on every
point ([P, nao] values and [3, P, nao] gradients, FP64) and differentiates the whole
construction with one autograd tape.  This module evaluates the same scalar with

  * spatial tiles of T points (balanced k-d bisection: compact boxes, T points each);
  * per tile a screened local shell list: a shell is dropped when its value/gradient bound
    is below ``ao_threshold`` everywhere in the tile's bounding sphere;
  * AO values, gradients (and, for forces, Hessians) recomputed per tile batch, never
    stored for the whole grid; local density blocks gathered from P, operator blocks
    scattered back into a dense nao x nao matrix;
  * closed-form point adjoints: d E / d w_g = e_g, d E / d r_g and d E / d R_A through the
    AO centres (AO Hessians), so the nuclear force needs no global tape over AO tensors:
    the remaining tape (controller, saturation, Becke) only holds O(P) point tensors;
  * neighbour-list versions of the two O(P x N) / O(P x N^2) grid kernels (cell-aware
    saturation and the Becke partition) with C2 fade-out at the cutoff (smooth energies) and
    row-screened Becke products, installed only while the grid is built.

Everything stays in the dense path's point order (owner-major), so point-quantity
consumers (Gaussian-cell J charges q_g = w_g drho_g, ML-J pooling) can use the exported
coordinates, weights and point densities unchanged.  ``TiledPointFeatures`` is the
differentiable point-density interface for those consumers.

Exactness: with ``ao_threshold=0`` and neighbour cutoffs covering the system every
contraction equals the dense one up to summation order.
"""
from __future__ import annotations

import math
import numpy as np
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial

import torch
from torch.utils.checkpoint import checkpoint

BOHR_ANG = 0.529177210903
HESSIAN_PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))   # xx xy xz yy yz zz
_PAIR_INDEX = {(i, j): k for k, (i, j) in enumerate(HESSIAN_PAIRS)}
for (_i, _j), _k in list(_PAIR_INDEX.items()):
    _PAIR_INDEX[(_j, _i)] = _k


# ----------------------------------------------------------------------------------------
# Basis: shell groups (angular momentum, primitive count) with screening radii
# ----------------------------------------------------------------------------------------
@dataclass
class ShellGroup:
    angular: int
    primitives: int
    atom: torch.Tensor          # [S] long
    exps: torch.Tensor          # [S, K]
    coeffs: torch.Tensor        # [S, K]  (one contraction per entry)
    ao_start: torch.Tensor      # [S] long, first global AO index of the entry
    cutoff: torch.Tensor        # [S] bohr, screening radius
    powers: tuple
    transform: torch.Tensor     # [ncart, 2l+1]

    @property
    def components(self) -> int:
        return 2 * self.angular + 1


@dataclass
class ShellTable:
    groups: list
    nao: int
    natm: int
    ao_atom: torch.Tensor
    threshold: float


def _shell_bound(exps, coeffs, angular, transform, radius):
    """Upper bound of |phi| and |grad phi| of one contracted shell at distance >= radius."""
    scale = float(transform.abs().sum(0).max())
    r = radius
    e = torch.exp(-exps[None, :] * r[:, None].square())
    value = (coeffs.abs()[None] * e).sum(-1) * r.pow(angular) * scale
    deriv = (coeffs.abs()[None] * e * (2 * exps[None] * r[:, None])).sum(-1) * r.pow(angular) * scale
    if angular:
        deriv = deriv + (coeffs.abs()[None] * e).sum(-1) * angular * r.pow(angular - 1) * scale
    return torch.maximum(value, deriv)


_SHELL_TABLES: dict = {}


def build_shell_table(basis, threshold: float, device) -> ShellTable:
    """Shell groups of a model.grids.ao BasisData; ``threshold`` <= 0 keeps every shell everywhere.

    Memoized per basis object (composition templates are cached, so warm geometries of a molecule reuse the
    table; building it copies every shell to the host)."""
    key = (id(basis), float(threshold), str(device))
    cached = _SHELL_TABLES.get(key)
    if cached is not None and cached[0] is basis:
        return cached[1]
    table = _build_shell_table(basis, threshold, device)
    if len(_SHELL_TABLES) > 64:
        _SHELL_TABLES.clear()
    _SHELL_TABLES[key] = (basis, table)
    return table


def _build_shell_table(basis, threshold: float, device) -> ShellTable:
    entries = {}
    natm = int(basis.ao_atom.max()) + 1
    radius = torch.linspace(0.0, 80.0, 16001, dtype=torch.float64)
    start = 0
    for shell in basis.shells:
        exps = shell.exps.detach().double().cpu()
        coeffs = shell.coeffs.detach().double().cpu()
        transform = shell.cart_to_spherical.detach().double().cpu()
        width = 2 * shell.angular + 1
        for contraction in range(coeffs.shape[1]):
            c = coeffs[:, contraction]
            if threshold > 0:
                bound = _shell_bound(exps, c, shell.angular, transform, radius)
                above = torch.nonzero(bound >= threshold).flatten()
                cutoff = float(radius[int(above.max())] + 0.01) if len(above) else 0.0
            else:
                cutoff = math.inf
            key = (shell.angular, int(exps.numel()))
            entries.setdefault(key, []).append(
                (int(shell.ia), exps, c, start + contraction * width, cutoff, shell.cartesian_powers, transform))
        start += width * coeffs.shape[1]
    if start != basis.nao:
        raise ValueError("basis AO count mismatch")
    groups = []
    for (angular, primitives), rows in sorted(entries.items()):
        groups.append(ShellGroup(
            angular=angular, primitives=primitives,
            atom=torch.as_tensor([r[0] for r in rows], dtype=torch.long, device=device),
            exps=torch.stack([r[1] for r in rows]).to(device),
            coeffs=torch.stack([r[2] for r in rows]).to(device),
            ao_start=torch.as_tensor([r[3] for r in rows], dtype=torch.long, device=device),
            cutoff=torch.as_tensor([r[4] for r in rows], dtype=torch.float64, device=device),
            powers=rows[0][5], transform=rows[0][6].to(device)))
    return ShellTable(groups=groups, nao=int(basis.nao), natm=natm,
                      ao_atom=basis.ao_atom.to(device), threshold=float(threshold))


# ----------------------------------------------------------------------------------------
# Spatial tiles: balanced k-d bisection into tiles of exactly T points (one partial tile)
# ----------------------------------------------------------------------------------------
def _kd_level(x, node, arange, ones, nodes: int, tile_points: int):
    """One bisection level of kd_tiles: the child node of every point (integer ops and stable sorts: exact)."""
    count = torch.zeros(nodes, dtype=torch.long, device=x.device).scatter_add_(0, node, ones)
    tiles = (count + tile_points - 1) // tile_points
    index = node[:, None].expand(-1, 3)
    low = torch.full((nodes, 3), math.inf, dtype=x.dtype, device=x.device).scatter_reduce(0, index, x, "amin")
    high = torch.full((nodes, 3), -math.inf, dtype=x.dtype, device=x.device).scatter_reduce(0, index, x, "amax")
    axis = torch.nan_to_num(high - low, nan=0.0, posinf=0.0, neginf=0.0).argmax(-1)
    value = x.gather(1, axis[node][:, None])[:, 0]
    order = torch.argsort(value, stable=True)
    order = order[torch.argsort(node[order], stable=True)]
    sorted_node = node[order]
    first = torch.cumsum(count, 0) - count
    rank = arange - first[sorted_node]
    left = (tiles // 2) * tile_points
    child = 2 * sorted_node + ((tiles[sorted_node] >= 2) & (rank >= left[sorted_node])).long()
    return node.scatter(0, order, child)


_KD_COMPILED = {}


def _kd_level_fn(device):
    """_kd_level compiled (MLES_KD_COMPILE=1, default, CUDA): one level in a few fused kernels and the two sorts
    instead of ~45 launches; the same integer result.  None: eager."""
    if os.environ.get("MLES_KD_COMPILE", "1") != "1" or torch.device(device).type != "cuda":
        return None
    if "fn" not in _KD_COMPILED:
        from model.grids.becke import persistent_compile_cache
        persistent_compile_cache()
        _KD_COMPILED["fn"] = torch.compile(_kd_level, dynamic=True)
    return _KD_COMPILED["fn"]


def kd_tiles(coordinates: torch.Tensor, tile_points: int) -> tuple[torch.Tensor, int]:
    """Tile label of every point and the tile count.

    Balanced k-d bisection: a node holding k tiles' worth of points is split along its
    longest box axis after (k // 2) * T points, so every tile but one holds exactly T
    points.  ceil(log2(ceil(P / T))) levels; no host synchronization inside the loop."""
    x = coordinates.detach()
    points = len(x)
    total = max(1, (points + tile_points - 1) // tile_points)
    levels = int(math.ceil(math.log2(total))) if total > 1 else 0
    node = torch.zeros(points, dtype=torch.long, device=x.device)
    arange = torch.arange(points, device=x.device)
    ones = torch.ones(points, dtype=torch.long, device=x.device)
    compiled = _kd_level_fn(x.device)
    for level in range(levels):
        nodes = 1 << level
        if compiled is not None and nodes >= 2:
            node = compiled(x, node, arange, ones, nodes, tile_points)
            continue
        count = torch.zeros(nodes, dtype=torch.long, device=x.device).scatter_add_(0, node, ones)
        tiles = (count + tile_points - 1) // tile_points
        index = node[:, None].expand(-1, 3)
        low = torch.full((nodes, 3), math.inf, dtype=x.dtype, device=x.device).scatter_reduce(0, index, x, "amin")
        high = torch.full((nodes, 3), -math.inf, dtype=x.dtype, device=x.device).scatter_reduce(0, index, x, "amax")
        axis = torch.nan_to_num(high - low, nan=0.0, posinf=0.0, neginf=0.0).argmax(-1)
        value = x.gather(1, axis[node][:, None])[:, 0]
        order = torch.argsort(value, stable=True)
        order = order[torch.argsort(node[order], stable=True)]
        sorted_node = node[order]
        first = torch.cumsum(count, 0) - count
        rank = arange - first[sorted_node]
        left = (tiles // 2) * tile_points
        child = 2 * sorted_node + ((tiles[sorted_node] >= 2) & (rank >= left[sorted_node])).long()
        node = node.scatter(0, order, child)
    count = torch.zeros(1 << levels, dtype=torch.long, device=x.device).scatter_add_(0, node, ones)
    present = count > 0
    compact = torch.cumsum(present.long(), 0) - 1
    return compact[node], int(present.sum())


def refine_tiles(coordinates: torch.Tensor, label: torch.Tensor, tiles: int, max_radius: float):
    """Bisect every tile whose bounding radius exceeds ``max_radius`` (bohr) at its median along the longest box axis,
    until all tiles fit or hold one point.  Sparse diffuse points (outer shells of standard radial grids) otherwise
    form balanced k-d tiles spanning much of a periodic cell, whose screened AO sets reach every image AO.  Labels stay
    compact.  One host synchronization per level."""
    x = coordinates.detach()
    arange = torch.arange(len(x), device=x.device)
    while True:
        index = label[:, None].expand(-1, 3)
        low = torch.full((tiles, 3), math.inf, dtype=x.dtype, device=x.device).scatter_reduce(0, index, x, "amin")
        high = torch.full((tiles, 3), -math.inf, dtype=x.dtype, device=x.device).scatter_reduce(0, index, x, "amax")
        center = 0.5 * (low + high)
        radius = torch.zeros(tiles, dtype=x.dtype, device=x.device).scatter_reduce(
            0, label, (x - center[label]).norm(dim=-1), "amax")
        count = torch.bincount(label, minlength=tiles)
        split = (radius > max_radius) & (count > 1)
        n_split = int(split.sum())
        if n_split == 0:
            return label, tiles
        axis = (high - low).argmax(-1)
        value = x.gather(1, axis[label][:, None])[:, 0]
        order = torch.argsort(value, stable=True)
        order = order[torch.argsort(label[order], stable=True)]
        sorted_label = label[order]
        first = torch.cumsum(count, 0) - count
        rank = arange - first[sorted_label]
        upper = split[sorted_label] & (rank >= count[sorted_label] // 2)
        new_id = tiles + torch.cumsum(split.long(), 0) - 1
        label = label.scatter(0, order, torch.where(upper, new_id[sorted_label], sorted_label))
        tiles += n_split


# ----------------------------------------------------------------------------------------
# Execution plan: tiles, screened local shells, padded batches
# ----------------------------------------------------------------------------------------
@dataclass
class TileBatch:
    points: torch.Tensor        # [B, T] global point index (padding repeats the tile's first point)
    weight: torch.Tensor        # [B, T] 1 for real points, 0 for padding (float64)
    slots: list                 # per group [B, S_g] long (-1 = padding)
    ao_index: torch.Tensor      # [B, n] global AO index (padding -> 0, with zero AO values)
    ao_atom: torch.Tensor       # [B, n] AO centre atom (natm = padding)


@dataclass
class TiledPlan:
    table: ShellTable
    batches: list
    points: int
    tile_points: int
    tiles: int
    local_ao: torch.Tensor      # [tiles] screened AO count per tile
    stats: dict = field(default_factory=dict)


# Cap on the [B, n, n] local density block of a batch (B tiles x n local AOs): tiles of diffuse standard-grid points
# reach nearly every AO (n >> tile_points), where the B x T x n budget alone admits 40 GB blocks (control A1
# radial rules on W64).  2^31 elements = 17 GB in FP64: above any block the runtime forms on a 32 GB card (plans
# there unchanged).
MAX_BLOCK_ELEMENTS = int(os.environ.get("MLES_TILED_MAX_BLOCK_ELEMENTS", str(1 << 31)))


def _sparse_plan(tiles, table):
    """MLES_TILED_PLAN_SPARSE: "1" the CSR kept-shell lists, "0" the dense [tiles, shells] masks and index tables, "auto"
    (default) CSR only when the dense tables would hold more than MLES_TILED_PLAN_SPARSE_ENTRIES (default 4M) tile-shell
    entries (both give the identical plan, tests/test_tiled_plan_sparse.py).  The CSR slicing costs ~12 launches per
    (batch, shell group) and a host synchronization per group against 3 gathers for the dense tables: +1-2.7k
    launches per grid plan at 33-38 atoms, where the dense tables are a few MB."""
    mode = os.environ.get("MLES_TILED_PLAN_SPARSE", "auto").strip().lower()
    if mode in ("0", "1"):
        return mode == "1"
    shells = sum(int(group.atom.numel()) for group in table.groups)
    return int(tiles) * shells > int(float(os.environ.get("MLES_TILED_PLAN_SPARSE_ENTRIES", str(1 << 22))))


def build_plan(coordinates, positions, table: ShellTable, *, tile_points=128,
               batch_elements=1 << 21, max_batch_tiles=64, tile_chunk=2048, tiling=None,
               max_tile_radius=None) -> TiledPlan:
    """Detached execution topology for one geometry (points and AO screening).  ``tiling`` = kd_tiles(coordinates,
    tile_points) may be passed for points that do not move (uniform meshes).

    Host synchronizations: tile count, per-tile kept-shell counts (one transfer)."""
    x = coordinates.detach().double()
    r = positions.detach().double()
    device = x.device
    label, tiles = tiling if tiling is not None else kd_tiles(x, tile_points)
    if max_tile_radius is not None:            # opt-in (diffuse standard grids); runtime plans keep the k-d tiles
        label, tiles = refine_tiles(x, label, tiles, float(max_tile_radius))
    order = torch.argsort(label, stable=True)
    count = torch.zeros(tiles, dtype=torch.long, device=device).scatter_add_(0, label, torch.ones_like(label))
    first = torch.cumsum(count, 0) - count
    rank = torch.arange(len(x), device=device) - first[label[order]]
    grid_points = order[first][:, None].repeat(1, tile_points)
    grid_points[label[order], rank] = order
    weight = (torch.arange(tile_points, device=device)[None] < count[:, None]).double()
    index = label[:, None].expand(-1, 3)
    low = torch.full((tiles, 3), math.inf, dtype=x.dtype, device=device).scatter_reduce(0, index, x, "amin")
    high = torch.full((tiles, 3), -math.inf, dtype=x.dtype, device=device).scatter_reduce(0, index, x, "amax")
    center = 0.5 * (low + high)
    radius = torch.zeros(tiles, dtype=x.dtype, device=device).scatter_reduce(
        0, label, (x - center[label]).norm(dim=-1), "amax")
    # Screening: shell kept where its bound reaches the threshold inside the tile sphere.
    vector = os.environ.get("MLES_TILED_PLAN_VECTOR", "1") != "0"
    # MLES_TILED_PLAN_SPARSE (default 1): the kept shells of every tile as CSR lists (tile-major, ascending shells:
    # the order of the dense masks' stable argsort, so the same plan) instead of dense [tiles, S_g] masks and index
    # tables, whose memory grows as N^2 (tiles x shells: several GB of int64 tables at 1500 atoms)
    sparse = vector and _sparse_plan(tiles, table)
    kept, csr = [], []  # per group [tiles, S_g] bool (dense) or (offsets [tiles + 1], shells [K]) (sparse)
    group_counts = []
    for group in table.groups:
        rows, tile_ids, shell_ids = [], [], []
        centres = r[group.atom]
        for t0 in range(0, tiles, tile_chunk):
            c = center[t0:t0 + tile_chunk]
            d = torch.cdist(c, centres) - radius[t0:t0 + tile_chunk, None]
            mask = d < group.cutoff[None]
            if sparse:
                ti, si = torch.nonzero(mask, as_tuple=True)
                tile_ids.append(ti + t0)
                shell_ids.append(si)
            else:
                rows.append(mask)
        if sparse:
            ti, si = torch.cat(tile_ids), torch.cat(shell_ids)
            cnt = torch.bincount(ti, minlength=tiles)
            offsets = torch.zeros(tiles + 1, dtype=torch.long, device=device)
            offsets[1:] = torch.cumsum(cnt, 0)
            csr.append((offsets, si))
            group_counts.append(cnt)
        else:
            kept.append(torch.cat(rows))
            group_counts.append(kept[-1].sum(-1))
    counts = torch.stack(group_counts, -1).cpu()                                 # [tiles, G]
    components = torch.as_tensor([g.components for g in table.groups])
    local_ao = (counts * components).sum(-1)
    # Batches of tiles with similar widths, planned on the host.
    by_width = torch.argsort(local_ao, stable=True)
    widths = local_ao[by_width].tolist()
    spans, start = [], 0
    sorted_counts = counts[by_width]                                              # [tiles, G] (host)
    if vector:                       # the same greedy spans with NumPy rows (no per-tile torch CPU ops)
        sorted_np, components_np = sorted_counts.numpy(), components.numpy()
    while start < tiles:
        stop = start + 1
        group_max = sorted_np[start].copy() if vector else sorted_counts[start].clone()
        while stop < tiles and stop - start < max_batch_tiles and \
                (stop - start + 1) * tile_points * max(widths[stop], 1) <= batch_elements:
            # the batch's AO width is the sum of per-group maxima over its tiles (the block below), not a tile's width
            if vector:
                candidate = np.maximum(group_max, sorted_np[stop])
                width = int((candidate * components_np).sum())
            else:
                candidate = torch.maximum(group_max, sorted_counts[stop])
                width = int((candidate * components).sum())
            if (stop - start + 1) * width ** 2 > MAX_BLOCK_ELEMENTS:
                break
            group_max = candidate
            stop += 1
        spans.append((start, stop))
        start = stop
    by_width_device = by_width.to(device)
    batches = []
    if vector:
        # MLES_TILED_PLAN_VECTOR (default 1): every group's kept-shell order, slots, AO and atom indices formed once
        # for all tiles (the stable per-row argsort is row-local: each batch's rows and leading columns are exactly
        # those of a per-batch argsort), then sliced per batch: 3 gathers per (batch, group) instead of ~12 kernels
        tables = []
        for k, group in zip(kept if not sparse else [], table.groups):
            index = torch.argsort((~k).to(torch.int8), dim=-1, stable=True)
            valid = torch.gather(k, 1, index)
            slot = torch.where(valid, index, torch.full_like(index, -1))
            m = torch.arange(group.components, device=device)
            ao = torch.where(valid[..., None], group.ao_start[slot.clamp_min(0)][..., None] + m, 0)
            at = torch.where(valid, group.atom[slot.clamp_min(0)], torch.full_like(slot, table.natm))
            tables.append((slot, ao, at))
    for start, stop in spans:
        ids = by_width_device[start:stop]
        group_widths = counts[by_width[start:stop]].amax(0).tolist()
        slots, ao_index, ao_atom = [], [], []
        if sparse:
            for (offsets, shells), group, width in zip(csr, table.groups, group_widths):
                base = offsets[ids]
                valid = torch.arange(width, device=device)[None] < (offsets[ids + 1] - base)[:, None]
                if shells.numel():
                    slot = torch.where(valid, shells[(base[:, None] + torch.arange(width, device=device)[None])
                                                     .clamp_max(shells.numel() - 1)], -1)
                else:
                    slot = torch.full((len(ids), width), -1, dtype=torch.long, device=device)
                m = torch.arange(group.components, device=device)
                ao = torch.where(valid[..., None], group.ao_start[slot.clamp_min(0)][..., None] + m, 0)
                at = torch.where(valid, group.atom[slot.clamp_min(0)], torch.full_like(slot, table.natm))
                slots.append(slot)
                ao_index.append(ao.reshape(len(ids), -1))
                ao_atom.append(at[..., None].expand(-1, -1, group.components).reshape(len(ids), -1))
            batches.append(TileBatch(points=grid_points[ids], weight=weight[ids], slots=slots,
                                     ao_index=torch.cat(ao_index, -1), ao_atom=torch.cat(ao_atom, -1)))
            continue
        if vector:
            for (slot_all, ao_all, at_all), group, width in zip(tables, table.groups, group_widths):
                slots.append(slot_all[ids, :width])
                ao_index.append(ao_all[ids, :width].reshape(len(ids), -1))
                ao_atom.append(at_all[ids, :width, None].expand(-1, -1, group.components).reshape(len(ids), -1))
            batches.append(TileBatch(points=grid_points[ids], weight=weight[ids], slots=slots,
                                     ao_index=torch.cat(ao_index, -1), ao_atom=torch.cat(ao_atom, -1)))
            continue
        for k, group, width in zip(kept, table.groups, group_widths):
            local = k[ids]
            index = torch.argsort((~local).to(torch.int8), dim=-1, stable=True)[:, :width]
            valid = torch.gather(local, 1, index)
            slot = torch.where(valid, index, torch.full_like(index, -1))
            slots.append(slot)
            m = torch.arange(group.components, device=device)
            ao = group.ao_start[slot.clamp_min(0)][..., None] + m
            # padded entries point at AO 0: their values are exactly zero (zero coefficients)
            ao = torch.where(valid[..., None], ao, torch.zeros_like(ao)).reshape(len(ids), -1)
            at = torch.where(valid, group.atom[slot.clamp_min(0)], torch.full_like(slot, table.natm))
            ao_index.append(ao)
            ao_atom.append(at[..., None].expand(-1, -1, group.components).reshape(len(ids), -1))
        batches.append(TileBatch(points=grid_points[ids], weight=weight[ids], slots=slots,
                                 ao_index=torch.cat(ao_index, -1), ao_atom=torch.cat(ao_atom, -1)))
    plan = TiledPlan(table=table, batches=batches, points=len(x), tile_points=tile_points,
                     tiles=tiles, local_ao=local_ao)
    plan.stats = dict(points=len(x), tiles=tiles, batches=len(batches), nao=table.nao,
                      local_ao_mean=float(local_ao.double().mean()), local_ao_max=int(local_ao.max()),
                      tile_radius_mean_bohr=float(radius.mean()), tile_radius_max_bohr=float(radius.max()),
                      ao_threshold=table.threshold)
    return plan


# ----------------------------------------------------------------------------------------
# AO values / gradients / Hessians on one batch of tiles
# ----------------------------------------------------------------------------------------
def _monomials(powers, d, hessian):
    """Cartesian monomials, first and (optionally) second derivatives on [..., 3] displacements."""
    axes = d.unbind(-1)
    ones = torch.ones_like(axes[0])

    def term(power, drop):
        coefficient, value = 1.0, ones
        for axis in range(3):
            exponent = power[axis]
            for dropped in drop:
                if dropped == axis:
                    coefficient *= exponent
                    exponent -= 1
            if coefficient == 0:
                return None
            if exponent:
                value = value * axes[axis].pow(exponent)
        return coefficient * value if coefficient != 1.0 else value

    zero = torch.zeros_like(axes[0])

    def column(power, drops):
        out = []
        for drop in drops:
            value = term(power, drop)
            out.append(zero if value is None else value)
        return torch.stack(out, -1)

    values, grads, hesses = [], [], []
    for power in powers:
        values.append(term(power, ()))
        grads.append(column(power, [(x,) for x in range(3)]))
        if hessian:
            hesses.append(column(power, HESSIAN_PAIRS))
    # [..., c], [..., 3, c], [..., 6, c]
    return (torch.stack(values, -1), torch.stack(grads, -1),
            torch.stack(hesses, -1) if hessian else None)


def _group_values(pts, center, exps, coeffs, transform, powers: tuple):
    """AO values of one shell group on a batch of tiles: [B,T,S,m] (no derivatives)."""
    d = pts[:, :, None, :] - center[:, None, :, :]                       # [B,T,S,3]
    r2 = d.square().sum(-1)
    r0 = (torch.exp(-r2[..., None] * exps[:, None]) * coeffs[:, None]).sum(-1)   # [B,T,S]
    x, y, z = d.unbind(-1)
    mono = torch.stack([x.pow(a) * y.pow(b) * z.pow(c) for a, b, c in powers], -1)
    return (r0[..., None] * mono) @ transform


def _group_values_grads(pts, center, exps, coeffs, transform, powers: tuple):
    """AO values [B,T,S,m] and gradients [B,3,T,S,m] of one shell group (no Hessian)."""
    d = pts[:, :, None, :] - center[:, None, :, :]                       # [B,T,S,3]
    r2 = d.square().sum(-1)
    e = torch.exp(-r2[..., None] * exps[:, None])                        # [B,T,S,K]
    r0 = (e * coeffs[:, None]).sum(-1)
    r1 = (e * (-exps * coeffs)[:, None]).sum(-1)
    x, y, z = d.unbind(-1)

    def mono(a, b, c):
        return x.pow(a) * y.pow(b) * z.pow(c)

    def dmono(a, b, c, axis):
        p = [a, b, c]
        if p[axis] == 0:
            return torch.zeros_like(x)
        k = p[axis]
        p[axis] -= 1
        return k * mono(*p)

    m0 = torch.stack([mono(*q) for q in powers], -1)                     # [B,T,S,c]
    value = (r0[..., None] * m0) @ transform
    grads = []
    for axis in range(3):
        dm = torch.stack([dmono(*q, axis) for q in powers], -1)
        grads.append((2.0 * r1[..., None] * d[..., axis, None] * m0 + r0[..., None] * dm) @ transform)
    return value, torch.stack(grads, 1)


def _group_values_grads_hessians(pts, center, exps, coeffs, transform, powers: tuple):
    """AO values [B,T,S,m], gradients [B,3,T,S,m] and Hessians [B,6,T,S,m] (HESSIAN_PAIRS order) of one shell group:
    eval_batch_ao's eager Hessian terms as one function (compiled: a few fused kernels per group instead of ~60)."""
    d = pts[:, :, None, :] - center[:, None, :, :]                       # [B,T,S,3]
    r2 = d.square().sum(-1)
    e = torch.exp(-r2[..., None] * exps[:, None])                        # [B,T,S,K]
    r0 = (e * coeffs[:, None]).sum(-1)
    r1 = (e * (-exps * coeffs)[:, None]).sum(-1)
    r2c = (e * (exps.square() * coeffs)[:, None]).sum(-1)
    x, y, z = d.unbind(-1)

    def mono(p):
        return x.pow(p[0]) * y.pow(p[1]) * z.pow(p[2])

    def deriv(power, drops):
        """d^k/d(drops) of the monomial (the eager _monomials term)."""
        p, c = list(power), 1
        for axis in drops:
            c *= p[axis]
            p[axis] -= 1
            if c == 0:
                return torch.zeros_like(x)
        return c * mono(p)

    m0 = torch.stack([mono(q) for q in powers], -1)                      # [B,T,S,c]
    dm = [torch.stack([deriv(q, (axis,)) for q in powers], -1) for axis in range(3)]
    value = (r0[..., None] * m0) @ transform
    grads = [(2.0 * r1[..., None] * d[..., axis, None] * m0 + r0[..., None] * dm[axis]) @ transform
             for axis in range(3)]
    hesses = []
    for a_, b_ in HESSIAN_PAIRS:
        hm = torch.stack([deriv(q, (a_, b_)) for q in powers], -1)
        h = (4.0 * r2c[..., None] * d[..., a_, None] * d[..., b_, None] * m0
             + 2.0 * r1[..., None] * (d[..., a_, None] * dm[b_] + d[..., b_, None] * dm[a_])
             + r0[..., None] * hm)
        if a_ == b_:
            h = h + 2.0 * r1[..., None] * m0
        hesses.append(h @ transform)
    return value, torch.stack(grads, 1), torch.stack(hesses, 1)


_AO_COMPILED = {}


def _contract(x, transform):
    """x [..., c] @ transform [c, m] as an explicit sum over the few Cartesian components: fused by inductor into the
    kernel that forms x (a K = c GEMM per group and derivative otherwise: s / p / d shells have c = 1 / 3 / 6)."""
    return (x.unsqueeze(-1) * transform).sum(-2)


def _all_groups(kind, pts, positions, groups: tuple):
    """AO values [B,T,W] (and gradients [B,3,T,W], Hessians [B,6,T,W], HESSIAN_PAIRS order) of every shell group of
    a batch in one function, concatenated in the batch AO order: the same terms as _group_values* with the transform
    as _contract.  ``groups``: per group (atom, exps, coeffs, slot, transform, powers)."""
    vals, grads, hesses = [], [], []
    for atom, exps, coeffs, slot, transform, powers in groups:
        valid = slot >= 0
        s_ = slot.clamp_min(0)
        center, ex, co = positions[atom[s_]], exps[s_], coeffs[s_] * valid[..., None]
        d = pts[:, :, None, :] - center[:, None, :, :]                   # [B,T,S,3]
        r2 = d.square().sum(-1)
        e = torch.exp(-r2[..., None] * ex[:, None])                      # [B,T,S,K]
        r0 = (e * co[:, None]).sum(-1)
        x, y, z = d.unbind(-1)

        def mono(p):
            return x.pow(p[0]) * y.pow(p[1]) * z.pow(p[2])

        def deriv(power, drops):
            p, c = list(power), 1
            for axis in drops:
                c *= p[axis]
                p[axis] -= 1
                if c == 0:
                    return torch.zeros_like(x)
            return c * mono(p)

        m0 = torch.stack([mono(q) for q in powers], -1)                  # [B,T,S,c]
        B, T, S = r0.shape
        m = transform.shape[1]
        vals.append(_contract(r0[..., None] * m0, transform).reshape(B, T, S * m))
        if kind == "values":
            continue
        r1 = (e * (-ex * co)[:, None]).sum(-1)
        dm = [torch.stack([deriv(q, (axis,)) for q in powers], -1) for axis in range(3)]
        gl = [_contract(2.0 * r1[..., None] * d[..., axis, None] * m0 + r0[..., None] * dm[axis], transform)
              for axis in range(3)]
        grads.append(torch.stack(gl, 1).reshape(B, 3, T, S * m))
        if kind != "hessians":
            continue
        r2c = (e * (ex.square() * co)[:, None]).sum(-1)
        hl = []
        for a_, b_ in HESSIAN_PAIRS:
            hm = torch.stack([deriv(q, (a_, b_)) for q in powers], -1)
            h = (4.0 * r2c[..., None] * d[..., a_, None] * d[..., b_, None] * m0
                 + 2.0 * r1[..., None] * (d[..., a_, None] * dm[b_] + d[..., b_, None] * dm[a_])
                 + r0[..., None] * hm)
            if a_ == b_:
                h = h + 2.0 * r1[..., None] * m0
            hl.append(_contract(h, transform))
        hesses.append(torch.stack(hl, 1).reshape(B, 6, T, S * m))
    return (torch.cat(vals, -1), torch.cat(grads, -1) if grads else None, torch.cat(hesses, -1) if hesses else None)


def _all_groups_grad_dot(pts, positions, groups: tuple, f):
    """sum_t f[b, t, j] d phi_j(r_bt) / dr [B, 3, W] (FP64 accumulation) of every shell group of a batch for the
    point weights f [B, T, W] (batch AO order): the AO gradients of _all_groups contracted over the tile points in the
    same compiled function, never stored ([B, 3, T, W]: 196 MB per W64 mesh batch)."""
    out, offset = [], 0
    for atom, exps, coeffs, slot, transform, powers in groups:
        valid = slot >= 0
        s_ = slot.clamp_min(0)
        center, ex, co = positions[atom[s_]], exps[s_], coeffs[s_] * valid[..., None]
        d = pts[:, :, None, :] - center[:, None, :, :]                   # [B,T,S,3]
        r2 = d.square().sum(-1)
        e = torch.exp(-r2[..., None] * ex[:, None])                      # [B,T,S,K]
        r0 = (e * co[:, None]).sum(-1)
        r1 = (e * (-ex * co)[:, None]).sum(-1)
        x, y, z = d.unbind(-1)

        def mono(p):
            return x.pow(p[0]) * y.pow(p[1]) * z.pow(p[2])

        def deriv(power, axis):
            p = list(power)
            c = p[axis]
            if c == 0:
                return torch.zeros_like(x)
            p[axis] -= 1
            return c * mono(p)

        m0 = torch.stack([mono(q) for q in powers], -1)                  # [B,T,S,c]
        B, T, S = r0.shape
        m = transform.shape[1]
        fg = f[:, :, offset:offset + S * m].reshape(B, T, S, m)
        offset += S * m
        gl = []
        for axis in range(3):
            dm = torch.stack([deriv(q, axis) for q in powers], -1)
            grad = _contract(2.0 * r1[..., None] * d[..., axis, None] * m0 + r0[..., None] * dm, transform)
            gl.append((fg * grad).double().sum(1))                       # [B,S,m]
        out.append(torch.stack(gl, 1).reshape(B, 3, S * m))
    return torch.cat(out, -1)


def ao_gradient_dot(batch, table, coordinates, positions, f):
    """sum_t f[b, t, j] grad phi_j [B, 3, n] FP64 of one batch (f [B, T, n] in the batch AO order): the compiled
    _all_groups_grad_dot (MLES_AO_FUSED), else eval_batch_ao's gradients contracted in torch."""
    pts = coordinates[batch.points]
    positions = positions.to(coordinates.dtype)
    if _ao_fused():
        groups = tuple((group.atom, group.exps, group.coeffs, slot, group.transform,
                        tuple(tuple(int(v) for v in p_) for p_ in group.powers))
                       for slot, group in zip(batch.slots, _table_groups(table, coordinates.dtype)) if slot.shape[1] > 0)
        if "grad_dot" not in _AO_COMPILED:
            _raise_recompile_limit()
            _AO_COMPILED["grad_dot"] = _with_recompile_limit(torch.compile(_all_groups_grad_dot, dynamic=True))
        return _AO_COMPILED["grad_dot"](pts, positions, groups, f.to(coordinates.dtype))
    _, dphi, _ = eval_batch_ao(batch, table, coordinates, positions, gradient=True)
    return (f.to(dphi.dtype)[:, None] * dphi).double().sum(2)


def _ao_fused():
    """MLES_AO_FUSED (default 0; the M2 runtime sets 1): eval_batch_ao evaluates every shell group of a batch in one
    compiled function (_all_groups) that writes the concatenated value / gradient / Hessian tables, with the Cartesian
    -> spherical transform as a fused sum, instead of one compiled kernel per group followed by a K = c transform GEMM
    and a copy into the batch table per group and derivative.  The same AO values in another FP32 summation order of
    the (<= 6-term) transform."""
    return os.environ.get("MLES_AO_FUSED", "0") == "1" and os.environ.get("MLES_AO_COMPILE", "1") != "0"


def _all_groups_fn(kind):
    key = "all_" + kind
    if key not in _AO_COMPILED:
        _raise_recompile_limit()
        import functools
        _AO_COMPILED[key] = _with_recompile_limit(torch.compile(functools.partial(_all_groups, kind), dynamic=True))
    return _AO_COMPILED[key]


def _gather_fused():
    """MLES_AO_GATHER_FUSED (default 1): the per-group gathers of eval_batch_ao (shell centres,
    exponents, masked coefficients from the batch slots) inside the compiled group kernels instead of ~7 eager launches
    per shell group and call; the same values."""
    return os.environ.get("MLES_AO_GATHER_FUSED", "1") != "0" and os.environ.get("MLES_AO_COMPILE", "1") != "0"


def _gathered_values(pts, positions, atom, exps, coeffs, slot, transform, powers: tuple):
    valid = slot >= 0
    s_ = slot.clamp_min(0)
    return _group_values(pts, positions[atom[s_]], exps[s_], coeffs[s_] * valid[..., None], transform, powers)


def _gathered_values_grads(pts, positions, atom, exps, coeffs, slot, transform, powers: tuple):
    valid = slot >= 0
    s_ = slot.clamp_min(0)
    return _group_values_grads(pts, positions[atom[s_]], exps[s_], coeffs[s_] * valid[..., None], transform, powers)


def _gathered_values_grads_hessians(pts, positions, atom, exps, coeffs, slot, transform, powers: tuple):
    valid = slot >= 0
    s_ = slot.clamp_min(0)
    return _group_values_grads_hessians(pts, positions[atom[s_]], exps[s_], coeffs[s_] * valid[..., None], transform,
                                        powers)


def _gathered_fn(kind):
    """The compiled gather-fused group kernel of ``kind`` ("values", "grads", "hessians")."""
    key = "gathered_" + kind
    if key not in _AO_COMPILED:
        _raise_recompile_limit()
        function = dict(values=_gathered_values, grads=_gathered_values_grads,
                        hessians=_gathered_values_grads_hessians)[kind]
        _AO_COMPILED[key] = _with_recompile_limit(torch.compile(function, dynamic=True))
    return _AO_COMPILED[key]


def _raise_recompile_limit():
    """The compiled AO kernels specialize on the shell group (angular powers, contraction length 1 or more) and dtype;
    dynamo compiles at most recompile_limit (default 8) variants per function and runs later ones eager.
    torch._dynamo.config.recompile_limit (cache_size_limit in older releases) is raised to at least
    MLES_RECOMPILE_LIMIT (default 64; 0 keeps dynamo's): the Hessian kernel of the geometry adjoint passes meets
    ~16 groups at def2-TZVP transition-metal complexes, and its eager fallbacks cost 0.2 s of a 97-atom S0 force
    backward (3.29 -> 3.06 s, H200).  Each extra variant compiles for seconds the first time a process meets it
    (inductor's on-disk cache keeps it for later processes)."""
    limit = int(os.environ.get("MLES_RECOMPILE_LIMIT", "64") or 0)
    if limit <= 0:
        return
    config = torch._dynamo.config
    for name in ("recompile_limit", "cache_size_limit"):
        if hasattr(config, name) and getattr(config, name) < limit:
            setattr(config, name, limit)


def _with_recompile_limit(compiled):
    """``compiled`` called with dynamo's recompile limit at MLES_RECOMPILE_LIMIT (default 64) for its own calls: the
    process-wide value can be back at dynamo's 8 when another wrapper restores what it saved (a 76-atom frame with five
    elements meets more than 8 shell-group variants of the AO kernels; later variants then ran eager)."""
    limit = int(os.environ.get("MLES_RECOMPILE_LIMIT", "64") or 0)
    if limit <= 0:
        return compiled
    config = torch._dynamo.config
    names = [name for name in ("recompile_limit", "cache_size_limit") if hasattr(config, name)]

    def call(*args):
        saved = [(name, getattr(config, name)) for name in names]
        for name, value in saved:
            if value < limit:
                setattr(config, name, limit)
        try:
            return compiled(*args)
        finally:
            for name, value in saved:
                setattr(config, name, value)
    return call


def _group_values_grads_fn():
    if os.environ.get("MLES_AO_COMPILE", "1") == "0":
        return _group_values_grads
    if "grads" not in _AO_COMPILED:
        _raise_recompile_limit()
        _AO_COMPILED["grads"] = _with_recompile_limit(torch.compile(_group_values_grads, dynamic=True))
    return _AO_COMPILED["grads"]


def _group_hessians_fn():
    """Compiled Hessian AO kernel of the geometry adjoint passes (97-atom TM S0 force backward 3.49 -> 3.06 s with the
    recompile limit, H200; results within the run-to-run scatter); MLES_AO_COMPILE_HESSIAN=0 (or MLES_AO_COMPILE=0)
    keeps eval_batch_ao's eager per-term path (None)."""
    if os.environ.get("MLES_AO_COMPILE", "1") == "0" or os.environ.get("MLES_AO_COMPILE_HESSIAN", "1") == "0":
        return None
    if "hessians" not in _AO_COMPILED:
        _raise_recompile_limit()
        _AO_COMPILED["hessians"] = _with_recompile_limit(torch.compile(_group_values_grads_hessians, dynamic=True))
    return _AO_COMPILED["hessians"]


def _group_values_fn():
    if os.environ.get("MLES_AO_COMPILE", "1") == "0":
        return _group_values
    if "values" not in _AO_COMPILED:
        _raise_recompile_limit()
        _AO_COMPILED["values"] = _with_recompile_limit(torch.compile(_group_values, dynamic=True))
    return _AO_COMPILED["values"]


def _table_groups(table: ShellTable, dtype):
    """The shell groups with exponents, coefficients and transforms in ``dtype`` (memoized per table)."""
    if dtype == torch.float64:
        return table.groups
    from dataclasses import replace
    cast = table.__dict__.setdefault("_cast_groups", {})
    if dtype not in cast:
        cast[dtype] = [replace(g, exps=g.exps.to(dtype), coeffs=g.coeffs.to(dtype), transform=g.transform.to(dtype))
                       for g in table.groups]
    return cast[dtype]


def _ao_dtype(work):
    """AO evaluation precision of an uncached tile pass: the GEMM precision (MLES_TILED_AO_WORK=1, default), else
    FP64.  The live force passes then evaluate AOs, their gradients and Hessians and the per-point geometry terms in
    FP32 (the SCF's cached AO tiles are FP32 already); point and nuclear adjoints accumulate in FP64."""
    if work is None or work == torch.float64 or os.environ.get("MLES_TILED_AO_WORK", "1") != "1":
        return torch.float64
    return work


def eval_batch_ao(batch: TileBatch, table: ShellTable, coordinates, positions, *, hessian=False, gradient=True):
    """phi [B,T,n], grad [B,3,T,n] and (optionally) Hessian [B,6,T,n] in the batch AO order, in the precision of
    ``coordinates``; ``gradient=False`` (no Hessian) returns (phi, None, None) without the derivative work."""
    pts = coordinates[batch.points]                                   # [B,T,3]
    positions = positions.to(coordinates.dtype)
    if _ao_fused():
        kind = "hessians" if hessian else "grads" if (gradient or hessian) else "values"
        groups = tuple((group.atom, group.exps, group.coeffs, slot, group.transform,
                        tuple(tuple(int(v) for v in p_) for p_ in group.powers))
                       for slot, group in zip(batch.slots, _table_groups(table, coordinates.dtype)) if slot.shape[1] > 0)
        return _all_groups_fn(kind)(pts, positions, groups)
    if not gradient and not hessian:
        # values only: one fused (compiled) kernel per shell group, written into a preallocated table
        groups = [(slot, group) for slot, group in zip(batch.slots, _table_groups(table, coordinates.dtype))
                  if slot.shape[1] > 0]
        width = sum(slot.shape[1] * group.transform.shape[1] for slot, group in groups)
        phi = pts.new_empty(pts.shape[0], pts.shape[1], width)
        fn = _group_values_fn()
        fused = _gathered_fn("values") if _gather_fused() else None
        offset = 0
        for slot, group in groups:
            powers = tuple(tuple(int(v) for v in p_) for p_ in group.powers)
            if fused is not None:
                value = fused(pts, positions, group.atom, group.exps, group.coeffs, slot, group.transform, powers)
            else:
                valid = slot >= 0
                s_ = slot.clamp_min(0)
                value = fn(pts, positions[group.atom[s_]], group.exps[s_], group.coeffs[s_] * valid[..., None],
                           group.transform, powers)
            B, T, S, m = value.shape
            phi[..., offset:offset + S * m] = value.reshape(B, T, S * m)
            offset += S * m
        return phi, None, None
    if not hessian:
        # values and gradients: fused (compiled) per shell group, preallocated outputs
        groups = [(slot, group) for slot, group in zip(batch.slots, _table_groups(table, coordinates.dtype))
                  if slot.shape[1] > 0]
        width = sum(slot.shape[1] * group.transform.shape[1] for slot, group in groups)
        phi = pts.new_empty(pts.shape[0], pts.shape[1], width)
        dphi = pts.new_empty(pts.shape[0], 3, pts.shape[1], width)
        fn = _group_values_grads_fn()
        fused = _gathered_fn("grads") if _gather_fused() else None
        offset = 0
        for slot, group in groups:
            powers = tuple(tuple(int(v) for v in p_) for p_ in group.powers)
            if fused is not None:
                value, grad = fused(pts, positions, group.atom, group.exps, group.coeffs, slot, group.transform,
                                    powers)
            else:
                valid = slot >= 0
                s_ = slot.clamp_min(0)
                value, grad = fn(pts, positions[group.atom[s_]], group.exps[s_], group.coeffs[s_] * valid[..., None],
                                 group.transform, powers)
            B, T, S, m = value.shape
            phi[..., offset:offset + S * m] = value.reshape(B, T, S * m)
            dphi[..., offset:offset + S * m] = grad.reshape(B, 3, T, S * m)
            offset += S * m
        return phi, dphi, None
    fn = _group_hessians_fn() if hessian else None
    if fn is not None:
        # values, gradients and Hessians: fused (compiled) per shell group, preallocated outputs
        groups = [(slot, group) for slot, group in zip(batch.slots, _table_groups(table, coordinates.dtype))
                  if slot.shape[1] > 0]
        width = sum(slot.shape[1] * group.transform.shape[1] for slot, group in groups)
        phi = pts.new_empty(pts.shape[0], pts.shape[1], width)
        dphi = pts.new_empty(pts.shape[0], 3, pts.shape[1], width)
        hphi = pts.new_empty(pts.shape[0], 6, pts.shape[1], width)
        fused = _gathered_fn("hessians") if _gather_fused() else None
        offset = 0
        for slot, group in groups:
            powers = tuple(tuple(int(v) for v in p_) for p_ in group.powers)
            if fused is not None:
                value, grad, hess = fused(pts, positions, group.atom, group.exps, group.coeffs, slot,
                                          group.transform, powers)
            else:
                valid = slot >= 0
                s_ = slot.clamp_min(0)
                value, grad, hess = fn(pts, positions[group.atom[s_]], group.exps[s_],
                                       group.coeffs[s_] * valid[..., None], group.transform, powers)
            B, T, S, m = value.shape
            phi[..., offset:offset + S * m] = value.reshape(B, T, S * m)
            dphi[..., offset:offset + S * m] = grad.reshape(B, 3, T, S * m)
            hphi[..., offset:offset + S * m] = hess.reshape(B, 6, T, S * m)
            offset += S * m
        return phi, dphi, hphi
    values, grads, hesses = [], [], []
    for slot, group in zip(batch.slots, _table_groups(table, coordinates.dtype)):
        if slot.shape[1] == 0:
            continue
        valid = slot >= 0
        s = slot.clamp_min(0)
        center = positions[group.atom[s]]                             # [B,S,3]
        d = pts[:, :, None, :] - center[:, None, :, :]                # [B,T,S,3]
        r2 = d.square().sum(-1)
        exps = group.exps[s]                                          # [B,S,K]
        coeffs = group.coeffs[s] * valid[..., None]
        e = torch.exp(-r2[..., None] * exps[:, None])                 # [B,T,S,K]
        r0 = torch.einsum("btsk,bsk->bts", e, coeffs)
        transform = group.transform
        if not gradient and not hessian:
            mono = _monomials(group.powers, d, False)[0]
            value = (r0[..., None] * mono) @ transform
            B, T, S, m = value.shape
            values.append(value.reshape(B, T, S * m))
            continue
        r1 = torch.einsum("btsk,bsk->bts", e, -exps * coeffs)
        mono, dmono, hmono = _monomials(group.powers, d, hessian)    # [..,c], [..,3,c], [..,6,c]
        value = (r0[..., None] * mono) @ transform                    # [B,T,S,m]
        grad = (2.0 * r1[..., None, None] * d[..., :, None] * mono[..., None, :]
                + r0[..., None, None] * dmono) @ transform            # [B,T,S,3,m]
        B, T, S, m = value.shape
        values.append(value.reshape(B, T, S * m))
        grads.append(grad.permute(0, 3, 1, 2, 4).reshape(B, 3, T, S * m))
        if hessian:
            r2c = torch.einsum("btsk,bsk->bts", e, exps.square() * coeffs)
            terms = []
            for k, (x, y) in enumerate(HESSIAN_PAIRS):
                h = (4.0 * r2c[..., None] * d[..., x, None] * d[..., y, None] * mono
                     + 2.0 * r1[..., None] * (d[..., x, None] * dmono[..., y, :] + d[..., y, None] * dmono[..., x, :])
                     + r0[..., None] * hmono[..., k, :])
                if x == y:
                    h = h + 2.0 * r1[..., None] * mono
                terms.append(h)
            hess = torch.stack(terms, -2) @ transform                 # [B,T,S,6,m]
            hesses.append(hess.permute(0, 3, 1, 2, 4).reshape(B, 6, T, S * m))
    phi = torch.cat(values, -1)
    if not gradient and not hessian:
        return phi, None, None
    grad = torch.cat(grads, -1)
    return phi, grad, (torch.cat(hesses, -1) if hessian else None)


def cache_budget(variable, small_gib):
    """Bytes of a tile AO cache budget: ``variable`` in GiB, or "auto" (default): ``small_gib`` on GPUs below 64 GiB
    (the former fixed defaults), min(16 GiB, 10 % of the card) on larger ones (as M2's mesh cache: GPU-sized), so that
    the B97 / J tile values of ~1000-atom systems stay cached instead of being re-evaluated in every Fock build, TDA
    vector and CPHF iteration (and the force's geometry passes read the shared cache)."""
    import os
    value = os.environ.get(variable, "auto")
    if value != "auto":
        return int(float(value) * 2**30)
    if not torch.cuda.is_available():
        return int(small_gib * 2**30)
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    if total < 64 * 2**30:
        return int(small_gib * 2**30)
    return int(max(small_gib * 2**30, min(16 * 2**30, 0.10 * total)))


class TiledAOCache:
    """AO values and gradients of every tile batch at one fixed (detached) geometry, kept while
    they fit ``budget_bytes``; batches beyond the budget are re-evaluated on use.  SCF and TDA
    contract the same tiles many times, so the cache turns each pass into GEMMs only."""

    def __init__(self, plan, coordinates, positions, budget_bytes, dtype=torch.float64, hessian=False,
                 gradients=True, eval_dtype=torch.float64):
        """``hessian``: also keep the AO Hessians (geometry adjoint passes); entries are (phi, dphi[, hphi]).
        ``gradients=False``: values only, entries (phi, None) for grids read by value passes alone (learned J
        grid); a pass that needs gradients re-evaluates the tile.  ``eval_dtype``: precision of the AO evaluation
        (FP32 for FP32 caches avoids the slow FP64 path on consumer GPUs)."""
        self.entries, self.bytes = [], 0
        self.hessian, self.gradients, self.dtype = bool(hessian), bool(gradients or hessian), dtype
        x64, r64 = coordinates.detach().to(eval_dtype), positions.detach().to(eval_dtype)
        size = torch.finfo(dtype).bits // 8
        for batch in plan.batches:
            b, t = batch.points.shape
            nbytes = (10 if hessian else 4 if gradients else 1) * b * t * batch.ao_index.shape[1] * size
            if self.bytes + nbytes <= budget_bytes:
                phi, dphi, hphi = eval_batch_ao(batch, plan.table, x64, r64, hessian=hessian,
                                                gradient=gradients or hessian)
                self.entries.append((phi.to(dtype), dphi.to(dtype) if gradients else None)
                                    + ((hphi.to(dtype),) if hessian else ()))
                self.bytes += nbytes
            else:
                self.entries.append(None)
        self.cached_batches = sum(e is not None for e in self.entries)
        self.complete = self.cached_batches == len(self.entries)

    @staticmethod
    def bytes_needed(plan, dtype=torch.float32, hessian=False, gradients=True):
        """Bytes of a complete cache of ``plan``."""
        size = torch.finfo(dtype).bits // 8
        per = 10 if hessian else 4 if gradients else 1
        return sum(per * b.points.shape[0] * b.points.shape[1] * b.ao_index.shape[1] * size for b in plan.batches)


class _LazyCast:
    """``tensor.to(dtype)`` formed on first use and reused: the tile passes cast the (large: 4.2M mesh points) point
    and centre arrays once per pass instead of once per batch (they used to call ``coordinates.to(ao)`` inside the
    batch loop: 64 FP64 -> FP32 copies of the W64 mesh per pass), and not at all when the AO cache holds every batch.
    The same values."""
    __slots__ = ("tensor", "dtype", "value")

    def __init__(self, tensor, dtype):
        self.tensor, self.dtype, self.value = tensor, dtype, None

    def get(self):
        if self.value is None:
            self.value = self.tensor.to(self.dtype)
        return self.value


def _resolve(x):
    return x.get() if isinstance(x, _LazyCast) else x


def _batch_ao(index, batch, table, coordinates, positions, *, hessian=False, cache=None, gradient=True):
    """AO values (gradients, Hessians) of one batch from ``cache`` or evaluated; ``coordinates`` / ``positions`` are
    tensors or _LazyCast."""
    entry = cache.entries[index] if cache is not None else None
    if entry is not None and (not hessian or len(entry) == 3) and (not gradient or entry[1] is not None):
        return entry[0], entry[1], (entry[2] if hessian else None)
    return eval_batch_ao(batch, table, _resolve(coordinates), _resolve(positions), hessian=hessian,
                         gradient=gradient or hessian)


def _density_list(densities, nao):
    """A sequence of [nao, nao] matrices from a stacked tensor or a list (never copies a matrix)."""
    if torch.is_tensor(densities):
        return list(densities.reshape(-1, nao, nao).unbind(0))
    return [d.reshape(nao, nao) for d in densities]


def _local_density(dense, batch):
    """Symmetrized [D, B, n, n] blocks of a list of [nao, nao] densities (only blocks are stacked)."""
    idx = batch.ao_index
    block = torch.stack([d[idx[:, :, None], idx[:, None, :]] for d in dense])
    return 0.5 * (block + block.mT)


def _symmetric_work(dense, work, symmetric=False):
    """The densities symmetrized once (FP64) and cast to the GEMM precision: their blocks are bit-for-bit those of
    _local_density(dense, batch).to(work) (an elementwise map commutes with the gather), at one nao^2 pass instead of
    a [D, B, n, n] FP64 gather, symmetrization and cast per batch.  ``symmetric``: the caller's matrices are already
    exactly symmetric in the GEMM precision (the stacks the batched rows passes save, _saved_densities): used as they
    are (0.5 (d + d^T) of an exactly symmetric matrix is d bit for bit), no second nao^2 copy per slice
    (MLES_TILED_PRESYMMETRIC=0: copied again as before)."""
    if symmetric and os.environ.get("MLES_TILED_PRESYMMETRIC", "1") != "0" and all(d.dtype == work for d in dense):
        return list(dense)
    return [(0.5 * (d + d.mT)).to(work) for d in dense]


def _gather_blocks(sym, batch):
    """[D, B, n, n] blocks of pre-symmetrized densities (_symmetric_work)."""
    idx = batch.ao_index
    return torch.stack([d[idx[:, :, None], idx[:, None, :]] for d in sym])


def _upper_slots(n, device, cache=None):
    """Local flat indices (i <= j) of an [n, n] block (row-major triu order) and of their transposes; ``cache``: the
    caller's per-plan dict (never a process-wide one: every batch width of every geometry would stay resident)."""
    key = ("slots", int(n))
    if cache is not None and key in cache:
        return cache[key]
    i, j = torch.triu_indices(int(n), int(n), device=device)
    out = (i * n + j, j * n + i)
    if cache is not None:
        cache[key] = out
        cache["bytes"] = cache.get("bytes", 0) + 16 * i.numel()
    return out


def _table_has_images(table):
    """Whether one AO can occupy two slots of a tile (a periodic image-extended shell table: more AO slots than AOs);
    a molecular table never folds a local pair onto the diagonal, so vjp_pass skips the fold mask and its weighting
    (MLES_TILED_FOLD_ALWAYS=1: computed for every table, as before; the same sums)."""
    if os.environ.get("MLES_TILED_FOLD_ALWAYS", "0") == "1":
        return True
    cached = table.__dict__.get("_has_images")
    if cached is None:
        slots = sum(int(g.ao_start.numel()) * int(g.transform.shape[1]) for g in table.groups)
        cached = slots > int(table.nao)
        table.__dict__["_has_images"] = cached
    return cached


def _upper_scatter():
    """MLES_TILED_UPPER_SCATTER (default 1): the operator pass scatters each symmetric tile block's upper triangle once
    into an upper accumulator (U + U^T - diag U at the end) instead of the full block: half the FP64 atomics and
    index traffic, the same sums (each AO pair receives the same tile values; FP64 atomic order is unordered either
    way; local pairs of two images of one AO, which fold onto the diagonal, are scattered twice).  0 restores the
    full-block scatter."""
    return os.environ.get("MLES_TILED_UPPER_SCATTER", "1") != "0"


def _geometry_fused():
    """MLES_TILED_GEOMETRY_FUSED (default 1): the gradient-channel geometry adjoint forms dE/dphi as
    2 sum_d (a_d phi + sum_x b_dx dphi_x) B_d (one GEMM per density) instead of 2 sum_d (a_d phi B_d + sum_x b_dx dphi_x
    B_d) (four); the same sum in another FP32 order.  0 restores the four GEMMs."""
    return os.environ.get("MLES_TILED_GEOMETRY_FUSED", "1") != "0"


# ----------------------------------------------------------------------------------------
# Tile passes
# ----------------------------------------------------------------------------------------
@torch.no_grad()
def features_pass(plan: TiledPlan, densities, coordinates, positions, *, gradient=True, dtype=None, cache=None,
                  symmetric=False, kernel=None):
    """rho [D,P] (and grad rho [D,3,P]) for symmetric AO densities [D,nao,nao] (``symmetric``: see _symmetric_work).
    ``kernel="triton"`` (opt-in, the M2 mesh): value-only FP32 passes by scripts/tiled_symmetric_triton.density_rows
    (the upper triangle of each density block, the row dot fused: the same rho in another FP32 order)."""
    table = plan.table
    dense = _density_list(densities, table.nao)
    work = dtype or torch.float64
    D = len(dense)
    rho = coordinates.new_zeros(D, plan.points, dtype=torch.float64)
    grad = coordinates.new_zeros(D, 3, plan.points, dtype=torch.float64) if gradient else None
    ao = _ao_dtype(dtype)
    sym = _symmetric_work(dense, work, symmetric)
    xs, rs = _LazyCast(coordinates, ao), _LazyCast(positions, ao)
    triton_rows = kernel == "triton" and not gradient and work == torch.float32 and coordinates.is_cuda
    if triton_rows:
        from scripts.tiled_symmetric_triton import density_rows
        sym = [s_.contiguous() for s_ in sym]
    for index, batch in enumerate(plan.batches):
        phi, dphi, _ = _batch_ao(index, batch, table, xs, rs, cache=cache, gradient=gradient)
        if triton_rows and phi.dtype == torch.float32:
            phi = phi.contiguous()
            for d in range(D):
                density_rows(rho[d], phi, sym[d], batch.ao_index, batch.points)
            continue
        block = _gather_blocks(sym, batch)                              # [D,B,n,n]
        x = phi.to(work)[None] @ block                                  # [D,B,T,n]
        local = (x * phi.to(work)[None]).sum(-1).double()               # [D,B,T]
        # padding rows duplicate the tile's first point: identical values, benign duplicate writes
        flat = batch.points.reshape(-1)
        rho[:, flat] = local.reshape(D, -1)
        if gradient:
            g = 2.0 * torch.einsum("dbtn,bxtn->dxbt", x, dphi.to(work)).double()
            grad[:, :, flat] = g.reshape(D, 3, -1)
    return rho, grad


@torch.no_grad()
def vjp_pass(plan: TiledPlan, densities, coordinates, positions, rho_bar, grad_bar=None, *,
             want_density=True, want_geometry=True, dtype=None, cache=None, index_cache=None, density_slices=None,
             symmetric=False, scatter=None, operator=None):
    """Adjoint of features_pass: (P_bar [D,nao,nao], coordinate bar [P,3], nuclear bar [N,3]).

    rho_g = phi_g^T P phi_g, grad rho_g = 2 dphi_g^T P phi_g; rho_bar [D,P], grad_bar [D,3,P].
    The nuclear bar contains only the AO-centre dependence (grid points held fixed).  ``index_cache``: a dict the
    caller keeps for repeated operator passes on this plan (SCF builds): the int32 upper-triangle scatter indices of
    each batch, within MLES_TILED_INDEX_CACHE_GB (default 1).  ``density_slices``: the slice indices whose P_bar is
    formed (default all; p_bar then lists those slices only), e.g. the slices with nonzero cotangents.
    ``scatter="fused"`` (opt-in, the M2 runtime): the operator blocks of every channel go into the upper accumulator
    in one Triton kernel per batch (scripts/tiled_scatter_triton.py: the same FP64 values) instead of the torch
    gather / cast / index_add sequence per channel.  ``operator="triton"`` with the fused scatter (opt-in, the M2
    mesh): value-only operators (no grad_bar, no geometry) by scripts/tiled_symmetric_triton.operator_upper (the upper
    blocks of each tile only, accumulated the same way: the same operator in another FP32 order)."""
    table = plan.table
    nao, natm = table.nao, table.natm
    work = dtype or torch.float64
    dense = _density_list(densities, nao) if want_geometry else None
    D = rho_bar.shape[0]
    selected = None if density_slices is None or list(density_slices) == list(range(D)) else list(density_slices)
    DP = D if selected is None else len(selected)
    want_density = want_density and DP > 0
    p_bar = [coordinates.new_zeros(nao, nao, dtype=torch.float64) for _ in range(DP)] if want_density else (
        [] if DP == 0 else None)
    c_bar = coordinates.new_zeros(plan.points, 3, dtype=torch.float64) if want_geometry else None
    a_bar = coordinates.new_zeros(natm + 1, 3, dtype=torch.float64) if want_geometry else None
    ao = _ao_dtype(dtype)
    geo = torch.float64 if ao == torch.float64 else work
    sym = _symmetric_work(dense, work, symmetric) if want_geometry else None
    upper = want_density and _upper_scatter()
    fused = want_geometry and grad_bar is not None and _geometry_fused()
    if not (want_density or want_geometry):
        return p_bar, None, None
    fused_scatter = upper and scatter == "fused" and work == torch.float32 and coordinates.is_cuda
    if fused_scatter:
        from scripts.tiled_scatter_triton import upper_scatter
        acc = coordinates.new_zeros(DP, nao * nao, dtype=torch.float64)
        p_bar = list(acc.view(DP, nao, nao).unbind(0))
        fold_any = _table_has_images(table)
    # the selected slices as a slice when contiguous (indexing a CUDA tensor with a Python list copies the list to
    # the device with a host synchronization per use), else one device index (MLES_TILED_SLICE_PICK=0: the list)
    pick = selected
    if selected and os.environ.get("MLES_TILED_SLICE_PICK", "1") != "0":
        if selected == list(range(selected[0], selected[-1] + 1)):
            pick = slice(selected[0], selected[-1] + 1)
        else:
            pick = torch.as_tensor(selected, dtype=torch.long, device=rho_bar.device)
    xs, rs = _LazyCast(coordinates, ao), _LazyCast(positions, ao)
    triton_op = fused_scatter and operator == "triton" and grad_bar is None and not want_geometry
    if triton_op:
        from scripts.tiled_symmetric_triton import operator_upper
    for index, batch in enumerate(plan.batches):
        hessian = want_geometry and grad_bar is not None
        phi, dphi, hphi = _batch_ao(index, batch, table, xs, rs, hessian=hessian, cache=cache,
                                    gradient=grad_bar is not None or want_geometry)
        m = batch.weight
        a = rho_bar[:, batch.points] * m                                # [D,B,T]
        if triton_op and phi.dtype == torch.float32:
            phi = phi.contiguous()
            a_d = (a if selected is None else a[pick]).to(work)
            valid = batch.ao_atom != natm
            for d in range(DP):
                operator_upper(acc[d], phi, a_d[d].contiguous(), batch.ao_index, valid, fold=fold_any)
            continue
        b = grad_bar[:, :, batch.points] * m if grad_bar is not None else None   # [D,3,B,T]
        idx = batch.ao_index
        # sum_x b_x dphi_x [D,B,T,n]: the density adjoint's gradient channel and (fused) the geometry pass's
        t = None
        if b is not None and (want_density or fused):
            bt = b if (fused or selected is None) else b[pick]
            t = torch.einsum("dxbt,bxtn->dbtn", bt.to(work), dphi.to(work))
        if want_density:
            phi_w = phi.to(work)
            a_d = a if selected is None else a[pick]
            w = a_d.to(work)[..., None] * phi_w[None]                   # [D,B,T,n]
            if b is not None:
                w = w + 2.0 * (t[pick] if (fused and selected is not None) else t)
            v = phi_w.mT[None] @ w                                      # [D,B,n,n]
            fold = None
            if fused_scatter:
                upper_scatter(acc, v.contiguous(), idx, batch.ao_atom != natm, fold=fold_any)
                del v
            elif upper:
                n = idx.shape[1]
                ij, ji = _upper_slots(n, v.device, index_cache)
                entry = None if index_cache is None else index_cache.get(index)
                if entry is None:
                    gi, gj = idx[:, ij // n], idx[:, ij % n]
                    flat = (torch.minimum(gi, gj) * nao + torch.maximum(gi, gj)).reshape(-1)
                    # two images of one AO in a tile (periodic cells): the local pair i < j folds onto the diagonal,
                    # where its transpose (j, i) is the same entry and U + U^T - diag U counts it once: those values
                    # are scattered with weight 2.  A mask, not an index list: no torch.nonzero (a host sync, which
                    # breaks the CUDA-graph capture of the data-centre SCF Fock build: garbage SCF states of W64 / W128
                    # on the H200 when the index cache could not hold every batch)
                    fold = (((gi == gj) & ((ij // n) != (ij % n))[None]).reshape(-1) if _table_has_images(table)
                            else None)
                    del gi, gj
                    if index_cache is not None and nao * nao < 2 ** 31:
                        used = index_cache.get("bytes", 0)
                        if used + 5 * flat.numel() <= float(os.environ.get("MLES_TILED_INDEX_CACHE_GB", "1")) * 2 ** 30:
                            flat = flat.to(torch.int32)
                            index_cache[index] = (flat, fold)
                            index_cache["bytes"] = used + 5 * flat.numel()
                else:
                    flat, fold = entry
                v = v.reshape(DP, v.shape[1], n * n)
                v = 0.5 * (v[:, :, ij] + v[:, :, ji])                   # the symmetric block's upper triangle
            else:
                v = 0.5 * (v + v.mT)
                flat = (idx[:, :, None] * nao + idx[:, None, :]).reshape(-1)
            if not fused_scatter:
                for d in range(DP):
                    vd = v[d].double().reshape(-1)
                    if fold is not None:
                        vd = torch.where(fold, 2.0 * vd, vd)
                    p_bar[d].view(-1).index_add_(0, flat, vd)
                del v, flat
        if want_geometry:
            # per-point terms in the AO precision (FP32 by default), FP64 point / nuclear accumulation
            block = _gather_blocks(sym, batch)
            phw, dphw = phi.to(geo), dphi.to(geo)
            x = (phi.to(work)[None] @ block).to(geo)                    # [D,B,T,n]
            if fused:
                # dE/dphi = 2 sum_d (a_d phi + sum_x b_dx dphi_x) B_d: one GEMM per density instead of the four of
                # x_d and the gradient rows y_dx = dphi_x B_d (MLES_TILED_GEOMETRY_FUSED)
                u = torch.addcmul(t, a.to(work)[..., None], phi.to(work)[None])
                f = 2.0 * (u @ block).sum(0).to(geo)                    # [B,T,n]
                del u
                bg = b.to(geo)
                gs = 2.0 * torch.einsum("dxbt,dbtn->bxtn", bg, x)       # dE/d(dphi_x) [B,3,T,n]
            else:
                f = 2.0 * (a.to(geo)[..., None] * x).sum(0)             # dE/dphi summed over densities [B,T,n]
            if b is not None and not fused:
                bg = b.to(geo)
                y = (dphi.to(work)[None] @ block[:, :, None]).to(geo)   # [D,B,3,T,n]
                f = f + 2.0 * torch.einsum("dxbt,dbxtn->btn", bg, y)
                gs = 2.0 * torch.einsum("dxbt,dbtn->bxtn", bg, x)       # dE/d(dphi_x) [B,3,T,n]
            local = f[:, None] * dphw                                   # [B,3,T,n]
            if b is not None:
                hg = hphi.to(geo)
                for y_axis in range(3):
                    local[:, y_axis] += sum(gs[:, x_axis] * hg[:, _PAIR_INDEX[(x_axis, y_axis)]]
                                            for x_axis in range(3))
            point = local.sum(-1).double()                              # [B,3,T]
            c_bar.index_add_(0, batch.points.reshape(-1), point.permute(0, 2, 1).reshape(-1, 3))
            centre = local.sum(2).double()                              # [B,3,n]
            a_bar.index_add_(0, batch.ao_atom.reshape(-1), -centre.permute(0, 2, 1).reshape(-1, 3))
    if upper:
        for d in range(DP):                      # U + U^T - diag(U): the full symmetric operator
            full = p_bar[d] + p_bar[d].mT
            full.diagonal().sub_(p_bar[d].diagonal())
            p_bar[d] = full
    return p_bar, c_bar, (a_bar[:natm] if want_geometry else None)     # p_bar: list of [nao, nao]


@torch.no_grad()
def mo_point_tables(plan: TiledPlan, coefficients, coordinates, positions, *, dtype=torch.float32, cache=None):
    """Phi [P, m] = phi_g^T C for orbital coefficients C [nao, m]: point tables of value-only consumers that work in
    the MO basis (the learned-J-grid TDA kernel).  O(P m) memory."""
    c = coefficients.to(dtype)
    out = coordinates.new_zeros(plan.points, c.shape[1], dtype=dtype)
    ao = _ao_dtype(dtype)
    xs, rs = _LazyCast(coordinates, ao), _LazyCast(positions, ao)
    for index, batch in enumerate(plan.batches):
        phi, _, _ = _batch_ao(index, batch, plan.table, xs, rs, cache=cache, gradient=False)
        local = phi.to(dtype) @ c[batch.ao_index]                       # [B,T,n] @ [B,n,m]
        # padding rows duplicate the tile's first point: identical values, benign duplicate writes
        out[batch.points.reshape(-1)] = local.reshape(-1, c.shape[1])
    return out


@torch.no_grad()
def diagonal_rows_pass(plan: TiledPlan, coefficients, coordinates, positions, *, dtype=None, cache=None):
    """Point rows of a diagonal AO matrix: r_g = sum_m c_m phi_m(g)^2 for c [D, nao] (or [nao]) -> [D, P] (or
    [P]), without an n x n contraction per tile (the ao charge mode of the cell J)."""
    single = coefficients.ndim == 1
    c = (coefficients[None] if single else coefficients).double()
    out = coordinates.new_zeros(c.shape[0], plan.points, dtype=torch.float64)
    ao = _ao_dtype(dtype)
    xs, rs = _LazyCast(coordinates, ao), _LazyCast(positions, ao)
    for index, batch in enumerate(plan.batches):
        phi, _, _ = _batch_ao(index, batch, plan.table, xs, rs, cache=cache, gradient=False)
        r = torch.einsum("btn,dbn->dbt", phi.double().square(), c[:, batch.ao_index])
        out[:, batch.points.reshape(-1)] = r.reshape(c.shape[0], -1)
    return out[0] if single else out


@torch.no_grad()
def diagonal_operator_pass(plan: TiledPlan, potentials, coordinates, positions, *, dtype=None, cache=None):
    """The diagonal of sum_g v_g phi_g phi_g^T: d_m = sum_g v_g phi_m(g)^2 for v [D, P] (or [P]) -> [D, nao]."""
    single = potentials.ndim == 1
    v = (potentials[None] if single else potentials).double()
    out = coordinates.new_zeros(v.shape[0], plan.table.nao, dtype=torch.float64)
    ao = _ao_dtype(dtype)
    xs, rs = _LazyCast(coordinates, ao), _LazyCast(positions, ao)
    for index, batch in enumerate(plan.batches):
        phi, _, _ = _batch_ao(index, batch, plan.table, xs, rs, cache=cache, gradient=False)
        d = torch.einsum("btn,dbt->dbn", phi.double().square(), v[:, batch.points] * batch.weight)
        out.index_add_(1, batch.ao_index.reshape(-1), d.reshape(v.shape[0], -1))
    return out[0] if single else out


@torch.no_grad()
def diagonal_geometry_pass(plan: TiledPlan, coefficients, row_bar, coordinates, positions, *, dtype=None,
                           cache=None):
    """(point bar [P, 3], nuclear bar [N, 3]) of L = sum_d sum_g rbar_dg sum_m c_dm phi_m(g)^2 (c [D, nao] and rbar
    [D, P], or [nao] and [P]); the nuclear bar holds the AO-centre dependence only (points fixed), as in vjp_pass."""
    table = plan.table
    c = (coefficients[None] if coefficients.ndim == 1 else coefficients).double()
    rb = (row_bar[None] if row_bar.ndim == 1 else row_bar).double()
    c_bar = coordinates.new_zeros(plan.points, 3, dtype=torch.float64)
    a_bar = coordinates.new_zeros(table.natm + 1, 3, dtype=torch.float64)
    ao = _ao_dtype(dtype)
    xs, rs = _LazyCast(coordinates, ao), _LazyCast(positions, ao)
    for index, batch in enumerate(plan.batches):
        phi, dphi, _ = _batch_ao(index, batch, table, xs, rs, cache=cache)
        s = torch.einsum("dbt,dbn->btn", rb[:, batch.points] * batch.weight, c[:, batch.ao_index])
        f = 2.0 * s * phi.double()                                       # [B,T,n] dL/dphi
        local = f[:, None] * dphi.double()                               # [B,3,T,n]
        c_bar.index_add_(0, batch.points.reshape(-1), local.sum(-1).permute(0, 2, 1).reshape(-1, 3))
        a_bar.index_add_(0, batch.ao_atom.reshape(-1), -local.sum(2).permute(0, 2, 1).reshape(-1, 3))
    return c_bar, a_bar[:table.natm]


def b97_point_terms(functional, floor, rho, grad, weights, *, derivatives=True):
    """Pointwise closed-shell B97: energy density e_g (per volume) and, with weights,
    a_g = dE/d rho_g, b_g = dE/d grad rho_g (dense ClosedShellB97 conventions).  A ``functional`` with its own
    ``point_terms`` (e.g. scripts.w64_tiled_xc.RevPBEPoints) supplies them directly."""
    if hasattr(functional, "point_terms"):
        return functional.point_terms(floor, rho, grad, weights, derivatives)
    from scripts.xc_point_derivatives import exc_density      # compiled wB97X-D partials (MLES_XC_COMPILED)
    with torch.enable_grad():
        r = rho.detach().requires_grad_(derivatives)
        g = grad.detach().requires_grad_(derivatives)
        half_r, half_g = 0.5 * r, 0.5 * g
        e = exc_density(functional, torch.stack((half_r, half_r)).clamp_min(floor), torch.stack((half_g, half_g)))
        if not derivatives:
            return e.detach(), None, None
        energy = (e.to(weights) * weights).sum()
        da, db = torch.autograd.grad(energy, (r, g))
    return e.detach(), da, db


_SPIN_FUNCTIONALS = {}


def spin_functional(functional):
    """The spin-resolved wB97X-D integrand for a B97 grid's functional.  The QM9 checkpoints carry the restricted
    adapter (model.xc.wb97xd_torch.WB97XDLocalFunctional), which evaluates the closed-shell formula of the
    summed density and gradient: called with (rho_a, rho_b) it returns E_xc[rho_a + rho_b] unpolarized, 5% off LibXC
    for spin-polarized points (the whole open-shell B97 'quadrature' error of the GMTKN55 attribution).  The spin
    adapter equals LibXC 'wb97xd' (spin=1) to 1e-15 and the restricted adapter at rho_a = rho_b to 1e-15."""
    from model.functional_spec import is_semilocal_functional, spin_functional_for
    if getattr(functional, "spin_polarization_supported", False) or not is_semilocal_functional(functional):
        return functional
    key = (type(functional), functional.evaluation_dtype_marker.dtype)
    if key not in _SPIN_FUNCTIONALS:
        _SPIN_FUNCTIONALS[key] = spin_functional_for(functional)
    return _SPIN_FUNCTIONALS[key]


def b97_point_terms_spin(functional, floor, rho, grad, weights):
    """Spin-resolved B97 point terms: rho [2,P] (alpha, beta), grad [2,3,P] -> e_g (per volume),
    a [2,P] = dE/d rho_sigma, b [2,3,P] = dE/d grad rho_sigma (weights included).  The integrand is always the
    spin-resolved one (spin_functional)."""
    functional = spin_functional(functional)
    with torch.enable_grad():
        r = rho.detach().requires_grad_(True)
        g = grad.detach().requires_grad_(True)
        e = functional.get_exc_density(dict(density=r.clamp_min(floor), grad=g))
        energy = (e.to(weights) * weights).sum()
        da, db = torch.autograd.grad(energy, (r, g))
    return e.detach(), da, db


@torch.no_grad()
def b97_pass(plan: TiledPlan, density, coordinates, weights, positions, functional, floor, *,
             operator=True, geometry=False, dtype=None, cache=None, scatter=None):
    """One tile pass: energy, optionally the operator dE/dP and the point/centre adjoints.  ``scatter="fused"``
    (opt-in, the M2 runtime): the operator blocks go into an upper accumulator in one Triton kernel per batch
    (scripts/tiled_scatter_triton.py, symmetrized in FP64 as here; U + U^T - diag U: the same sums as the full-block
    index_add).

    Returns dict(energy, operator, weight_bar [P], coordinate_bar [P,3], nuclear_bar [N,3])."""
    table = plan.table
    nao, natm = table.nao, table.natm
    work = dtype or torch.float64
    dense = [density.reshape(nao, nao)]
    energy = coordinates.new_zeros((), dtype=torch.float64)
    v_aug = coordinates.new_zeros(nao, nao, dtype=torch.float64) if operator else None
    fused_scatter = operator and scatter == "fused" and work == torch.float32 and coordinates.is_cuda
    if fused_scatter:
        from scripts.tiled_scatter_triton import upper_scatter
        fold_any = _table_has_images(table)
    w_bar = coordinates.new_zeros(plan.points, dtype=torch.float64) if geometry else None
    c_bar = coordinates.new_zeros(plan.points, 3, dtype=torch.float64) if geometry else None
    a_bar = coordinates.new_zeros(natm + 1, 3, dtype=torch.float64) if geometry else None
    x64, r64, w64 = coordinates.double(), positions.double(), weights.double()
    for index, batch in enumerate(plan.batches):
        phi, dphi, hphi = _batch_ao(index, batch, table, x64, r64, hessian=geometry, cache=cache)
        block = _local_density(dense, batch)[0].to(work)                 # [B,n,n]
        x = (phi.to(work) @ block).double()                             # [B,T,n]
        phi, dphi = phi.double(), dphi.double()                         # cached tiles may be FP32
        rho = (x * phi).sum(-1)                                         # [B,T]
        grad = 2.0 * torch.einsum("btn,bxtn->bxt", x, dphi)             # [B,3,T]
        w = w64[batch.points] * batch.weight
        e, a, b = b97_point_terms(functional, floor, rho.reshape(-1), grad.permute(1, 0, 2).reshape(3, -1),
                                  w.reshape(-1), derivatives=operator or geometry)
        e = e.reshape(rho.shape).double()
        energy += (e * w).sum()
        if a is not None:
            a = a.reshape(rho.shape) * batch.weight
            b = b.reshape(3, *rho.shape).permute(1, 0, 2) * batch.weight[:, None]   # [B,3,T]
        idx = batch.ao_index
        if operator:
            wphi = a[..., None] * phi + 2.0 * torch.einsum("bxt,bxtn->btn", b, dphi)
            if fused_scatter:
                upper_scatter(v_aug.view(1, -1), (phi.to(work).mT @ wphi.to(work))[None].contiguous(), idx,
                              batch.ao_atom != natm, fold=fold_any, sym64=True)
            else:
                v = (phi.to(work).mT @ wphi.to(work)).double()
                v = 0.5 * (v + v.mT)
                v_aug.view(-1).index_add_(0, (idx[:, :, None] * nao + idx[:, None, :]).reshape(-1), v.reshape(-1))
        if geometry:
            flat = batch.points.reshape(-1)
            w_bar[flat] = e.reshape(-1)
            y = (dphi.to(work) @ block[:, None]).double()                # [B,3,T,n]
            f = 2.0 * a[..., None] * x + 2.0 * torch.einsum("bxt,bxtn->btn", b, y)   # dE/dphi
            local = f[:, None] * dphi                                   # [B,3,T,n]
            g = 2.0 * b[..., None] * x[:, None]                         # dE/d(dphi_x) [B,3,T,n]
            for y_axis in range(3):
                local[:, y_axis] += sum(g[:, x_axis] * hphi[:, _PAIR_INDEX[(x_axis, y_axis)]]
                                        for x_axis in range(3))
            c_bar.index_add_(0, flat, local.sum(-1).permute(0, 2, 1).reshape(-1, 3))
            a_bar.index_add_(0, batch.ao_atom.reshape(-1), -local.sum(2).permute(0, 2, 1).reshape(-1, 3))
    if fused_scatter:                          # U + U^T - diag(U): the full symmetric operator
        full = v_aug + v_aug.mT
        full.diagonal().sub_(v_aug.diagonal())
        v_aug = full
    return dict(energy=energy,
                operator=v_aug,
                weight_bar=w_bar, coordinate_bar=c_bar,
                nuclear_bar=a_bar[:natm] if geometry else None)


@torch.no_grad()
def b97_operator_pass(plan: TiledPlan, density, coordinates, weights, positions, functional, floor, *, dtype=None,
                      cache=None, scatter=None):
    """b97_pass(operator=True, geometry=False) in two sweeps over the batches: the point densities and gradients of
    every point first, the functional's point terms of all points in one call (b97_point_terms per batch is ~240
    FP64 elementwise launches per batch: 7.5k launches of the W64 S0 semilocal pass), then the operator blocks; the
    density blocks from one pre-symmetrized copy (bit for bit _local_density's, _symmetric_work).  The same FP64
    values (the energy summed over the points in one sum).  Returns dict(energy, operator)."""
    table = plan.table
    nao, natm = table.nao, table.natm
    work = dtype or torch.float64
    sym = _symmetric_work([density.reshape(nao, nao)], work)
    x64, r64, w64 = coordinates.double(), positions.double(), weights.double()
    rho = coordinates.new_zeros(plan.points, dtype=torch.float64)
    grad = coordinates.new_zeros(3, plan.points, dtype=torch.float64)
    for index, batch in enumerate(plan.batches):
        phi, dphi, _ = _batch_ao(index, batch, table, x64, r64, cache=cache)
        x = (phi.to(work) @ _gather_blocks(sym, batch)[0]).double()     # [B,T,n]
        phi64, dphi64 = phi.double(), dphi.double()
        # padding rows duplicate the tile's first point: identical values, benign duplicate writes
        flat = batch.points.reshape(-1)
        rho[flat] = (x * phi64).sum(-1).reshape(-1)
        grad[:, flat] = (2.0 * torch.einsum("btn,bxtn->bxt", x, dphi64)).permute(1, 0, 2).reshape(3, -1)
        del x, phi64, dphi64
    e, a, b = b97_point_terms(functional, floor, rho, grad, w64, derivatives=True)
    energy = (e.double() * w64).sum()
    v_aug = coordinates.new_zeros(nao, nao, dtype=torch.float64)
    fused_scatter = scatter == "fused" and work == torch.float32 and coordinates.is_cuda
    if fused_scatter:
        from scripts.tiled_scatter_triton import upper_scatter
        fold_any = _table_has_images(table)
    for index, batch in enumerate(plan.batches):
        phi, dphi, _ = _batch_ao(index, batch, table, x64, r64, cache=cache)
        phi64, dphi64 = phi.double(), dphi.double()
        ab = a[batch.points] * batch.weight                              # [B,T]
        bb = b[:, batch.points].permute(1, 0, 2) * batch.weight[:, None]  # [B,3,T]
        wphi = ab[..., None] * phi64 + 2.0 * torch.einsum("bxt,bxtn->btn", bb, dphi64)
        idx = batch.ao_index
        if fused_scatter:
            upper_scatter(v_aug.view(1, -1), (phi.to(work).mT @ wphi.to(work))[None].contiguous(), idx,
                          batch.ao_atom != natm, fold=fold_any, sym64=True)
        else:
            v = (phi.to(work).mT @ wphi.to(work)).double()
            v = 0.5 * (v + v.mT)
            v_aug.view(-1).index_add_(0, (idx[:, :, None] * nao + idx[:, None, :]).reshape(-1), v.reshape(-1))
    if fused_scatter:                          # U + U^T - diag(U): the full symmetric operator
        full = v_aug + v_aug.mT
        full.diagonal().sub_(v_aug.diagonal())
        v_aug = full
    return dict(energy=energy, operator=v_aug)


# ----------------------------------------------------------------------------------------
# Autograd boundaries (first derivatives; no global tape over AO tensors)
# ----------------------------------------------------------------------------------------
class TiledB97Energy(torch.autograd.Function):
    """E_B97(P; coordinates, weights, positions) with one tile pass for value and adjoints."""

    @staticmethod
    def forward(ctx, density, coordinates, weights, positions, plan, functional, floor, dtype):
        need_p = ctx.needs_input_grad[0]
        need_g = any(ctx.needs_input_grad[1:4])
        out = b97_pass(plan, density.detach(), coordinates.detach(), weights.detach(), positions.detach(),
                       functional, floor, operator=need_p, geometry=need_g, dtype=dtype)
        ctx.save_for_backward(*(t if t is not None else torch.empty(0) for t in (
            out["operator"], out["coordinate_bar"], out["weight_bar"], out["nuclear_bar"])))
        ctx.dtypes = (density.dtype, coordinates.dtype, weights.dtype, positions.dtype)
        return out["energy"].to(weights.dtype)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, bar):
        operator, c_bar, w_bar, a_bar = ctx.saved_tensors
        d, c, w, r = ctx.dtypes
        bar = bar.double()
        return ((bar * operator).to(d) if ctx.needs_input_grad[0] else None,
                (bar * c_bar).to(c) if ctx.needs_input_grad[1] else None,
                (bar * w_bar).to(w) if ctx.needs_input_grad[2] else None,
                (bar * a_bar).to(r) if ctx.needs_input_grad[3] else None,
                None, None, None, None)


class TiledPointFeatures(torch.autograd.Function):
    """Point densities rho [D,P] and gradients [D,3,P] of AO densities (D matrices [nao,nao]
    passed separately, never stacked): the cell-J / ML-J point interface, differentiable in
    each density, the points and the AO centres."""

    @staticmethod
    def forward(ctx, coordinates, positions, plan, gradient, dtype, *densities):
        dense = [d.detach() for d in densities]
        rho, grad = features_pass(plan, dense, coordinates.detach(), positions.detach(), gradient=gradient,
                                  dtype=dtype)
        ctx.save_for_backward(coordinates.detach(), positions.detach(), *dense)
        ctx.plan, ctx.gradient, ctx.dtype = plan, gradient, dtype
        out_dtype = densities[0].dtype
        if gradient:
            return rho.to(out_dtype), grad.to(out_dtype)
        return rho.to(out_dtype), rho.new_zeros(0)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, rho_bar, grad_bar):
        coordinates, positions, *dense = ctx.saved_tensors
        need_density = any(ctx.needs_input_grad[5:])
        geometry = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        p_bar, c_bar, a_bar = vjp_pass(
            ctx.plan, dense, coordinates, positions, rho_bar.double(),
            grad_bar.double() if ctx.gradient and grad_bar is not None and grad_bar.numel() else None,
            want_density=need_density, want_geometry=geometry, dtype=ctx.dtype)
        density_bars = tuple(
            (p_bar[d].to(dense[d].dtype) if need_density and ctx.needs_input_grad[5 + d] else None)
            for d in range(len(dense)))
        return (c_bar.to(coordinates.dtype) if ctx.needs_input_grad[0] else None,
                a_bar.to(positions.dtype) if ctx.needs_input_grad[1] else None,
                None, None, None) + density_bars


# ----------------------------------------------------------------------------------------
# Neighbour-list grid kernels (cell-aware saturation, Becke partition)
# ----------------------------------------------------------------------------------------
class AtomCells:
    """Uniform cell list of (detached) atom positions for fixed-radius neighbour queries.

    ``cutoff`` = inf degenerates to "all atoms".  Queries return padded candidate indices
    [Q, K] (-1 padding) with an optional ``always`` atom per query inserted first."""

    def __init__(self, atoms: torch.Tensor, cutoff: float):
        self.atoms = atoms.detach().double()
        self.cutoff = float(cutoff)
        self.all = not math.isfinite(self.cutoff) or len(self.atoms) <= 1
        if self.all:
            return
        h = self.cutoff
        self.origin = self.atoms.amin(0) - h * 4096
        cell = ((self.atoms - self.origin) / h).floor().long()
        self.base = 1 << 20
        key = (cell[:, 0] * self.base + cell[:, 1]) * self.base + cell[:, 2]
        self.order = torch.argsort(key)
        self.unique, self.counts = torch.unique_consecutive(key[self.order], return_counts=True)
        self.starts = torch.cumsum(self.counts, 0) - self.counts
        self.width = int(self.counts.max())
        device = self.atoms.device
        self.offsets = torch.stack(torch.meshgrid(*(torch.arange(-1, 2, device=device),) * 3, indexing="ij"),
                                   -1).reshape(-1, 3)

    def query(self, points: torch.Tensor, always=None) -> torch.Tensor:
        q = points.detach().double()
        device = q.device
        n = len(self.atoms)
        if self.all:
            idx = torch.arange(n, device=device)[None].expand(len(q), -1)
            if always is None:
                return idx.clone()
            rest = idx[idx != always[:, None]].reshape(len(q), n - 1)
            return torch.cat((always[:, None], rest), 1)
        h = self.cutoff
        qc = ((q - self.origin) / h).floor().long().clamp(1, self.base - 2)
        nc = qc[:, None, :] + self.offsets[None]                               # [c,27,3]
        nk = (nc[..., 0] * self.base + nc[..., 1]) * self.base + nc[..., 2]
        pos = torch.searchsorted(self.unique, nk).clamp_max(len(self.unique) - 1)
        hit = self.unique[pos] == nk
        st = self.starts[pos]
        cn = torch.where(hit, self.counts[pos], torch.zeros_like(pos))
        j = torch.arange(self.width, device=device)
        cand = torch.where(j[None, None] < cn[..., None], self.order[(st[..., None] + j).clamp_max(n - 1)],
                           torch.full_like(st[..., None].expand(-1, -1, self.width), -1)).reshape(len(q), -1)
        dist = (q[:, None, :] - self.atoms[cand.clamp_min(0)]).norm(dim=-1)
        ok = (cand >= 0) & (dist < h)
        if always is not None:
            ok &= cand != always[:, None]
        count = ok.sum(-1)
        width = int(count.max()) if len(count) else 0
        order = torch.argsort((~ok).to(torch.int8), dim=-1, stable=True)[:, :width]
        sel = torch.gather(cand, 1, order)
        sel = torch.where(torch.arange(width, device=device)[None] < count[:, None], sel, torch.full_like(sel, -1))
        if always is not None:
            sel = torch.cat((always[:, None], sel), 1)
        return sel


def neighbour_lists(queries, atoms, cutoff, *, always=None):
    """Padded atom indices within ``cutoff`` of each query (see AtomCells)."""
    return AtomCells(atoms, cutoff).query(queries, always)


def element_a_table(numbers):
    """Treutler a[i,j] on element indices (same formula as model.grids.atom_grid.bragg_a_matrix)."""
    from model.grids.atom_grid import bragg_a_matrix
    z = sorted(set(int(v) for v in numbers))
    return bragg_a_matrix(z), {v: i for i, v in enumerate(z)}


def _smoothstep(x):
    """C2 switch on [0, 1]: 0 below, 1 above, 6x^5 - 15x^4 + 10x^3 between; and its derivative."""
    y = x.clamp(0.0, 1.0)
    return y * y * y * (10.0 - 15.0 * y + 6.0 * y * y), 30.0 * y * y * (1.0 - y) * (1.0 - y)


_BECKE_COMPILED = {}


def _becke_kernel(name):
    """The Becke row kernels fused by torch.compile (dozens of elementwise passes over [n, R, K] FP64 tensors per
    chunk); MLES_BECKE_COMPILE=0 keeps them eager.  Values agree with eager to 1e-13."""
    function = dict(forward=_becke_forward, backward=_becke_backward, rows=_becke_rows)[name]
    if os.environ.get("MLES_BECKE_COMPILE", "1") == "0":
        return function
    if name not in _BECKE_COMPILED:
        _BECKE_COMPILED[name] = torch.compile(function, dynamic=True)
    return _BECKE_COMPILED[name]


def _becke_forward(points, positions, cand, valid, a_elem, elem, iterations, taper=None, rows=None):
    """Becke product formula on per-point candidate sets (first candidate = owner).

    ``taper`` = (r_off, width) fades candidate atom j with tau_j = S((r_off - d_j) / width):
    s~_kj = 1 - tau_j (1 - s_kj) and P~_k = tau_k prod_j s~_kj (tau_owner = 1).  This is the exact
    all-atom Becke partition whenever every atom lies within r_off - width of the point, and a
    C2 function of all positions otherwise.

    ``rows`` [n, R] (candidate positions, rows[:, 0] = 0 = owner) restricts the cell products
    P~_k to those candidates (the others are treated as zero); every candidate still enters as a
    column factor.  Returns the value and the adjoint intermediates."""
    n, k = cand.shape
    c = cand.long().clamp_min(0)
    centre = positions.index_select(0, c.reshape(-1)).reshape(n, k, 3)
    dvec = points[:, None, :] - centre                                  # [n,K,3]
    d = dvec.norm(dim=-1)
    if rows is None:
        rows = torch.arange(k, device=cand.device)[None].expand(n, -1)
    row_valid = valid.gather(1, rows)
    column = torch.arange(k, device=cand.device)
    keep = row_valid[:, :, None] & valid[:, None, :] & (rows[:, :, None] != column[None, None, :])
    row_centre = centre.gather(1, rows[..., None].expand(-1, -1, 3))
    # padded and diagonal pairs get a unit displacement (finite, and masked below)
    disp = row_centre[:, :, None, :] - centre[:, None, :, :]           # [n,R,K,3]
    disp = torch.where(keep[..., None], disp, torch.ones_like(disp))
    pair = disp.norm(dim=-1)
    d_row = d.gather(1, rows)
    mu = (d_row[:, :, None] - d[:, None, :]) / pair
    e = elem[c]
    a = a_elem[e.gather(1, rows)[:, :, None], e[:, None, :]]
    xs = [mu + a * (1.0 - mu.square())]
    for _ in range(iterations):
        x = xs[-1]
        xs.append(0.5 * x * (3.0 - x.square()))
    s = 0.5 * (1.0 - xs[-1])
    if taper is None:
        tau = dtau = None
        factor = torch.where(keep, s, torch.ones_like(mu))
        cell = torch.where(row_valid, factor.prod(-1), torch.zeros_like(d_row))     # [n,R]
    else:
        r_off, width = taper
        tau, dtau = _smoothstep((r_off - d) / width)
        dtau = -dtau / width                                            # d tau / d d
        tau = torch.cat((torch.ones_like(tau[:, :1]), tau[:, 1:]), 1)  # owner never fades
        dtau = torch.cat((torch.zeros_like(dtau[:, :1]), dtau[:, 1:]), 1)
        tau = torch.where(valid, tau, torch.zeros_like(tau))
        factor = torch.where(keep, 1.0 - tau[:, None, :] * (1.0 - s), torch.ones_like(mu))
        cell = tau.gather(1, rows) * factor.prod(-1)
    total = cell.sum(-1)
    value = cell[:, 0] / total.clamp_min(1e-300)
    return value, (c, dvec, d, keep, disp, pair, mu, a, xs, s, factor, cell, total, tau, dtau, rows, row_valid)


def _becke_backward(bar, points, positions, cand, valid, a_elem, elem, iterations, positions_bar, taper=None,
                    rows=None):
    """Closed-form adjoint of _becke_forward; returns the point bar, accumulates positions_bar."""
    value, (c, dvec, d, keep, disp, pair, mu, a, xs, s, factor, cell, total, tau, dtau, rows, row_valid) = \
        _becke_forward(points, positions, cand, valid, a_elem, elem, iterations, taper, rows)
    R = rows.shape[1]
    owner = torch.zeros(R, dtype=bar.dtype, device=bar.device)
    owner[0] = 1.0
    clamped = total < 1e-300
    safe = total.clamp_min(1e-300)
    cell_bar = torch.where(clamped[:, None], bar[:, None] * owner[None] / safe[:, None],
                           bar[:, None] * (owner[None] - value[:, None]) / safe[:, None])
    cell_bar = torch.where(row_valid, cell_bar, torch.zeros_like(cell_bar))
    # exclusive products prod_{i != j} factor_ri (exact with zero factors)
    ones = torch.ones_like(factor[..., :1])
    left = torch.cat((ones, torch.cumprod(factor[..., :-1], -1)), -1)
    right = torch.cat((torch.cumprod(factor.flip(-1)[..., :-1], -1).flip(-1), ones), -1)
    factor_bar = cell_bar[..., None] * left * right                    # dL/dfactor_rj (without tau_r)
    d_bar = torch.zeros_like(d)
    if tau is None:
        s_bar = torch.where(keep, factor_bar, torch.zeros_like(factor))
    else:
        factor_bar = factor_bar * tau.gather(1, rows)[:, :, None]
        s_bar = torch.where(keep, factor_bar * tau[:, None, :], torch.zeros_like(factor))
        # tau_j enters every factor of column j and the cell weight of row j
        tau_bar = torch.where(keep, -factor_bar * (1.0 - s), torch.zeros_like(factor)).sum(1)
        tau_bar = tau_bar.scatter_add(1, rows, cell_bar * torch.where(row_valid, factor.prod(-1),
                                                                        torch.zeros_like(cell_bar)))
        d_bar = d_bar + tau_bar * dtau
    x_bar = -0.5 * s_bar
    for x in reversed(xs[:-1]):
        x_bar = x_bar * 1.5 * (1.0 - x.square())
    g = x_bar * (1.0 - 2.0 * a * mu)                                    # dL/dmu [n,R,K]
    gr = g / pair
    d_bar = d_bar.scatter_add(1, rows, gr.sum(-1)) - gr.sum(1)          # [n,K]
    r_bar = -g * mu / pair
    unit_pair = r_bar[..., None] * disp / pair[..., None]               # dL/d(row centre) per pair
    atom = torch.zeros_like(dvec).scatter_add(1, rows[..., None].expand(-1, -1, 3), unit_pair.sum(2))
    atom = atom - unit_pair.sum(1)
    unit = dvec / d.clamp_min(1e-300)[..., None]
    point_bar = (d_bar[..., None] * unit).sum(1)
    atom = atom - d_bar[..., None] * unit
    atom = torch.where(valid[..., None], atom, torch.zeros_like(atom))
    positions_bar.index_add_(0, c.reshape(-1), atom.reshape(-1, 3))
    return point_bar


@torch.no_grad()
def _becke_rows(points, positions, cand, valid, a_elem, elem, iterations, taper, rows_per_point, near=4,
                tolerance=1e-13):
    """Row screening: (rows [n,R], screened mask [n], R-row values [n]).  Each candidate's cell product
    is bounded by its factors against the ``near`` nearest atoms (all factors are <= 1); the R rows with
    the largest bounds are kept (owner first).  A point is screened only if the dropped rows' bounds
    sum to <= tolerance x the kept exact total; otherwise it must use every row.  The R-row value is
    the partition weight of every screened point."""
    n, k = cand.shape
    rows_per_point = _becke_row_count(rows_per_point, k)
    if k <= rows_per_point:
        return None, torch.zeros(n, dtype=torch.bool, device=cand.device), None
    c = cand.long().clamp_min(0)
    centre = positions.index_select(0, c.reshape(-1)).reshape(n, k, 3)
    d = (points[:, None, :] - centre).norm(dim=-1)
    m = min(near, k)
    near_idx = torch.topk(torch.where(valid, d, torch.full_like(d, math.inf)), m, dim=-1, largest=False).indices
    near_valid = valid.gather(1, near_idx)
    near_centre = centre.gather(1, near_idx[..., None].expand(-1, -1, 3))
    column = torch.arange(k, device=cand.device)
    keep = valid[:, :, None] & near_valid[:, None, :] & (column[None, :, None] != near_idx[:, None, :])
    disp = centre[:, :, None, :] - near_centre[:, None, :, :]          # [n,K,m,3]
    pair = torch.where(keep, disp.norm(dim=-1), torch.ones_like(keep, dtype=d.dtype))
    mu = (d[:, :, None] - d.gather(1, near_idx)[:, None, :]) / pair
    e = elem[c]
    a = a_elem[e[:, :, None], e.gather(1, near_idx)[:, None, :]]
    x = mu + a * (1.0 - mu.square())
    for _ in range(iterations):
        x = 0.5 * x * (3.0 - x.square())
    s = 0.5 * (1.0 - x)
    if taper is None:
        tau = torch.where(valid, torch.ones_like(d), torch.zeros_like(d))
        f = s
    else:
        tau, _ = _smoothstep((taper[0] - d) / taper[1])
        tau = torch.cat((torch.ones_like(tau[:, :1]), tau[:, 1:]), 1)
        tau = torch.where(valid, tau, torch.zeros_like(tau))
        f = 1.0 - tau.gather(1, near_idx)[:, None, :] * (1.0 - s)
    bound = tau * torch.where(keep, f, torch.ones_like(f)).prod(-1)    # >= P~_k
    score = torch.cat((torch.full_like(bound[:, :1], math.inf), bound[:, 1:]), 1)
    rows = torch.topk(score, rows_per_point, dim=-1).indices
    rows = torch.cat((torch.zeros_like(rows[:, :1]), rows[:, 1:]), 1)   # owner first
    dropped = bound.sum(-1) - bound.gather(1, rows).sum(-1)
    value, inter = _becke_forward(points, positions, cand, valid, a_elem, elem, iterations, taper, rows)
    screened = dropped.clamp_min(0.0) <= tolerance * inter[12]
    return rows, screened, value


def _becke_blocks(points, positions, cand, a_elem, elem, iterations, taper, rows_per_point, values=False):
    """Split one candidate block into (index, rows) groups: screened points with R rows, the rest
    with every row.  Deterministic, so forward and backward use the same partition.  ``values``:
    also return the R-row values of the screened group ((index, rows, value) triples, value None for
    groups that still need their forward)."""
    valid = cand >= 0
    if not rows_per_point:
        return [(None, None, None)] if values else [(None, None)]
    rows, screened, value = _becke_kernel("rows")(points, positions, cand, valid, a_elem, elem, iterations, taper,
                                                  rows_per_point)
    if rows is None:
        return [(None, None, None)] if values else [(None, None)]
    out = []
    hit = torch.nonzero(screened).flatten()
    miss = torch.nonzero(~screened).flatten()
    if len(hit):
        out.append((hit, rows.index_select(0, hit), value.index_select(0, hit)))
    # further tiers (MLES_BECKE_ROW_TIERS): the points the first row count misses are screened again with more rows,
    # at the same 1e-13 tolerance, before the all-row fallback (K^2 pair factors per point)
    for tier in _becke_row_tiers(rows.shape[1], cand.shape[1]):
        if not len(miss):
            break
        sub = cand.index_select(0, miss)
        rows_t, screened_t, value_t = _becke_kernel("rows")(points.index_select(0, miss), positions, sub, sub >= 0,
                                                            a_elem, elem, iterations, taper, tier)
        if rows_t is None:
            break
        hit_t = torch.nonzero(screened_t).flatten()
        if len(hit_t):
            out.append((miss.index_select(0, hit_t), rows_t.index_select(0, hit_t), value_t.index_select(0, hit_t)))
        miss = miss.index_select(0, torch.nonzero(~screened_t).flatten())
    if len(miss):
        out.append((miss, None, None))
    if not values:
        return [(index, r) for index, r, _ in out]
    return out


_SYSTEM = {"atoms": None}


def set_system_atoms(natm):
    """The size of the system whose geometry context is being built (GeometryContext): read by work_scale's "auto"
    rule for small systems; returns the previous value."""
    previous = _SYSTEM["atoms"]
    _SYSTEM["atoms"] = None if natm is None else int(natm)
    return previous


def work_scale(kind=None):
    """MLES_WORK_SCALE (default 1): multiplies chunk / work budgets of the tiled B97, neighbour-list Becke and
    saturation kernels, the linear THC K and the pair-RI K0.  Larger chunks = fewer kernel launches (the
    small-system force pass is launch-bound) at proportionally more temporary memory.  "auto" (the M1 family
    default, scripts/runtime_model.py): MLES_WORK_SCALE_DC (default 2) on data-centre GPUs (compute capability
    8.0 / 9.0 / 10.0: host-bound frames, >= 80 GB), 1 elsewhere; on data-centre GPUs, systems of at most
    MLES_WORK_SCALE_SMALL_ATOMS atoms (default 100; the current GeometryContext, set_system_atoms) take
    MLES_WORK_SCALE_SMALL (default 8) for the budgets named in MLES_WORK_SCALE_SMALL_KINDS (``kind``: "tiles" tile
    batches, "becke", "saturation", "thc", "pair_ri"; "all", or a list separated by "," or "+"; default
    "becke,saturation,thc,pair_ri"): whole-system Becke / saturation / THC / pair-RI chunks, H200 S1 frames at 33-74
    atoms 0.5-1.2 % faster.  The tile batches stay at the DC scale: at scale 8 their padded
    batches cost more GPU time than the launches they save (H200 ibuprofen 0.950 vs 0.881 s)."""
    value = (os.environ.get("MLES_WORK_SCALE", "1") or "1").strip()
    if value.lower() == "auto":
        from scripts.cuda_graph_replay import datacentre_gpu
        if not datacentre_gpu() and os.environ.get("MLES_WORK_SCALE_ANY_GPU", "0") != "1":      # (testing aid)
            value = "1"
        else:
            value = os.environ.get("MLES_WORK_SCALE_DC", "2")
            kinds = (os.environ.get("MLES_WORK_SCALE_SMALL_KINDS", _SMALL_KINDS) or _SMALL_KINDS).replace(
                " ", "").replace("+", ",").split(",")
            if small_system() and ("all" in kinds or kind in kinds):
                value = os.environ.get("MLES_WORK_SCALE_SMALL", "8")
    return max(float(value), 1e-3)


_SMALL_KINDS = "becke,saturation,thc,pair_ri"


def small_system():
    """The data-centre small-system rule: a data-centre GPU (MLES_WORK_SCALE_ANY_GPU=1: any GPU, a testing aid) and a
    current GeometryContext of at most MLES_WORK_SCALE_SMALL_ATOMS atoms (default 100; 0 = never).  Read by
    work_scale's "auto" budgets and the MO-chart TDA preconditioner's pair range (MLES_TDA_K_DIAGONAL_RANGE_ANG_MO)."""
    from scripts.cuda_graph_replay import datacentre_gpu
    if not datacentre_gpu() and os.environ.get("MLES_WORK_SCALE_ANY_GPU", "0") != "1":
        return False
    small = int(float(os.environ.get("MLES_WORK_SCALE_SMALL_ATOMS", "100") or 0))
    atoms = _SYSTEM["atoms"]
    return small > 0 and atoms is not None and atoms <= small


def small_system_factor(kind):
    """work_scale(kind) over the same scale without the small-system rule (1 when the rule does not apply): the factor
    for budgets fixed before the system size is known (the model's TiledOptions, made at model load)."""
    with_rule = work_scale(kind)
    saved = _SYSTEM["atoms"]
    _SYSTEM["atoms"] = None
    try:
        without = work_scale(kind)
    finally:
        _SYSTEM["atoms"] = saved
    return with_rule / without


def _becke_row_tiers(first, width):
    """Row counts of the further screening tiers of a candidate block (_becke_blocks) after a first tier of ``first``
    rows: MLES_BECKE_ROW_TIERS = comma-separated multipliers of the first row count (default "4"; "0" or "" = none,
    the single tier and the all-row fallback as before), each kept only while below the block width.  Exact: every
    tier applies the same 1e-13 bound test, so each point's value is the all-row partition weight to that tolerance."""
    value = (os.environ.get("MLES_BECKE_ROW_TIERS", "4") or "").strip()
    out, last = [], int(first)
    for item in value.split(","):
        item = item.strip()
        if not item or float(item) <= 1:
            continue
        rows = int(round(float(item) * int(first)))
        if rows <= last or rows >= int(width):
            continue
        out.append(rows)
        last = rows
    return out


def _becke_row_count(rows_per_point, width):
    """Screened rows per point for a candidate block of ``width``: at least ``rows_per_point``, up to width / 6
    (at most 32).  Dense 3D blocks (water W64: 184 candidates) then screen 89% instead of 68% of the points
    (unscreened points cost width^2 pair factors); every choice is exact to the 1e-13 screening tolerance."""
    if not rows_per_point:
        return 0
    return max(int(rows_per_point), min(32, int(width) // 6))


def _becke_chunks(grid_coords, parent, cells, work_entries, rows_per_point=0, query_points=None):
    """(start, stop, candidates) blocks with at most ``work_entries`` candidate pairs each
    (pairs per point: K^2 without row screening, about (R + 4) K with it)."""
    query_points = query_points or max(256, int(16384 * work_scale("becke")))
    for s in range(0, len(grid_coords), query_points):
        stop = min(len(grid_coords), s + query_points)
        cand = cells.query(grid_coords[s:stop], always=parent[s:stop])
        width = cand.shape[1]
        rows = _becke_row_count(rows_per_point, width)
        per_point = width * width if not rows else max(width * (rows + 4), 1)
        step = max(1, work_entries // per_point)
        for t in range(s, stop, step):
            u = min(stop, t + step)
            sub = cand[t - s:u - s]
            used = int((sub >= 0).sum(-1).max())
            yield t, u, sub[:, :used]


def _becke_topology_budget():
    """MLES_BECKE_TOPOLOGY_GB: bytes of Becke topology (int32 candidate sets, screened rows) the forward may keep for
    the backward; a number in GiB, or "auto" (default): 1 GiB, or 6 % of the card on cards of >= 64 GiB.  The 12 A
    candidate sets of a dense 3D cluster's grids outgrow 1 GiB at a few hundred waters, and the backward then
    recomputes the candidates and the row screening of every group (H200 W128 -> W256 Becke backward 2.0 -> 17.5 s
    with 1 GiB: x8.7 for x2 atoms, the forward x3.4)."""
    value = (os.environ.get("MLES_BECKE_TOPOLOGY_GB", "auto") or "auto").strip().lower()
    if value != "auto":
        return int(float(value) * 2**30)
    gib = 1.0
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 2**30
        if total >= 64:
            gib = max(gib, 0.06 * total)
    return int(gib * 2**30)


class _NeighbourBecke(torch.autograd.Function):
    """Becke partition of all points on neighbour candidate sets; closed-form backward.

    The forward keeps its detached topology (candidate sets, screened rows) for the backward when it fits
    ``MLES_BECKE_TOPOLOGY_GB`` (_becke_topology_budget): the backward then only recomputes each group's
    intermediates.  Beyond the budget the candidates and the row screening are recomputed (same deterministic
    partition)."""

    @staticmethod
    def _groups(grid_coords, atom_coords, parent, cells, a_elem, elem, iterations, work, taper, rows_per_point,
                values=False):
        for s, u, cand in _becke_chunks(grid_coords, parent, cells, work, rows_per_point):
            points = grid_coords[s:u]
            for index, rows, *value in _becke_blocks(points, atom_coords, cand, a_elem, elem, iterations, taper,
                                                     rows_per_point, values=values):
                if index is None:
                    yield s, u, None, points, cand, None, *value
                else:
                    yield s, u, index, points.index_select(0, index), cand.index_select(0, index), rows, *value

    @staticmethod
    def forward(ctx, grid_coords, atom_coords, parent, cells, a_elem, elem, iterations, work_entries, taper,
                rows_per_point):
        out = grid_coords.new_empty(len(grid_coords))
        args = (grid_coords, atom_coords, parent, cells, a_elem, elem, iterations, work_entries, taper, rows_per_point)
        budget = _becke_topology_budget()
        topology, used = ([], 0) if any(ctx.needs_input_grad[:2]) else (None, 0)
        for s, u, index, points, cand, rows, value in _NeighbourBecke._groups(*args, values=True):
            if value is None:
                value = _becke_kernel("forward")(points, atom_coords, cand, cand >= 0, a_elem, elem, iterations,
                                                 taper, rows)[0]
            if index is None:
                out[s:u] = value
            else:
                out.index_copy_(0, index + s, value)
            if topology is not None:
                cand32 = cand.to(torch.int32)
                used += 4 * cand32.numel() + (0 if index is None else 8 * index.numel()) + (
                    0 if rows is None else 8 * rows.numel())
                topology = topology + [(s, u, index, cand32, rows)] if used <= budget else None
        ctx.save_for_backward(grid_coords, atom_coords, parent, a_elem, elem)
        ctx.cells, ctx.iterations, ctx.work, ctx.taper, ctx.rows = cells, iterations, work_entries, taper, rows_per_point
        ctx.topology = topology
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, bar):
        grid_coords, atom_coords, parent, a_elem, elem = ctx.saved_tensors
        point_bar = torch.zeros_like(grid_coords)
        atom_bar = torch.zeros_like(atom_coords)
        topology = ctx.topology

        def make_groups():
            if topology is not None:
                return ((s, u, index, grid_coords[s:u] if index is None else grid_coords[s:u].index_select(0, index),
                         cand, rows) for s, u, index, cand, rows in topology)
            return _NeighbourBecke._groups(grid_coords, atom_coords, parent, ctx.cells, a_elem, elem,
                                           ctx.iterations, ctx.work, ctx.taper, ctx.rows)
        low = atom_coords.dtype != torch.float64
        # MLES_BECKE_DEFERRED_CHECK (default 1): the FP32 overflow check once after all groups (one host sync instead
        # of one per group; a failure reruns every group in FP64) instead of after each group (0: per group, as before)
        deferred = low and os.environ.get("MLES_BECKE_DEFERRED_CHECK", "1") != "0"
        for s, u, index, points, cand, rows in make_groups():
            local_bar = bar[s:u] if index is None else bar.index_select(0, index + s)
            saved = atom_bar.clone() if low and not deferred else None
            value = _becke_kernel("backward")(local_bar, points, atom_coords, cand, cand >= 0, a_elem, elem, ctx.iterations,
                                    atom_bar, ctx.taper, rows)
            if low and not deferred and not (bool(torch.isfinite(value).all())
                                             and bool(torch.isfinite(atom_bar).all())):
                # a partition whose cell products are near the bottom of the FP32 range overflows the adjoint's
                # 1 / total: this group's backward again in FP64 (exact; rare)
                group64 = torch.zeros_like(atom_bar, dtype=torch.float64)
                value = _becke_backward(local_bar.double(), points.double(), atom_coords.double(), cand, cand >= 0,
                                        a_elem.double(), elem, ctx.iterations, group64, ctx.taper, rows).to(value.dtype)
                atom_bar.copy_(saved + group64.to(atom_bar.dtype))
            if index is None:
                point_bar[s:u] = value
            else:
                point_bar.index_copy_(0, index + s, value)
        if deferred and not bool(torch.isfinite(point_bar).all() & torch.isfinite(atom_bar).all()):
            # an FP32 overflow somewhere (rare): every group again in FP64
            atom64 = torch.zeros_like(atom_bar, dtype=torch.float64)
            for s, u, index, points, cand, rows in make_groups():
                local_bar = bar[s:u] if index is None else bar.index_select(0, index + s)
                value = _becke_backward(local_bar.double(), points.double(), atom_coords.double(), cand, cand >= 0,
                                        a_elem.double(), elem, ctx.iterations, atom64, ctx.taper, rows)
                if index is None:
                    point_bar[s:u] = value.to(point_bar.dtype)
                else:
                    point_bar.index_copy_(0, index + s, value.to(point_bar.dtype))
            atom_bar = atom64.to(atom_bar.dtype)
        ctx.topology = None
        return point_bar, atom_bar, None, None, None, None, None, None, None, None


def neighbour_becke(grid_coords, atom_coords, parent, a_matrix=None, eps=1e-300, *, cutoff_bohr=math.inf,
                    taper_bohr=0.0, rows_per_point=0, numbers=None, work_entries=None):
    """Becke partition with per-point candidate atoms within ``cutoff_bohr`` (owner always kept).

    ``taper_bohr`` > 0 fades atoms smoothly (C2) between cutoff - taper and cutoff (see
    _becke_forward); 0 is a hard cutoff.  Identical to
    model.grids.becke.becke_partition_weights when every atom lies inside the (inner)
    cutoff.  ``rows_per_point`` > 0 enables row screening (_becke_rows): cell products of
    candidates bounded below 1e-13 of the total are skipped, others use every row.  Chunks of at
    most ``work_entries`` candidate pairs; closed-form backward."""
    natm = int(atom_coords.shape[0])
    if natm == 1:
        return torch.ones(len(grid_coords), dtype=atom_coords.dtype, device=atom_coords.device)
    # 4M candidate pairs per chunk (~1 GB of FP64 temporaries): the kernel is launch-bound below that
    work_entries = work_entries or int((1 << 22) * work_scale("becke"))
    iterations = int(os.environ.get("MLES_BECKE_ITERATIONS", "3"))
    if numbers is None:
        raise ValueError("neighbour Becke needs the atomic numbers")
    a_elem, index = element_a_table(numbers)
    a_elem = a_elem.to(atom_coords)
    elem = torch.as_tensor([index[int(v)] for v in numbers], device=atom_coords.device)
    cells = AtomCells(atom_coords, cutoff_bohr)
    taper = (float(cutoff_bohr), float(taper_bohr)) if taper_bohr > 0 and math.isfinite(cutoff_bohr) else None
    if os.environ.get("MLES_BECKE_TRITON", "0") == "1" and not cells.all:
        # opt-in (the M2 runtime): the tapered FP32 partition without row screening in three Triton kernels
        # (scripts/becke_triton.py: the same candidate sets, the same arithmetic in another FP32 order)
        from scripts import becke_triton
        if becke_triton.usable(grid_coords, atom_coords, taper, rows_per_point, iterations):
            out = becke_triton.neighbour_becke_triton(grid_coords, atom_coords, parent.to(grid_coords.device), cells,
                                                      a_elem, elem, taper)
            if out is not None:
                return out
    return _NeighbourBecke.apply(grid_coords, atom_coords, parent.to(grid_coords.device), cells, a_elem, elem,
                                 iterations, work_entries, taper, int(rows_per_point))


def _saturation_chunk(radius, direction, origin, neighbours, valid, positions, a_owner, margin, power, softmin,
                      taper=None):
    nb = neighbours.long().clamp_min(0)
    vec = positions.index_select(0, nb.reshape(-1)).reshape(*nb.shape, 3) - origin[:, None, :]   # [c,K,3]
    dist = vec.norm(dim=-1)
    self_mask = dist < 1e-8
    unit = vec / dist.clamp_min(1e-8)[..., None]
    cos = (direction[:, None, :].to(unit) * unit).sum(-1)
    a = a_owner
    safe_a = torch.where(a.abs() > 1e-12, a, torch.full_like(a, 1e-12))
    mu_star = torch.where(a.abs() > 1e-12, (1.0 - torch.sqrt(1.0 + 4.0 * safe_a * safe_a)) / (2.0 * safe_a),
                          torch.zeros_like(a))
    boundary = dist * 0.5 * (1.0 + mu_star)
    beta = 20.0
    facing = torch.nn.functional.softplus(beta * cos) / beta + 1e-3
    t = boundary / facing
    t = torch.where(self_mask, torch.full_like(t, 1e6), t)
    logits = -t / softmin
    if taper is not None:
        # smooth removal of neighbours approaching the cutoff: weight tau in the soft-min sum
        tau, _ = _smoothstep((taper[0] - dist) / taper[1])
        logits = logits + torch.log(torch.where(self_mask, torch.ones_like(tau), tau).clamp_min(1e-300))
    logits = torch.where(valid, logits, torch.full_like(t, -math.inf))
    limit = margin * (-softmin * torch.logsumexp(logits, dim=-1))
    ratio = (radius / limit.to(radius)).clamp_min(0.0)
    base = 1.0 + ratio.pow(power)
    new_radius = radius / base.pow(1.0 / power)
    jacobian = base.pow(-1.0 / power - 1.0)
    scale = torch.where(radius > 0, (new_radius / radius.clamp_min(1e-30)).square(), torch.ones_like(radius))
    return new_radius, scale * jacobian


class _NeighbourSaturation(torch.autograd.Function):
    """Cell-aware saturation of all points; backward recomputes each chunk under autograd and
    writes into preallocated gradients (no per-chunk full-size gradient buffers)."""

    @staticmethod
    def forward(ctx, radius, direction, positions, owner, atom_lists, a_elem, elem, params, chunk, taper):
        ctx.owner, ctx.atom_lists, ctx.a_elem, ctx.elem, ctx.params, ctx.chunk, ctx.taper = (
            owner, atom_lists, a_elem, elem, params, chunk, taper)
        new_r, factor = torch.empty_like(radius), torch.empty_like(radius)
        for s in range(0, len(radius), chunk):
            u = min(len(radius), s + chunk)
            new_r[s:u], factor[s:u] = _NeighbourSaturation._chunk_window(ctx, radius[s:u], direction, positions,
                                                                        s, u)
        ctx.save_for_backward(radius, direction, positions)
        return new_r, factor

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, r_bar, f_bar):
        radius, direction, positions = ctx.saved_tensors
        radius_bar, direction_bar = torch.zeros_like(radius), torch.zeros_like(direction)
        positions_bar = torch.zeros_like(positions)
        r_bar = torch.zeros_like(radius) if r_bar is None else r_bar
        f_bar = torch.zeros_like(radius) if f_bar is None else f_bar
        for s in range(0, len(radius), ctx.chunk):
            u = min(len(radius), s + ctx.chunk)
            with torch.enable_grad():
                rc = radius[s:u].detach().requires_grad_(True)
                dc = direction.detach().requires_grad_(direction.requires_grad or ctx.needs_input_grad[1])
                pc = positions.detach().requires_grad_(True)
                nr, fc = _NeighbourSaturation._chunk_window(ctx, rc, dc, pc, s, u)
                inputs = (rc, pc) + ((dc,) if ctx.needs_input_grad[1] else ())
                grads = torch.autograd.grad((nr, fc), inputs, (r_bar[s:u], f_bar[s:u]), allow_unused=True)
            radius_bar[s:u] = grads[0] if grads[0] is not None else 0.0
            if grads[1] is not None:
                positions_bar += grads[1]
            if ctx.needs_input_grad[1] and grads[2] is not None:
                direction_bar += grads[2]
        return (radius_bar, direction_bar if ctx.needs_input_grad[1] else None, positions_bar,
                None, None, None, None, None, None, None)

    @staticmethod
    def _chunk_window(ctx, radius_chunk, direction, pos, s, u):
        o = ctx.owner[s:u]
        nb = ctx.atom_lists[o]
        a_owner = ctx.a_elem[ctx.elem[o][:, None], ctx.elem[nb.clamp_min(0)]]
        return _saturation_chunk(radius_chunk, direction[s:u], pos.index_select(0, o), nb, nb >= 0, pos, a_owner,
                                 *ctx.params, taper=ctx.taper)


def neighbour_cell_saturated_radii(radius, direction, positions, parent_atoms, a_matrix, *, margin, power,
                                   softmin, cutoff_bohr=math.inf, taper_bohr=0.0, numbers=None,
                                   work_entries=None):
    """hub_spoke_grid.cell_saturated_radii restricted to neighbours within ``cutoff_bohr`` of the
    spoke owner (the owner itself is always included, t = 1e6, as in the dense softmin);
    ``taper_bohr`` > 0 weights neighbours by a C2 switch over [cutoff - taper, cutoff]."""
    if radius.shape[0] != 1:
        raise ValueError("neighbour saturation is single-geometry")
    pos = positions[0]
    owner = parent_atoms.to(device=pos.device, dtype=torch.long)
    natm = len(pos)
    a_elem, index = element_a_table(numbers)
    a_elem = a_elem.to(pos)
    elem = torch.as_tensor([index[int(v)] for v in numbers], device=pos.device)
    atom_lists = AtomCells(pos, cutoff_bohr).query(pos, always=torch.arange(natm, device=pos.device))
    work_entries = work_entries or int((1 << 20) * work_scale("saturation"))
    chunk = max(1, work_entries // atom_lists.shape[1])
    taper = (float(cutoff_bohr), float(taper_bohr)) if taper_bohr > 0 and math.isfinite(cutoff_bohr) else None
    new_r, factor = _NeighbourSaturation.apply(radius[0], direction[0], pos, owner, atom_lists, a_elem, elem,
                                               (margin, power, softmin), chunk, taper)
    return new_r[None], factor[None]


@contextmanager
def neighbour_grid_kernels(numbers, *, becke_cutoff_bohr=math.inf, saturation_cutoff_bohr=math.inf,
                           becke_taper_bohr=0.0, saturation_taper_bohr=0.0, becke_rows=0):
    """Install the neighbour-list saturation and Becke kernels for one grid build.

    The B97 controller (hub_spoke_grid.HubSpokeGridController.forward_batch) and the transport
    assembly (transport_quadrature.assemble_transport_grid) look these names up at call time;
    nothing else changes.  Not thread-safe (module attributes are swapped)."""
    import model.pbe_operator.hub_spoke_grid as hub
    import model.pbe_operator.transport_quadrature as transport
    for name in ("NAO_BECKE_COMPONENT_LINK_CUTOFF_ANGSTROM", "NAO_LOCAL_BECKE_CUTOFF_ANGSTROM",
                 "NAO_LOCAL_BECKE_NEIGHBORS"):
        if float(os.environ.get(name, "0") or 0) > 0:
            raise RuntimeError(f"{name} selects another Becke kernel; unset it for the tiled grid")
    numbers = [int(v) for v in numbers]
    saved = (hub.cell_saturated_radii, transport.becke_partition_weights)
    hub.cell_saturated_radii = partial(neighbour_cell_saturated_radii, cutoff_bohr=saturation_cutoff_bohr,
                                       taper_bohr=saturation_taper_bohr, numbers=numbers)
    transport.becke_partition_weights = partial(neighbour_becke, cutoff_bohr=becke_cutoff_bohr,
                                                taper_bohr=becke_taper_bohr, rows_per_point=becke_rows,
                                                numbers=numbers)
    try:
        yield
    finally:
        hub.cell_saturated_radii, transport.becke_partition_weights = saved


@contextmanager
def chunked_spoke_head(controller, *, spokes_per_chunk=4096):
    """Checkpoint the direct-CDF spoke head of ``controller`` in spoke chunks.

    DirectCDFSpokeHead gathers every atom's generated [parameters x channels] matrix onto
    its 146 spokes for every degree and keeps those copies on the autograd tape
    (~12 MB per atom).  Per-spoke outputs are independent, so the head is evaluated on
    spoke chunks inside non-reentrant checkpoints: the tape keeps only the chunk inputs.
    The parameters in effect at call time (functional_call of the master controller) are
    captured and re-installed for the backward recomputation."""
    from torch.nn.utils.stateless import _reparametrize_module
    head = getattr(controller, "direct_quantile_head", None)
    if head is None:
        yield
        return
    original = type(head)._forward_batch

    def forward_batch(features, spoke_directions, spoke_atoms):
        grad = torch.is_grad_enabled()
        params = dict(head.named_parameters())

        def run(directions, atoms, *feats):
            with _reparametrize_module(head, params):
                out, diag = original(head, list(feats), directions, atoms)
            return out, diag["spoke_outputs_by_l"]

        outs, by_l = [], []
        # memory for compute (MLES_SPOKE_CHECKPOINT_ABOVE, default 16384 spokes, ~110 atoms; 0: always): smaller
        # molecules keep the head's tape (~12 MB per atom) instead of recomputing it in the force backward
        above = int(os.environ.get("MLES_SPOKE_CHECKPOINT_ABOVE", "16384"))
        checkpointed = grad and (above <= 0 or spoke_atoms.numel() > above)
        step = spokes_per_chunk if checkpointed or not grad else max(1, spoke_atoms.numel())
        for start in range(0, spoke_atoms.numel(), step):
            sl = slice(start, start + step)
            args = (spoke_directions[..., sl, :], spoke_atoms[sl], *features)
            out, by = (checkpoint(run, *args, use_reentrant=False, determinism_check="none") if checkpointed
                       else run(*args))
            outs.append(out)
            by_l.append(by)
        by_l = torch.cat(by_l, dim=2)
        zero = by_l.new_zeros(len(features))
        return torch.cat(outs, dim=1), {
            "spoke_outputs_by_l": by_l, "hub_feature_rms_by_l": zero, "tp_weight_rms_by_l": zero,
            "inactive_tp_fraction_by_l": zero, "active_l_max": head.active_l_max.to(by_l),
            "resolution_allowed_l": torch.full((len(features),), head.l_max, dtype=by_l.dtype, device=by_l.device)}

    head.forward_batch = forward_batch
    try:
        yield
    finally:
        del head.forward_batch


@contextmanager
def fast_composition_templates():
    """Build ClassicalGridTemplate objects without PySCF's molecular Becke partition.

    ClassicalGridTemplate reads only gen_atomic_grids() and the rule attributes of the PySCF
    Grids object; Grids.build() additionally partitions every point over every atom on the
    CPU (O(P N^2)), which dominates composition setup for large systems.  The templates are
    bitwise identical."""
    import model.pbe_operator.classical_grid_rules as rules
    saved = rules.build_classical_grid

    def build_without_partition(molecule, rule, *, partition=False):  # never partitions (signature as patched)
        if os.environ.get("FOCK_INFERENCE_DISABLE_GPU4PYSCF") == "1":
            import sys
            sys.modules.setdefault("gpu4pyscf", None)
        from model.grids.unsorted import UnsortedGrids
        grid = UnsortedGrids(molecule)
        grid.atom_grid = rule.atom_grid()
        grid.prune = rules._pruning(rule)
        grid.alignment = int(rule.alignment)
        return grid

    rules.build_classical_grid = build_without_partition
    try:
        yield
    finally:
        rules.build_classical_grid = saved


# ----------------------------------------------------------------------------------------
# High-level object
# ----------------------------------------------------------------------------------------
@dataclass
class TiledOptions:
    """Execution options.  Defaults are the validated production setting
    (runs/audits/qm9_cs_20261007/scaling/b97_tiled_*.json): AO screening at 1e-9; Becke
    neighbours within 12 A of each point with a C2 fade-out over the outer 2 A and row screening
    (12 rows, exact to 1e-13); saturation neighbours within 8 A of the spoke owner with a 1 A
    C2 fade-out.  Hard cutoffs (taper 0) make the energy discontinuous in the positions.
    ao_threshold=0 and infinite cutoffs reproduce the dense path to summation order."""
    tile_points: int = 128
    ao_threshold: float = 1e-9
    # MLES_BECKE_CUTOFF_ANG / MLES_BECKE_TAPER_ANG (defaults 12 / 2 A)
    becke_cutoff_bohr: float = field(default_factory=lambda: float(os.environ.get("MLES_BECKE_CUTOFF_ANG", "12"))
                                     / BOHR_ANG)
    saturation_cutoff_bohr: float = 8.0 / BOHR_ANG
    becke_taper_bohr: float = field(default_factory=lambda: float(os.environ.get("MLES_BECKE_TAPER_ANG", "2"))
                                    / BOHR_ANG)   # C2 fade-out width below the cutoff (0 = hard cutoff)
    saturation_taper_bohr: float = 1.0 / BOHR_ANG
    becke_rows: int = 12                    # row screening: rows per point (0 = all candidate rows)
    batch_elements: int = field(default_factory=lambda: int((1 << 21) * work_scale("tiles")))
    max_batch_tiles: int = field(default_factory=lambda: max(16, int(64 * work_scale("tiles"))))
    gemm_dtype: torch.dtype | None = None     # None = FP64 (dense-path precision)
    spokes_per_chunk: int = 4096

    def contract(self):
        return dict(tile_points=self.tile_points, ao_threshold=self.ao_threshold,
                    becke_cutoff_bohr=self.becke_cutoff_bohr, saturation_cutoff_bohr=self.saturation_cutoff_bohr,
                    becke_taper_bohr=self.becke_taper_bohr, saturation_taper_bohr=self.saturation_taper_bohr,
                    becke_rows=self.becke_rows,
                    batch_elements=self.batch_elements, gemm_dtype=str(self.gemm_dtype or torch.float64))


class TiledB97Grid:
    """Learned B97 quadrature with tiled AO execution.

    coordinates [P,3], weights [P], atomic_grid_sizes, positions [N,3] are the (live or
    detached) point quantities of the grid; the plan is the detached execution topology.
    """

    def __init__(self, grid, coordinates, weights, atomic_grid_sizes, positions, options: TiledOptions,
                 table: ShellTable | None = None, prepared=None):
        from model.functional_spec import is_semilocal_functional
        if not is_semilocal_functional(grid.functional):
            raise ValueError("tiled B97 requires an analytic closed-shell semilocal integrand (wB97X-D or B3LYP5)")
        if getattr(grid, "_reference_center_p_alpha", None) is not None:
            raise ValueError("tiled B97 implements the full integrand (b97_mode='full') only")
        self.grid, self.functional = grid, grid.functional
        self.floor = grid.controller.config.density_derivative_floor
        self.coordinates, self.weights, self.positions = coordinates, weights, positions
        self.atomic_grid_sizes = atomic_grid_sizes
        self.prepared = prepared            # AO-free PreparedGridBatch (ML-J readout geometry)
        self.options = options
        self.table = table or build_shell_table(grid.template.basis, options.ao_threshold, positions.device)
        factor = small_system_factor("tiles")          # (the small-system rule of work_scale: options predate the size)
        self.plan = build_plan(coordinates, positions, self.table, tile_points=options.tile_points,
                               batch_elements=int(options.batch_elements * factor),
                               max_batch_tiles=int(options.max_batch_tiles * factor))
        self.ao_cache = None

    def detached(self):
        """The same grid (plan, shell table, options) with detached point quantities: the fixed-geometry SCF
        view of a live grid whose graph is kept for a later force backward."""
        from dataclasses import replace
        out = object.__new__(TiledB97Grid)
        out.__dict__.update(self.__dict__)
        out.coordinates, out.weights = self.coordinates.detach(), self.weights.detach()
        out.positions = self.positions.detach()
        if self.prepared is not None:
            out.prepared = replace(self.prepared, coordinates=self.prepared.coordinates.detach(),
                                   grid_weights=self.prepared.grid_weights.detach(),
                                   atomic_grid_weights=self.prepared.atomic_grid_weights.detach(),
                                   positions=self.prepared.positions.detach())
        out.ao_cache = None
        return out

    def enable_ao_cache(self, budget_bytes=None, *, gradients=True, hessian=False):
        """Cache tile AO values for value-only passes at this fixed geometry (SCF / TDA).  Budget:
        env MLES_TILED_AO_CACHE_GB (default 4).  ``gradients=False``: AO values only (a grid read by value
        passes alone, such as the learned J grid).  ``hessian``: also the AO Hessians, so that the same cache serves
        a later force pass's geometry adjoints (shared_force_cache)."""
        if self.coordinates.requires_grad or self.positions.requires_grad:
            raise ValueError("the AO cache serves a detached (fixed) geometry only")
        if budget_bytes is None:
            budget_bytes = cache_budget("MLES_TILED_AO_CACHE_GB", 4.0)
        self.ao_cache = TiledAOCache(self.plan, self.coordinates, self.positions, budget_bytes,
                                     dtype=self.options.gemm_dtype or torch.float64, gradients=gradients,
                                     hessian=hessian)
        return self.ao_cache

    def shared_force_cache(self, *, hessian=True):
        """MLES_SHARED_AO_CACHE (default 1): for a context whose force pass follows (kept force graph), one AO
        cache with what the force's geometry adjoints read (values, gradients and, for gradient-channel grids, Hessians)
        instead of a value cache for the SCF / TDA and a second evaluation of every tile in the force (_TiledSpec reuses
        it).  Built when the complete cache fits the geometry budget MLES_TILED_GEOMETRY_CACHE_GB (default 2);
        otherwise the plain SCF cache (None returned)."""
        import os
        if os.environ.get("MLES_SHARED_AO_CACHE", "1") == "0":
            return None
        dtype = self.options.gemm_dtype or torch.float64
        budget = cache_budget("MLES_TILED_GEOMETRY_CACHE_GB", 2.0)
        if TiledAOCache.bytes_needed(self.plan, dtype, hessian=hessian, gradients=True) > budget:
            return None
        return self.enable_ao_cache(budget, gradients=True, hessian=hessian)

    # -- differentiable scalars ------------------------------------------------------
    def energy(self, density):
        """E_B97[P] (closed shell, total P), differentiable in P, points, weights and centres."""
        return TiledB97Energy.apply(density, self.coordinates, self.weights, self.positions, self.plan,
                                    self.functional, self.floor, self.options.gemm_dtype)

    def point_features(self, densities, *, gradient=False):
        """rho [D,P] (and grad rho [D,3,P]) for a list/stack of D densities, or [P] for one matrix."""
        single = torch.is_tensor(densities) and densities.ndim == 2
        items = [densities] if single else (list(densities.unbind(0)) if torch.is_tensor(densities)
                                            else list(densities))
        if self.ao_cache is not None and not (torch.is_grad_enabled() and any(d.requires_grad for d in items)):
            rho, grad = features_pass(self.plan, items, self.coordinates.detach(), self.positions.detach(),
                                      gradient=gradient, dtype=self.options.gemm_dtype, cache=self.ao_cache)
        else:
            rho, grad = TiledPointFeatures.apply(self.coordinates, self.positions, self.plan, gradient,
                                                 self.options.gemm_dtype, *items)
        if single:
            return (rho[0], grad[0]) if gradient else rho[0]
        return (rho, grad) if gradient else rho

    # -- value-only (SCF / TDA) ------------------------------------------------------
    @torch.no_grad()
    def energy_operator(self, density):
        out = b97_pass(self.plan, density, self.coordinates.detach(), self.weights.detach(),
                       self.positions.detach(), self.functional, self.floor, operator=True, geometry=False,
                       dtype=self.options.gemm_dtype, cache=self.ao_cache)
        return out["energy"], out["operator"]

    @torch.no_grad()
    def potential_operator(self, potentials):
        """sum_g v_g phi_g phi_g^T for point potentials v [D,P] or [P] (J consumers' adjoint)."""
        single = potentials.ndim == 1
        v = potentials[None] if single else potentials
        p_bar, _, _ = vjp_pass(self.plan, [], self.coordinates.detach(), self.positions.detach(), v.double(), None,
                               want_density=True, want_geometry=False, dtype=self.options.gemm_dtype,
                               cache=self.ao_cache)
        return p_bar[0] if single else torch.stack(p_bar)

    def response(self, density, triplet=False):
        """Singlet (triplet) B97 response (TDA / CPHF kernel) at the ground density; see TiledB97Response."""
        return TiledB97Response(self, density, triplet=triplet)

    def export(self):
        """Point quantities for the cell-J and ML-J consumers (dense-path point order)."""
        return dict(coordinates=self.coordinates, weights=self.weights, atomic_grid_sizes=self.atomic_grid_sizes,
                    positions=self.positions, point_features=self.point_features,
                    potential_operator=self.potential_operator, plan_stats=self.plan.stats)


def _compiled_response(functional, rho):
    """MLES_B97_RESPONSE_COMPILED (default 1): the singlet response Hessian from the compiled wB97X-D partials where
    the compiled point derivatives apply (scripts/xc_point_derivatives.enabled, CUDA)."""
    if os.environ.get("MLES_B97_RESPONSE_COMPILED", "1") == "0" or not rho.is_cuda:
        return False
    from scripts.xc_point_derivatives import enabled
    return enabled(functional)


class TiledB97Response:
    """Exact singlet (or triplet) B97 second-derivative action on the tiled grid.

    Same algebra as scripts/qm9_cs_tda.B97PointResponse (per-point 8x8 descriptor Hessian
    in (rho_a, rho_b, grad_a, grad_b), singlet reduction), but the transition densities are
    AO matrices contracted tile-wise: memory O(P) for the Hessian plus the AO matrices.
    ``triplet``: the spin-flip kernel f_aa - f_ab (d rho_a = -d rho_b) of the spin-resolved integrand
    (spin_functional; the checkpoint's restricted adapter has f_aa = f_ab, a zero triplet kernel)."""

    def __init__(self, tiled: TiledB97Grid, density, triplet=False):
        self.tiled = tiled
        plan, x, r = tiled.plan, tiled.coordinates.detach(), tiled.positions.detach()
        weights = tiled.weights.detach().double()
        rho, grad = features_pass(plan, density.detach()[None], x, r, gradient=True, dtype=tiled.options.gemm_dtype,
                                  cache=tiled.ao_cache)
        rho, grad = 0.5 * rho[0], 0.5 * grad[0]                       # per-spin descriptors
        functional, floor = tiled.functional, tiled.floor
        self.triplet = triplet
        if not triplet and _compiled_response(functional, rho):
            self._compiled(functional, floor, rho, grad, weights)
            return
        if triplet:
            functional = spin_functional(functional)
        with torch.enable_grad():
            rr = torch.stack((rho, rho)).requires_grad_(True)          # [2, P]
            gg = torch.stack((grad, grad)).requires_grad_(True)        # [2, 3, P]
            value = functional.get_exc_density(dict(density=rr.clamp_min(floor), grad=gg))
            energy = (value.to(weights) * weights).sum()
            dr, dg = torch.autograd.grad(energy, (rr, gg), create_graph=True)
            points = rho.shape[0]
            basis_r = torch.zeros(8, 2, points, dtype=rr.dtype, device=rr.device)
            basis_g = torch.zeros(8, 2, 3, points, dtype=gg.dtype, device=gg.device)
            basis_r[0, 0] = 1
            basis_r[1, 1] = 1
            for spin in range(2):
                for axis in range(3):
                    basis_g[2 + 3 * spin + axis, spin, axis] = 1
            hr, hg = torch.autograd.grad((dr, dg), (rr, gg), grad_outputs=(basis_r, basis_g),
                                         is_grads_batched=True)
        h = torch.cat((hr, hg.reshape(8, 6, -1)), dim=1).permute(2, 1, 0).detach()   # [P, out, in]
        sign = -1.0 if triplet else 1.0         # alpha response to (d rho_a, d rho_b) = (1, +-1) d rho
        self.h_rho = h[:, 0, 0] + sign * h[:, 0, 1]
        self.h_rho_grad = h[:, 0, 2:5] + sign * h[:, 0, 5:8]
        self.h_grad_rho = h[:, 2:5, 0] + sign * h[:, 2:5, 1]
        self.h_grad_grad = h[:, 2:5, 2:5] + sign * h[:, 2:5, 5:8]

    def _compiled(self, functional, floor, rho, grad, weights):
        """The singlet Hessian of the restricted wB97X-D adapter from its compiled point partials
        (scripts/xc_point_derivatives): E = sum_g w e(rho, sigma), rho = sum_s max(rho_s, floor), sigma = |sum_s grad_s|^2
        with equal spin descriptors rho_s = rho / 2, grad_s = grad / 2 gives
          h_rho = 2 w e_rr m,  h_rho_grad = h_grad_rho = 4 w e_rs G m,  h_grad_grad = 4 w e_s I + 8 w e_ss G G^T
        (G the total gradient, m = [rho_s >= floor] the clamp's derivative mask), the same values as the eager autograd
        Hessian of the integrand (~1.5k kernel launches) in a few fused kernels.  MLES_B97_RESPONSE_COMPILED=0: eager."""
        from scripts.xc_point_derivatives import _third
        dtype = functional.evaluation_dtype_marker.dtype
        half = rho.to(dtype)
        mask = (half >= floor).to(dtype)
        total = 2.0 * half.clamp_min(floor)
        g = 2.0 * grad.to(dtype)                                      # total gradient [3, P]
        sigma = g.square().sum(0)
        _, e_s, e_rr, e_rs, e_ss, *_ = _third(total, sigma)
        w = weights.to(dtype)
        self.h_rho = 2.0 * w * e_rr * mask
        self.h_rho_grad = (4.0 * w * e_rs * mask)[:, None] * g.mT           # [P, 3]
        self.h_grad_rho = self.h_rho_grad
        self.h_grad_grad = ((8.0 * w * e_ss)[:, None, None] * (g.mT[:, :, None] * g.mT[:, None, :])
                            + (4.0 * w * e_s)[:, None, None] * torch.eye(3, dtype=dtype, device=g.device))

    @torch.no_grad()
    def potential(self, transition):
        """Alpha potential response dF [D,nao,nao] to symmetric AO transition densities
        X [D,nao,nao] with d rho_a = d rho_b = phi^T X phi."""
        tiled = self.tiled
        rho, grad = features_pass(tiled.plan, transition, tiled.coordinates.detach(), tiled.positions.detach(),
                                  gradient=True, dtype=tiled.options.gemm_dtype,
                                  cache=tiled.ao_cache)                                   # [D,P], [D,3,P]
        v_rho = self.h_rho * rho + torch.einsum("gx,dxg->dg", self.h_rho_grad, grad)
        v_grad = (self.h_grad_rho.mT[None] * rho[:, None, :]
                  + torch.einsum("gxy,dyg->dxg", self.h_grad_grad, grad))
        operator, _, _ = vjp_pass(tiled.plan, transition, tiled.coordinates.detach(), tiled.positions.detach(),
                                  v_rho, v_grad, want_density=True, want_geometry=False,
                                  dtype=tiled.options.gemm_dtype, cache=tiled.ao_cache)
        return torch.stack(operator)

    def tda_action(self, amplitude, occupied, virtual):
        """amplitude [..., nocc, nvir] -> C_o^T dF_alpha C_v (B97PointResponse.__call__ convention)."""
        shape = amplitude.shape
        x = amplitude.reshape(-1, *shape[-2:]).to(occupied)
        m = occupied[None] @ x @ virtual.mT[None]
        operator = self.potential(0.5 * (m + m.mT))
        return (occupied.mT[None] @ operator @ virtual[None]).reshape(shape)


def tiled_b97_grid(model, row, positions, shared, options: TiledOptions | None = None, *, live=True,
                   detach_parameters=False):
    """Build the learned B97 grid without dense AO tensors and wrap it for tiled execution.

    ``live``: keep the autograd graph from positions (and the trunk features in ``shared``)
    to the point coordinates and weights; otherwise the geometry is detached (SCF).
    ``detach_parameters``: B97 CDF parameters enter as constants (a reader such as ML-J that
    may not move the B97 quadrature); coordinate derivatives stay live."""
    from torch.func import functional_call
    from scripts.qm9_cs_ml_j import _GridPreparation
    options = options or TiledOptions()
    with fast_composition_templates():
        _, _, (b97, _) = model.topology(row)
    params = {"grid.controller." + n: (v.detach() if detach_parameters else v)
              for n, v in model.master.named_parameters() if not n.startswith("backbone.")}

    class _NoAO(_GridPreparation):
        def forward(self, positions, features):
            result = self.grid.prepare_density_batch(positions[None], detach_geometry=False, evaluate_ao=False,
                                                     precomputed_controller_features=features)
            self.grid.last_transport_grids = ()
            self.grid.last_transport_grid = None
            self.grid.last_diagnostics = None
            return result

    with neighbour_grid_kernels(row["numbers"], becke_cutoff_bohr=options.becke_cutoff_bohr,
                                saturation_cutoff_bohr=options.saturation_cutoff_bohr,
                                becke_taper_bohr=options.becke_taper_bohr,
                                saturation_taper_bohr=options.saturation_taper_bohr,
                                becke_rows=options.becke_rows), \
            chunked_spoke_head(b97.grid.controller, spokes_per_chunk=options.spokes_per_chunk):
        with torch.set_grad_enabled(live and torch.is_grad_enabled()):
            prepared = functional_call(_NoAO(b97.grid), params, (positions, shared[0]), strict=False)
    if prepared.geometry_residual_energy is not None:
        raise ValueError("geometry residual energies are not supported by the tiled path")
    if not live:
        from dataclasses import replace
        prepared = replace(prepared, coordinates=prepared.coordinates.detach(),
                           grid_weights=prepared.grid_weights.detach(),
                           atomic_grid_weights=prepared.atomic_grid_weights.detach(),
                           positions=prepared.positions.detach())
    coords, weights = prepared.coordinates[0], prepared.grid_weights[0]
    return TiledB97Grid(b97.grid, coords, weights, prepared.atomic_grid_sizes, positions, options,
                        prepared=prepared)


# ----------------------------------------------------------------------------------------
# J consumers on the tiled B97 points (ML-J readout, Gaussian-cell J)
# ----------------------------------------------------------------------------------------
def _ml_j_inputs(model, row, positions, tiled, shared, geometry=None):
    """(j, AO-free prepared batch, clone, readout features, edges); ``geometry`` = a precomputed
    ColdJ.geometry() tuple of this grid (its own trunk is then not rerun)."""
    j = model.j
    if not hasattr(j, "inner"):
        raise NotImplementedError("the GNN-free LocalJ consumer reads its own prepared grid; not adapted")
    if geometry is not None:
        _, clone, features, edges = geometry
        return j, tiled.prepared, clone, features, edges
    prepared, clone, features, edges = j.geometry(row, positions, shared, prepared=tiled.prepared)
    return j, prepared, clone, features, edges


def tiled_ml_j_energy(model, row, positions, tiled, density, reference, shared):
    """ColdJ.energy on the tiled grid: point densities from TiledPointFeatures (FP64, cast to the
    readout's FP32) instead of dense AO collocation.  Live in P, positions and the grid."""
    j, prepared, clone, features, edges = _ml_j_inputs(model, row, positions, tiled, shared)
    if j.inner.scales is None:
        raise ValueError("J requires training-only all-species calibration")
    from torch.func import functional_call
    rows = tiled.point_features([density.double(), reference.double().to(density.device)])
    rho, rho0 = rows[0].float()[None], rows[1].float()[None]
    result = functional_call(clone, j.inner.parameters(), (rho, prepared), dict(
        reference_density=rho0, total_electron_count=rho.new_tensor([sum(row["numbers"]) - int(row.get("charge", 0))]),
        compute_potential=False, create_potential_graph=False,
        precomputed_features=features, precomputed_edge_scalars=edges), strict=False)
    return result.energy.sum()


def _cell_inputs(model, tiled):
    cell = model.j_cell
    if cell is None or cell.points != "b97":
        raise ValueError("the tiled adapter serves the Gaussian-cell J on the B97 points")
    base = float(model.config["width_scale"]) * cell.width_scale
    weights = tiled.weights
    sigma = weights.abs().clamp_min(1e-18).pow(1.0 / 3.0) * base
    return cell, weights, sigma


def tiled_cell_j_energy(model, tiled, density, reference, live_overlap=None):
    """GaussianCellJ.energy (points='b97') with q_g = w_g drho_g from tiled point densities.
    Matrix-free kernel (cell_apply); live in P, positions and the grid."""
    cell, weights, sigma = _cell_inputs(model, tiled)
    delta = density.double() - reference.double()
    if getattr(cell, "charge", None) == "ao":
        from scripts.qm9_tiled_fock import _TiledSpec, ao_charge_correction
        rows = tiled.point_features(delta) - ao_charge_correction(
            _TiledSpec(tiled), tiled.coordinates, tiled.positions, weights.double(), live_overlap, delta)
        return cell.quadratic(weights * rows, tiled.coordinates, sigma).double()
    if cell.neutralize:
        rows = tiled.point_features([delta, reference.double()])
        q = weights * rows[0]
        q0 = weights * rows[1]
        excess = q.sum() - (live_overlap.to(delta) * delta).sum().to(q)
        q = q - excess * (q0 / q0.sum())
    else:
        q = weights * tiled.point_features(delta)
    return cell.quadratic(q, tiled.coordinates, sigma).double()


def tiled_force_energy(model, row, positions, tiled, density, reference, shared, live_overlap=None, *,
                       learned_j=True, j_geometry=None, s_grid=None, cell_grid=None, spin=None):
    """E_B97 + E_ML-J + E_cell at a fixed density on the live tiled grid, for the force backward.

    One fused point pass over (P - P0, P0) feeds all three consumers (rho[P] = rho[P - P0] + rho[P0]), so
    the forward and the geometry backward are one tile pass each instead of one per consumer.  The same
    algebra as TiledB97Grid.energy + ColdJ.energy + tiled_cell_j_energy; P and P0 are constants here (no
    operator is formed).  ``cell_grid``: the learned J grid of the cell J (live), read by its own value pass;
    None = the cell J reads the B97 points (and ``s_grid`` belongs to whichever grid the cell reads).
    ``spin`` = (P_alpha, P_beta) with P_alpha + P_beta = ``density``: the open-shell energy of
    scripts/qm9_tiled_fock.UnrestrictedFockEngine (spin-resolved B97 integrand, spin_functional, of
    (rho_alpha, rho_beta); the learned J of the total density), from one point pass over
    (P_alpha - P0/2, P_beta - P0/2, P0)."""
    from torch.func import functional_call
    weights = tiled.weights
    if spin is None:
        delta = (density - reference).detach().double()
        ref = reference.detach().double().to(delta.device)
        rho, grad = tiled.point_features([delta, ref], gradient=True)
        rho_p, grad_p = rho[0] + rho[1], grad[0] + grad[1]
        half_r, half_g = 0.5 * rho_p, 0.5 * grad_p
        e = tiled.functional.get_exc_density(dict(density=torch.stack((half_r, half_r)).clamp_min(tiled.floor),
                                                  grad=torch.stack((half_g, half_g))))
    else:
        ref = reference.detach().double()
        half = 0.5 * ref
        sa, sb = (s.detach().double().to(ref.device) - half for s in spin)
        delta = sa + sb
        rows, grads = tiled.point_features([sa, sb, ref], gradient=True)
        rho = [rows[0] + rows[1], rows[2]]                      # (rho[P - P0], rho[P0]) as in the closed shell
        rho_p = rho[0] + rho[1]
        r_a, r_b = rows[0] + 0.5 * rows[2], rows[1] + 0.5 * rows[2]
        g_a, g_b = grads[0] + 0.5 * grads[2], grads[1] + 0.5 * grads[2]
        e = spin_functional(tiled.functional).get_exc_density(dict(
            density=torch.stack((r_a, r_b)).clamp_min(tiled.floor), grad=torch.stack((g_a, g_b))))
    energy = (e.to(weights) * weights).sum().double()
    j = model.j if learned_j else None
    if j is not None:
        if not hasattr(j, "inner"):
            raise NotImplementedError("the fused force energy serves the Equiformer ML-J readout")
        if j.inner.scales is None:
            raise ValueError("J requires training-only all-species calibration")
        _, clone, features, edges = (j_geometry if j_geometry is not None
                                     else j.geometry(row, positions, shared, prepared=tiled))
        result = functional_call(clone, j.inner.parameters(), (rho_p.float()[None], tiled.prepared), dict(
            reference_density=rho[1].float()[None],
            total_electron_count=rho_p.new_tensor([float(sum(row["numbers"]) - int(row.get("charge", 0)))]).float(),
            compute_potential=False, create_potential_graph=False,
            precomputed_features=features, precomputed_edge_scalars=edges), strict=False)
        energy = energy + result.energy.sum().double()
    if learned_j and model.j_cell is not None:
        grid = tiled if cell_grid is None else cell_grid
        cell, weights, sigma = _cell_inputs(model, grid)
        global_charge = getattr(cell, "charge", None) != "ao" and cell.neutralize     # reads w rho[P0]
        if getattr(cell, "charge", None) == "ao" and cell_grid is not None:
            # learned J grid: the cell sees dP - diag(c(dP)) in one value pass (TiledShiftedRows)
            from scripts.qm9_tiled_fock import TiledShiftedRows, _TiledSpec, ao_charge_terms
            spec = _TiledSpec(grid)
            error, s_diag = ((s_grid - live_overlap.to(s_grid), s_grid.diagonal()) if s_grid is not None else
                             ao_charge_terms(spec, grid.coordinates, grid.positions, weights.double(), live_overlap))
            c = (delta.to(error) * error).sum(-1) / s_diag
            q = weights * TiledShiftedRows.apply(grid.coordinates, grid.positions, spec, delta, c)
            return energy + cell.quadratic(q, grid.coordinates, sigma).double()
        rows = rho if cell_grid is None else cell_grid.point_features([delta, ref] if global_charge else [delta])
        q = weights * rows[0]
        if getattr(cell, "charge", None) == "ao":
            from scripts.qm9_tiled_fock import _TiledSpec, ao_charge_correction
            terms = None if s_grid is None else (s_grid - live_overlap.to(s_grid), s_grid.diagonal())
            q = weights * (rows[0] - ao_charge_correction(_TiledSpec(grid), grid.coordinates, grid.positions,
                                                          weights.double(), live_overlap, delta, terms=terms))
        elif cell.neutralize:
            q0 = weights * rows[1]
            excess = q.sum() - (live_overlap.to(delta) * delta).sum().to(q)
            q = q - excess * (q0 / q0.sum())
        energy = energy + cell.quadratic(q, grid.coordinates, sigma).double()
    return energy


class TiledCachedMLJ:
    """Fixed-geometry ML-J for SCF (scripts/qm9_cs_runtime.CachedJ on tiled point densities):
    exact quadratic point tape around the reference rows; operator = sum_g v_g phi_g phi_g^T."""

    def __init__(self, model, row, positions, tiled, reference, shared, geometry=None):
        from torch.func import functional_call
        from scripts.qm9_cs_point_functional import CachedQuadraticPointFunctional
        j, prepared, clone, features, edges = _ml_j_inputs(model, row, positions, tiled, shared, geometry)
        self.tiled = tiled
        reference_rows = tiled.point_features(reference.double()).float()
        params = j.inner.parameters()
        count = reference.new_tensor([float(sum(row["numbers"]) - int(row.get("charge", 0)))]).float()

        def point_energy(rows):
            result = functional_call(clone, params, (rows[None], prepared), dict(
                reference_density=reference_rows[None], total_electron_count=count,
                compute_potential=False, create_potential_graph=False,
                precomputed_features=features, precomputed_edge_scalars=edges), strict=False)
            return result.energy.sum()

        self.point_energy = point_energy
        exactly_quadratic = (bool(clone.density_hessian_is_geometry_only)
                             and float(clone.config.local_high_degree_soft_bound) == 0.0)
        if not exactly_quadratic:
            raise NotImplementedError("tiled cached ML-J needs the exactly quadratic readout")
        self.cached = CachedQuadraticPointFunctional(point_energy, reference_rows, quadratic=True)

    @torch.no_grad()
    def __call__(self, density):
        rows = self.tiled.point_features(density.double()).float()
        e, v = self.cached(rows)
        return e, self.tiled.potential_operator(v.double())


class TiledCachedCellJ:
    """Fixed-geometry Gaussian-cell J for SCF / TDA on tiled point densities.

    Same kernel selection as scripts/qm9_gaussian_cell_j.CachedGaussianCellJ, made once per
    geometry: the linear-scaling range-split plan (scripts/qm9_cell_j_linear.py) at or above the
    cell J's ``linear_min_points`` (env MLES_CELL_J_LINEAR_MIN_POINTS), the stored FP32 kernel
    matrix below it.  Chart rows and the operator come from the tiled B97 grid instead of a
    dense [points, nao] chart.  (Trees without the linear module fall back to the matrix-free
    all-pairs kernel.)"""

    def __init__(self, model, tiled, reference, overlap, s_grid=None):
        """``s_grid``: sum_g w_g phi phi^T of this grid if already formed (ao charge mode)."""
        cell, weights, sigma = _cell_inputs(model, tiled)
        self.cell, self.tiled = cell, tiled
        self.dual = weights.detach().double()
        self.sigma = sigma.detach()
        self.coordinates = tiled.coordinates.detach()
        self.reference = reference.double()
        self.overlap = overlap.double()
        self.n_points = len(self.dual)
        self.v, self.plan, self.kernel = None, None, "matrix-free"
        with torch.no_grad():
            if hasattr(cell, "use_linear") and cell.use_linear(self.n_points):
                self.plan = cell.linear_plan(self.coordinates, self.sigma)
                self.kernel = "linear plan"
            elif hasattr(cell, "use_linear"):
                from scripts.qm9_gaussian_cell_j import _inverse_omega2, _kernel
                c, w = self.coordinates.float(), self.sigma.float()
                self.v = c.new_empty((len(w), len(w)))
                value, inverse = _kernel("value"), _inverse_omega2(cell)
                for i in range(0, len(w), cell.chunk):
                    rows = slice(i, i + cell.chunk)
                    self.v[rows] = value(c[rows], c, w[rows], w, inverse)
                self.kernel = "stored FP32 matrix"
            self.u = self.error = self.s_diag = None
            if getattr(cell, "charge", None) == "ao":
                # ao charge mode: the cell sees dP - diag(c(dP)), c = [dP (S_grid - S)]_mm / S_grid_mm
                if s_grid is None:
                    s_grid = tiled.potential_operator(self.dual)
                s_grid = 0.5 * (s_grid + s_grid.mT)
                self.error, self.s_diag = s_grid - self.overlap, s_grid.diagonal().clone()
            elif cell.neutralize:
                q0 = self.dual * tiled.point_features(self.reference)
                self.u = q0 / q0.sum()

    def _apply(self, q):
        """V q for q [..., P] (V symmetric)."""
        if self.plan is not None:
            return self.plan.apply(q).to(q.dtype)
        if self.v is not None:
            return (q.float() @ self.v).to(q.dtype)
        from scripts.qm9_gaussian_cell_j import _cell_apply
        return _cell_apply(self.cell, q, self.coordinates, self.sigma)

    def _project(self, gamma, trace):
        q = self.dual * gamma
        if self.u is not None:
            q = q - (q.sum(-1, keepdim=True) - trace) * self.u
        return q

    def _adjoint(self, potential):
        if self.u is None:
            return self.dual * potential, potential.new_zeros(potential.shape[:-1] + (1,))
        mean = (self.u * potential).sum(-1, keepdim=True)
        return self.dual * (potential - mean), mean

    def _square_table(self):
        """phi_m(g)^2 [P, nao] (FP64: the exact squares of the cached FP32 AO values) of this grid, or None.
        MLES_CELL_AO_TABLE_GB (default 1; 0 = off): the ao-charge rows / diagonal passes of every SCF build, TDA vector
        and CPHF action become one GEMM each instead of a per-batch tile loop (the same products, summed in another
        order).  Built on first use from a complete AO cache."""
        if getattr(self, "_squares", False) is not False:
            return self._squares
        self._squares = None
        tiled = self.tiled
        cache, plan = tiled.ao_cache, tiled.plan
        budget = float(os.environ.get("MLES_CELL_AO_TABLE_GB", "1")) * 2**30
        if (cache is None or not getattr(cache, "complete", False) or budget <= 0
                or 8.0 * plan.points * plan.table.nao > budget):
            return None
        table = torch.zeros(plan.points, plan.table.nao, dtype=torch.float64, device=self.dual.device)
        for index, batch in enumerate(plan.batches):
            phi = cache.entries[index][0].double()                                # [B, T, n]
            squares = phi.square() * batch.weight[..., None]                      # padding points carry weight 0
            rows = batch.points.reshape(-1, 1).expand(-1, phi.shape[-1])
            cols = batch.ao_index[:, None, :].expand(-1, phi.shape[1], -1).reshape(-1, phi.shape[-1])
            table.index_put_((rows, cols), squares.reshape(-1, phi.shape[-1]), accumulate=True)
        self._squares = table
        return table

    def _diagonal_rows(self, c):
        """Point rows sum_m c_m phi_m(g)^2 of diag(c) for c [..., nao]."""
        table = self._square_table()
        if table is not None:
            return c.double() @ table.mT
        tiled = self.tiled
        return diagonal_rows_pass(tiled.plan, c.double(), tiled.coordinates.detach(), tiled.positions.detach(),
                                  dtype=tiled.options.gemm_dtype, cache=tiled.ao_cache)

    def _diagonal_operator(self, weights):
        """diag(sum_g w_g phi phi^T) for point weights [..., P]."""
        table = self._square_table()
        if table is not None:
            return weights.double() @ table
        tiled = self.tiled
        return diagonal_operator_pass(tiled.plan, weights, tiled.coordinates.detach(), tiled.positions.detach(),
                                      dtype=tiled.options.gemm_dtype, cache=tiled.ao_cache)

    def ao_rows(self, delta):
        """Point rows of diag(c(dP)) for dP [..., nao, nao] (ao charge mode)."""
        c = (delta.double() * self.error).sum(-1) / self.s_diag
        return self._diagonal_rows(c)

    def ao_rows_c(self, c):
        """Point rows of diag(c) for ao charges c [..., nao] already formed (ao_rows without the AO matrix)."""
        return self._diagonal_rows(c)

    def ao_chain_diagonal(self, weights):
        """d / s of ao_chain (its operator is -sym(diag(d / s) E)) [..., nao]."""
        return self._diagonal_operator(weights) / self.s_diag

    def ao_chain(self, weights):
        """Operator term through c(dP) for point potentials ``weights`` = a o (V q) [..., P]: -sym(diag(d / s) E),
        d = diag(sum_g weights_g phi phi^T)."""
        d = self._diagonal_operator(weights)
        g = (d / self.s_diag)[..., :, None] * self.error
        return -0.5 * (g + g.mT)

    @torch.no_grad()
    def __call__(self, density):
        delta = density.double() - self.reference
        rows = self.tiled.point_features(delta)
        if self.error is not None:
            rows = rows - self.ao_rows(delta)
        q = self._project(rows, (self.overlap * delta).sum())
        potential = self._apply(q).double()
        energy = 0.5 * (q * potential).sum()
        weights, s_coefficient = self._adjoint(potential)
        operator = self.tiled.potential_operator(weights) + s_coefficient * self.overlap
        if self.error is not None:
            operator = operator + self.ao_chain(weights)
        return energy, operator

    @torch.no_grad()
    def response_action_c(self, rows, c):
        """response_action with the ao charges c [..., nao] of the transitions given instead of their AO matrices."""
        rows = rows.double() - self.ao_rows_c(c)
        return self._adjoint(self._apply(self._project(rows, 0.0)).double())[0]

    @torch.no_grad()
    def response_action(self, rows, transitions=None):
        """Hessian action on point transition densities [..., P] (tr S dP = 0 for o-v transitions).  ao charge
        mode: ``transitions`` are the AO densities behind ``rows`` (their diag(c) rows are removed); the operator
        term through c is ao_chain(returned weights)."""
        rows = rows.double()
        if self.error is not None:
            rows = rows - self.ao_rows(transitions)
        return self._adjoint(self._apply(self._project(rows, 0.0)).double())[0]
