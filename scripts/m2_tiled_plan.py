#!/usr/bin/env python3
"""build_plan of the M2 runtime: scripts/qm9_b97_tiled.build_plan's plan (the same TiledPlan, field for field) with
the per-batch kept-shell tables formed for all batches at once.

build_plan slices every batch's slot / AO / atom tables from the per-tile tables with ~3 gathers per (batch, shell
group) and two concatenations per batch (the dense tables) or ~12 launches per (batch, group) (the CSR lists): W64
mesh 1.5k, XC grid 1.4k, exchange chart 1.0k launches per step after the dense switch (host-bound: the setup phases
are 33-63 % GPU-busy on the RTX 5090).  Here the batch layout (widths per batch and group, all host integers already)
gives every entry's position in one flat buffer per table; each table is one gather (slots) or one scatter (AO
indices and atoms) per group, and every batch holds contiguous views of those buffers.  The screening, the tiles and
the batch spans are build_plan's own code.  Values: identical (integer tables and the same FP64 tile weights).

Every view starts at a multiple of ALIGN elements, never at offset 0: build_plan's tables are separate (aligned,
offset-0) tensors, and views at geometry-dependent offsets gave the consumers new specialization keys in the middle
of an MD run (a Triton pointer's 16-byte alignment; torch.compile's 0 / 1 specialization of a storage offset, which
recompiled the mesh force's _all_groups_grad_dot at W64 step 20: 1.6 s warm, 11-16 s with a cold cache).
"""
from __future__ import annotations

import math

import numpy as np
import torch

__all__ = ["build_plan"]

ALIGN = 16                       # elements (128 bytes of int64): view offsets are multiples of this, and >= ALIGN


def _starts(sizes):
    """(start of every segment, buffer length) for segments of ``sizes`` elements, each at a multiple of ALIGN >= ALIGN."""
    padded = (np.asarray(sizes, dtype=np.int64) + ALIGN - 1) // ALIGN * ALIGN
    starts = ALIGN + np.concatenate([[0], np.cumsum(padded)[:-1]]).astype(np.int64) if len(padded) else \
        np.zeros(0, np.int64)
    return starts, int(ALIGN + padded.sum())


def _no_single_tile_batches(spans, fits):
    """Spans with every 1-tile span widened by one tile of a neighbour that keeps >= 2 (the previous span's widest
    tile, else the next span's narrowest) where ``fits(start, stop)`` allows it."""
    spans = [list(s) for s in spans]
    for i, (s0, s1) in enumerate(spans):
        if s1 - s0 != 1:
            continue
        if i > 0 and spans[i - 1][1] - spans[i - 1][0] >= 3 and fits(s0 - 1, s1):
            spans[i - 1][1] -= 1
            spans[i][0] -= 1
        elif i + 1 < len(spans) and spans[i + 1][1] - spans[i + 1][0] >= 3 and fits(s0, s1 + 1):
            spans[i][1] += 1
            spans[i + 1][0] += 1
    return [tuple(s) for s in spans]


def build_plan(coordinates, positions, table, *, tile_points=128, batch_elements=1 << 21, max_batch_tiles=64,
               tile_chunk=2048, tiling=None, max_tile_radius=None, min_batch_tiles=2):
    """scripts.qm9_b97_tiled.build_plan (same signature, same plan) with the batch tables formed in one pass.

    ``min_batch_tiles`` 2 (default): a batch of one tile (build_plan's last span when one tile is left over, which
    depends on the geometry) takes a tile from its neighbour within the same limits.  A 1-tile batch hits
    torch.compile's 0 / 1 size specialization in the batch functions of scripts/qm9_b97_tiled.py (_all_groups and
    _all_groups_grad_dot recompiled in the middle of a W64 MD: 10-28 s with a cold cache).  The tiles and their tables
    are the same; only the grouping of two neighbouring batches changes, i.e. the summation order of their
    contributions.  1: build_plan's spans exactly."""
    from scripts.qm9_b97_tiled import MAX_BLOCK_ELEMENTS, TileBatch, TiledPlan, _sparse_plan, kd_tiles, refine_tiles
    x = coordinates.detach().double()
    r = positions.detach().double()
    device = x.device
    label, tiles = tiling if tiling is not None else kd_tiles(x, tile_points)
    if max_tile_radius is not None:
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
    # screening, as build_plan (vector path): dense masks or CSR lists per group
    sparse = _sparse_plan(tiles, table)
    kept, csr, group_counts = [], [], []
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
    by_width = torch.argsort(local_ao, stable=True)
    widths = local_ao[by_width].tolist()
    spans, start = [], 0
    sorted_np, components_np = counts[by_width].numpy(), components.numpy()
    while start < tiles:
        stop = start + 1
        group_max = sorted_np[start].copy()
        while stop < tiles and stop - start < max_batch_tiles and \
                (stop - start + 1) * tile_points * max(widths[stop], 1) <= batch_elements:
            candidate = np.maximum(group_max, sorted_np[stop])
            width = int((candidate * components_np).sum())
            if (stop - start + 1) * width ** 2 > MAX_BLOCK_ELEMENTS:
                break
            group_max = candidate
            stop += 1
        spans.append((start, stop))
        start = stop
    if min_batch_tiles > 1 and len(spans) > 1:
        def fits(a, b):
            width = int((sorted_np[a:b].max(0) * components_np).sum())
            return (b - a <= max_batch_tiles and (b - a) * tile_points * max(widths[b - 1], 1) <= batch_elements
                    and (b - a) * width ** 2 <= MAX_BLOCK_ELEMENTS)
        spans = _no_single_tile_batches(spans, fits)
    # ---------------------------------------------------------------- batch tables, all batches at once
    ngr = len(table.groups)
    nb = len(spans)
    span_np = np.array(spans, dtype=np.int64).reshape(-1, 2)
    nrows = span_np[:, 1] - span_np[:, 0]
    gw = np.maximum.reduceat(sorted_np, span_np[:, 0], axis=0) if nb else np.zeros((0, ngr), np.int64)  # [nb, G]
    comp = components_np.astype(np.int64)
    bw = (gw * comp[None]).sum(1)                                                 # batch AO width
    tile_batch = np.repeat(np.arange(nb), nrows)                                  # sorted tile -> batch
    row_in_batch = np.arange(tiles) - np.repeat(span_np[:, 0], nrows)
    ao_off, ao_total = _starts(nrows * bw)                                     # flat AO tables (aligned segments)
    col0 = np.concatenate([np.zeros((nb, 1), np.int64), np.cumsum(gw * comp[None], 1)[:, :-1]], 1)  # [nb, G]
    slot_off = np.concatenate([np.zeros((1, ngr), np.int64), np.cumsum(nrows[:, None] * gw, 0)], 0)  # [nb + 1, G]
    slot_seg = [_starts(nrows * gw[:, g]) for g in range(ngr)]                 # aligned segments of the slot buffers
    host = [by_width.numpy(), ao_off[tile_batch] + row_in_batch * bw[tile_batch]]
    for g in range(ngr):
        shift = slot_seg[g][0] - slot_off[:-1, g]                               # compact -> aligned slot position
        host += [gw[tile_batch, g], col0[tile_batch, g], shift[tile_batch]]
    meta = torch.as_tensor(np.stack(host), device=device)                        # one host-to-device copy
    by_width_device, row_start = meta[0], meta[1]
    ao_flat = torch.zeros(ao_total, dtype=torch.long, device=device)
    at_flat = torch.full((ao_total,), table.natm, dtype=torch.long, device=device)
    slot_flat = []
    for g, group in enumerate(table.groups):
        wt, c0, shift = meta[2 + 3 * g], meta[3 + 3 * g], meta[4 + 3 * g]     # per sorted tile: width, AO column
        total = int(slot_off[-1, g])
        wmax = int(gw[:, g].max()) if nb else 0
        if total == 0 or wmax == 0:
            slot_flat.append(torch.zeros(0, dtype=torch.long, device=device))
            continue
        ids = by_width_device
        if sparse:
            offsets, shells = csr[g]
            base = offsets[ids]
            valid = torch.arange(wmax, device=device)[None] < (offsets[ids + 1] - base)[:, None]
            if shells.numel():
                slot_pad = torch.where(valid, shells[(base[:, None] + torch.arange(wmax, device=device)[None])
                                                     .clamp_max(shells.numel() - 1)], -1)
            else:
                slot_pad = torch.full((tiles, wmax), -1, dtype=torch.long, device=device)
        else:
            k = kept[g][ids]
            index = torch.argsort((~k).to(torch.int8), dim=-1, stable=True)[:, :wmax]
            slot_pad = torch.where(torch.gather(k, 1, index), index, -1)
        rowq = torch.repeat_interleave(torch.arange(tiles, device=device), wt, output_size=total)
        startq = torch.cumsum(wt, 0) - wt
        col = torch.arange(total, device=device) - torch.repeat_interleave(startq, wt, output_size=total)
        slot = slot_pad[rowq, col]                                                # batch-major, row-major
        buf = torch.full((slot_seg[g][1],), -1, dtype=torch.long, device=device)
        buf[torch.arange(total, device=device) + shift[rowq]] = slot
        slot_flat.append(buf)
        cg = group.components
        valid = slot >= 0
        safe = slot.clamp_min(0)
        m = torch.arange(cg, device=device)
        pos = (row_start[rowq] + c0[rowq] + col * cg)[:, None] + m[None]          # [total, cg]
        ao_flat[pos.reshape(-1)] = torch.where(valid[:, None], group.ao_start[safe][:, None] + m[None], 0).reshape(-1)
        at_flat[pos.reshape(-1)] = torch.where(valid, group.atom[safe], table.natm)[:, None].expand(-1, cg).reshape(-1)
    points_sorted = grid_points[by_width_device]
    weight_sorted = weight[by_width_device]
    batches = []
    for b, (s0, s1) in enumerate(spans):
        n, w = s1 - s0, int(bw[b])
        slots = []
        for g in range(ngr):
            a = int(slot_seg[g][0][b])
            if slot_flat[g].numel() == 0:
                slots.append(torch.zeros(n, 0, dtype=torch.long, device=device))
            else:
                slots.append(slot_flat[g][a:a + n * int(gw[b, g])].view(n, int(gw[b, g])))
        a = int(ao_off[b])
        batches.append(TileBatch(points=points_sorted[s0:s1], weight=weight_sorted[s0:s1], slots=slots,
                                 ao_index=ao_flat[a:a + n * w].view(n, w), ao_atom=at_flat[a:a + n * w].view(n, w)))
    plan = TiledPlan(table=table, batches=batches, points=len(x), tile_points=tile_points, tiles=tiles,
                     local_ao=local_ao)
    plan.stats = dict(points=len(x), tiles=tiles, batches=len(batches), nao=table.nao,
                      local_ao_mean=float(local_ao.double().mean()), local_ao_max=int(local_ao.max()),
                      tile_radius_mean_bohr=float(radius.mean()), tile_radius_max_bohr=float(radius.max()),
                      ao_threshold=table.threshold)
    return plan


def plans_equal(a, b):
    """(equal, reason) of two TiledPlans field by field (the validation of this module)."""
    if (a.points, a.tile_points, a.tiles, len(a.batches)) != (b.points, b.tile_points, b.tiles, len(b.batches)):
        return False, "shape"
    if not torch.equal(a.local_ao, b.local_ao):
        return False, "local_ao"
    for k, (x, y) in enumerate(zip(a.batches, b.batches)):
        for name in ("points", "weight", "ao_index", "ao_atom"):
            u, v = getattr(x, name), getattr(y, name)
            if u.shape != v.shape or not torch.equal(u, v):
                return False, f"batch {k} {name}"
        if len(x.slots) != len(y.slots) or any(u.shape != v.shape or not torch.equal(u, v)
                                                for u, v in zip(x.slots, y.slots)):
            return False, f"batch {k} slots"
    return True, ""

