#!/usr/bin/env python3
"""Integral-free Gamma-point exchange reference K[P0] for periodic cells from the pair-atomic RI tables.

For a periodic superposition of spherical atoms P0 and Gamma-point (lattice-summed) AOs,

  K^Gamma[P0]_{mu nu} = sum_{C in cell} sum_{L, L'} sum_a (mu_L a_C | nu_L' a_C),

i.e. every NO centre of the cell once, with both AO indices running over all images and folded onto the cell AOs.
The engine is the linear-scaling ``PairRIExchangeReference`` (model/hybrid/pair_ri_exchange.py) evaluated on
an extended cluster (the cell atoms first, then every image within the fit cutoff of the cell) with the NO centres
restricted to the cell atoms and an accumulating (folding) AO scatter.  Positions of the images are R[parent] +
shift, so autograd returns cell forces.  The tables' full-range metric stands in for the truncated (R_c = 6 A)
kernel: the products (mu a_C) live on the compact valence natural orbitals a_C, well inside R_c.

Deformation exchange (scripts/periodic_point_exchange.py for the point part):
  E_x[P] = -(alpha / 4) (2 P - P0) : K[P0] + E_points[P - P0],   dE/dP = -(alpha / 2) K[P0] + dE_points/dP.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from model.hybrid.pair_ri_exchange import (PairRIExchangeReference, PairRIExchangeTables, _PairRIFunction,
                                                    _PhaseTimer, load_pair_ri_tables)

__all__ = ["PeriodicPairRIK0", "load_tables"]


def load_tables(path, map_location="cpu") -> PairRIExchangeTables:
    state = torch.load(path, map_location=map_location, weights_only=False)
    return PairRIExchangeTables.from_state(state) if isinstance(state, dict) else load_pair_ri_tables(path)


def _images(wrapped, cell, skin):
    """(parent, integer image) of the cell atoms (first, zero image) and every image within ``skin`` bohr of the cell
    parallelepiped (model.periodic.periodic_lattice.periodic_images; orthorhombic: the box distance)."""
    from model.periodic.periodic_lattice import periodic_images
    parent, image = periodic_images(torch.as_tensor(wrapped, dtype=torch.float64),
                                    torch.as_tensor(cell, dtype=torch.float64), skin)
    return parent.numpy(), image.numpy()


class _FoldedEngine(PairRIExchangeReference):
    """Pair-RI engine on an extended cluster: NO centres = the first ``n_centres`` atoms; AO output folded by
    ``fold`` (extended AO -> cell AO) into an ``n_fold`` square matrix.

    ``batch_metric`` (M2 runtime): every contraction batch's metric M_L over its atom layout L is written straight
    from the super-block's metric-pair pool (Triton block copies, model/hybrid/pair_ri_triton.place) and its
    adjoint is read straight back into the pool gradient (pair_ri_triton.extract), instead of assembling the block's
    neighbourhood-union metric M_U ([n_ch, U, U]: 0.86 GB per W64 block, zero-filled) and gathering M_L =
    M_U[:, idx, idx] per batch (2-d advanced indexing, ~0.3 ms per batch), with the adjoint scattered back by a 2-d
    index_put into a second union-sized matrix.  The same M_L (pure copies of the same pool blocks: the union's pairs
    with both atoms in L are exactly L's placed pairs) and the same adjoint sums in another FP32 order."""

    def __init__(self, tables, symbols, n_centres, fold, n_fold, batch_metric=False, fused=False, fused_tables=None,
                 **kw):
        super().__init__(tables, symbols, **kw)
        self.n_centres, self.n_fold = int(n_centres), int(n_fold)
        self.fold = torch.as_tensor(fold, dtype=torch.long, device=self.device)
        self.batch_metric = bool(batch_metric)
        # fused (M2 runtime): the pair-block contraction of scripts/periodic_k0_fused.py (no per-batch metric,
        # assembly or scatter; one channel); the plan carries its integer arrays instead of the batch-metric placements
        self.fused = bool(fused)
        self._fold_np = np.asarray(fold, dtype=np.int64)
        # fused_tables (default: with fused): the fit / metric tables and their pull-back by the Triton kernels of
        # scripts/periodic_k0_tables.py (one autograd function per super-block instead of the eager chunk graph)
        self.fused_tables = self.fused if fused_tables is None else bool(fused_tables)
        if self.fused_tables and not self.fused:
            raise ValueError("fused_tables needs fused")
        # with the fused tables the Wigner rows are the only eager geometry graph left (W64: 9 ms forward, 12 ms
        # backward, ~600 launches); they run compiled (PairRIExchangeReference's _wigner_math: the same operations,
        # max |W - W_FP64| 1.7e-6 vs 1.6e-6 eager; ~2 s compile per process with a warm inductor cache, ~11 s cold)
        # unless MLES_PAIR_RI_COMPILE=0
        self.compile_wigner = self.fused_tables and os.environ.get("MLES_PAIR_RI_COMPILE", "auto").strip() != "0"

    def _partition(self, xyz, closed):
        out, stack = [], [np.arange(self.n_centres)]
        while stack:
            ids = stack.pop()
            if len(ids) > 1:
                union = np.unique(np.concatenate([closed[c] for c in ids]))
                if len(ids) > self.block_atoms or self.atom_aux[union].sum() > self.block_aux:
                    axis = int(np.argmax(np.ptp(xyz[ids], axis=0)))
                    ordered = ids[np.argsort(xyz[ids, axis], kind="stable")]
                    half = len(ordered) // 2
                    stack += [ordered[half:], ordered[:half]]
                    continue
            out.append(ids)
        return out

    # ------------------------------------------------------------------ planning (batch_metric bookkeeping)
    def _block_vectorized(self, block, closed, csr, n_channels, up):
        blk = super()._block_vectorized(block, closed, csr, n_channels, up)
        if self.fused:
            blk._m2_centres = np.asarray(block, dtype=np.int64)        # planning-only: the block's NO centres
        elif self.batch_metric:
            # planning-only: the block's metric pairs (atom ids) and every batch's atom set L (_batch_sets is
            # deterministic: the same sets, in the same order, as the batches just built)
            blk._m2_pairs = dict(blk.metric_pairs)
            blk._m2_lsets = [lset for _, _, lset in self._batch_sets(np.asarray(block).tolist(), closed, n_channels)]
            if len(blk._m2_lsets) != len(blk.batches):
                raise RuntimeError("batch_metric: batch sets do not match the block's batches")
        return blk

    def _super(self, blocks, natm, up, codes):
        if self.fused:
            # planning-only: the super-block's centres, fit pairs (A, C) per fit group in the group's row order and
            # the sorted pair codes of each pool group (its rows), as the base _super lays them out
            fit_keys = {}
            for key in sorted({k for blk in blocks for k in blk.fit_lists},
                              key=lambda k: (self.rt.order[k[1]], self.rt.order[k[0]])):
                parts = [blk.fit_lists[key] for blk in blocks if key in blk.fit_lists]
                fit_keys[key] = (np.concatenate([a for a, _ in parts]), np.concatenate([c for _, c in parts]))
            pool_keys = {}
            for key in {k for blk in blocks for k in blk.metric_pairs}:
                parts = [blk.metric_pairs[key] for blk in blocks if key in blk.metric_pairs]
                pool_keys[key] = np.unique(np.concatenate([gx.astype(np.int64) * natm + gy for gx, gy, _, _ in parts]))
            centres = np.concatenate([blk._m2_centres for blk in blocks])
            sup = super()._super(blocks, natm, up, codes)
            sup._fused_np = (centres, fit_keys, pool_keys)
            return sup
        if self.batch_metric:
            # the pool rows of every block's pairs (base _super: np.unique over the super-block's pair codes)
            for key in {k for blk in blocks for k in blk.metric_pairs}:
                parts = [blk.metric_pairs[key] for blk in blocks if key in blk.metric_pairs]
                pair_codes = np.concatenate([gx.astype(np.int64) * natm + gy for gx, gy, _, _ in parts])
                _, inverse = np.unique(pair_codes, return_inverse=True)
                start = 0
                for blk in blocks:
                    if key in blk.metric_pairs:
                        n = len(blk.metric_pairs[key][0])
                        blk.__dict__.setdefault("_m2_rows", {})[key] = inverse[start:start + n]
                        start += n
        return super()._super(blocks, natm, up, codes)

    def plan(self, positions, n_channels=2):
        prefetched = self.__dict__.pop("_prefetched", None)
        if prefetched is not None:                  # planned by the helper process (scripts/periodic_k0_planner.py)
            plan, self.last_plan_stats = prefetched
            return plan
        if self.batch_metric and os.environ.get("MLES_PAIR_RI_PLAN_LOOPS", "0") == "1":
            raise ValueError("batch_metric needs the vectorized planner")
        plan = super().plan(positions, n_channels)
        if self.fused:
            if n_channels != 1:
                raise ValueError("fused K0: one channel")
            self._fused_plan(plan)
            return plan
        for sup in plan.supers:
            for block in sup.blocks:
                for batch in block.batches:
                    batch.ao_index = self.fold[batch.ao_index]
        if self.batch_metric:
            self._batch_metric_plan(plan)
        return plan

    def _fused_plan(self, plan):
        """Per super-block the integer arrays of scripts/periodic_k0_fused (one host-to-device transfer for all)."""
        from scripts.periodic_k0_fused import build_arrays
        element = np.array([self.present.index(s) for s in self.symbols], dtype=np.int64)
        ao0 = self._fold_np[self.ao_offset[:-1]]                   # folded first AO of every extended atom
        parts, size, todo = [], 0, []
        for sup in plan.supers:
            centres, fit_keys, pool_keys = sup.__dict__.pop("_fused_np")
            arrays, groups, cgroups = build_arrays(centres, fit_keys, pool_keys, self.present, self.rank, element,
                                                   ao0, self.atom_ao, len(self.symbols))
            spans = {}
            for name, a in arrays.items():
                parts.append(a)
                spans[name] = (size, size + len(a))
                size += len(a)
            todo.append((sup, spans, groups, cgroups))
        buffer = torch.as_tensor(np.concatenate(parts) if parts else np.zeros(0, np.int64), device=self.device)
        for sup, spans, groups, cgroups in todo:
            sup._fused = {name: buffer[a:b] for name, (a, b) in spans.items()}
            sup._fused_groups, sup._fused_cgroups = groups, cgroups
            for block in sup.blocks:                 # the batches are not used by the fused contraction
                block.batches = []

    def _wigner(self, positions, plan, rows=slice(None)):
        if self.compile_wigner and positions.is_cuda:
            from model.hybrid.pair_ri_exchange import _compiled, _padded_call, _rotation_data
            d = (positions[plan.pair_dst[rows]] - positions[plan.pair_src[rows]]).to(self.dtype)
            if not d.shape[0]:
                return {}
            values = _padded_call(_compiled("wigner"), d, None, *_rotation_data(self.lmax, d.dtype, d.device))
            return {l + 1: v for l, v in enumerate(values)}
        return super()._wigner(positions, plan, rows)

    def _fused_self_rows(self):
        """Per element the fit row of the centre's own AOs in the (C, C) fit layout: [n_ao, n_no, 2 n_aux] with zeros
        on the A auxiliaries and the one-centre fit on the C auxiliaries."""
        rows = self.__dict__.get("_self_rows")
        if rows is None:
            rows = {}
            for s in self.present:
                e = self.rt.element(s)
                fit = e.fit_self.to(torch.float32)
                rows[s] = torch.cat([torch.zeros_like(fit), fit], dim=-1).contiguous()
            self._self_rows = rows
        return rows

    def _batch_metric_plan(self, plan):
        """Per batch: its placed metric pairs (key, pool rows, X / Y slab positions in L) and whether they cover every
        atom pair of L (then M_L needs no zero fill); one host-to-device transfer for all index arrays."""
        natm = len(self.symbols)
        parts, size, todo = [], 0, []

        def stage(a):
            nonlocal size
            a = np.asarray(a, dtype=np.int64).reshape(-1)
            parts.append(a)
            size += len(a)
            return (size - len(a), size)

        for sup in plan.supers:
            for blk in sup.blocks:
                rows_of = getattr(blk, "_m2_rows", {})
                for batch, lset in zip(blk.batches, blk._m2_lsets):
                    order = lset[np.lexsort((lset, self.rank[lset]))]          # L: element-major, then atom index
                    slot = np.full(natm, -1, dtype=np.int64)
                    for e, count, _, _ in batch.layout:
                        atoms = order[self.rank[order] == self.rt.order[e]]
                        if len(atoms) != count:
                            raise RuntimeError("batch_metric: layout mismatch")
                        slot[atoms] = np.arange(count)
                    place, placed = [], 0
                    for key, (gx, gy, _, _) in blk._m2_pairs.items():
                        sel = (slot[gx] >= 0) & (slot[gy] >= 0)
                        if not sel.any():
                            continue
                        place.append((key, stage(rows_of[key][sel]), stage(slot[gx[sel]]), stage(slot[gy[sel]])))
                        placed += int(sel.sum())
                    n = len(order)
                    todo.append((batch, place, placed == n * (n - 1) // 2))
                del blk._m2_pairs, blk._m2_lsets
                blk.__dict__.pop("_m2_rows", None)
        buffer = torch.as_tensor(np.concatenate(parts) if parts else np.zeros(0, np.int64), device=self.device)
        for batch, place, complete in todo:
            batch.metric_index = None                   # M_L is formed directly in the L layout
            batch.m2_place = [(key, buffer[r[0]:r[1]], buffer[x[0]:x[1]], buffer[y[0]:y[1]]) for key, r, x, y in place]
            batch.m2_complete = complete

    # ------------------------------------------------------------------ per-batch metric
    def _self_blocks(self, weights):
        return {s: torch.einsum("rc,rab->cab", weights, self.rt.element(s).metric_self).to(self.gemm_dtype)
                for s in self.present}

    def _batch_metric(self, batch, pool, self_blocks):
        """M_L [n_ch, n_aux(L), n_aux(L)] of one batch from the pool (pair_ri_triton.place) and the one-centre
        blocks."""
        from model.hybrid import pair_ri_triton
        n_ch = next(iter(self_blocks.values())).shape[0]
        alloc = torch.empty if batch.m2_complete else torch.zeros
        m = alloc(n_ch, batch.n_aux, batch.n_aux, dtype=self.gemm_dtype, device=self.device)
        for e, count, _, aux_off in batch.layout:
            a = self.rt.element(e).n_aux
            k = torch.arange(count, device=self.device)
            m[:, aux_off:aux_off + count * a, aux_off:aux_off + count * a].view(n_ch, count, a, count, a)[
                :, k, :, k, :] = self_blocks[e]
        triton_copy = pair_ri_triton.available(m)
        for key, rows, xl, yl in batch.m2_place:
            x0, y0 = batch.entry(key[0])[3], batch.entry(key[1])[3]
            if triton_copy:
                pair_ri_triton.place(m, pool[key], rows, xl, yl, x0, y0)
                continue
            ax, ay = self.rt.element(key[0]).n_aux, self.rt.element(key[1]).n_aux
            nx, ny = batch.entry(key[0])[1], batch.entry(key[1])[1]
            b = pool[key][rows]
            m[:, x0:x0 + nx * ax, y0:y0 + ny * ay].view(n_ch, nx, ax, ny, ay)[:, xl, :, yl, :] = b
            m[:, y0:y0 + ny * ay, x0:x0 + nx * ax].view(n_ch, ny, ay, nx, ax)[:, yl, :, xl, :] = b.transpose(-1, -2)
        return m

    def _batch_metric_adjoint(self, batch, dml, dpool):
        """dpool[key][rows] += both placements of each of the batch's pair blocks in dml (rows distinct per batch)."""
        from model.hybrid import pair_ri_triton
        triton_copy = pair_ri_triton.available(dml)
        for key, rows, xl, yl in batch.m2_place:
            x0, y0 = batch.entry(key[0])[3], batch.entry(key[1])[3]
            if triton_copy:
                pair_ri_triton.extract(dml, dpool[key], rows, xl, yl, x0, y0)
                continue
            n_ch = dml.shape[0]
            ax, ay = self.rt.element(key[0]).n_aux, self.rt.element(key[1]).n_aux
            nx, ny = batch.entry(key[0])[1], batch.entry(key[1])[1]
            g = (dml[:, x0:x0 + nx * ax, y0:y0 + ny * ay].view(n_ch, nx, ax, ny, ay)[:, xl, :, yl, :]
                 + dml[:, y0:y0 + ny * ay, x0:x0 + nx * ax].view(n_ch, ny, ay, nx, ax)[:, yl, :, xl, :].transpose(-1, -2))
            dpool[key].index_add_(0, rows, g)

    # ------------------------------------------------------------------ evaluation
    def _forward(self, positions, plan, channels):
        """K; with ``retain`` (memory for compute, PeriodicPairRIK0 ``retain_gb``) the fit / metric tables are evaluated
        from a leaf copy of the positions with their graph and kept for _backward: the backward then neither evaluates
        the tables nor the Wigner matrices again (no-grad for the contraction adjoint, chunked with grad for the
        pull-back) but runs one autograd backward through the kept graph.  The same tables, so the same K and force."""
        retain = bool(getattr(self, "retain", False)) and (self.batch_metric or self.fused)
        if retain and not self.fused_tables:          # (the fused tables keep r, the Wigner rows and C: ~0.2 GB)
            word = torch.finfo(self.gemm_dtype).bits // 8
            total = 0
            for sup in plan.supers:
                for (sa, sc), rows in sup.fit_groups:
                    ea, ec = self.rt.element(sa), self.rt.element(sc)
                    total += int(rows.shape[0]) * ea.n_ao * ec.n_no * (ea.n_aux + ec.n_aux) * word
                for (sx, sy), rows in sup.pool_groups:
                    total += int(rows.shape[0]) * len(channels) * self.rt.element(sx).n_aux * \
                        self.rt.element(sy).n_aux * word
            # x6: the tables plus the graph of their evaluation (W64: 1.05 GB of tables, +6.3 GB peak)
            retain = 6 * total <= float(getattr(self, "retain_budget", 0.0)) * 2 ** 30
        weights = torch.as_tensor(channels, dtype=self.dtype, device=self.device).T
        n_ch = weights.shape[1]
        if self.fused:
            # FP64 accumulator: the fused contraction adds ~10 FP32 pieces per centre and element by atomics; summed
            # in FP32 they biased the large diagonal (W64: K0 energy +50 uHa, error vs FP64 6e-6 against the batch
            # path's 9e-7); in FP64 the error is the batch path's (9.5e-7) at no measurable cost
            k = torch.zeros(self.n_fold, self.n_fold, dtype=torch.float64, device=self.device)
        else:
            k = torch.zeros(n_ch, self.n_fold * self.n_fold, dtype=self.gemm_dtype, device=self.device)
        phase = _PhaseTimer()
        leaf = positions.detach().requires_grad_(True) if retain else None
        with phase("wigner"), (torch.enable_grad() if retain else torch.no_grad()):
            wigner = self._wigner(leaf if retain else positions, plan)
            if self.fused_tables:
                from scripts import periodic_k0_tables
                r_all, wall = periodic_k0_tables.pair_inputs(self, leaf if retain else positions, plan, wigner)
        self_blocks = self._self_blocks(weights) if (self.batch_metric or self.fused) else None
        stored = []
        for sup in plan.supers:
            with phase("tables"):
                if self.fused_tables:
                    with (torch.enable_grad() if retain else torch.no_grad()):
                        live_fits, live_pool = periodic_k0_tables.tables(self, sup, r_all, wall, weights)
                    fits = {key: v.detach() for key, v in live_fits.items()}
                    pool = {key: v.detach() for key, v in live_pool.items()}
                    if retain:
                        stored.append((live_fits, live_pool, fits, pool))
                elif retain:
                    with torch.enable_grad():
                        live_fits, live_pool = self._tables(leaf, plan, sup, weights, wigner)
                    fits = {key: v.detach() for key, v in live_fits.items()}
                    pool = {key: v.detach() for key, v in live_pool.items()}
                    stored.append((live_fits, live_pool, fits, pool))
                else:
                    fits, pool = self._tables(positions, plan, sup, weights, wigner)
            if self.fused:
                from scripts import periodic_k0_fused
                with phase("contract"):
                    periodic_k0_fused.forward(self, sup, fits, pool, self_blocks, k)
                del fits, pool
                continue
            for block in sup.blocks:
                metric = None if self.batch_metric else self._metric_union(block, pool, weights)
                for batch in block.batches:
                    with phase("metric"):
                        if self.batch_metric:
                            ml = self._batch_metric(batch, pool, self_blocks)
                    with phase("assemble"):
                        if self.batch_metric:
                            za, zc, _ = self._assemble(batch, fits, ml)
                        else:
                            za, zc, ml = self._assemble(batch, fits, metric)
                    with phase("contract"):
                        kb = self._batch_forward(batch, za, zc, ml)
                    with phase("scatter"):
                        ao = batch.ao_index
                        flat = (ao[:, None] * self.n_fold + ao[None, :]).reshape(-1)
                        k.index_add_(1, flat, (0.5 * (kb + kb.transpose(-1, -2))).reshape(n_ch, -1))
                    del ml
                del metric
            del fits, pool
        self._retained = (leaf, stored) if retain else None
        self.last_profile = dict(forward=phase.times)
        return k.view(n_ch, self.n_fold, self.n_fold).to(self.dtype)

    def _fused_adjoint(self, sup, fits, pool, self_blocks, grad, phase):
        """_super_adjoint by scripts/periodic_k0_fused (``grad``: the symmetrized FP32 [n_fold, n_fold] cotangent)."""
        from scripts import periodic_k0_fused
        with phase("contract"):
            return periodic_k0_fused.adjoint(self, sup, fits, pool, self_blocks, grad)

    def _super_adjoint(self, sup, fits, pool, self_blocks, grad, phase):
        """dE/dfits, dE/dpool of one super-block (batch metrics from the pool, their adjoint straight back)."""
        dfits = {key: torch.zeros_like(v) for key, v in fits.items()}
        dpool = {key: torch.zeros_like(v) for key, v in pool.items()}
        for block in sup.blocks:
            for batch in block.batches:
                with phase("metric"):
                    ml = self._batch_metric(batch, pool, self_blocks)
                with phase("assemble"):
                    za, zc, _ = self._assemble(batch, fits, ml)
                    ao = batch.ao_index
                    g = grad[:, ao[:, None], ao[None, :]]
                    g = 0.5 * (g + g.transpose(-1, -2))
                    dml = torch.zeros_like(ml)
                with phase("contract"):
                    dza, dzc = self._batch_backward(batch, za, zc, ml, g, dml)
                del ml, g
                with phase("extract"):
                    self._batch_metric_adjoint(batch, dml, dpool)
                del dml
                with phase("dfits"):
                    n_no = self.rt.element(batch.symbol).n_no
                    dzc = dzc.view(batch.m, batch.n_ao, n_no, -1)
                    for key, start, stop, ii, kk in batch.pieces:
                        e = self.rt.element(key[0])
                        target = dfits[key][start:stop]
                        target[..., :e.n_aux] = dza[key[0]][ii, kk].view(-1, e.n_ao, n_no, e.n_aux)
                        target[..., e.n_aux:] = self._zc_slab(dzc, batch, key[0])[ii, kk]
        return dfits, dpool

    def _backward(self, positions, plan, channels, grad):
        if not (self.batch_metric or self.fused):
            return super()._backward(positions, plan, channels, grad)
        # PairRIExchangeReference._backward with the per-batch metric and its direct pool adjoint
        weights = torch.as_tensor(channels, dtype=self.dtype, device=self.device).T
        grad = grad.to(self.gemm_dtype)
        phase = _PhaseTimer()
        adjoint = self._super_adjoint
        if self.fused:
            g = grad[0].float()
            gsym = (0.5 * (g + g.T)).contiguous()
            adjoint = lambda sup, fits, pool, self_blocks, _, ph: self._fused_adjoint(  # noqa: E731
                sup, fits, pool, self_blocks, gsym, ph)
        retained, self._retained = getattr(self, "_retained", None), None
        if retained is None and self.fused_tables:
            # recompute the tables with their graph (the retained path's state)
            from scripts import periodic_k0_tables
            leaf = positions.detach().requires_grad_(True)
            stored = []
            with torch.enable_grad(), phase("tables"):
                r_all, wall = periodic_k0_tables.pair_inputs(self, leaf, plan, self._wigner(leaf, plan))
                for sup in plan.supers:
                    live_fits, live_pool = periodic_k0_tables.tables(self, sup, r_all, wall, weights)
                    stored.append((live_fits, live_pool, {key: v.detach() for key, v in live_fits.items()},
                                   {key: v.detach() for key, v in live_pool.items()}))
            retained = (leaf, stored)
        if retained is not None:
            leaf, stored = retained
            with torch.no_grad():
                self_blocks = self._self_blocks(weights)
            outputs, cotangents = [], []
            for sup, (live_fits, live_pool, fits, pool) in zip(plan.supers, stored):
                with torch.no_grad():
                    dfits, dpool = adjoint(sup, fits, pool, self_blocks, grad, phase)
                for key in fits:
                    outputs.append(live_fits[key])
                    cotangents.append(dfits[key].to(live_fits[key].dtype))
                for key in pool:
                    outputs.append(live_pool[key])
                    cotangents.append(dpool[key].to(live_pool[key].dtype))
                del dfits, dpool
            del stored
            leaf.grad = None
            # (one backward per retained graph: self._retained is consumed above, so compiled tables are never
            # backpropagated twice; see PairRIExchangeReference._backward_retained.  torch._functorch.config is per
            # thread: the autograd worker thread this backward runs on gets donated_buffer=False here)
            with phase("pull_back"), torch.enable_grad(), torch._functorch.config.patch(donated_buffer=False):
                torch.autograd.backward(outputs, cotangents)
            profile = getattr(self, "last_profile", None)
            if profile is not None:
                profile["backward"] = phase.times
            return leaf.grad if leaf.grad is not None else torch.zeros_like(leaf)
        with torch.no_grad(), phase("wigner"):
            wigner = self._wigner(positions, plan)
            self_blocks = self._self_blocks(weights)
        p = positions.detach().requires_grad_(True)
        leaves = {l: v.clone().requires_grad_(True) for l, v in wigner.items()}
        for sup in plan.supers:
            with torch.no_grad():
                with phase("tables"):
                    fits, pool = self._tables(positions, plan, sup, weights, wigner)
                dfits, dpool = adjoint(sup, fits, pool, self_blocks, grad, phase)
                del fits, pool
            with phase("pull_back"):
                self._pull_back(p, plan, sup, dfits, dpool, weights, leaves)
            del dfits, dpool
        with torch.enable_grad(), phase("wigner_backward"):
            n = int(plan.pair_src.shape[0])
            for q in range(0, n, 8 * self.chunk_pairs):
                rows = slice(q, min(n, q + 8 * self.chunk_pairs))
                w = self._wigner(p, plan, rows)
                pending = [(w[l], leaves[l].grad[rows]) for l in w if leaves[l].grad is not None]
                if pending:
                    torch.autograd.backward([v for v, _ in pending], [gv for _, gv in pending])
        profile = getattr(self, "last_profile", None)
        if profile is not None:
            profile["backward"] = phase.times
        return p.grad if p.grad is not None else torch.zeros_like(p)


class PeriodicPairRIK0:
    """K^Gamma[P0] (unit exchange fraction, AO order of the cell) of a periodic cell (any lattice); differentiable in
    the cell-atom positions (bohr)."""

    def __init__(self, tables, numbers, *, device="cuda", dtype=torch.float64, gemm_dtype=None, fit_cutoff=14.0,
                 fit_taper=2.0, retain_gb=0.0, **engine):
        self.tables = load_tables(tables) if not isinstance(tables, PairRIExchangeTables) else tables
        self.numbers = [int(z) for z in numbers]
        from pyscf.data.elements import ELEMENTS
        self.symbols = [ELEMENTS[z] for z in self.numbers]
        missing = sorted(set(self.symbols) - set(self.tables.elements))
        if missing:
            raise ValueError(f"no K0 tables for {missing}")
        self.device, self.dtype, self.gemm_dtype = torch.device(device), dtype, gemm_dtype
        self.fit_cutoff, self.fit_taper, self.engine_options = float(fit_cutoff), float(fit_taper), engine
        n_ao = {s: self.tables.elements[s].n_ao for s in set(self.symbols)}
        self.atom_ao = np.array([n_ao[s] for s in self.symbols])
        self.ao_offset = np.concatenate([[0], np.cumsum(self.atom_ao)])
        self.n_ao = int(self.atom_ao.sum())
        self.last_stats = {}
        self.planner, self._prefetch = None, None
        # retain_gb: keep the forward's tables with their graph for the force when they fit this budget (x6 for the
        # graph; _FoldedEngine._forward ``retain``)
        self.retain_gb = float(retain_gb)

    def start_planner(self, tables_path):
        """Plan in a helper process (scripts/periodic_k0_planner.PlanWorker): prefetch() at the start of a geometry's
        setup, operator() picks the plan up."""
        if self.planner is None:
            from scripts.periodic_k0_planner import PlanWorker
            self.planner = PlanWorker(tables_path, dict(dtype=self.dtype, gemm_dtype=self.gemm_dtype,
                                                        fit_cutoff=self.fit_cutoff, fit_taper=self.fit_taper,
                                                        **self.engine_options))

    def prefetch(self, positions, cell):
        """Send this geometry's extended positions to the planner (topology and extension as operator() forms them)."""
        if self.planner is None:
            return
        offset, parent, image = topology = self.topology(positions, cell)
        p = torch.as_tensor(parent, device=positions.device)
        x = positions.detach()
        extended = (x - offset)[p] + torch.as_tensor(image, dtype=x.dtype, device=x.device) @ cell.to(x)
        fold = np.concatenate([self.ao_offset[q] + np.arange(self.atom_ao[q]) for q in parent])
        self._prefetch = dict(positions=x.clone(), topology=topology, fold=fold)
        self.planner.request(id(self._prefetch), [self.symbols[q] for q in parent], len(self.numbers), fold,
                             self.n_ao, extended.to(self.dtype).double().cpu().numpy())

    def topology(self, positions, cell):
        """Detached (wrap offset, parent [M], integer image [M, 3]) of one configuration."""
        from model.periodic.periodic_lattice import wrap_offset
        offset = wrap_offset(positions, cell)
        wrapped = (positions.detach() - offset).cpu().numpy()
        parent, image = _images(wrapped, cell.detach().cpu().numpy(), self.fit_cutoff + 1e-6)
        return offset, parent, image

    def operator(self, positions, cell, topology=None, channel=(1.0, 0.0)):
        """K[P0] [nao, nao]; ``topology`` freezes the image list (finite-difference partners).  A plan prefetched for
        these positions (prefetch()) is used when the helper delivers it."""
        pre, self._prefetch = self._prefetch, None
        if pre is not None and (topology is not None or not torch.equal(positions.detach(), pre["positions"])):
            pre = None
        offset, parent, image = topology if topology is not None else (
            pre["topology"] if pre is not None else self.topology(positions, cell))
        p = torch.as_tensor(parent, device=positions.device)
        extended = (positions - offset)[p] + torch.as_tensor(image, dtype=positions.dtype,
                                                              device=positions.device) @ cell.to(positions)
        fold = pre["fold"] if pre is not None else np.concatenate(
            [self.ao_offset[q] + np.arange(self.atom_ao[q]) for q in parent])
        engine = _FoldedEngine(self.tables, [self.symbols[q] for q in parent], len(self.numbers), fold, self.n_ao,
                               device=self.device, dtype=self.dtype, gemm_dtype=self.gemm_dtype,
                               fit_cutoff=self.fit_cutoff, fit_taper=self.fit_taper, **self.engine_options)
        if self.planner is not None:
            try:
                got = self.planner.result(id(pre) if pre is not None else None, self.device)
            except Exception as exc:  # noqa: BLE001  (the helper failed: plan here from now on)
                print(f"K0 planner disabled: {exc}", flush=True)
                self.planner.close()
                self.planner, got = None, None
            if got is not None:
                engine._prefetched = got
        if self.retain_gb > 0 and positions.requires_grad and (engine.batch_metric or engine.fused):
            engine.retain = True                     # if the plan's tables fit retain_gb (_FoldedEngine._forward)
            engine.retain_budget = self.retain_gb
        k = _PairRIFunction.apply(extended.to(self.device, self.dtype), engine, (tuple(channel),))[0]
        self.last_stats = dict(engine.last_plan_stats, extended_atoms=len(parent))
        return k
