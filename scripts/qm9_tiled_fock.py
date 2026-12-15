"""Fused fixed-geometry Fock contribution of the point functionals on one tiled B97 grid.

B97 (full wB97X-D semilocal integrand), the learned J correction (Equiformer ML-J or the GNN-free
LocalJ, both exactly quadratic point tapes) and the Gaussian-cell J all read the same point densities
and return point potentials.  Per Fock build this executes ONE tiled density pass (rho, grad rho)
and ONE tiled operator pass with the summed potentials

    V = sum_g [ (a_B97 + v_J + w_g (V_cell q)_g) phi phi^T + 2 b_B97 . (grad phi phi^T) ]_g

instead of one density/operator pass pair per component.  With the tile AO cache
(TiledB97Grid.enable_ao_cache) both passes are GEMM-only.  Value-only (SCF); TDA and forces keep
their own adapters.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

import torch

from scripts.adjoint_scope import geometry_adjoints
from scripts.qm9_b97_tiled import (b97_point_terms, diagonal_geometry_pass, diagonal_operator_pass,
                                    diagonal_rows_pass, features_pass, mo_point_tables, vjp_pass)
from scripts.xc_point_derivatives import exc_density


class TiledCachedLocalJ:
    """GNN-free LocalJ (scripts/qm9_local_j.py) on the tiled B97 points, exact quadratic tape."""

    def __init__(self, model, row, tiled, reference):
        from scripts.qm9_cs_point_functional import CachedQuadraticPointFunctional
        j = model.j
        positions = tiled.positions.detach()
        _t, numbers, _ = model.topology(row)
        sizes = tiled.atomic_grid_sizes.to(positions.device)
        owners = torch.repeat_interleave(torch.arange(len(sizes), device=positions.device), sizes)
        self.tiled = tiled
        coords, weights = tiled.coordinates.detach().float(), tiled.weights.detach().float()
        reference_rows = tiled.point_features(reference.double()).float()
        readout = j.readout

        def point_energy(rows):
            return readout.energy(coords, weights * (rows - reference_rows), owners, positions.float(), numbers)
        self.point_energy = point_energy
        self.cached = CachedQuadraticPointFunctional(point_energy, reference_rows, quadratic=True)

    @torch.no_grad()
    def __call__(self, density):
        rows = self.tiled.point_features(density.double()).float()
        e, v = self.cached(rows)
        return e, self.tiled.potential_operator(v.double())


_MO_SPLIT_CHUNK = 2048
_MO_SPLIT_BYTES = 512 * 2**20


def _mo_split():
    """MLES_TDA_J_MO_SPLIT (default 1): the cell-J MO-table rows on the occupied side and the operator as a split-K
    batched GEMM (TiledTDAKernel._mo_rows / _mo_operator); 0: the single-GEMM forms."""
    return os.environ.get("MLES_TDA_J_MO_SPLIT", "1") != "0"


def dense_fock_enabled(plan, gradient=True):
    """MLES_DENSE_FOCK: the SCF Fock builds' density / operator passes on dense [points, nao] AO tables
    (DenseAOTable) instead of the tile batches.  "auto" (default): where the tiles reach most AOs anyway, nao^2 <=
    MLES_DENSE_FOCK_RATIO (default 5) x (mean AOs per tile)^2, i.e. the dense GEMMs do at most ~5x the tiles' GEMM work
    and save their block gathers and FP64 operator scatter (H200: c12 2.8, ibuprofen 2.0 dense, SCF -19 / -43 ms;
    c24 8.3 tiled, dense +46 ms), up to MLES_DENSE_FOCK_NAO (default 1600) AOs; "1": whenever the tables fit; "0":
    the tiled passes.  The tables (FP32 values and, for the B97 grid, gradients) must fit MLES_DENSE_FOCK_GB
    (default 2)."""
    mode = os.environ.get("MLES_DENSE_FOCK", "auto").strip().lower()
    if mode == "0":
        return False
    nao = int(plan.table.nao)
    nbytes = 4 * int(plan.points) * nao * (4 if gradient else 1)
    if nbytes > float(os.environ.get("MLES_DENSE_FOCK_GB", "2")) * 2 ** 30:
        return False
    if mode == "1":
        return True
    if nao > int(os.environ.get("MLES_DENSE_FOCK_NAO", "1600")):
        return False
    width = float(plan.stats.get("local_ao_mean", 0.0) or 0.0)
    return nao * nao <= float(os.environ.get("MLES_DENSE_FOCK_RATIO", "5")) * width * width


class DenseAOTable:
    """AO values (and gradients) of a fixed tiled grid as dense FP32 [P, nao] ([3, P, nao]) tables, scattered once
    from the tile AO values (screened AOs stay zero, as in the tiles), for value-only SCF passes:

        rho_g = phi_g^T P phi_g, grad rho_g = 2 dphi_g^T P phi_g     (one [P, nao] x [nao, nao] GEMM)
        V = sum_g a_g phi_g phi_g^T + 2 b_g . (dphi_g phi_g^T)        (FP32 partial sums over point blocks of
                                                                       MLES_DENSE_FOCK_BLOCK (default 256) points,
                                                                       added in FP64, as the tiles' FP32 / FP64 sums)
    Same algebra as features_pass / vjp_pass (density part) of the plan."""

    def __init__(self, plan, coordinates, positions, *, cache=None, gradient=True):
        from scripts.qm9_b97_tiled import _ao_dtype, _batch_ao
        table = plan.table
        self.points, self.nao, self.gradient = int(plan.points), int(table.nao), bool(gradient)
        self.block = int(os.environ.get("MLES_DENSE_FOCK_BLOCK", "256"))
        padded = -(-self.points // self.block) * self.block
        device = coordinates.device
        # one spare column receives the tiles' padded AO slots (zero values): every (point, AO) is written once,
        # by a plain index_put (no sorting accumulate)
        channels = 4 if gradient else 1
        full = torch.zeros(channels, padded, self.nao + 1, dtype=torch.float32, device=device)
        ao = _ao_dtype(torch.float32)
        x, r = coordinates.detach().to(ao), positions.detach().to(ao)
        for index, batch in enumerate(plan.batches):
            phi, dphi, _ = _batch_ao(index, batch, table, x, r, cache=cache, gradient=gradient)
            keep = batch.weight > 0                                            # padding rows repeat a point
            cols = torch.where(batch.ao_atom == table.natm, self.nao, batch.ao_index)      # [B, n]
            rows = batch.points[keep]                                          # [K]
            cols = cols[:, None, :].expand(-1, batch.points.shape[1], -1)[keep]  # [K, n]
            values = phi.float()[None] if not gradient else torch.cat((phi.float()[None],
                                                                        dphi.float().permute(1, 0, 2, 3)))
            full[:, rows[:, None], cols] = values[:, keep]
        self.full = full
        self.phi = full[0, :, :self.nao]
        self.dphi = full[1:, :, :self.nao] if gradient else None

    def features(self, density):
        """(rho [P] FP64, grad [3, P] FP64 or None) of a symmetric AO density."""
        p = (0.5 * (density + density.mT)).float()
        y = self.phi @ p                                                       # [P', nao]
        rho = (y * self.phi).sum(-1)[:self.points].double()
        grad = None
        if self.gradient:
            grad = 2.0 * (y[None] * self.dphi).sum(-1)[:, :self.points].double()
        return rho, grad

    def operator(self, a, b=None):
        """[nao, nao] FP64 of the point potentials a [P] (and b [3, P])."""
        n, padded = self.points, self.phi.shape[0]
        av = torch.zeros(padded, dtype=torch.float32, device=self.phi.device)
        av[:n] = a.float()
        w = av[:, None] * self.phi
        if b is not None:
            bv = torch.zeros(3, padded, dtype=torch.float32, device=self.phi.device)
            bv[:, :n] = b.float()
            w = w + 2.0 * (bv[..., None] * self.dphi).sum(0)
        nb = padded // self.block
        partial = torch.bmm(self.phi.view(nb, self.block, self.nao).mT, w.view(nb, self.block, self.nao))
        v = torch.sum(partial, 0, dtype=torch.float64)
        return 0.5 * (v + v.mT)


class TiledFockEngine:
    def __init__(self, tiled, *, ml_j=None, cell_j=None, reference=None, gemm_dtype="auto", use_cache=True,
                 reference_fp64=False):
        """gemm_dtype "auto": the grid's TiledOptions; None = FP64.  use_cache=False re-evaluates the tile AO
        values in FP64 on every pass (the precise end phase of the SCF).  reference_fp64: the cell J's reference rows
        (the point features of P0) in FP64 GEMMs on uncached AO values too (the FP64 energy readout); otherwise the
        grid's GEMM precision and AO cache."""
        self.tiled, self.ml_j, self.cell_j = tiled, ml_j, cell_j
        self.gemm = tiled.options.gemm_dtype if gemm_dtype == "auto" else gemm_dtype
        self.use_cache = bool(use_cache)
        self.x, self.r = tiled.coordinates.detach(), tiled.positions.detach()
        self.w = tiled.weights.detach().double()
        self.reference_rows = None
        # learned J grid: the cell J reads its own points (one value pass + one operator pass on them)
        self.cell_grid = None if cell_j is None or cell_j.tiled is tiled else cell_j.tiled
        if cell_j is not None:
            grid = tiled if self.cell_grid is None else self.cell_grid
            if reference_fp64:
                self.reference_rows = features_pass(grid.plan, [reference.double()], grid.coordinates.detach(),
                                                    grid.positions.detach(), gradient=False, dtype=None,
                                                    cache=None)[0][0].double()
            else:
                self.reference_rows = grid.point_features(reference.double()).double()
        self.timings = []
        # int32 operator-scatter indices of the B97 and J-grid plans, reused by every build (vjp_pass index_cache)
        self.index_cache, self.cell_index_cache = {}, {}
        # dense AO tables of small systems (MLES_DENSE_FOCK): FP32 GEMM builds on the cached tile values only
        self.dense = self.cell_dense = None
        if self.use_cache and self.gemm == torch.float32 and type(self) is TiledFockEngine:
            with torch.no_grad():
                if dense_fock_enabled(tiled.plan, gradient=True):
                    self.dense = DenseAOTable(tiled.plan, self.x, self.r, cache=tiled.ao_cache, gradient=True)
                grid = self.cell_grid
                if grid is not None and self.dense is not None and dense_fock_enabled(grid.plan, gradient=False):
                    self.cell_dense = DenseAOTable(grid.plan, grid.coordinates.detach(), grid.positions.detach(),
                                                   cache=grid.ao_cache, gradient=False)

    @torch.no_grad()
    def __call__(self, density):
        tiled, plan = self.tiled, self.tiled.plan
        dtype, cache = self.gemm, (tiled.ao_cache if self.use_cache else None)
        if self.dense is not None:
            rho, grad = self.dense.features(density.double())
        else:
            rho, grad = features_pass(plan, [density.double()], self.x, self.r, gradient=True, dtype=dtype,
                                      cache=cache)
            rho, grad = rho[0], grad[0]
        e, a, b = b97_point_terms(tiled.functional, tiled.floor, rho, grad, self.w)
        energy = (e.double() * self.w).sum()
        a, b = a.double(), b.double()
        e_j, a_j, operator_j = self._j_terms(density.double(), rho)
        energy = energy + e_j
        if a_j is not None:
            a = a + a_j
        if self.dense is not None:
            operator = self.dense.operator(a, b)
        else:
            operator, _, _ = vjp_pass(plan, [], self.x, self.r, a[None], b[None], want_density=True,
                                      want_geometry=False, dtype=dtype, cache=cache, index_cache=self.index_cache)
            operator = operator[0]
        if operator_j is not None:
            operator = operator + operator_j
        return energy, operator

    @torch.no_grad()
    def energy(self, density):
        """The point energy (B97 + learned J) of the AO density alone: one density pass per grid, no operator pass.
        With gemm_dtype=None and use_cache=False it is the FP64 readout of the reported energy (GeometryContext.
        precise_point_energy)."""
        tiled, plan = self.tiled, self.tiled.plan
        dtype, cache = self.gemm, (tiled.ao_cache if self.use_cache else None)
        density = density.double()
        rho, grad = features_pass(plan, [density], self.x, self.r, gradient=True, dtype=dtype, cache=cache)
        e, _, _ = b97_point_terms(tiled.functional, tiled.floor, rho[0], grad[0], self.w, derivatives=False)
        energy = (e.double() * self.w).sum()
        if self.ml_j is not None:
            energy = energy + self.ml_j.cached(rho[0].float())[0].double()
        if self.cell_j is not None:
            cell = self.cell_j
            trace = 0.0
            if cell.u is not None:
                trace = (cell.overlap * (density - cell.reference)).sum()
            rows = (rho[0] if self.cell_grid is None else self._cell_pass(density)) - self.reference_rows
            if getattr(cell, "error", None) is not None:
                rows = rows - cell.ao_rows(density - cell.reference)
            q = cell._project(rows, trace)
            energy = energy + 0.5 * (q * cell._apply(q).double()).sum()
        return energy

    def _j_terms(self, density, rho):
        """Learned J of the total AO density [n,n] (total point density ``rho`` [P] on the B97 grid): energy, the
        point potential on the B97 grid (None) and the AO operator not carried by the B97 points (None)."""
        energy = torch.zeros((), dtype=torch.float64, device=density.device)
        a = s_term = cell_operator = None
        if self.ml_j is not None:
            e_j, v_j = self.ml_j.cached(rho.float())
            energy = energy + e_j.double()
            a = v_j.double()
        if self.cell_j is not None:
            cell = self.cell_j
            trace = 0.0
            if cell.u is not None:
                trace = (cell.overlap * (density - cell.reference)).sum()
            rows = (rho if self.cell_grid is None else self._cell_pass(density)) - self.reference_rows
            ao = getattr(cell, "error", None) is not None
            if ao:                                   # ao charge mode: the cell sees dP - diag(c(dP))
                rows = rows - cell.ao_rows(density - cell.reference)
            q = cell._project(rows, trace)
            potential = cell._apply(q).double()
            energy = energy + 0.5 * (q * potential).sum()
            weights, s_coefficient = cell._adjoint(potential)
            if self.cell_grid is None:
                a = weights if a is None else a + weights
            else:
                cell_operator = self._cell_pass(weights)
            if cell.u is not None:
                s_term = s_coefficient * cell.overlap
            if ao:
                s_term = cell.ao_chain(weights)
        operator = None
        for term in (cell_operator, s_term):
            if term is not None:
                operator = term if operator is None else operator + term
        return energy, a, operator

    def _cell_pass(self, value):
        """Learned J grid, in this engine's precision and caching: point rows of an AO density [n, n], or the
        operator sum_g v_g phi_g phi_g^T of point potentials [P]."""
        grid = self.cell_grid
        if self.cell_dense is not None:
            if value.ndim == 2:
                return self.cell_dense.features(value.double())[0]
            return self.cell_dense.operator(value)
        cache = grid.ao_cache if self.use_cache else None
        x, r = grid.coordinates.detach(), grid.positions.detach()
        if value.ndim == 2:
            return features_pass(grid.plan, [value], x, r, gradient=False, dtype=self.gemm, cache=cache)[0][0]
        return vjp_pass(grid.plan, [], x, r, value[None], None, want_density=True, want_geometry=False,
                        dtype=self.gemm, cache=cache, index_cache=self.cell_index_cache)[0][0]


class UnrestrictedFockEngine(TiledFockEngine):
    """Open-shell (UKS) Fock pass on the tiled grid: spin-resolved B97 from (P_alpha, P_beta) in one density pass,
    the learned J (ML-J / Gaussian-cell J) of the total density added to both spins, one operator pass for both."""

    @torch.no_grad()
    def __call__(self, alpha, beta):
        from scripts.qm9_b97_tiled import b97_point_terms_spin
        tiled, plan = self.tiled, self.tiled.plan
        dtype, cache = self.gemm, (tiled.ao_cache if self.use_cache else None)
        rho, grad = features_pass(plan, [alpha.double(), beta.double()], self.x, self.r, gradient=True,
                                  dtype=dtype, cache=cache)
        e, a, b = b97_point_terms_spin(tiled.functional, tiled.floor, rho, grad, self.w)
        energy = (e.double() * self.w).sum()
        a, b = a.double(), b.double()
        e_j, a_j, operator_j = self._j_terms((alpha + beta).double(), rho[0] + rho[1])
        self.last_parts = dict(b97=float(energy), j=float(e_j))
        energy = energy + e_j
        if a_j is not None:
            a = a + a_j[None]
        operators, _, _ = vjp_pass(plan, [], self.x, self.r, a, b, want_density=True, want_geometry=False,
                                   dtype=dtype, cache=cache, index_cache=self.index_cache)
        if operator_j is not None:
            operators = [op + operator_j for op in operators]
        return energy, operators[0], operators[1]


class TiledTDAKernel:
    """Singlet TDA action of B97 + J correction + Gaussian-cell J on the tiled grid (one fused pass pair).

    For amplitudes X [..., nocc, nvir]: the AO transition density T = sym(C_o X C_v^T) gives the point
    transition density rho_X and its gradient (tiled density pass); the point potentials are
        B97:  per-point singlet descriptor Hessian (TiledB97Response) on (rho_X, grad rho_X),
        J:    cached quadratic point Hessian on the total rows 2 rho_X (ML-J or LocalJ),
        cell: TiledCachedCellJ.response_action on 2 rho_X,
    summed and contracted once (tiled operator pass), then projected to C_o^T V C_v.  Same conventions
    and factors as scripts/qm9_cs_tda.B97PointResponse / JPointResponse / GaussianCellResponse.
    Vectors are processed in chunks bounded by ``budget_bytes`` of n x n work matrices.
    """

    def __init__(self, ctx, state, occupied, virtual, *, budget_bytes=None, triplet=False):
        """``triplet``: the triplet TDA kernel of a closed-shell reference: the spin-flip B97 kernel f_aa - f_ab
        (TiledB97Response(triplet=True)), no Coulomb (ML-J / cell J) term; the exchange (THC K) action, added by
        QM9TDA, is the same as for singlets."""
        import os
        tiled = ctx.b97_tiled
        self.tiled, self.plan = tiled, tiled.plan
        self.x, self.r = tiled.coordinates.detach(), tiled.positions.detach()
        self.dtype, self.cache = tiled.options.gemm_dtype, tiled.ao_cache
        self.response = tiled.response(state.density.detach(), triplet=triplet)
        self.j_hessian = None if (ctx.j is None or triplet) else ctx.j.cached.hessian
        self.cell = None if triplet else getattr(ctx, "j_cell", None)
        # learned J grid: the cell response reads its own points (one value + one operator pass per chunk)
        self.cell_grid = None if self.cell is None or self.cell.tiled is tiled else self.cell.tiled
        # FP32 transition densities lose relative accuracy in the near-linearly-dependent diffuse subspace
        # (large virtual coefficients cancelling on the grid); FP64 unless the tiled GEMMs are FP32-only.
        self.work = torch.float64 if (self.dtype in (None, torch.float64) or
                                      os.environ.get("MLES_TILED_TDA_FP64", "1") == "1") else torch.float32
        self.occupied, self.virtual = occupied.to(self.work), virtual.to(self.work)
        n = occupied.shape[0]
        if budget_bytes is None:
            budget_bytes = int(float(os.environ.get("MLES_TILED_TDA_BUDGET_GB", "4")) * 2**30)
        self.chunk = max(1, int(budget_bytes // (24 * n * n)))
        # Learned J grid: the cell J reads point values only and TDA needs only C_o^T V C_v, so MO point tables
        # Phi_o / Phi_v on the J grid turn its value and operator passes into GEMMs (no per-tile scatter);
        # O(P n_mo) memory within MLES_TDA_J_MO_GB (default 2), the tiled AO passes beyond it.
        self.cell_mo = None
        if self.cell_grid is not None:
            g = self.cell_grid
            mo_bytes = 4 * g.coordinates.shape[0] * (occupied.shape[1] + virtual.shape[1])
            if mo_bytes <= float(os.environ.get("MLES_TDA_J_MO_GB", "2")) * 2**30:
                x, r = g.coordinates.detach(), g.positions.detach()
                self.cell_mo = (mo_point_tables(g.plan, occupied, x, r, cache=g.ao_cache),
                                mo_point_tables(g.plan, virtual, x, r, cache=g.ao_cache))

    @torch.no_grad()
    def __call__(self, amplitude):
        shape = amplitude.shape
        x = amplitude.reshape(-1, *shape[-2:]).to(self.work)
        results = []
        for start in range(0, x.shape[0], self.chunk):
            xs = x[start:start + self.chunk]
            # (nocc-wide intermediates: C_o (X C_v^T) and (C_o^T V) C_v cost nao^2 nocc, not nao^2 nvir)
            t = self.occupied[None] @ (xs @ self.virtual.mT[None])                   # [m, n, n]
            operators, cell_mo = self.ao_operators(xs, t)
            for index, v in enumerate(operators):
                ov = (self.occupied.mT @ v.to(self.work)) @ self.virtual
                results.append(ov if cell_mo is None else ov + cell_mo[index].to(ov))
            del t, operators
        return torch.stack(results).reshape(shape).to(amplitude.dtype)

    @torch.no_grad()
    def ao_operators(self, xs, t):
        """(AO operators [V_b] of the B97 + J correction + cell J response of the symmetrised AO transition densities
        t [m, n, n] = C_o X C_v^T of the amplitudes xs, the MO-space cell-J term [m, nocc, nvir] of the learned J grid's
        MO tables or None): C_o^T V_b C_v (+ the MO term) is the kernel action (scripts/qm9_cs_tda.FusedAOKernel adds
        the AO-form THC exchange operator before that one projection)."""
        t = 0.5 * (t + t.mT)
        dens = list(t.unbind(0))
        rho, grad = features_pass(self.plan, dens, self.x, self.r, gradient=True, dtype=self.dtype,
                                  cache=self.cache)                               # [m, P], [m, 3, P]
        h = self.response
        v_rho = h.h_rho * rho + torch.einsum("gx,dxg->dg", h.h_rho_grad, grad)
        v_grad = h.h_grad_rho.mT[None] * rho[:, None, :] + torch.einsum("gxy,dyg->dxg", h.h_grad_grad, grad)
        rows = 2.0 * rho
        if self.j_hessian is not None:
            v_rho = v_rho + self.j_hessian.action(rows.to(self.j_hessian.input)).to(v_rho)
        chain = cell_operators = cell_mo = None
        if self.cell is not None:
            ao = getattr(self.cell, "error", None) is not None
            cell_rows = rows
            if self.cell_mo is not None:
                cell_rows = 2.0 * self._mo_rows(xs).double()
            elif self.cell_grid is not None:
                g = self.cell_grid
                cell_rows = 2.0 * features_pass(g.plan, dens, g.coordinates.detach(), g.positions.detach(),
                                                gradient=False, dtype=g.options.gemm_dtype, cache=g.ao_cache)[0]
            cell_weights = self.cell.response_action(cell_rows, transitions=2.0 * t if ao else None).to(v_rho)
            if self.cell_grid is None:
                v_rho = v_rho + cell_weights
            elif self.cell_mo is not None:
                cell_mo = self._mo_operator(cell_weights)
            else:
                cell_operators = self.cell_grid.potential_operator(cell_weights)
            if ao:                               # operator term through c(dP) of the ao charge mode
                chain = self.cell.ao_chain(cell_weights)
        operators, _, _ = vjp_pass(self.plan, dens, self.x, self.r, v_rho, v_grad, want_density=True,
                                   want_geometry=False, dtype=self.dtype, cache=self.cache)
        out = []
        for index, v in enumerate(operators):
            if chain is not None:
                v = v + chain[index]
            if cell_operators is not None:
                v = v + cell_operators[index]
            out.append(v)
        del t, dens, rho, grad, v_rho, v_grad, operators
        return out, cell_mo

    def _mo_steps(self, vectors):
        """Point blocks of the MO-table contractions: [vectors, block, nvir] FP32 work within 256 MiB."""
        points, nvir = self.cell_mo[1].shape
        step = max(1024, int(2**28 // (4 * nvir * max(1, vectors))))
        return (slice(s, s + step) for s in range(0, points, step))

    def _mo_rows(self, xs):
        """rho_X(g) = sum_ia Phi_o(g,i) X_ia Phi_v(g,a) for amplitudes xs [m, nocc, nvir] -> [m, P]."""
        po, pv = self.cell_mo
        x = xs.float()
        out = po.new_empty(x.shape[0], po.shape[0])
        if _mo_split():
            # occupied side (as the MO-point B97 kernel): W = X Phi_v^T [m, nocc, Pb], rho = sum_i Phi_o W, on
            # nocc-wide intermediates instead of [m, Pb, nvir] ones; the same sums in another order
            m, nocc = x.shape[0], x.shape[1]
            xf = x.reshape(m * nocc, -1)
            step = max(1024, int(2**26 // max(1, m * nocc)))
            for s in range(0, po.shape[0], step):
                block = slice(s, s + step)
                w = (xf @ pv[block].mT).reshape(m, nocc, -1)
                out[:, block] = (po[block].mT[None] * w).sum(1)
            return out
        for block in self._mo_steps(x.shape[0]):
            out[:, block] = (torch.matmul(po[block][None], x) * pv[block][None]).sum(-1)
        return out

    def _mo_operator(self, weights):
        """C_o^T (sum_g w_g phi_g phi_g^T) C_v = Phi_o^T diag(w) Phi_v for point weights [m, P] -> [m, nocc, nvir]."""
        po, pv = self.cell_mo
        w = weights.float()
        if _mo_split():
            # split-K: the point sum (K ~ 10^4-10^5 for a [nocc, nvir] output) as a batched GEMM over point chunks
            # and a sum over chunks; the single GEMM ran on a handful of thread blocks (RTX 5090 testosterone:
            # 3.4 ms for 10 GFLOP)
            # Chunk groups under _MO_SPLIT_BYTES of temporaries (the [m, g, nocc, nvir] FP32 terms and their FP64
            # copy, the [m, g * chunk, nocc] weighted rows), views of the tables instead of padded copies, the last
            # partial chunk as its own GEMM
            m, points = w.shape
            nocc, nvir = po.shape[1], pv.shape[1]
            chunk = _MO_SPLIT_CHUNK
            full = points // chunk
            per_chunk = m * (12 * nocc * nvir + 4 * chunk * nocc)
            group = max(1, int(_MO_SPLIT_BYTES // max(1, per_chunk)))
            acc = None
            for c0 in range(0, full, group):
                c1 = min(full, c0 + group)
                rows = slice(c0 * chunk, c1 * chunk)
                po_g = po[rows].reshape(c1 - c0, chunk, nocc)
                pv_g = pv[rows].reshape(c1 - c0, chunk, nvir)
                w_g = w[:, rows].reshape(m, c1 - c0, chunk)
                part = torch.matmul((po_g[None] * w_g[..., None]).mT, pv_g[None]).double().sum(1)  # FP64 chunk sums
                acc = part if acc is None else acc + part
            if full * chunk < points:
                rows = slice(full * chunk, points)
                part = torch.matmul((po[rows][None] * w[:, rows, None]).mT, pv[rows][None]).double()
                acc = part if acc is None else acc + part
            return acc.float()
        out = None
        for block in self._mo_steps(w.shape[0]):
            term = torch.matmul((po[block][None] * w[:, block, None]).mT, pv[block])
            out = term if out is None else out + term
        return out


# ----------------------------------------------------------------------------------------------------------
# Live (geometry-differentiable) point functionals with derivatives of any order in the density
# ----------------------------------------------------------------------------------------------------------
class _TiledSpec:
    """Non-tensor execution data of one tiled grid (plan, GEMM precision and an optional AO-value cache of the
    same plan at the same geometry; the cache serves value / density passes, geometry passes evaluate AOs)."""

    def __init__(self, tiled, cache=None, geometry_cache=False, hessian=True):
        """``hessian=False``: the geometry cache keeps AO values and gradients only (value-only grids)."""
        self.plan, self.dtype = tiled.plan, tiled.options.gemm_dtype
        self.cache = cache
        self._geometry = (tiled.coordinates.detach(), tiled.positions.detach()) if geometry_cache else None
        self._geometry_cache = None
        self._hessian = bool(hessian)

    def geometry_cache(self):
        """AO values, gradients and Hessians for the geometry adjoint passes (built on first use; budget
        MLES_TILED_GEOMETRY_CACHE_GB, default 2): one fixed-geometry backward runs many such passes."""
        if self._geometry is None:
            return None
        if self._geometry_cache is None:
            import os
            from scripts.qm9_b97_tiled import TiledAOCache
            shared = self.cache
            if (shared is not None and getattr(shared, "complete", False) and getattr(shared, "gradients", False)
                    and (getattr(shared, "hessian", False) or not self._hessian)
                    and getattr(shared, "dtype", None) == (self.dtype or torch.float64)):
                self._geometry_cache = shared          # the context's shared AO cache (TiledB97Grid.shared_force_cache)
                return shared
            from scripts.qm9_b97_tiled import cache_budget
            budget = cache_budget("MLES_TILED_GEOMETRY_CACHE_GB", 2.0)
            self._geometry_cache = TiledAOCache(self.plan, *self._geometry, budget,
                                                dtype=self.dtype or torch.float64, hessian=self._hessian)
        return self._geometry_cache


class TiledRows(torch.autograd.Function):
    """(rho [P], grad rho [3, P]) = F_R(D) for one AO matrix D (linear in D).

    Backward: the density cotangent is TiledOperator.apply(bars) (itself differentiable, so density
    derivatives of every order compose); point-coordinate / AO-centre cotangents are closed-form and
    first order: they are formed only in a non-differentiable backward (grad mode off) outside
    scripts.adjoint_scope.density_adjoints_only(), i.e. the final force backward.  Never request a create_graph
    derivative with respect to the geometry."""

    @staticmethod
    def forward(ctx, coordinates, positions, spec, density):
        rho, grad = features_pass(spec.plan, [density.detach()], coordinates.detach(), positions.detach(),
                                  gradient=True, dtype=spec.dtype, cache=spec.cache)
        ctx.save_for_backward(coordinates, positions, density)
        ctx.spec = spec
        return rho[0].to(density.dtype), grad[0].to(density.dtype)

    @staticmethod
    def backward(ctx, rho_bar, grad_bar):
        coordinates, positions, density = ctx.saved_tensors
        spec = ctx.spec
        if rho_bar is None:
            rho_bar = torch.zeros(coordinates.shape[0], dtype=density.dtype, device=density.device)
        if grad_bar is None:
            grad_bar = torch.zeros(3, coordinates.shape[0], dtype=density.dtype, device=density.device)
        d_bar = TiledOperator.apply(coordinates, positions, spec, rho_bar, grad_bar) if ctx.needs_input_grad[3] else None
        c_bar = a_bar = None
        if (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]) and not torch.is_grad_enabled() and geometry_adjoints():
            _, c_bar, a_bar = vjp_pass(spec.plan, [density.detach()], coordinates.detach(), positions.detach(),
                                       rho_bar.detach().double()[None], grad_bar.detach().double()[None],
                                       want_density=False, want_geometry=True, dtype=spec.dtype,
                                       cache=spec.geometry_cache())
            c_bar, a_bar = c_bar.to(coordinates.dtype), a_bar.to(positions.dtype)
        return c_bar, a_bar, None, d_bar


class TiledOperator(torch.autograd.Function):
    """M = sum_g [v_g phi_g phi_g^T + w_g . grad(phi_g phi_g^T)] (symmetric AO matrix), linear in (v, w).

    Backward: (v, w) cotangents are TiledRows.apply(sym Y) (differentiable); geometry cotangents as in
    TiledRows (first order, final backward only)."""

    @staticmethod
    def forward(ctx, coordinates, positions, spec, rho_bar, grad_bar):
        p_bar, _, _ = vjp_pass(spec.plan, [], coordinates.detach(), positions.detach(),
                               rho_bar.detach().double()[None], grad_bar.detach().double()[None],
                               want_density=True, want_geometry=False, dtype=spec.dtype, cache=spec.cache)
        ctx.save_for_backward(coordinates, positions, rho_bar, grad_bar)
        ctx.spec = spec
        return p_bar[0].to(rho_bar.dtype)

    @staticmethod
    def backward(ctx, y):
        coordinates, positions, rho_bar, grad_bar = ctx.saved_tensors
        spec = ctx.spec
        y = 0.5 * (y + y.mT)
        r_bar = g_bar = None
        if ctx.needs_input_grad[3] or ctx.needs_input_grad[4]:
            r_bar, g_bar = TiledRows.apply(coordinates, positions, spec, y)
        c_bar = a_bar = None
        if (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]) and not torch.is_grad_enabled() and geometry_adjoints():
            _, c_bar, a_bar = vjp_pass(spec.plan, [y.detach()], coordinates.detach(), positions.detach(),
                                       rho_bar.detach().double()[None], grad_bar.detach().double()[None],
                                       want_density=False, want_geometry=True, dtype=spec.dtype,
                                       cache=spec.geometry_cache())
            c_bar, a_bar = c_bar.to(coordinates.dtype), a_bar.to(positions.dtype)
        return c_bar, a_bar, None, r_bar, g_bar


_SLICE_HINT = {"slices": None}


@contextmanager
def density_slice_hint(slices):
    """Inside, the batched rows backwards form the density cotangents of these slices only: the caller knows that
    the other slices' point cotangents are zero (an energy read from one slice of the batch).  No zero test and no
    host synchronization.  Module-global (the backward runs on the autograd thread while the caller waits)."""
    previous = _SLICE_HINT["slices"]
    _SLICE_HINT["slices"] = tuple(int(i) for i in slices)
    try:
        yield
    finally:
        _SLICE_HINT["slices"] = previous


def _density_slices(needs, rho_bar, grad_bar=None):
    """Slices of a batched rows backward whose density cotangent is formed: those the caller marks as needing one
    (``needs``, None = all), restricted to an active density_slice_hint.  MLES_TILED_SKIP_ZERO_SLICES=0: the hint is
    ignored (every needed slice)."""
    nd = rho_bar.shape[0]
    wanted = list(range(nd)) if needs is None else [i for i in range(nd) if needs[i]]
    hint = _SLICE_HINT["slices"]
    if hint is None or os.environ.get("MLES_TILED_SKIP_ZERO_SLICES", "1") == "0":
        return wanted
    return [i for i in wanted if i in hint]


def _scatter_slices(p_bar, slices, nd, like):
    """[nd, nao, nao] density cotangents with the formed slices in place and zeros elsewhere.  The list entries are
    copied into the output one by one and dropped (MLES_TILED_SCATTER_INPLACE, default 1): no stacked copy of the whole
    list next to it (4 x nao^2 FP64 at the S1-force backward peak, 8.9 GB at 17k AOs); the same values."""
    if os.environ.get("MLES_TILED_SCATTER_INPLACE", "1") != "0" and isinstance(p_bar, list):
        out = like.new_zeros(like.shape) if len(slices) != nd else like.new_empty(like.shape)
        for position, index in enumerate(list(slices)):
            out[index].copy_(p_bar[position])
            p_bar[position] = None
        return out
    if len(slices) == nd:
        return torch.stack(p_bar).to(like.dtype)
    out = like.new_zeros(like.shape)
    if slices:
        slices = list(slices)
        if (slices == list(range(slices[0], slices[-1] + 1))
                and os.environ.get("MLES_TILED_SLICE_PICK", "1") != "0"):
            index = slice(slices[0], slices[-1] + 1)        # no host list -> device copy (a synchronization)
        else:
            index = torch.as_tensor(slices, device=like.device)
        out[index] = torch.stack(p_bar).to(like.dtype)
    return out


def _saved_densities(densities, spec):
    """(the stack a batched rows pass saves for its geometry backward, the original dtype or None).  MLES_TILED_SAVE_WORK
    (default 1): when the grid's GEMM precision is lower than the densities' (FP32 GEMMs on FP64 AO matrices), the
    densities symmetrized once and cast to it, exactly what every pass reads (vjp_pass / features_pass symmetrize and
    cast the same way, and an exactly symmetric FP32 matrix is its own symmetrization bit for bit), at half the memory
    of the FP64 stacks the force Lagrangian keeps for its final backward (4 x nao^2 at 17k AOs: 9.6 -> 4.8 GB)."""
    work = spec.dtype or torch.float64
    if (os.environ.get("MLES_TILED_SAVE_WORK", "1") == "0" or not densities.is_floating_point()
            or torch.finfo(work).bits >= torch.finfo(densities.dtype).bits):
        return densities, None
    d = densities.detach()
    return (0.5 * (d + d.mT)).to(work), densities.dtype


def _presymmetric(densities, spec, out_dtype):
    """(saved stack, output dtype) for a stack the caller already symmetrized and cast to the grid's GEMM precision
    (``out_dtype``: the precision of the point features it stands for, e.g. FP64): no copy of it is made, and the
    B97-grid and J-grid passes of one point_features call save the same tensor.  Only without density derivatives
    (a geometry-only Lagrangian pass: the split force, qm9_cs_excited_force._split_point_lagrangian_forces); (None,
    None) otherwise."""
    work = spec.dtype or torch.float64
    if out_dtype is None or densities.requires_grad or densities.dtype != work:
        return None, None
    return densities, out_dtype


def _like(saved, original):
    """A shape / dtype template of the original densities for _scatter_slices (no allocation)."""
    return saved if original is None else saved.new_empty((), dtype=original).expand(saved.shape)


class TiledRowsBatch(torch.autograd.Function):
    """(rho [D,P], grad rho [D,3,P]) = F_R(D_d) for a stack of AO matrices [D,nao,nao] in one tiled pass.

    First order only: one adjoint pass gives the density cotangents of every slice and, outside
    scripts.adjoint_scope.density_adjoints_only(), the summed point-coordinate / AO-centre cotangents.  For
    Lagrangians written at the points (all density derivatives taken on the point features), so that the final
    force backward runs one geometry pass for all slices instead of one per TiledRows / TiledOperator node.
    ``needs``: per slice, whether its density cotangent is wanted at all (None = every slice; a detached slice
    such as the frozen ground density of the Lagrangian needs none); slices with zero point cotangents are skipped
    as well (_density_slices)."""

    @staticmethod
    def forward(ctx, coordinates, positions, spec, densities, needs=None, out_dtype=None):
        saved, original = _presymmetric(densities, spec, out_dtype)
        if saved is None:
            saved, original = _saved_densities(densities, spec)
        rho, grad = features_pass(spec.plan, saved.detach(), coordinates.detach(), positions.detach(),
                                  gradient=True, dtype=spec.dtype, cache=spec.cache, symmetric=original is not None)
        ctx.save_for_backward(coordinates, positions, saved)
        ctx.spec, ctx.needs, ctx.original = spec, needs, original
        out = original if original is not None else densities.dtype
        return rho.to(out), grad.to(out)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, rho_bar, grad_bar):
        coordinates, positions, densities = ctx.saved_tensors
        spec = ctx.spec
        want_density = ctx.needs_input_grad[3]
        want_geometry = (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]) and geometry_adjoints()
        if not (want_density or want_geometry):
            return None, None, None, None, None, None
        nd, points = densities.shape[0], coordinates.shape[0]
        if rho_bar is None:
            rho_bar = densities.new_zeros(nd, points)
        if grad_bar is None:
            grad_bar = densities.new_zeros(nd, 3, points)
        slices = _density_slices(ctx.needs, rho_bar, grad_bar) if want_density else None
        p_bar, c_bar, a_bar = vjp_pass(spec.plan, densities.detach() if want_geometry else [], coordinates.detach(),
                                       positions.detach(), rho_bar.double(), grad_bar.double(),
                                       want_density=want_density, want_geometry=want_geometry, dtype=spec.dtype,
                                       cache=spec.geometry_cache() if want_geometry else spec.cache,
                                       density_slices=slices, symmetric=ctx.original is not None)
        d_bar = _scatter_slices(p_bar, slices, nd, _like(densities, ctx.original)) if want_density else None
        if want_geometry:
            c_bar, a_bar = c_bar.to(coordinates.dtype), a_bar.to(positions.dtype)
        return c_bar, a_bar, None, d_bar, None, None


class TiledValueRowsBatch(torch.autograd.Function):
    """rho [D,P] for a stack of AO matrices: TiledRowsBatch without the density gradient (the cell J on the learned J
    grid); same derivative contract."""

    @staticmethod
    def forward(ctx, coordinates, positions, spec, densities, needs=None, out_dtype=None):
        saved, original = _presymmetric(densities, spec, out_dtype)
        if saved is None:
            saved, original = _saved_densities(densities, spec)
        rho, _ = features_pass(spec.plan, saved.detach(), coordinates.detach(), positions.detach(),
                               gradient=False, dtype=spec.dtype, cache=spec.cache, symmetric=original is not None)
        ctx.save_for_backward(coordinates, positions, saved)
        ctx.spec, ctx.needs, ctx.original = spec, needs, original
        return rho.to(original if original is not None else densities.dtype)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, rho_bar):
        coordinates, positions, densities = ctx.saved_tensors
        spec = ctx.spec
        want_density = ctx.needs_input_grad[3]
        want_geometry = (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]) and geometry_adjoints()
        if not (want_density or want_geometry):
            return None, None, None, None, None, None
        nd = densities.shape[0]
        slices = _density_slices(ctx.needs, rho_bar) if want_density else None
        p_bar, c_bar, a_bar = vjp_pass(spec.plan, densities.detach() if want_geometry else [], coordinates.detach(),
                                       positions.detach(), rho_bar.double(), None, want_density=want_density,
                                       want_geometry=want_geometry, dtype=spec.dtype,
                                       cache=spec.geometry_cache() if want_geometry else spec.cache,
                                       density_slices=slices, symmetric=ctx.original is not None)
        d_bar = _scatter_slices(p_bar, slices, nd, _like(densities, ctx.original)) if want_density else None
        if want_geometry:
            c_bar, a_bar = c_bar.to(coordinates.dtype), a_bar.to(positions.dtype)
        return c_bar, a_bar, None, d_bar, None, None


class TiledValueRows(torch.autograd.Function):
    """rho [P] = phi_g^T D phi_g for one AO matrix D: TiledRows without the density gradient (LDA-type
    consumers such as the cell J on the learned J grid).  Same derivative contract as TiledRows."""

    @staticmethod
    def forward(ctx, coordinates, positions, spec, density):
        rho, _ = features_pass(spec.plan, [density.detach()], coordinates.detach(), positions.detach(),
                               gradient=False, dtype=spec.dtype, cache=spec.cache)
        ctx.save_for_backward(coordinates, positions, density)
        ctx.spec = spec
        return rho[0].to(density.dtype)

    @staticmethod
    def backward(ctx, rho_bar):
        coordinates, positions, density = ctx.saved_tensors
        spec = ctx.spec
        d_bar = TiledValueOperator.apply(coordinates, positions, spec, rho_bar) if ctx.needs_input_grad[3] else None
        c_bar = a_bar = None
        if (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]) and not torch.is_grad_enabled() and geometry_adjoints():
            _, c_bar, a_bar = vjp_pass(spec.plan, [density.detach()], coordinates.detach(), positions.detach(),
                                       rho_bar.detach().double()[None], None, want_density=False,
                                       want_geometry=True, dtype=spec.dtype, cache=spec.geometry_cache())
            c_bar, a_bar = c_bar.to(coordinates.dtype), a_bar.to(positions.dtype)
        return c_bar, a_bar, None, d_bar


class TiledValueOperator(torch.autograd.Function):
    """M = sum_g v_g phi_g phi_g^T, linear in v: the adjoint of TiledValueRows (contract as TiledOperator)."""

    @staticmethod
    def forward(ctx, coordinates, positions, spec, rho_bar):
        p_bar, _, _ = vjp_pass(spec.plan, [], coordinates.detach(), positions.detach(),
                               rho_bar.detach().double()[None], None, want_density=True, want_geometry=False,
                               dtype=spec.dtype, cache=spec.cache)
        ctx.save_for_backward(coordinates, positions, rho_bar)
        ctx.spec = spec
        return p_bar[0].to(rho_bar.dtype)

    @staticmethod
    def backward(ctx, y):
        coordinates, positions, rho_bar = ctx.saved_tensors
        spec = ctx.spec
        y = 0.5 * (y + y.mT)
        r_bar = TiledValueRows.apply(coordinates, positions, spec, y) if ctx.needs_input_grad[3] else None
        c_bar = a_bar = None
        if (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]) and not torch.is_grad_enabled() and geometry_adjoints():
            _, c_bar, a_bar = vjp_pass(spec.plan, [y.detach()], coordinates.detach(), positions.detach(),
                                       rho_bar.detach().double()[None], None, want_density=False,
                                       want_geometry=True, dtype=spec.dtype, cache=spec.geometry_cache())
            c_bar, a_bar = c_bar.to(coordinates.dtype), a_bar.to(positions.dtype)
        return c_bar, a_bar, None, r_bar


class TiledDiagonalRows(torch.autograd.Function):
    """r_g = sum_m c_m phi_m(g)^2 (the point rows of diag(c), linear in c).  Backward: the c cotangent is
    TiledDiagonalOperator.apply(rbar) (differentiable, so derivatives of every order in c compose); point /
    AO-centre cotangents are first order, formed only in a non-differentiable backward (as TiledRows)."""

    @staticmethod
    def forward(ctx, coordinates, positions, spec, coefficients):
        r = diagonal_rows_pass(spec.plan, coefficients.detach(), coordinates.detach(), positions.detach(),
                               dtype=spec.dtype, cache=spec.cache)
        ctx.save_for_backward(coordinates, positions, coefficients)
        ctx.spec = spec
        return r.to(coefficients.dtype)

    @staticmethod
    def backward(ctx, row_bar):
        coordinates, positions, coefficients = ctx.saved_tensors
        spec = ctx.spec
        c_bar = TiledDiagonalOperator.apply(coordinates, positions, spec, row_bar) if ctx.needs_input_grad[3] else None
        x_bar = a_bar = None
        if (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]) and not torch.is_grad_enabled() and geometry_adjoints():
            x_bar, a_bar = diagonal_geometry_pass(spec.plan, coefficients.detach(), row_bar.detach(),
                                                  coordinates.detach(), positions.detach(), dtype=spec.dtype,
                                                  cache=spec.geometry_cache() or spec.cache)
            x_bar, a_bar = x_bar.to(coordinates.dtype), a_bar.to(positions.dtype)
        return x_bar, a_bar, None, c_bar


class TiledDiagonalOperator(torch.autograd.Function):
    """d_m = sum_g v_g phi_m(g)^2 (the diagonal of sum_g v_g phi_g phi_g^T, linear in v); adjoint of
    TiledDiagonalRows."""

    @staticmethod
    def forward(ctx, coordinates, positions, spec, potentials):
        d = diagonal_operator_pass(spec.plan, potentials.detach(), coordinates.detach(), positions.detach(),
                                   dtype=spec.dtype, cache=spec.cache)
        ctx.save_for_backward(coordinates, positions, potentials)
        ctx.spec = spec
        return d.to(potentials.dtype)

    @staticmethod
    def backward(ctx, d_bar):
        coordinates, positions, potentials = ctx.saved_tensors
        spec = ctx.spec
        v_bar = TiledDiagonalRows.apply(coordinates, positions, spec, d_bar) if ctx.needs_input_grad[3] else None
        x_bar = a_bar = None
        if (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]) and not torch.is_grad_enabled() and geometry_adjoints():
            x_bar, a_bar = diagonal_geometry_pass(spec.plan, d_bar.detach(), potentials.detach(),
                                                  coordinates.detach(), positions.detach(), dtype=spec.dtype,
                                                  cache=spec.geometry_cache() or spec.cache)
            x_bar, a_bar = x_bar.to(coordinates.dtype), a_bar.to(positions.dtype)
        return x_bar, a_bar, None, v_bar


class TiledWeightedOverlap(torch.autograd.Function):
    """S_v = sum_g v_g phi_g phi_g^T (no gradient channel), first derivatives only: the v cotangent is rho(sym Y)
    and the geometry cotangent one AO-gradient pass (no AO Hessians, unlike TiledOperator with a zero w)."""

    @staticmethod
    def forward(ctx, coordinates, positions, spec, potentials):
        s_v, _, _ = vjp_pass(spec.plan, [], coordinates.detach(), positions.detach(), potentials.detach().double()[None],
                             None, want_density=True, want_geometry=False, dtype=spec.dtype, cache=spec.cache)
        ctx.save_for_backward(coordinates, positions, potentials)
        ctx.spec = spec
        return s_v[0].to(potentials.dtype)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, y):
        coordinates, positions, potentials = ctx.saved_tensors
        spec = ctx.spec
        y = 0.5 * (y + y.mT)
        v_bar = c_bar = a_bar = None
        if ctx.needs_input_grad[3]:
            rho, _ = features_pass(spec.plan, [y.detach()], coordinates.detach(), positions.detach(), gradient=False,
                                   dtype=spec.dtype, cache=spec.cache)
            v_bar = rho[0].to(potentials.dtype)
        if (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]) and geometry_adjoints():
            _, c_bar, a_bar = vjp_pass(spec.plan, [y.detach()], coordinates.detach(), positions.detach(),
                                       potentials.detach().double()[None], None, want_density=False, want_geometry=True,
                                       dtype=spec.dtype, cache=spec.cache)
            c_bar, a_bar = c_bar.to(coordinates.dtype), a_bar.to(positions.dtype)
        return c_bar, a_bar, None, v_bar


class TiledShiftedRows(torch.autograd.Function):
    """rows_g = phi_g^T (D - diag(c)) phi_g for a constant AO matrix D and AO coefficients c: the ao-charge cell rows
    of the ground-state force pass in ONE value pass (instead of rows(D) and rows(diag c) separately).  First order
    only (the final force backward): c cotangent = -diag(sum_g rbar_g phi_g phi_g^T), geometry from one adjoint
    pass of the shifted matrix.  D itself must not require a gradient."""

    @staticmethod
    def forward(ctx, coordinates, positions, spec, density, coefficients):
        if density.requires_grad:
            raise ValueError("TiledShiftedRows holds the AO density constant (ground-state force pass)")
        shifted = density.detach().double() - torch.diag_embed(coefficients.detach().double())
        rho, _ = features_pass(spec.plan, [shifted], coordinates.detach(), positions.detach(), gradient=False,
                               dtype=spec.dtype, cache=spec.cache)
        ctx.save_for_backward(coordinates, positions, shifted)
        ctx.spec = spec
        return rho[0].to(coefficients.dtype)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, row_bar):
        coordinates, positions, shifted = ctx.saved_tensors
        spec = ctx.spec
        c_bar = x_bar = a_bar = None
        if ctx.needs_input_grad[4]:
            c_bar = -diagonal_operator_pass(spec.plan, row_bar.double(), coordinates.detach(), positions.detach(),
                                            dtype=spec.dtype, cache=spec.cache).to(row_bar.dtype)
        if (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]) and geometry_adjoints():
            _, x_bar, a_bar = vjp_pass(spec.plan, [shifted], coordinates.detach(), positions.detach(),
                                       row_bar.detach().double()[None], None, want_density=False,
                                       want_geometry=True, dtype=spec.dtype,
                                       cache=spec.geometry_cache() or spec.cache)
            x_bar, a_bar = x_bar.to(coordinates.dtype), a_bar.to(positions.dtype)
        return x_bar, a_bar, None, None, c_bar


def ao_charge_terms(spec, coordinates, positions, weights, live_overlap):
    """(E = S_grid - S, diag(S_grid)) on a live tiled grid, S_grid = sum_g w_g phi phi^T (ao charge mode); geometry
    only, so first derivatives suffice."""
    s_grid = TiledWeightedOverlap.apply(coordinates, positions, spec, weights)
    return s_grid - live_overlap.to(s_grid), s_grid.diagonal()


def ao_charge_correction(spec, coordinates, positions, weights, live_overlap, delta, terms=None):
    """Point rows of diag(c) for the cell J's ao charge mode (GaussianCellJ.charge = "ao") on a live tiled grid:
    c_m = [dP (S_grid - S)]_mm / S_grid_mm with S_grid = sum_g w_g phi phi^T and the live S; the cell rows are
    rows(dP) minus these.  Differentiable in dP (any order) and the geometry (first order).  ``terms``: a
    precomputed ao_charge_terms() of this grid."""
    error, s_diag = terms if terms is not None else ao_charge_terms(spec, coordinates, positions, weights, live_overlap)
    c = (delta.to(error) * error).sum(-1) / s_diag
    return TiledDiagonalRows.apply(coordinates, positions, spec, c)


class _RowContract(torch.autograd.Function):
    """c [D, n] = sum_j D_dij E_ij for a detached stack D (any precision, read in E's) and an [n, n] matrix E with a
    graph, in row blocks (MLES_ROW_CONTRACT_MB of temporaries); the E cotangent sum_d cbar_di D_dij in the same
    blocks.  No D cotangent (the caller's stack needs none)."""

    @staticmethod
    def forward(ctx, densities, error):
        n = error.shape[-1]
        rows = max(1, int(float(os.environ.get("MLES_ROW_CONTRACT_MB", "256")) * 2**20) // (16 * n))
        out = error.new_empty((densities.shape[0], n))
        e_all = error.detach()
        for start in range(0, n, rows):
            stop = min(n, start + rows)
            e = e_all[start:stop]
            for d in range(densities.shape[0]):
                out[d, start:stop] = (densities[d, start:stop].to(e) * e).sum(-1)
        ctx.save_for_backward(densities)
        ctx.rows = rows
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, c_bar):
        densities, = ctx.saved_tensors
        if not ctx.needs_input_grad[1]:
            return None, None
        n = densities.shape[-1]
        e_bar = c_bar.new_zeros((n, n))
        for start in range(0, n, ctx.rows):
            stop = min(n, start + ctx.rows)
            for d in range(densities.shape[0]):
                e_bar[start:stop] += c_bar[d, start:stop, None] * densities[d, start:stop].to(c_bar)
        return None, e_bar


class TiledLiveDensityFunctional:
    """E_B97 + E_J(local) + E_cell as a scalar of the total AO density P on the live tiled grid.

    Exact in P to every order (point functionals of TiledRows), first order in the geometry: the scalar the
    excited-state Lagrangian of scripts/qm9_cs_excited_force.py differentiates.  The J correction must be the
    GNN-free LocalJ (the Equiformer ML-J readout is not supported here)."""

    def __init__(self, model, row, positions, shared, reference, live_overlap=None, *, grid=None, j_geometry=None,
                 ao_cache=None, cell_grid=None, cell_cache=None, s_grid=None, ao_terms=None):
        """``grid`` / ``j_geometry``: a live TiledB97Grid and its ColdJ.geometry() tuple built from ``positions``
        (a context's kept force graph); built here otherwise.  ``ao_cache``: the SCF grid's TiledAOCache when
        it shares ``grid``'s plan (value and density passes then reuse its AO tiles).  ``cell_grid`` /
        ``cell_cache``: the same for the learned J grid of a model with one (the cell J then reads its points).
        ``s_grid``: the live S_grid = sum_g w_g phi phi^T of the cell J's grid when already formed (a context's kept
        force graph, ao charge mode); formed here otherwise.  ``ao_terms``: (S_grid - S, diag S_grid) already formed (the
        SCF context's TiledCachedCellJ at a fixed geometry: the force's density-only passes, no geometry graph)."""
        self.model, self.row = model, row
        self.grid = model.b97_grid(row, positions, shared) if grid is None else grid   # live TiledB97Grid
        if ao_cache is not None and grid is None:
            raise ValueError("an AO cache needs the grid (plan) it was built for")
        self.spec = _TiledSpec(self.grid, cache=ao_cache, geometry_cache=True)
        self.x, self.r, self.w = self.grid.coordinates, self.grid.positions, self.grid.weights
        self.reference = reference.detach()
        self._ref_rho = None            # P0 rows on the B97 grid: formed on first use (ref_rho)
        self.j = model.j
        self.ml_j = None
        if self.j is not None and hasattr(self.j, "inner"):
            # Equiformer ML-J readout on the live tiled points (own trunk, sparse native edges)
            prepared, clone, features, edges = (self.j.geometry(row, positions, shared, prepared=self.grid)
                                                if j_geometry is None else j_geometry)
            self.ml_j = (prepared.prepared, clone, features, edges)
        elif self.j is not None:
            _t, numbers, _ = model.topology(row)
            sizes = self.grid.atomic_grid_sizes.to(positions.device)
            self.owners = torch.repeat_interleave(torch.arange(len(sizes), device=positions.device), sizes)
            self.numbers = numbers
        self.cell = model.j_cell
        self.cell_grid = None
        if self.cell is not None:
            if self.cell.points != "b97":
                raise NotImplementedError("tiled excited-state forces: B97-point cell J only")
            if cell_grid is None and getattr(model, "j_grid_master", None) is not None:
                if cell_cache is not None:
                    raise ValueError("an AO cache needs the J grid (plan) it was built for")
                cell_grid = model.j_tiled(row, positions, shared)
            self.cell_grid = cell_grid
            if cell_grid is None:                    # the cell J reads the B97 points
                self.cell_spec, self.cx, self.cr, self.cw = self.spec, self.x, self.r, self.w
                self.cell_ref = self.ref_rho
            else:                                    # learned J grid: value-only passes on its own points
                self.cell_spec = _TiledSpec(cell_grid, cache=cell_cache, geometry_cache=True, hessian=False)
                self.cx, self.cr, self.cw = cell_grid.coordinates, cell_grid.positions, cell_grid.weights
                self.cell_ref = TiledValueRows.apply(self.cx, self.cr, self.cell_spec, self.reference)
            base = float(model.config["width_scale"]) * self.cell.width_scale
            self.sigma = self.cw.abs().clamp_min(1e-18).pow(1.0 / 3.0) * base
            self.u = self.live_overlap = None
            self.ao_charge = getattr(self.cell, "charge", None) == "ao"
            if self.ao_charge:
                if live_overlap is None:
                    raise ValueError("the ao cell-charge mode needs the live overlap S(R)")
                self.live_overlap = live_overlap
                self.ao_terms = (ao_terms if ao_terms is not None else
                                 ao_charge_terms(self.cell_spec, self.cx, self.cr, self.cw, live_overlap)
                                 if s_grid is None else (s_grid - live_overlap.to(s_grid), s_grid.diagonal()))
            elif self.cell.neutralize:
                # q -> q - (sum q - tr(S dP)) u,  u = q0 / sum q0,  q0 = w rho[P0]  (GaussianCellJ.charges)
                if live_overlap is None:
                    raise ValueError("a neutralized cell J needs the live overlap S(R)")
                q0 = self.cw * self.cell_ref
                self.u = q0 / q0.sum()
                self.live_overlap = live_overlap

    @property
    def ref_rho(self):
        """Point density of the reference P0 on the live B97 grid (read by the J correction and by a cell J on the
        B97 points only: a cell J on its own learned grid never needs it)."""
        if self._ref_rho is None:
            self._ref_rho, _ = TiledRows.apply(self.x, self.r, self.spec, self.reference)
        return self._ref_rho

    def __call__(self, density):
        rho, grad = TiledRows.apply(self.x, self.r, self.spec, density)
        cell = (TiledValueRows.apply(self.cx, self.cr, self.cell_spec, density)
                if self.cell is not None and self.cell_grid is not None else None)
        return self.point_energy(rho, grad, cell, density)

    @property
    def supports_points(self):
        """point_features / point_energy cover this configuration (no Equiformer ML-J readout, no neutralized cell;
        an ao-charge cell only on its own learned J grid)."""
        if self.ml_j is not None:
            return False
        return self.cell is None or (self.u is None and (not self.ao_charge or self.cell_grid is not None))

    def point_features(self, densities, needs=None, out_dtype=None):
        """Point features of a stack of AO matrices [D,nao,nao], each linear in its matrix: (rho [D,P], grad rho
        [D,3,P]) on the B97 grid and the cell charge rows [D,P'] on the learned J grid (rows(D) - rows(diag c(D)) in
        the ao-charge mode; None when the cell J reads the B97 points or there is no cell J).  One tiled pass per
        grid; first order (TiledRowsBatch).  ``needs``: per slice, whether a density cotangent is ever wanted (None:
        every slice)."""
        needs = None if needs is None else tuple(bool(n) for n in needs)
        rho, grad = TiledRowsBatch.apply(self.x, self.r, self.spec, densities, needs, out_dtype)
        cell = None
        if self.cell is not None and self.cell_grid is not None:
            cell = TiledValueRowsBatch.apply(self.cx, self.cr, self.cell_spec, densities, needs, out_dtype)
            if self.ao_charge:
                cell = cell - self._ao_charge_rows(densities, presymmetric=out_dtype is not None)
        return rho, grad, cell

    def presymmetric_stack(self, matrices):
        """The detached AO matrices symmetrized (FP64) and cast to the grids' GEMM precision slice by slice, into one
        stack: the tensor that point_features(..., out_dtype=FP64) passes save, bit for bit the stack _saved_densities
        forms from the FP64 stack of the same matrices, without that FP64 stack and its symmetrized copy; None when
        the grids' GEMM precisions differ or are FP64, or a matrix carries a graph."""
        work = self.spec.dtype or torch.float64
        with_cell = self.cell is not None and self.cell_grid is not None
        cell_work = (self.cell_spec.dtype or torch.float64) if with_cell else work
        if work == torch.float64 or cell_work != work or any(m.requires_grad for m in matrices):
            return None
        n = matrices[0].shape[-1]
        out = matrices[0].new_empty((len(matrices), n, n), dtype=work)
        for i, m in enumerate(matrices):
            out[i] = (0.5 * (m + m.mT)).to(work)
        return out

    def _ao_charge_rows(self, densities, presymmetric=False):
        """rows(diag c(D)) per slice, c_m = [D (S_grid - S)]_mm / S_grid_mm (the ao charge correction, linear in D).
        ``presymmetric``: ``densities`` is a detached work-precision stack (presymmetric_stack): the row sums are taken
        slice by slice in row blocks (_RowContract) instead of through an FP64 copy of the stack and an FP64 product
        stack, whose autograd also kept the copy for the geometry backward (2 x 3 nao^2 FP64 at the split force's
        Lagrangian pass)."""
        error, s_diag = self.ao_terms
        if presymmetric:
            c = _RowContract.apply(densities, error) / s_diag
        else:
            c = (densities.to(error) * error).sum(-1) / s_diag
        return TiledDiagonalRows.apply(self.cx, self.cr, self.cell_spec, c)

    def _cell_point_reference(self):
        """Cell charge rows of the reference density in point mode (geometry-dependent, built once)."""
        if getattr(self, "_cell_reference", None) is None:
            self._cell_reference = self.cell_ref
            if self.ao_charge:
                self._cell_reference = self.cell_ref - self._ao_charge_rows(self.reference[None])[0]
        return self._cell_reference

    def point_energy(self, rho, grad, cell=None, density=None):
        """E at the total density whose point features are (rho, grad, cell).  ``density`` None: point mode, ``cell``
        from point_features (charge rows); otherwise ``cell`` are the plain J-grid rows of the AO matrix ``density``,
        which the ao-charge / neutralized cell modes read."""
        functional, floor = self.grid.functional, self.grid.floor
        half_r, half_g = 0.5 * rho, 0.5 * grad
        e = exc_density(functional, torch.stack((half_r, half_r)).clamp_min(floor), torch.stack((half_g, half_g)))
        energy = (e.to(self.w) * self.w).sum()
        if self.j is None and self.cell is None:
            return energy
        b97_points = self.ml_j is not None or self.j is not None or self.cell_grid is None
        q = self.w * (rho - self.ref_rho) if b97_points else None
        if self.ml_j is not None:
            from torch.func import functional_call
            prepared, clone, features, edges = self.ml_j
            result = functional_call(clone, self.j.inner.parameters(), (rho.float()[None], prepared), dict(
                reference_density=self.ref_rho.float()[None],
                total_electron_count=rho.new_tensor([float(sum(self.row["numbers"]) - int(self.row.get("charge", 0)))]).float(),
                compute_potential=False, create_potential_graph=False,
                precomputed_features=features, precomputed_edge_scalars=edges), strict=False)
            energy = energy + result.energy.sum().to(energy)
        elif self.j is not None:
            energy = energy + self.j.readout.energy(self.x.float(), q.float(), self.owners, self.r.float(),
                                                    self.numbers).to(energy)
        if self.cell is not None and density is None:          # point mode (supports_points)
            qc = q if self.cell_grid is None else self.cw * (cell - self._cell_point_reference())
            energy = energy + self.cell.quadratic(qc, self.cx, self.sigma).to(energy)
        elif self.cell is not None:
            qc = q if self.cell_grid is None else self.cw * (cell - self.cell_ref)
            if self.ao_charge:
                qc = qc - self.cw * ao_charge_correction(self.cell_spec, self.cx, self.cr, self.cw, self.live_overlap,
                                                         density - self.reference, terms=self.ao_terms)
            elif self.u is not None:
                excess = qc.sum() - (self.live_overlap.to(density) * (density - self.reference)).sum().to(qc)
                qc = qc - excess * self.u
            energy = energy + self.cell.quadratic(qc, self.cx, self.sigma).to(energy)
        return energy
