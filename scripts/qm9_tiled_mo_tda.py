"""B97 (+ ML-J / cell-J) TDA kernel of the tiled runtime in the MO point basis (exact reformulation).

scripts/qm9_tiled_fock.TiledTDAKernel forms the AO transition density T = sym(C_o X C_v^T) per vector, contracts it
tile-wise with the AO values (features_pass), applies the per-point B97 Hessian, and contracts back (vjp_pass,
FP64 AO scatter) before projecting C_o^T V C_v.  Here the MOs are tabulated once per geometry on the same grid
(values and gradients, computed in FP64 and stored in FP32):

    rho_X(g)      = sum_ia Phi_o(g,i) X_ia Phi_v(g,a)
    grad rho_X(g) = sum_ia (dPhi_o(g,i) Phi_v(g,a) + Phi_o(g,i) dPhi_v(g,a)) X_ia
    [C_o^T V C_v]_ia = sum_g v_rho(g) Phi_o Phi_v + v_grad(g) . (dPhi_o Phi_v + Phi_o dPhi_v)

which are dense GEMMs over point blocks (the same algebra as scripts/qm9_cs_tda.B97PointResponse, the dense-path
kernel).  The point potentials (B97 Hessian, ML-J Hessian, cell-J response) are those of the tiled kernel.
The cell-J terms that need AO matrices (ao charge mode; a separate J grid without MO tables) use the AO transition
density of the tiled kernel for that part only.  Tables beyond MLES_TDA_B97_MO_GB keep the tiled kernel
(``supported`` False).
"""
from __future__ import annotations

import os

import torch


def mo_point_tables_with_gradient(plan, coefficients, coordinates, positions, *, cache=None):
    """(Phi [P, m], dPhi [3, P, m]) in FP32 from FP64 products of the tile AO values and C [nao, m]."""
    from scripts.qm9_b97_tiled import _ao_dtype, _batch_ao
    c = coefficients.double()
    m = c.shape[1]
    phi_out = coordinates.new_zeros(plan.points, m, dtype=torch.float32)
    dphi_out = coordinates.new_zeros(3, plan.points, m, dtype=torch.float32)
    ao = _ao_dtype(None)
    for index, batch in enumerate(plan.batches):
        phi, dphi, _ = _batch_ao(index, batch, plan.table, coordinates.to(ao), positions.to(ao), cache=cache,
                                 gradient=True)
        local_c = c[batch.ao_index]                                          # [B, n, m]
        value = phi.double() @ local_c                                       # [B, T, m]
        grad = dphi.double() @ local_c[:, None]                              # [B, 3, T, m]
        flat = batch.points.reshape(-1)          # padding rows repeat the tile's first point: identical values
        phi_out[flat] = value.reshape(-1, m).float()
        dphi_out[:, flat] = grad.permute(1, 0, 2, 3).reshape(3, -1, m).float()
    return phi_out, dphi_out


def _rows_block(xf, pv, dpv, po, dpo, m: int, nocc: int):
    """(rho [m, Pb], grad [m, 3, Pb]) FP64 of one occupied-side point block (MOPointTDAKernel.__call__)."""
    po_t = po.mT[None]
    w = (xf @ pv.mT).reshape(m, nocc, -1)                                    # [m, nocc, Pb]
    rho = (po_t * w).sum(1).double()
    grads = []
    for axis in range(3):
        wd = (xf @ dpv[axis].mT).reshape(m, nocc, -1)
        grads.append(((dpo[axis].mT[None] * w).sum(1) + (po_t * wd).sum(1)).double())
    return rho, torch.stack(grads, 1)


def _back_block(vr, vg, po, pv, dpo, dpv, m: int, nocc: int, nvir: int):
    """[C_o^T V C_v] FP64 [m, nocc, nvir] of one occupied-side point block."""
    po_t = po.mT[None]
    left = vr[:, None] * po_t
    for axis in range(3):
        left = left + vg[:, axis, None] * dpo[axis].mT[None]
    term = left.reshape(m * nocc, -1) @ pv
    for axis in range(3):
        term = term + (vg[:, axis, None] * po_t).reshape(m * nocc, -1) @ dpv[axis]
    return term.reshape(m, nocc, nvir).double()


def _potentials(h_rho, h_rho_grad, h_grad_rho, h_grad_grad, rho, grad):
    """B97 point potentials (v_rho [m, P], v_grad [m, 3, P]) of the transition rows."""
    v_rho = h_rho * rho + torch.einsum("gx,dxg->dg", h_rho_grad, grad)
    v_grad = h_grad_rho.mT[None] * rho[:, None, :] + torch.einsum("gxy,dyg->dxg", h_grad_grad, grad)
    return v_rho, v_grad


_COMPILED = {}


def _compiled(name):
    """The block functions above compiled (MLES_TDA_MO_COMPILE=1, default, CUDA): fused point products and
    reductions around the four GEMMs per side (~90 -> ~40 launches per action).  None: eager."""
    if os.environ.get("MLES_TDA_MO_COMPILE", "1") != "1" or not torch.cuda.is_available():
        return None
    if name not in _COMPILED:
        from model.grids.becke import persistent_compile_cache
        import torch.fx.experimental._config as fx_config
        persistent_compile_cache()
        fn = torch.compile({"rows": _rows_block, "back": _back_block, "potentials": _potentials}[name], dynamic=True)
        config = torch._dynamo.config
        limit = int(os.environ.get("MLES_RECOMPILE_LIMIT", "64") or 0)
        names = [n for n in ("recompile_limit", "cache_size_limit")
                 if limit > 0 and hasattr(config, n) and getattr(config, n) < limit]

        def call(*args, fn=fn):
            saved = [(n, getattr(config, n)) for n in names]
            previous = fx_config.use_duck_shape
            for n in names:
                setattr(config, n, limit)
            fx_config.use_duck_shape = False
            try:
                return fn(*args)
            finally:
                for n, v in saved:
                    setattr(config, n, v)
                fx_config.use_duck_shape = previous
        _COMPILED[name] = call
    return _COMPILED[name]


class MOPointTDAKernel:
    """Drop-in for TiledTDAKernel.__call__ (same base kernel for the point potentials)."""

    def __init__(self, base, *, budget_bytes=None):
        self.base = base
        self.cell_ao = base.cell is not None and getattr(base.cell, "error", None) is not None
        if budget_bytes is None:
            budget_bytes = int(float(os.environ.get("MLES_TDA_B97_MO_GB", "8")) * 2**30)
        points = base.plan.points
        nocc, nvir = base.occupied.shape[1], base.virtual.shape[1]
        self.table_bytes = 16 * points * (nocc + nvir)
        self.supported = self.table_bytes <= budget_bytes
        if not self.supported:
            return
        with torch.no_grad():
            self.phi_o, self.dphi_o = mo_point_tables_with_gradient(base.plan, base.occupied, base.x, base.r,
                                                                    cache=base.cache)
            self.phi_v, self.dphi_v = mo_point_tables_with_gradient(base.plan, base.virtual, base.x, base.r,
                                                                    cache=base.cache)
        self.nocc, self.nvir, self.points = nocc, nvir, points
        # ao charge mode in the MO basis (MLES_TDA_CELL_AO_MO, default 1): c(T) = diag(T E) / s and the chain term
        # C_o^T sym(diag(d / s) E) C_v from E C_o, E C_v (E = S_grid - S, formed once) instead of the AO transition
        # density T = C_o X C_v^T [nao, nao] and the AO chain matrix per vector (two n^2 x n_mo FP64 GEMMs each)
        self.ao_mo = None
        if self.cell_ao and os.environ.get("MLES_TDA_CELL_AO_MO", "1") == "1":
            error = base.cell.error.double()
            occ, vir = base.occupied.double(), base.virtual.double()
            self.ao_mo = (occ, vir, error @ occ, error @ vir, base.cell.s_diag.double())

    def _blocks(self, vectors):
        step = max(1024, int(2**28 // (4 * self.nvir * max(1, vectors) * 4)))
        return [slice(s, min(s + step, self.points)) for s in range(0, self.points, step)]

    def _occupied_blocks(self, vectors):
        """Point blocks of the occupied-side contraction: [m, nocc, Pb] temporaries of at most 256 MiB."""
        step = max(1024, int(2**26 // (max(1, vectors) * self.nocc)))
        return [slice(s, min(s + step, self.points)) for s in range(0, self.points, step)]

    @torch.no_grad()
    def __call__(self, amplitude):
        base = self.base
        shape = amplitude.shape
        x = amplitude.reshape(-1, *shape[-2:]).float()
        m = x.shape[0]
        # MLES_TDA_MO_CONTRACT "occ" (default): W = X Phi_v^T [m, nocc, Pb] and its gradient GEMMs, so that every
        # per-point product / reduction runs on occupied-width arrays (nocc << nvir: 165 vs 1373 at a 97-atom TM
        # complex) instead of virtual-width ones; the same four GEMMs per side.  "vir": Y = Phi_o X [m, Pb, nvir].
        occ_side = os.environ.get("MLES_TDA_MO_CONTRACT", "occ") == "occ"
        blocks = self._occupied_blocks(m) if occ_side else self._blocks(m)
        rho = x.new_zeros(m, self.points, dtype=torch.float64)
        grad = x.new_zeros(m, 3, self.points, dtype=torch.float64)
        xf = x.reshape(m * self.nocc, self.nvir)
        rows_fn = _compiled("rows") if occ_side else None
        for b in blocks:
            pv, dpv = self.phi_v[b], self.dphi_v[:, b]
            if rows_fn is not None:
                rho[:, b], grad[:, :, b] = rows_fn(xf, pv, dpv, self.phi_o[b], self.dphi_o[:, b], m, self.nocc)
                continue
            if occ_side:
                po_t, dpo = self.phi_o[b].mT[None], self.dphi_o[:, b]
                w = (xf @ pv.mT).reshape(m, self.nocc, -1)                   # [m, nocc, Pb]
                rho[:, b] = (po_t * w).sum(1).double()
                for axis in range(3):
                    wd = (xf @ dpv[axis].mT).reshape(m, self.nocc, -1)
                    grad[:, axis, b] = ((dpo[axis].mT[None] * w).sum(1) + (po_t * wd).sum(1)).double()
                del w
                continue
            y = torch.matmul(self.phi_o[b][None], x)                         # [m, Pb, nvir]
            rho[:, b] = (y * pv[None]).sum(-1).double()
            for axis in range(3):
                dy = torch.matmul(self.dphi_o[axis, b][None], x)
                grad[:, axis, b] = ((dy * pv[None]).sum(-1) + (y * dpv[axis][None]).sum(-1)).double()
        h = base.response
        potentials = _compiled("potentials")
        if potentials is not None:
            v_rho, v_grad = potentials(h.h_rho, h.h_rho_grad, h.h_grad_rho, h.h_grad_grad, rho, grad)
        else:
            v_rho = h.h_rho * rho + torch.einsum("gx,dxg->dg", h.h_rho_grad, grad)
            v_grad = h.h_grad_rho.mT[None] * rho[:, None, :] + torch.einsum("gxy,dyg->dxg", h.h_grad_grad, grad)
        rows = 2.0 * rho
        if base.j_hessian is not None:
            v_rho = v_rho + base.j_hessian.action(rows.to(base.j_hessian.input)).to(v_rho)
        cell_mo, ao_terms, chain_d = None, None, None
        if base.cell is not None:
            t = dens = None
            c_ao = None
            if self.ao_mo is not None and not (base.cell_grid is not None and base.cell_mo is None):
                occ, vir, e_occ, e_vir, s_diag = self.ao_mo
                x64 = x.double()
                # c(2 sym(T)) = diag((T + T^T) E) / s, T = C_o X C_v^T:
                #   diag((T + T^T) E)_m = sum_a (C_o X)_ma (E C_v)_ma + C_v,ma ((E C_o) X)_ma  (E symmetric)
                c_ao = (((occ[None] @ x64) * e_vir[None]).sum(-1)
                        + ((e_occ[None] @ x64) * vir[None]).sum(-1)) / s_diag
            elif self.cell_ao or (base.cell_grid is not None and base.cell_mo is None):
                xs = x.to(base.work)                                          # AO transition density, J part only
                t = base.occupied[None] @ (xs @ base.virtual.mT[None])
                t = 0.5 * (t + t.mT)
                dens = list(t.unbind(0))
            if base.cell_grid is None:
                cell_rows = rows
            elif base.cell_mo is not None:
                cell_rows = 2.0 * base._mo_rows(x.double()).double()
            else:
                from scripts.qm9_b97_tiled import features_pass
                g = base.cell_grid
                cell_rows = 2.0 * features_pass(g.plan, dens, g.coordinates.detach(), g.positions.detach(),
                                                gradient=False, dtype=g.options.gemm_dtype, cache=g.ao_cache)[0]
            if c_ao is not None:
                cell_weights = base.cell.response_action_c(cell_rows, c_ao)
            else:
                cell_weights = base.cell.response_action(cell_rows, transitions=2.0 * t if self.cell_ao else None)
            cell_weights = cell_weights.to(v_rho)
            if base.cell_grid is None:
                v_rho = v_rho + cell_weights
            elif base.cell_mo is not None:
                cell_mo = base._mo_operator(cell_weights)
            else:
                # (potential_operator returns the stacked [m, n, n] operators of [m, P] potentials: a second stack
                # raised TypeError on the branch where the MO-point B97 tables fit and the J grid's do not)
                op = base.cell_grid.potential_operator(cell_weights)
                ao_terms = (op if torch.is_tensor(op) else torch.stack(list(op))).double()
            if self.cell_ao and c_ao is not None:
                chain_d = base.cell.ao_chain_diagonal(cell_weights)          # d / s [m, nao]
            elif self.cell_ao:
                chain = torch.stack(list(base.cell.ao_chain(cell_weights))).double()
                ao_terms = chain if ao_terms is None else ao_terms + chain
        out = x.new_zeros(m, self.nocc, self.nvir, dtype=torch.float64)
        vr, vg = v_rho.float(), v_grad.float()
        back_fn = _compiled("back") if occ_side else None
        for b in blocks:
            po, pv, dpo, dpv = self.phi_o[b], self.phi_v[b], self.dphi_o[:, b], self.dphi_v[:, b]
            if back_fn is not None:
                out += back_fn(vr[:, b], vg[:, :, b], po, pv, dpo, dpv, m, self.nocc, self.nvir)
                continue
            if occ_side:
                # [C_o^T V C_v] = (v_rho Phi_o + v_grad . dPhi_o)^T Phi_v + sum_x (v_grad,x Phi_o)^T dPhi_v,x
                po_t = po.mT[None]                                           # [1, nocc, Pb]
                left = vr[:, None, b] * po_t
                for axis in range(3):
                    left += vg[:, axis, None, b] * dpo[axis].mT[None]
                term = left.reshape(m * self.nocc, -1) @ pv                 # [m * nocc, nvir]
                del left
                for axis in range(3):
                    term += (vg[:, axis, None, b] * po_t).reshape(m * self.nocc, -1) @ dpv[axis]
                out += term.reshape(m, self.nocc, self.nvir).double()
                del term
                continue
            right = vr[:, b, None] * pv[None]                                # [m, Pb, nvir]
            for axis in range(3):
                right = right + vg[:, axis, b, None] * dpv[axis][None]
            term = torch.matmul(po.mT[None], right)                         # [m, nocc, nvir]
            for axis in range(3):
                term = term + torch.matmul(dpo[axis].mT[None], vg[:, axis, b, None] * pv[None])
            out += term.double()
        if cell_mo is not None:
            out += cell_mo.double()
        if chain_d is not None:
            # C_o^T (-sym(diag(d / s) E)) C_v = -1/2 [(d/s o C_o)^T (E C_v) + (E C_o)^T (d/s o C_v)]
            occ, vir, e_occ, e_vir, _ = self.ao_mo
            ds = chain_d.double()[..., None]
            out -= 0.5 * ((ds * occ[None]).mT @ e_vir[None] + e_occ.mT[None] @ (ds * vir[None]))
        if ao_terms is not None:
            occ, vir = base.occupied.double(), base.virtual.double()
            out += occ.mT[None] @ ao_terms @ vir[None]
        return out.reshape(*shape[:-2], self.nocc, self.nvir).to(amplitude.dtype)


def prefer_mo_point(tiled_kernel, nocc, nvir):
    """True when the MO-point B97 kernel is expected to be faster per vector than the tiled AO kernel.

    MO point basis: 16 P nocc nvir flops per vector (rows, gradients and the back contraction over the B97 points P):
    O(N^3).  Tiled AO kernel: ~16 P a^2 (a = mean AO count of a 128-point tile, constant in N) plus the dense FP64
    transforms T = C_o X C_v^T and C_o^T V C_v (~4 nao^2 nvir).  Relative rates MLES_TDA_B97_FORM_RATES = "mo,tiled,
    fp64" (defaults "2,1,0.1" on GPUs with reduced FP64, "2,1,2" on compute capability 8.0 / 9.0 / 10.0; RTX 5090
    measurements: MO-point ~25-30 TFLOPS, tiled ~16, FP64 GEMMs ~1.6).  The J-grid terms are common to both kernels.
    Measured crossovers: ~150 atoms (1D alkanes, 5090 and H200); 3D water stays MO-point to its memory gate."""
    import os
    plan = tiled_kernel.plan
    points = float(plan.stats.get("points", plan.points))
    width = float(plan.stats.get("local_ao_mean", 0.0))
    device = tiled_kernel.x.device
    full_fp64 = device.type == "cuda" and torch.cuda.get_device_capability(device) in ((8, 0), (9, 0), (10, 0))
    default = "2,1,2" if full_fp64 else "2,1,0.1"
    r_mo, r_tiled, r_64 = (float(v) for v in os.environ.get("MLES_TDA_B97_FORM_RATES", default).split(","))
    nao = tiled_kernel.occupied.shape[0]
    mo = 16.0 * points * nocc * nvir / r_mo
    dense = (4.0 * nao * nao * nvir + 4.0 * nao * nocc * nvir) / (r_64 if tiled_kernel.work == torch.float64 else r_tiled)
    tiled = 16.0 * points * width * width / r_tiled + dense
    return mo <= tiled
