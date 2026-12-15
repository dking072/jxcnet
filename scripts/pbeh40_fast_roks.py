#!/usr/bin/env python3
"""Fast ROKS S1 (Frank et al., J. Chem. Phys. 108, 4060 (1998); CP2K LOW_SPIN_ROKS) for periodic PBEh(40)-rVV10 water.

E_S1 = 2 E[M] - E[T] with one set of spatial orbitals: a doubly occupied core and two singly occupied orbitals a, b;
  triplet T: alpha = core + a + b, beta = core;  mixed M: alpha = core + a, beta = core + b.
Both determinants have the same total density, so the spin-independent terms (kinetic, GTH, Hartree, rVV10, the K0
linear term, ion-ion) enter once at P_tot = 2 P_core + D_a + D_b (scripts/pbeh40_fast_scf.FastPBEh40 machinery).
Spin-resolved per determinant:
  semilocal 0.6 PBE-x + PBE-c (collinear spin PBE, model.xc.pbe_torch.pbe_spin_energy_density) on the learned grid,
  exchange -(a/2) sum_s P_s:K[P_s] = K0 terms + -(a/2) sum_s dP_s:K[dP_s], dP_s = P_s - P0/2, the deformation part on
  the learned exchange points (alpha_eff = 2 a; Y+ = Phi C_s, Y- = Phi L0 / sqrt 2), applied per spin as the occupied-projected
  operator (exact in the blocks the gradient uses).
Orbitals: direct minimization over the non-redundant rotations (core-a, core-b, core-virtual, a-b, a-virtual,
b-virtual) by L-BFGS with an energy line search, preconditioned by the diagonal orbital-energy Hessian.  Forces: analytic at convergence; the orthonormality
multipliers give the Pulay matrix W = 1/2 C (C^T dE/dC) C^T.
"""
from __future__ import annotations

import math

import torch

from scripts.pbeh40_fast_scf import ALPHA, FastPBEh40

WEIGHTS = {"T": -1.0, "M": 2.0}
CHANNELS = (("T", 0), ("T", 1), ("M", 0), ("M", 1))        # (determinant, spin): T alpha, T beta, M alpha, M beta


def _spin_energy(r, g, weights):
    """(e [P], sum_P e w) of 0.6 PBE-x + PBE-c (collinear) at rho [2,P], grad [2,3,P] (FP64)."""
    from model.xc.pbe_torch import _pbe_exchange_density, pbe_spin_energy_density
    saa, sab, sbb = (g[0] * g[0]).sum(0), (g[0] * g[1]).sum(0), (g[1] * g[1]).sum(0)
    e = pbe_spin_energy_density(r[0], r[1], saa, sab, sbb)
    ex = 0.5 * _pbe_exchange_density(2.0 * r[0].clamp_min(0.0), 4.0 * saa) + \
        0.5 * _pbe_exchange_density(2.0 * r[1].clamp_min(0.0), 4.0 * sbb)
    e = e - 0.4 * ex
    return e, (e * weights).sum()


_COMPILED_SPIN = {}


def points_compile_enabled(device):
    """MLES_M2_POINTS_COMPILE (default 1): the semilocal point terms of the M2 runtime (the spin-resolved ROKS terms
    and the closed-shell S0 ones, FastPBEh40) through torch.compile'd functions: the same FP64 operations fused, forward
    and backward (W64, 190k points, RTX 5090: 11.3 -> 1.7 ms per ROKS determinant, 2.6 -> 0.2 ms per S0 call; values
    and derivatives within 1e-15 relative); "0": eager."""
    import os
    return torch.device(device).type == "cuda" and os.environ.get("MLES_M2_POINTS_COMPILE", "1").strip() != "0"


def spin_semilocal_terms(rho, grad, weights):
    """0.6 PBE-x + PBE-c (collinear): e [P] per volume, a [2,P] = dE/drho_s, b [2,3,P] = dE/dgrad rho_s."""
    energy_fn = _spin_energy
    if points_compile_enabled(rho.device):
        if "spin" not in _COMPILED_SPIN:
            _COMPILED_SPIN["spin"] = torch.compile(_spin_energy, dynamic=True)
        energy_fn = _COMPILED_SPIN["spin"]
    with torch.enable_grad():
        r = rho.detach().double().requires_grad_(True)
        g = grad.detach().double().requires_grad_(True)
        e, energy = energy_fn(r, g, weights.double())
        da, db = torch.autograd.grad(energy, (r, g))
    return e.detach(), da.detach(), db.detach()


@torch.no_grad()
def orbital_features(plan, orbitals, coordinates, positions, cache=None):
    """Values [k, P] and gradients [k, 3, P] of a few orbitals [nao, k] on a tiled grid (FP32 tiles, T n k per tile:
    the rank-one open-shell densities need no T n^2 density pass)."""
    from scripts.qm9_b97_tiled import _ao_dtype, _batch_ao, _LazyCast
    table = plan.table
    k = orbitals.shape[1]
    val = coordinates.new_zeros(k, plan.points, dtype=torch.float64)
    grd = coordinates.new_zeros(k, 3, plan.points, dtype=torch.float64)
    ao = _ao_dtype(torch.float32)
    cf = orbitals.to(torch.float32)
    xs, rs = _LazyCast(coordinates, ao), _LazyCast(positions, ao)      # cast once per pass (not per batch)
    for index, batch in enumerate(plan.batches):
        phi, dphi, _ = _batch_ao(index, batch, table, xs, rs, cache=cache, gradient=True)
        cb = cf[batch.ao_index]                                          # [B,n,k]
        y = (phi.to(torch.float32) @ cb).double()                        # [B,T,k]
        dy = (dphi.to(torch.float32) @ cb[:, None]).double()             # [B,3,T,k]
        flat = batch.points.reshape(-1)
        val[:, flat] = y.permute(2, 0, 1).reshape(k, -1)
        grd[:, :, flat] = dy.permute(3, 1, 0, 2).reshape(k, 3, -1)
    return val, grd


@torch.no_grad()
def mesh_centre_force(plan, density, potential, orbitals, orbital_bar, points, extended):
    """AO-centre adjoint [N_ext, 3] on a fixed uniform mesh of E = sum_r potential_r rho_r(P) + E_o(Y), Y = Phi C_o:
    one AO / AO-gradient pass for the density term (scripts.qm9_b97_tiled.vjp_pass geometry, rho_bar = potential)
    and the rank-k orbital term (dE/dY = orbital_bar [P, k]) together."""
    from scripts.qm9_b97_tiled import _ao_dtype, _batch_ao, _local_density
    table = plan.table
    f32 = torch.float32
    a_bar = points.new_zeros(table.natm + 1, 3, dtype=torch.float64)
    ao = _ao_dtype(f32)
    c32 = orbitals.to(f32)
    points_ao, extended_ao = points.to(ao), extended.to(ao)            # cast once (not per batch)
    for index, batch in enumerate(plan.batches):
        phi, dphi, _ = _batch_ao(index, batch, table, points_ao, extended_ao, gradient=True)
        phi, dphi = phi.to(f32), dphi.to(f32)
        m = batch.weight.to(f32)
        a = (potential[batch.points] * batch.weight).to(f32)                  # [B,T]
        block = _local_density([density], batch)[0].to(f32)                   # [B,n,n]
        f = 2.0 * a[..., None] * (phi @ block)                                # dE/dphi from the density [B,T,n]
        go = (orbital_bar[batch.points].to(f32) * m[..., None])               # [B,T,k]
        f = f + go @ c32[batch.ao_index].mT                                   # + dE/dY C_o^T
        centre = (f[:, None] * dphi).sum(2).double()                          # [B,3,n]
        a_bar.index_add_(0, batch.ao_atom.reshape(-1), -centre.permute(0, 2, 1).reshape(-1, 3))
    return a_bar[:table.natm]


@torch.no_grad()
def mesh_force_pass(plan, density, potential, points, extended, orbitals=None, orbital_bar=None, want_rho=False,
                    cache=None):
    """mesh_centre_force (and, with ``want_rho``, the mesh density rho_r(P) [P] of the same pass: x = Phi B is
    formed for the force anyway) with fewer kernels per batch: the density blocks from one pre-symmetrized FP32 copy
    (scripts.qm9_b97_tiled._symmetric_work: bit for bit the blocks _local_density casts), dE/dphi = x (2 v w) in one
    product, the rank-k orbital term as k fused multiply-adds (not a K = k GEMM: 0.14 ms per W64 batch), and the
    AO-centre reduction in one Triton kernel (scripts/mesh_force_triton.py: no [B, 3, T, n] product, FP64
    accumulation).  The same quantities, another FP32 rounding order.  With the fused AO kernels (MLES_AO_FUSED) and
    the mesh's value cache (``cache``): the values come from the cache and the AO gradients are contracted with
    dE/dphi inside their compiled kernel (scripts.qm9_b97_tiled.ao_gradient_dot: no [B, 3, T, n] gradient table).
    Returns (a_bar [N_ext, 3], rho or None)."""
    from scripts.mesh_force_triton import centre_reduce
    from scripts.qm9_b97_tiled import _ao_dtype, _ao_fused, _batch_ao, _gather_blocks, _symmetric_work, ao_gradient_dot
    table = plan.table
    f32 = torch.float32
    a_bar = points.new_zeros(table.natm + 1, 3, dtype=torch.float64)
    rho = points.new_zeros(plan.points, dtype=torch.float64) if want_rho else None
    ao = _ao_dtype(f32)
    points_ao, extended_ao = points.to(ao), extended.to(ao)
    sym = _symmetric_work([density], f32)
    c32 = None if orbitals is None else orbitals.to(f32)
    pot2 = 2.0 * potential
    dot = _ao_fused() and cache is not None
    for index, batch in enumerate(plan.batches):
        if dot:
            phi = _batch_ao(index, batch, table, points_ao, extended_ao, cache=cache, gradient=False)[0].to(f32)
            dphi = None
        else:
            phi, dphi, _ = _batch_ao(index, batch, table, points_ao, extended_ao, gradient=True)
            phi, dphi = phi.to(f32), dphi.to(f32)
        x = phi @ _gather_blocks(sym, batch)[0]                                # [B,T,n]
        if want_rho:
            # padding rows duplicate the tile's first point: identical values, benign duplicate writes
            rho[batch.points.reshape(-1)] = (x * phi).sum(-1).double().reshape(-1)
        f = x * (pot2[batch.points] * batch.weight).to(f32)[..., None]        # dE/dphi from the density [B,T,n]
        del x
        if c32 is not None:
            go = orbital_bar[batch.points].to(f32) * batch.weight.to(f32)[..., None]     # [B,T,k]
            cb = c32[batch.ao_index]                                                     # [B,n,k]
            for j in range(cb.shape[-1]):                                                # + dE/dY C_o^T
                f.addcmul_(go[..., j:j + 1], cb[:, None, :, j])
        if dot:
            centre = -ao_gradient_dot(batch, table, points_ao, extended_ao, f).permute(0, 2, 1)       # [B,n,3]
        else:
            centre = centre_reduce(f.contiguous(), dphi.contiguous())
        a_bar.index_add_(0, batch.ao_atom.reshape(-1), centre.reshape(-1, 3))
    return a_bar[:table.natm], rho


# spin densities [T alpha, T beta, M alpha, M beta] = P_core + BETA_SPIN a a^T + GAMMA_SPIN b b^T
BETA_SPIN = (1.0, 0.0, 1.0, 0.0)
GAMMA_SPIN = (1.0, 0.0, 0.0, 1.0)


@torch.no_grad()
def roks_semilocal_geometry(plan, core_density, opn, rho_bar, grad_bar, coordinates, positions):
    """Grid-point and AO-centre adjoints of the four ROKS spin densities (scripts.qm9_b97_tiled.vjp_pass with
    want_geometry, want_density=False) from their decomposition P_s = P_core + beta_s a a^T + gamma_s b b^T: one
    T n^2 core GEMM set per tile instead of four.  rho_bar [4,P], grad_bar [4,3,P]."""
    from scripts.qm9_b97_tiled import _PAIR_INDEX, _ao_dtype, _batch_ao, _local_density
    table = plan.table
    natm = table.natm
    f32 = torch.float32
    c_bar = coordinates.new_zeros(plan.points, 3, dtype=torch.float64)
    a_bar = coordinates.new_zeros(natm + 1, 3, dtype=torch.float64)
    ao = _ao_dtype(f32)
    beta = torch.tensor(BETA_SPIN, dtype=f32, device=coordinates.device)
    gamma = torch.tensor(GAMMA_SPIN, dtype=f32, device=coordinates.device)
    o32 = opn.to(f32)
    coordinates_ao, positions_ao = coordinates.to(ao), positions.to(ao)    # cast once (not per batch)
    for index, batch in enumerate(plan.batches):
        phi, dphi, hphi = _batch_ao(index, batch, table, coordinates_ao, positions_ao, hessian=True, gradient=True)
        phi, dphi, hphi = phi.to(f32), dphi.to(f32), hphi.to(f32)
        m = batch.weight.to(f32)
        a = (rho_bar[:, batch.points] * batch.weight).to(f32)                         # [4,B,T]
        b = (grad_bar[:, :, batch.points] * batch.weight).to(f32)                     # [4,3,B,T]
        block = _local_density([core_density], batch)[0].to(f32)                       # [B,n,n]
        u = o32[batch.ao_index]                                                        # [B,n,2]
        xc = phi @ block                                                               # [B,T,n]
        yc = dphi @ block[:, None]                                                     # [B,3,T,n]
        po = phi @ u                                                                   # [B,T,2]
        do = dphi @ u[:, None]                                                         # [B,3,T,2]
        s_a = a.sum(0)                                                                 # [B,T]
        s_b = torch.einsum("dxbt->bxt", b)                                             # [B,3,T]
        wa = torch.stack([torch.einsum("d,dbt->bt", beta, a), torch.einsum("d,dbt->bt", gamma, a)], -1)   # [B,T,2]
        wb = torch.stack([torch.einsum("d,dxbt->bxt", beta, b), torch.einsum("d,dxbt->bxt", gamma, b)], -1)  # [B,3,T,2]
        # f = 2 sum_d a_d x_d + 2 sum_d sum_x b_dx y_dx   (x_d = phi P_d, y_dx = dphi_x P_d)
        f = 2.0 * (s_a[..., None] * xc + (wa * po) @ u.mT)
        f = f + 2.0 * ((s_b[..., None] * yc).sum(1) + ((wb * do).sum(1)) @ u.mT)
        gs = 2.0 * (s_b[..., None] * xc[:, None] + (wb * po[:, None]) @ u[:, None].mT)   # [B,3,T,n]
        local = f[:, None] * dphi                                                       # [B,3,T,n]
        for y_axis in range(3):
            local[:, y_axis] += sum(gs[:, x_axis] * hphi[:, _PAIR_INDEX[(x_axis, y_axis)]] for x_axis in range(3))
        point = local.sum(-1).double()
        c_bar.index_add_(0, batch.points.reshape(-1), point.permute(0, 2, 1).reshape(-1, 3))
        centre = local.sum(2).double()
        a_bar.index_add_(0, batch.ao_atom.reshape(-1), -centre.permute(0, 2, 1).reshape(-1, 3))
    return c_bar, a_bar[:natm]


class SpinSemilocalFixedP(torch.autograd.Function):
    """sum_det w_det E_sl(P_a^det, P_b^det) at fixed densities [2*n_det, nao, nao], differentiable in the grid."""

    @staticmethod
    def forward(ctx, coordinates, weights, extended, densities, det_weights, plan, cache):
        from scripts.qm9_b97_tiled import features_pass
        rho, grad = features_pass(plan, densities, coordinates.detach(), extended.detach(), gradient=True,
                                  dtype=torch.float32, cache=cache)
        w = weights.detach().double()
        es, a_all, b_all = [], [], []
        for k, dw in enumerate(det_weights):
            e, a, b = spin_semilocal_terms(rho[2 * k:2 * k + 2], grad[2 * k:2 * k + 2], w)
            es.append(dw * e)
            a_all.append(dw * a)
            b_all.append(dw * b)
        e_w = sum(es)
        ctx.save_for_backward(coordinates, extended, densities, e_w, torch.cat(a_all), torch.cat(b_all))
        ctx.plan = plan
        return (e_w * w).sum()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, bar):
        from scripts.qm9_b97_tiled import vjp_pass
        coordinates, extended, densities, e_w, a, b = ctx.saved_tensors
        _, c_bar, a_bar = vjp_pass(ctx.plan, densities, coordinates.detach(), extended.detach(), a, b,
                                   want_density=False, want_geometry=True, dtype=torch.float32)
        bar = float(bar)
        return (bar * c_bar).to(coordinates.dtype), (bar * e_w).to(coordinates.dtype), \
            (bar * a_bar).to(extended.dtype), None, None, None, None


class SpinSemilocalROKS(torch.autograd.Function):
    """SpinSemilocalFixedP for the ROKS determinants from the core density and the open orbitals [nao, 2]: the
    rank-one parts by orbital values, one core density / core GEMM set per tile (forward and geometry adjoint)."""

    @staticmethod
    def forward(ctx, coordinates, weights, extended, core_density, opn, det_weights, plan, cache):
        from scripts.qm9_b97_tiled import features_pass
        rho_c, grad_c = features_pass(plan, core_density[None], coordinates.detach(), extended.detach(),
                                      gradient=True, dtype=torch.float32, cache=cache)
        y, dy = orbital_features(plan, opn, coordinates.detach(), extended.detach(), cache=cache)
        ro, go = y * y, 2.0 * y[:, None] * dy
        beta = torch.tensor(BETA_SPIN, dtype=ro.dtype, device=ro.device)
        gamma = torch.tensor(GAMMA_SPIN, dtype=ro.dtype, device=ro.device)
        rho = rho_c + beta[:, None] * ro[0] + gamma[:, None] * ro[1]                     # [4,P]
        grad = grad_c + beta[:, None, None] * go[0] + gamma[:, None, None] * go[1]       # [4,3,P]
        w = weights.detach().double()
        es, a_all, b_all = [], [], []
        for k, dw in enumerate(det_weights):
            e, a, b = spin_semilocal_terms(rho[2 * k:2 * k + 2], grad[2 * k:2 * k + 2], w)
            es.append(dw * e)
            a_all.append(dw * a)
            b_all.append(dw * b)
        e_w = sum(es)
        ctx.save_for_backward(coordinates, extended, core_density, opn, e_w, torch.cat(a_all), torch.cat(b_all))
        ctx.plan = plan
        return (e_w * w).sum()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, bar):
        coordinates, extended, core_density, opn, e_w, a, b = ctx.saved_tensors
        c_bar, a_bar = roks_semilocal_geometry(ctx.plan, core_density, opn, a, b, coordinates.detach(),
                                               extended.detach())
        bar = float(bar)
        return (bar * c_bar).to(coordinates.dtype), (bar * e_w).to(coordinates.dtype), \
            (bar * a_bar).to(extended.dtype), None, None, None, None, None


def _antisym_dot(a, b, no):
    """Full-matrix dot product of two antisymmetric rotations from their occupied-row blocks [no, nmo] (the virtual
    rows hold minus the transposed occupied-virtual block)."""
    a, b = a.double(), b.double()
    return float((a * b).sum() + (a[:, no:] * b[:, no:]).sum())


def _antisym_full(block, nmo):
    """The [nmo, nmo] antisymmetric rotation of an occupied-row block."""
    no = block.shape[0]
    out = block.new_zeros(nmo, nmo)
    out[:no] = block
    out[no:, :no] = -block[:, no:].mT
    return out


def predict_orbitals(c, s, q, nc, eigh=torch.linalg.eigh):
    """ROKSMixin.predict's linear algebra for any device (the MD driver runs it on the host, overlapping the GPU
    setup): c Loewdin-orthonormalized in S; with the extrapolated class projectors q [3, nao, nao] (None: none) the
    core (nc columns), a and b are projected onto them and S-orthonormalized in that order, the virtuals on the
    complement.  ``eigh``: the eigensolver (scripts.pbeh40_fast_md: the host's for GPU operands, --host-predict 3)."""
    def loewdin(x):
        lam, u = eigh(x.mT @ s @ x)
        return x @ (u / lam.sqrt()) @ u.mT

    c = loewdin(c)
    if q is None:
        return c
    blocks = []
    for k, (lo, hi) in enumerate(((0, nc), (nc, nc + 1), (nc + 1, nc + 2), (nc + 2, c.shape[1]))):
        x = q[k] @ (s @ c[:, lo:hi]) if k < 3 else c[:, lo:hi]
        for o in blocks:                                  # S-orthogonal to the classes already built
            x = x - o @ (o.mT @ (s @ x))
        blocks.append(loewdin(x))
    return torch.cat(blocks, 1)


class ROKSMixin:
    """Determinants, MD start orbitals, orbital optimizer and Pulay matrix of ROKS S1, shared by the fast runtime
    and the exact-component reference (scripts/pbeh40_exact_roks.py).  Needs nocc, dev, timer, g (dict with the
    overlap "s") and roks_fock(c, rvv10_fresh) -> (E_S1, terms, parts), terms as in terms_from_focks."""

    # ---------------------------------------------------------------- determinants
    def determinants(self, c):
        """{det: (C_alpha, C_beta)} occupied orbitals per spin from the full orbital set c [nao, nmo]."""
        nc = self.nocc - 1
        core, a, b = c[:, :nc], c[:, nc:nc + 1], c[:, nc + 1:nc + 2]
        return {"T": (torch.cat([core, a, b], 1), core), "M": (torch.cat([core, a], 1), torch.cat([core, b], 1))}

    def occupations(self, nmo):
        """{det: (n_alpha, n_beta)} occupation vectors over the orbital set."""
        nc = self.nocc - 1
        out = {}
        for det, (alpha, beta) in {"T": ([0, 1, 2], [0]), "M": ([0, 1], [0, 2])}.items():
            occ = []
            for idx in (alpha, beta):
                n = torch.zeros(nmo, dtype=torch.float64, device=self.dev)
                if 0 in idx:
                    n[:nc] = 1.0
                if 1 in idx:
                    n[nc] = 1.0
                if 2 in idx:
                    n[nc + 1] = 1.0
                occ.append(n)
            out[det] = tuple(occ)
        return out

    # ---------------------------------------------------------------- MD start orbitals
    def projectors(self, c):
        """[3, nao, nao] class projectors (core, a, b) of converged orbitals: the gauge-free MD history."""
        nc = self.nocc - 1
        core, a, b = c[:, :nc], c[:, nc:nc + 1], c[:, nc + 1:nc + 2]
        return torch.stack([core @ core.mT, a @ a.mT, b @ b.mT])

    def predict(self, c, history=(), coefficients=None):
        """Start orbitals at the current geometry (overlap g["s"]) from the previous orbitals c [nao, nmo]: with a
        projector history (newest first) and predictor coefficients (Kolafa ASPC), c's core, a and b are projected
        onto the extrapolated class projectors and S-orthonormalized in that order, the virtuals on the complement;
        otherwise c is Loewdin-orthonormalized (predict_orbitals)."""
        q = sum(b * h for b, h in zip(coefficients, history)) if coefficients is not None and history else None
        return predict_orbitals(c, self.g["s"], q, self.nocc - 1)

    # ---------------------------------------------------------------- orbital optimization
    def _rotation_mask(self, nmo):
        nc = self.nocc - 1
        mask = torch.zeros(nmo, nmo, dtype=torch.float64, device=self.dev)
        mask[:nc, nc:] = 1.0                    # core-a, core-b, core-virtual
        mask[nc, nc + 1:] = 1.0                 # a-b, a-virtual
        mask[nc + 1, nc + 2:] = 1.0             # b-virtual
        return mask + mask.mT

    def terms_from_focks(self, focks):
        """Gradient terms from per-channel Fock matrices {det: (F_alpha, F_beta)} (exact reference)."""
        f = [focks[d][s] for d, s in CHANNELS]
        return dict(focks=f, average=0.5 * sum(WEIGHTS[d] * fk for (d, _), fk in zip(CHANNELS, f)))

    def _action_diag(self, c, terms):
        """dE/dC = 2 [G_c C_core, G_a a, G_b b] (G_c = sum_(det,s) w F_s, G_a = w_T F_Ta + w_M F_Ma,
        G_b = w_T F_Ta + w_M F_Mb) and the channel diagonals diag(C^T F_s C) [4, nmo] (CHANNELS order) for orbitals c
        that may differ from the evaluation orbitals by rotations within the core and within the virtuals.  terms:
        "focks" the four channel operators; optional "exchange" = (core frame L, X_c = G_c^x L, [G_a^x a, G_b^x b]),
        weighted actions of a term without an operator (the fast runtime's deformation exchange; its occupied
        diagonal from the actions, zero on the unoccupied orbitals of a channel)."""
        nc = self.nocc - 1
        f = terms["focks"]
        wt, wm = WEIGHTS["T"], WEIGHTS["M"]
        core, opn = c[:, :nc], c[:, nc:nc + 2]
        g_c = sum(WEIGHTS[d] * fk for (d, _), fk in zip(CHANNELS, f))
        action = torch.cat([g_c @ core, (wt * f[0] + wm * f[2]) @ opn[:, :1], (wt * f[0] + wm * f[3]) @ opn[:, 1:]], 1)
        c32 = c.float()                                                 # preconditioner only: FP32
        diag = torch.stack([(c32 * (fk.float() @ c32)).sum(0) for fk in f]).double()
        if terms.get("exchange") is not None:
            frame, x_c, x_o = terms["exchange"]
            x_c = x_c @ (frame.mT @ self.g["s"] @ core)                # X_c U for core = frame U
            action = action + torch.cat([x_c, x_o], 1)
            diag[:, :nc] += 0.5 * (core * x_c).sum(0)                   # summed over two spins
            x_a, x_b = (opn * x_o).sum(0)                               # weights summing to one
            diag[0, nc] += x_a; diag[2, nc] += x_a                      # a: T alpha, M alpha
            diag[0, nc + 1] += x_b; diag[3, nc + 1] += x_b              # b: T alpha, M beta
        return action, diag

    def _gmo(self, c, action):
        """C^T dE/dC [nmo, nmo] (occupied columns core, a, b)."""
        nmo = c.shape[1]
        gmo = torch.zeros(nmo, nmo, dtype=torch.float64, device=self.dev)
        gmo[:, :self.nocc + 1] = 2.0 * (c.mT @ action)
        return gmo

    def _gradient(self, c, terms, occ, mask):
        """dE/dK for C -> C exp(K) on the non-redundant pairs (antisymmetric) and the diagonal orbital-energy Hessian
        d2E/dK_pq^2 = 2 sum_det w sum_s (n_p - n_q)(F_qq - F_pp) (per spin: the core-a pair only rotates in beta)."""
        action, diag = self._action_diag(c, terms)
        gmo = self._gmo(c, action)
        hdiag = torch.zeros_like(gmo)
        for k, (d, s) in enumerate(CHANNELS):
            n, e = occ[d][s], diag[k]
            hdiag += WEIGHTS[d] * 2.0 * (n[:, None] - n[None, :]) * (e[None, :] - e[:, None])
        return (gmo - gmo.mT) * mask, hdiag

    def _canonicalize(self, c, terms):
        """Rotate the core and the virtual orbitals among themselves to diagonalize their blocks of the determinant-
        and-spin averaged Fock (accurate diagonal preconditioning); the energy and the AO Fock matrices are
        invariant, so no re-evaluation is needed."""
        nc = self.nocc - 1
        avg = terms["average"]
        out = c.clone()
        rotations = []
        for lo, hi in ((0, nc), (nc + 2, c.shape[1])):
            block = c[:, lo:hi]
            fb = block.mT @ avg @ block
            _, u = torch.linalg.eigh(0.5 * (fb + fb.mT))
            out[:, lo:hi] = block @ u
            rotations.append((lo, hi, u))
        return out, rotations

    @staticmethod
    def _rotate_pairs(pairs, rotations):
        """Carry L-BFGS pairs into the frame rotated within the core and the virtual blocks: s -> U^T s U.  Pairs are
        stored as the occupied-row block x[:nocc + 1] (core, a, b rows) of the antisymmetric rotation, in FP32: the
        virtual rows follow by antisymmetry and only the core rows rotate on the left (the pairs only shape the
        quasi-Newton metric)."""
        out = []
        for pair in pairs:
            moved = []
            for x in pair:
                x = x.float().clone()
                for lo, hi, u in rotations:
                    u = u.float()
                    if hi <= x.shape[0]:
                        x[lo:hi] = u.mT @ x[lo:hi]
                    x[:, lo:hi] = x[:, lo:hi] @ u
                moved.append(x)
            out.append(tuple(moved))
        return out

    @staticmethod
    def _rotate(c, block):
        """c exp(K) for the antisymmetric K [nmo, nmo] whose occupied rows are ``block`` [no, nmo] and whose
        virtual-virtual block is zero (every rotation of the optimizer): with the thin QR B^T = Q R of the
        occupied-virtual block B, K = V k V^T on V = diag(I_no, Q) with the 2 no x 2 no antisymmetric
        k = [[A, R^T], [-R, 0]] (A = block[:, :no]), so exp(K) = I + V (exp(k) - I) V^T exactly (K vanishes on the
        complement of V): FP64 throughout (an exact exp(K), orthogonal to FP64 rounding) at ~3.5 instead of ~32 FP64
        GFLOP for 1472 orbitals (FP32 exp of the full K, two FP64 Newton-Schulz polar steps and c @ U: 23 -> 3 ms on the
        RTX 5090)."""
        no = block.shape[0]
        b = block[:, no:]
        q, r = torch.linalg.qr(b.mT)                                    # [nv, no], [no, no]
        k = block.new_zeros(2 * no, 2 * no)
        k[:no, :no] = block[:, :no]
        k[:no, no:] = r.mT
        k[no:, :no] = -r
        e = torch.linalg.matrix_exp(k)
        e.diagonal().sub_(1.0)
        d = torch.cat([c[:, :no], c[:, no:] @ q], 1) @ e                # (c V)(exp(k) - I) [nao, 2 no]
        out = c.clone()
        out[:, :no] += d[:, :no]
        out[:, no:] += d[:, no:] @ q.mT
        return out

    @staticmethod
    def _rotation(k):
        """exp(K) for antisymmetric K: FP32 matrix exponential plus two FP64 Newton-Schulz polar steps (orthogonal to
        ~1e-15; 40 -> 16 ms for 1472 orbitals on the 5090)."""
        u = torch.matrix_exp(k.float()).double()
        eye = torch.eye(u.shape[0], dtype=u.dtype, device=u.device)
        for _ in range(2):
            u = u @ (1.5 * eye - 0.5 * (u.mT @ u))
        return u

    def roks(self, c, *, max_iter=80, tol=1e-4, method="lbfgs", diis_space=10, memory=12, max_rotation=0.2,
             hessian_floor=0.3, noise=2e-6, lagged_rvv10=True, verbose=False, pairs=None):
        """Minimize E_S1 over the non-redundant orbital rotations from the orthonormal set c [nao, nmo] (S0 orbitals
        with a = HOMO, b = LUMO, or the previous MD step).  Preconditioner: the diagonal orbital-energy Hessian, |h|
        floored at ``hessian_floor``.  "lbfgs": L-BFGS steps C -> C exp(t D) in the frame of the current orbitals with
        Armijo backtracking on E_S1 (stable along the soft hole-localization modes; the lagged-rVV10 energy is
        linearized, so energy and gradient are consistent); "diis": DIIS of the preconditioned steps in the frame of
        the start orbitals."""
        nmo = c.shape[1]
        occ = self.occupations(nmo)
        mask = self._rotation_mask(nmo)
        self.g.pop("rvv10", None)
        energy, terms, parts = self.roks_fock(c, rvv10_fresh=True)
        with self.timer("roks_canonicalize"):
            c, rotations = self._canonicalize(c, terms)
        grad, hdiag = self._gradient(c, terms, occ, mask)
        evaluations, history = 1, []
        # L-BFGS (s, y); pairs from the previous MD step (returned as "pairs") seed the metric
        pairs = self._rotate_pairs(pairs, rotations) if pairs else []
        xs, rs = [], []                              # DIIS (parameters, preconditioned residuals)
        c0, kappa = c, torch.zeros_like(grad)
        for it in range(max_iter):
            err = float(grad.abs().max())
            history.append(dict(iteration=it, energy=energy, gradient=err, evaluations=evaluations))
            if verbose:
                nc = self.nocc - 1
                blocks = dict(ca=grad[:nc, nc], cb=grad[:nc, nc + 1], cv=grad[:nc, nc + 2:], ab=grad[nc, nc + 1:nc + 2],
                              av=grad[nc, nc + 2:], bv=grad[nc + 1, nc + 2:])
                norms = " ".join(f"{k}={float(v.abs().max()):.1e}" for k, v in blocks.items())
                print(f"roks-{method} {it:3d} E {energy:.10f} |g| {err:.2e} evals {evaluations} {norms}", flush=True)
            if err < tol:
                break
            denom = hdiag.abs().clamp_min(hessian_floor)
            if method == "diis":
                step = -(grad / denom) * mask
                xs.append(kappa + step)
                rs.append(step)
                if len(xs) > diis_space:
                    xs.pop(0); rs.pop(0)
                n = len(rs)
                b = torch.zeros(n + 1, n + 1, dtype=torch.float64, device=self.dev)
                for i in range(n):
                    for j in range(i + 1):
                        b[i, j] = b[j, i] = (rs[i] * rs[j]).sum()
                b[n, :n] = b[:n, n] = -1.0
                rhs = torch.zeros(n + 1, dtype=torch.float64, device=self.dev); rhs[n] = -1.0
                b[:n, :n] /= b[:n, :n].diagonal().abs().max().clamp_min(1e-300)
                coef = torch.linalg.lstsq(b.cpu(), rhs.cpu()).solution[:n].to(self.dev)
                kappa = sum(cf * x for cf, x in zip(coef, xs))
                kappa = 0.5 * (kappa - kappa.mT)
                c = self._rotate(c0, kappa[:self.nocc + 1])
                energy, terms, parts = self.roks_fock(c, rvv10_fresh=not lagged_rvv10)
                evaluations += 1
                grad, hdiag = self._gradient(c, terms, occ, mask)
                continue
            # two-loop recursion with H0 = diag(1 / denom) on the occupied-row blocks of the antisymmetric matrices
            # (rows core, a, b: every non-redundant rotation; the virtual rows are minus the transposed occupied-virtual
            # block, so a full dot product is the block's plus its virtual columns'), the pairs in FP32
            no = self.nocc + 1
            q, coefs = grad[:no].clone(), []
            for s_i, y_i in reversed(pairs):
                rho = 1.0 / _antisym_dot(y_i, s_i, no)
                a_i = rho * _antisym_dot(s_i, q, no)
                coefs.append((a_i, rho, s_i, y_i))
                q = q - a_i * y_i.double()
            z = (q / denom[:no]) * mask[:no]
            for a_i, rho, s_i, y_i in reversed(coefs):
                z = z + (a_i - rho * _antisym_dot(y_i, z, no)) * s_i.double()
            d = -z * mask[:no]
            d[:, :no] = 0.5 * (d[:, :no] - d[:, :no].mT)
            gb = grad[:no]
            slope = 0.5 * _antisym_dot(gb, d, no)            # each pair appears twice in an antisymmetric matrix
            if slope >= 0:                                  # not a descent direction: restart from the preconditioner
                pairs.clear()
                d = -(gb / denom[:no]) * mask[:no]
                slope = 0.5 * _antisym_dot(gb, d, no)
            big = float(d.abs().max())
            if big > max_rotation:
                d = d * (max_rotation / big)
                slope *= max_rotation / big
            t = 1.0
            for ls in range(6):
                c_try = self._rotate(c, t * d)
                e_try, f_try, p_try = self.roks_fock(c_try, rvv10_fresh=not lagged_rvv10)
                evaluations += 1
                if e_try <= energy + 1e-4 * t * slope + noise or ls == 5:
                    break
                t *= 0.5
            g_try, h_try = self._gradient(c_try, f_try, occ, mask)
            s_k, y_k = (t * d).float(), (g_try[:no] - gb).float()
            if _antisym_dot(s_k, y_k, no) > 1e-10:
                pairs.append((s_k, y_k))
                if len(pairs) > memory:
                    pairs.pop(0)
            c, energy, terms, parts, grad, hdiag = c_try, e_try, f_try, p_try, g_try, h_try
        if lagged_rvv10:            # exact rVV10 at the converged total density (energy, mesh potential for forces)
            with self.timer("rvv10_final"):
                g = self.g
                e_vdw, v_vdw = self.rvv10_terms(g["p_mesh"], g["rho_mesh"])
                self._rvv10_last = (e_vdw, v_vdw, g["rho_mesh"].clone())
                energy += e_vdw - parts["rvv10"]
                parts["rvv10"] = e_vdw
                g["v_tot"] = g["v_h"] + g["v_loc1"] + v_vdw
        self._roks_state = dict(c=c, terms=terms, occ=occ)
        return dict(energy=energy, parts=parts, converged=err < tol, iterations=evaluations, history=history, c=c,
                    pairs=pairs,
                    gradient=err)

    def energy_weighted_density(self, c, terms):
        """Pulay matrix W = 1/2 C (C^T dE/dC) C^T (symmetrized)."""
        gmo = self._gmo(c, self._action_diag(c, terms)[0])
        return c @ (0.25 * (gmo + gmo.mT)) @ c.mT


class FastPBEh40ROKS(ROKSMixin, FastPBEh40):
    """ROKS S1 on top of the fast PBEh(40)-rVV10 runtime (same grids, mesh, K0 and exchange chart)."""

    def __init__(self, record, **kw):
        super().__init__(record, **kw)
        from scripts.periodic_point_exchange import exchange_options
        o = self.options
        self.options_spin = exchange_options(alpha=2.0 * ALPHA, rc_bohr=o["rc"], width=o["width"],
                                             pair_cutoff=o["cutoff"], taper=o["taper"],
                                             reference_threshold=o["reference_threshold"],
                                             tf32_action=False, plus_threshold=o["plus_threshold"])
        self.options_spin["open_open"] = 0.0      # open-open exchange on the mesh at full range (_open_exchange)
        # FP32 (not TF32) actions: E_S1 = 2 E_M - E_T amplifies the action noise, and TF32 put the S1 gradient
        # floor above 3e-5 for +4% cost

    # ---------------------------------------------------------------- open-open exchange (mesh)
    def _exchange_kernel(self):
        """Truncated-Coulomb kernel (R_c) on the rfft grid of the electrostatics mesh (cached per mesh)."""
        key = tuple(self.mesh.mesh)
        if getattr(self, "_xk", None) is None or self._xk[0] != key:
            from scripts.periodic_truncated_exx import truncated_kernel_rfft
            k = truncated_kernel_rfft(self.mesh.cell.cpu().numpy(), key, self.options["rc"])
            self._xk = (key, torch.as_tensor(k, dtype=torch.float32, device=self.dev))
        return self._xk[1]

    def _open_exchange(self, opn, extended):
        """Exact truncated-Coulomb exchange of the open-open pairs on the 161^3 mesh (the 8-bohr point-pair cutoff
        loses half of the diffuse electron's self-exchange): the channel energies [Ta, Tb, Ma, Mb] =
        -(a/2) [(aa|aa) + (bb|bb) + 2 (ab|ba), 0, (aa|aa), (bb|bb)] and the mesh fields -a dV [a v_aa - b v_ab,
        b v_bb - a v_ab] whose AO adjoint is the open actions (differentiable in ``extended``)."""
        from scripts.periodic_point_exchange import point_tables
        g, m = self.g, self.mesh
        y = point_tables(m.points, extended, m.plan, opn, cache=g["m_cache"])
        a, b = y[:, 0], y[:, 1]
        kx, shape = self._exchange_kernel(), tuple(m.mesh)
        conv = lambda r: torch.fft.irfftn(kx * torch.fft.rfftn(r.reshape(shape)), s=shape).reshape(-1)  # noqa: E731
        v_aa, v_bb, v_ab = conv(a * a), conv(b * b), conv(a * b)
        aa, bb, ab = (m.dv * (x * v).sum().double() for x, v in ((a * a, v_aa), (b * b, v_bb), (a * b, v_ab)))
        h = -0.5 * ALPHA
        energies = torch.stack([h * (aa + bb + 2.0 * ab), torch.zeros_like(aa), h * aa, h * bb])
        fields = (-ALPHA * m.dv) * torch.stack([a * v_aa - b * v_ab, b * v_bb - a * v_ab], 1)
        return energies, fields

    # ---------------------------------------------------------------- energy and Fock matrices
    @torch.no_grad()
    def _core_localizer(self):
        """Pivot-keeping localized factor of the ROKS core orbitals (nocc - 1 columns; scripts.periodic_point_exchange.
        LocalizedFactor), separate from the closed-shell one."""
        from scripts.periodic_point_exchange import LocalizedFactor
        if getattr(self, "_roks_localizer", None) is None:
            self._roks_localizer = LocalizedFactor()
        return self._roks_localizer

    def _roks_table_threshold(self, localized):
        return self.options_spin["plus_threshold"] if self.screen_tables and localized else 0.0

    def roks_fock(self, c, rvv10_fresh=True):
        """E_S1 and the gradient terms (ROKSMixin.terms_from_focks layout): full spin-independent and semilocal channel
        operators; the deformation exchange only through the weighted actions on the core and the open orbitals
        (scripts.periodic_point_exchange.point_exchange_roks: one core sweep instead of four channel sweeps)."""
        from scripts.periodic_point_exchange import (cholesky_orbitals, occupied_operator, point_exchange_roks,
                                                     point_table_adjoint, point_tables)
        from scripts.qm9_b97_tiled import features_pass, vjp_pass
        g, t = self.g, self.timer
        nc = self.nocc - 1
        core, opn = c[:, :nc], c[:, nc:nc + 2]
        p_tot = 2.0 * core @ core.mT + opn @ opn.mT
        # spin-independent part (closed-shell machinery at the total density; its K0 term is the closed-shell one:
        # -(a/2) dP_s:K0 summed over spins equals -(a/4)(2 P_tot - P0):K0 + const, f_si carries -(a/2) K0 per spin)
        f_si, _, e_si, parts = self.fock(None, density=p_tot, rvv10_fresh=rvv10_fresh, semilocal=False)
        with t("semilocal"):
            # channel features are linear in P: from the core, a and b densities (T alpha = c + a + b, T beta = c,
            # M alpha = c + a, M beta = c + b)
            dens = torch.stack([core @ core.mT, opn[:, :1] @ opn[:, :1].mT, opn[:, 1:] @ opn[:, 1:].mT])
            rho_c, grad_c = features_pass(g["plan"], dens[:1], g["coords"], g["extended"], gradient=True,
                                          dtype=torch.float32, cache=g["cache"])
            y, dy = orbital_features(g["plan"], opn, g["coords"], g["extended"], cache=g["cache"])
            rho3 = torch.cat([rho_c, y * y])                                 # [3,P]: core, a, b
            grad3 = torch.cat([grad_c, 2.0 * y[:, None] * dy])               # [3,3,P]
            mix = torch.tensor([[1, 1, 1], [1, 0, 0], [1, 1, 0], [1, 0, 1]], dtype=rho3.dtype, device=self.dev)
            rho, grad = torch.einsum("kd,dp->kp", mix, rho3), torch.einsum("kd,dxp->kxp", mix, grad3)
            w = g["weights"].double()
            e_sd, a_ch, b_ch = {}, [], []
            for k, det in enumerate(("T", "M")):
                e, a, b = spin_semilocal_terms(rho[2 * k:2 * k + 2], grad[2 * k:2 * k + 2], w)
                e_sd[det] = float((e * w).sum())
                a_ch += list(a)
                b_ch += list(b)
            # the four channel operators (exact channel diagonals for the preconditioner)
            ops, _, _ = vjp_pass(g["plan"], dens, g["coords"], g["extended"], torch.stack(a_ch), torch.stack(b_ch),
                                 want_density=True, want_geometry=False, dtype=torch.float32, cache=g["cache"],
                                 scatter=self.operator_scatter)
            v_ch = [0.5 * (op + op.mT) for op in ops]
        with t("exchange"):
            gx = g["x_grid"]
            if self.exchange_backend == "ao":
                # core deformation per spin in the AO basis; open orbitals as point values (pair products and
                # actions inside the sweep); the core operator is the full dE/dD_c
                from scripts.periodic_ao_exchange import ao_exchange_roks
                y_o = point_tables(gx["coords"], gx["extended"], gx["plan"], opn, cache=gx["cache"])
                e_w, g_c, act_o = ao_exchange_roks(gx["ao_plan"], core @ core.mT - 0.5 * self.p0, y_o,
                                                   self.ao_options(alpha=self.options_spin["alpha"],
                                                                   tf32_action=False))
                xi_o = -0.5 * self.options_spin["alpha"] * point_table_adjoint(gx["plan"], act_o, gx["coords"],
                                                                               gx["extended"], self.nao,
                                                                               cache=gx["cache"])
                xi_c = g_c @ core
                e_x = torch.stack([e_w, torch.zeros_like(e_w), e_w, torch.zeros_like(e_w)])
                core_operator = 0.5 * g_c
            else:
                lmo = self._core_localizer()(core) if self.options_spin["plus_threshold"] > 0 else core
                y_c = point_tables(gx["coords"], gx["extended"], gx["plan"], lmo, cache=gx["cache"],
                                   threshold=self._roks_table_threshold(lmo is not core))
                y_o = point_tables(gx["coords"], gx["extended"], gx["plan"], opn, cache=gx["cache"])
                e_x, act_c, act_o = point_exchange_roks(gx["coords"], gx["weights"], y_c, y_o,
                                                        gx["y_minus"] / math.sqrt(2.0), gx["pair"], self.options_spin)
                act = torch.cat([act_c, act_o], 1)
                athr = self.adjoint_threshold * float(act.abs().max()) if self.screen_tables else 0.0
                xi = -0.5 * self.options_spin["alpha"] * point_table_adjoint(gx["plan"], act, gx["coords"],
                                                                             gx["extended"], self.nao,
                                                                             cache=gx["cache"], threshold=athr)
                xi_c, xi_o = xi[:, :-2], xi[:, -2:]
                if lmo is not core:
                    xi_c = xi_c @ (core.mT @ g["s"] @ lmo).mT
                core_operator = occupied_operator(0.5 * xi_c, core, g["s"])
            e_oo, f_oo = self._open_exchange(opn, g["m_ext"])
            e_x = e_x + e_oo
            xi_o = xi_o + point_table_adjoint(self.mesh.plan, f_oo, self.mesh.points, g["m_ext"], self.nao,
                                              cache=g["m_cache"])
        f_ch = [f_si + v for v in v_ch]
        average = 0.5 * sum(WEIGHTS[d] * fk for (d, _), fk in zip(CHANNELS, f_ch)) + core_operator
        e_xd = {"T": float(e_x[0] + e_x[1]), "M": float(e_x[2] + e_x[3])}
        energy = e_si + sum(WEIGHTS[d] * (e_sd[d] + e_xd[d]) for d in ("T", "M"))
        parts = dict(parts, semilocal_T=e_sd["T"], semilocal_M=e_sd["M"], exchange_points_T=e_xd["T"],
                     exchange_points_M=e_xd["M"])
        return energy, dict(focks=f_ch, exchange=(core, xi_c, xi_o), average=average), parts

    # ---------------------------------------------------------------- forces
    def roks_forces(self):
        """-dE_S1/dR at the converged ROKS orbitals (fixed-density terms + Pulay)."""
        import numpy as np
        from scripts.qm9_b97_tiled import features_pass, vjp_pass
        g, t, m = self.g, self.timer, self.mesh
        st = self._roks_state
        c = st["c"]
        dets = self.determinants(c)
        p_tot = dets["T"][0] @ dets["T"][0].mT + dets["T"][1] @ dets["T"][1].mT
        w_mat = self.energy_weighted_density(c, st["terms"])
        r0 = g["r"]
        cell = g["cell"]
        self.k0_force_begin(-0.25 * ALPHA * (2.0 * p_tot - self.p0))
        cpu_future, pool = self._core_forces(cell, p_tot, w_mat)
        out = {}
        with t("force_mesh"):
            # Hartree / GTH local / rVV10 at the total density and the open-open exchange in one AO-gradient pass:
            # sum_det w E_oo = h [(aa|aa) + (bb|bb) - 2 (ab|ba)] (w_T = -1, w_M = 2), dE/dy = 2 x the mesh fields
            nc = self.nocc - 1
            opn = c[:, nc:nc + 2]
            _, fields = self._open_exchange(opn, g["m_ext"])
            if self.mesh_force == "fused":
                a_bar, _ = mesh_force_pass(m.plan, p_tot, m.dv * g["v_tot"], m.points, g["m_ext"], opn, 2.0 * fields,
                                           cache=g["m_cache"])
            else:
                a_bar = mesh_centre_force(m.plan, p_tot, m.dv * g["v_tot"], opn, 2.0 * fields, m.points, g["m_ext"])
            rho = g["rho_mesh"]                 # the converged total density of the last evaluation
            out["mesh"] = torch.zeros_like(r0).index_add_(0, m.parent, a_bar.double()) + \
                m.local_pp_structure_gradient(rho, r0)
        with t("force_grid"):
            dens = torch.stack([d for det in ("T", "M") for d in (dets[det][0] @ dets[det][0].mT,
                                                                   dets[det][1] @ dets[det][1].mT)])
            det_w = [WEIGHTS["T"], WEIGHTS["M"]]
            if self.trunk_memo is not None and g["grid_live"] is not None:
                # shared trunk: both grids' cotangents in one backward (one pass through the trunk)
                outs, bars = self._roks_grid_force(dens, det_w, dets, semilocal=True, exchange=False, backward=False)
                outs_x, bars_x = self._roks_grid_force(dens, det_w, dets, semilocal=False, exchange=True,
                                                       backward=False)
                with t("force_grid_backward"):
                    grid_grad = torch.autograd.grad(outs + outs_x, g["r_grid"], bars + bars_x)[0]
            else:
                grid_grad = self._roks_grid_force(dens, det_w, dets, semilocal=True, exchange=self.tiled_x is None)
                if self.tiled_x is not None:
                    grid_grad = grid_grad + self._roks_grid_force(dens, det_w, dets, semilocal=False, exchange=True)
        with t("force_k0"):
            out["grid"] = grid_grad + self.k0_force_end()
        with t("force_cpu_wait"):
            core, pulay, nuclear = cpu_future.result() if pool is not None else cpu_future
            if pool is not None:
                pool.shutdown()
            T = lambda v: (v if torch.is_tensor(v) else torch.as_tensor(np.asarray(v))).to(self.dev, torch.float64)  # noqa: E731
            out["core_cpu"], out["pulay"], out["nuclear"] = T(core), T(pulay), T(nuclear)
        grad = sum(out.values())
        return -grad, {k: -v for k, v in out.items()}

    def _roks_grid_force(self, dens, det_w, dets, *, semilocal, exchange, backward=True):
        from scripts.periodic_point_exchange import PointExchangeROKS, cholesky_orbitals, point_tables
        g, t = self.g, self.timer
        gset = g if semilocal else g["x_grid"]
        gx = g["x_grid"]
        r, live = (g["r_grid"], g["grid_live"]) if semilocal else (g["r_xgrid"], g["xgrid_live"])
        if live is None:
            with torch.enable_grad():
                live = (self.tiled if semilocal else self.tiled_x).grid(r, self.lattice, self.numbers,
                                                                         gset["topology"])[:3]
        coords, weights, extended = live
        plan = gset["plan"]
        leaves = [v.detach().requires_grad_() for v in (coords, weights, extended)]
        cc, wt, ext = leaves
        bars = [torch.zeros_like(v) for v in leaves]
        if semilocal:
            with t("force_semilocal"):
                nc = self.nocc - 1
                core = dets["T"][1]
                e_sl = SpinSemilocalROKS.apply(cc, wt, ext, core @ core.mT, dets["T"][0][:, nc:nc + 2], det_w, plan,
                                               g["cache"])
                for b, v in zip(bars, torch.autograd.grad(e_sl, leaves)):
                    b += v
        if exchange and self.exchange_backend == "ao":
            from scripts.periodic_ao_exchange import AOExchangeROKS
            with t("force_exchange_points"):
                nc = self.nocc - 1
                core, opn = dets["T"][1], dets["T"][0][:, nc:nc + 2]
                y_o = point_tables(cc, ext, plan, opn, cache=gx["cache"])
                y_leaf = y_o.detach().requires_grad_()
                e = AOExchangeROKS.apply(cc, wt, ext, y_leaf, core @ core.mT - 0.5 * self.p0, gx["ao_plan"],
                                         self.ao_options(alpha=self.options_spin["alpha"], tf32_action=False), 0.0)
                bx = torch.autograd.grad(e, (cc, wt, ext, y_leaf))
                by = torch.autograd.grad(y_o, (cc, ext), bx[3])
                bars[0] += bx[0] + by[0]
                bars[1] += bx[1]
                bars[2] += bx[2] + by[1]
        elif exchange:
            with t("force_exchange_points"):
                # sum_(det,s) w E_s from the shared core and the open orbitals: one backward sweep
                nc = self.nocc - 1
                core, opn = dets["T"][1], dets["T"][0][:, nc:nc + 2]
                lmo = self._core_localizer()(core) if self.options_spin["plus_threshold"] > 0 else core
                thr = (self._roks_table_threshold(lmo is not core), 0.0,
                       self._table_threshold("reference") / math.sqrt(2.0))
                tables = [point_tables(cc, ext, plan, q, cache=gx["cache"], threshold=th)
                          for q, th in zip((lmo, opn, self.l0 / math.sqrt(2.0)), thr)]
                table_leaves = [y.detach().requires_grad_() for y in tables]
                e = PointExchangeROKS.apply(cc, wt, *table_leaves, gx["pair"], self.options_spin, 0.0)
                bx = torch.autograd.grad(e, (cc, wt, *table_leaves))
                by = torch.autograd.grad(tables, (cc, ext), bx[2:])
                bars[0] += bx[0] + by[0]
                bars[1] += bx[1]
                bars[2] += by[1]
        if not backward:
            return (coords, weights, extended), bars
        with t("force_grid_backward"):
            keep = self.trunk_memo is not None and g["grid_live"] is not None
            return torch.autograd.grad((coords, weights, extended), r, bars, retain_graph=keep)[0]
