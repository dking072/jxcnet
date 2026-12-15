"""Analytic singlet TDA excited-state forces for the cached QM9 ML-B97K+J runtime.

Integral-free (pair-RI K0, Gaussian J0, learned B97/K/J) and full-integrand B97
only.  The excitation energy is one differentiable scalar of the MO
coefficients C and the geometry R:

  omega = X^T X : F_vv - X X^T : F_oo                    (gap Rayleigh, F = F[2 C_o C_o^T])
        + 1/2 d^2/du^2 [E_B97 + E_J](P + 2u sym(C_o X C_v^T))   (density functionals)
        + sum_blocks -gamma_lr^2 * coupling              (one-sided THC exchange, TDA's A)

Orbital relaxation: (A+B) z = (d omega / d kappa)/4 with the exact symmetric
orbital Hessian (scripts/qm9_cs_tda.py pieces); L = omega - 4 z : C_o^T F C_v.
One backward of L through the live geometry gives the learned nuclear terms;
dL/dC gives the overlap multiplier W and dL/d(static operator) the relaxed
density that contracts the one-electron, J0 and K0 reference derivatives.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
from torch.nn.utils.stateless import _reparametrize_module

from scripts.adjoint_scope import density_adjoints_only


def _sync():
    from scripts.cuda_graph_replay import timing_sync      # (MLES_TIMING_SYNC)
    timing_sync()


def orbital_rotation_gradient(coefficients, gradient, occupied):
    co, cv = coefficients[:, :occupied], coefficients[:, occupied:]
    go, gv = gradient[:, :occupied], gradient[:, occupied:]
    return go.mT @ cv - co.mT @ gv


def overlap_multiplier(coefficients, coefficient_gradient):
    """dC = -1/2 C C^T dS C  ->  dL = -W : dS at C^T S C = I."""
    value = .5 * coefficients @ coefficient_gradient.mT @ coefficients @ coefficients.mT
    return .5 * (value + value.mT)


def full_virtual_amplitude(ctx, tda, amplitude, cv):
    """TDA amplitudes in the SCF virtual basis ``cv``.  A TDA on a restricted virtual space (tda.lindep_threshold)
    lives in span(cv) (frame inside the SCF frame, orthogonal to the occupied orbitals), so X_full = X R^T with
    R = cv^T S C_v' gives the same transition density and omega; the Lagrangian then differentiates in the full
    SCF orbital space with the restricted subspace co-rotating with the SCF virtuals."""
    if getattr(tda, "lindep_threshold", None) is None or tda.virtual.shape[1] == cv.shape[1]:
        return amplitude
    rotation = cv.detach().mT.double() @ (ctx.overlap.double() @ tda.virtual.double())
    return amplitude.double() @ rotation.mT


def gap_rayleigh(fock, co, cv, amplitude):
    foo, fvv = co.mT @ fock @ co, cv.mT @ fock @ cv
    return (amplitude * (amplitude @ fvv - foo @ amplitude)).sum()


def k_rayleigh(context, occupied_rows, virtual_rows, amplitude):
    """sum over THC blocks of the one-sided exchange quadratic form (TDA A, not A+B)."""
    value = amplitude.new_zeros((), dtype=occupied_rows.dtype)
    x = amplitude.to(occupied_rows)
    for start in range(0, len(context.left_atom), context.block_chunk_size):
        stop = min(start + context.block_chunk_size, len(context.left_atom))
        left, right = context.left_atom[start:stop], context.right_atom[start:stop]
        coupling = context.coupling_blocks[start:stop]
        gamma = (occupied_rows.index_select(0, left) @ x) @ virtual_rows.index_select(0, right).mT
        value = value - (gamma.square() * coupling).sum()
        reverse = (occupied_rows.index_select(0, right) @ x) @ virtual_rows.index_select(0, left).mT
        off = (left != right).to(reverse)[:, None, None]
        value = value - (reverse.square() * coupling.mT * off).sum()
    return value


class LiveGeometry:
    """Live-geometry learned scalars of one context (positions are the graph leaf)."""

    def __init__(self, ctx, *, k_dtype=None):
        if k_dtype is None:
            # FP32 K: with the 1/2 PFP ground Pulay the FD agreement matches FP64 (0.1-2 meV/A) on the 5090,
            # where FP64 batched GEMMs were ~40% of the Lagrangian; MLES_EXCITED_K_DTYPE=float64 restores it.
            k_dtype = getattr(torch, os.environ.get("MLES_EXCITED_K_DTYPE", "float32"))
        model = ctx.model
        if model.b97_mode != "full":
            raise NotImplementedError("excited forces support the full-integrand B97 (no H2 reference)")
        self.ctx = ctx
        # A context built with keep_force_graph holds the live trunk, tiled grid, ML-J geometry and THC K of this
        # geometry; the Lagrangian backward consumes (frees) that graph, so it serves one LiveGeometry.
        tape = getattr(ctx, "tape", None) if getattr(model, "b97_execution", None) is not None else None
        ctx.tape = None if tape is not None else getattr(ctx, "tape", None)
        self.positions = tape.positions if tape is not None else ctx.positions.detach().clone().requires_grad_(True)
        r, row = self.positions, ctx.row
        self.shared = tape.shared if tape is not None else model.features(row, r)
        self.tiled = None
        if getattr(model, "b97_execution", None) is not None:
            # Tiled runtime: B97 + LocalJ + cell J as point functionals on the live tiled grid (any order in P,
            # first order in R); no dense AO tape.
            from scripts.qm9_tiled_fock import TiledLiveDensityFunctional
            from scripts.qm9_k_thc_linear import k_context_dtype, k_context_to
            live_overlap = None
            if model.j_cell is not None and model.j_cell.neutralize:
                if hasattr(ctx.ip, "overlap_of_positions"):          # block-sparse LocalOverlap
                    live_overlap = ctx.ip.overlap_of_positions(r, ctx.overlap)
                else:       # dense one-electron terms (the TM runtime): the int1e_ipovlp bridge, as the dense branch
                    from model.integrals.one_electron import overlap_of_positions
                    owner = torch.as_tensor(ctx.owner, device=r.device, dtype=torch.long)
                    live_overlap = overlap_of_positions(r[None], ctx.overlap[None],
                                                        torch.as_tensor(ctx.ip, device=r.device)[None], owner,
                                                        len(row["numbers"]))[0]
            scf_grid = getattr(ctx, "b97_tiled", None)
            cache = (scf_grid.ao_cache if tape is not None and scf_grid is not None and scf_grid.plan is tape.grid.plan
                     else None)                       # the SCF grid is the detached view of the kept live grid
            live_j_grid = None if tape is None else getattr(tape, "j_grid", None)
            scf_j_grid = getattr(ctx, "j_tiled", None)
            cell_cache = (scf_j_grid.ao_cache if live_j_grid is not None and scf_j_grid is not None
                          and scf_j_grid.plan is live_j_grid.plan else None)
            self.tiled = TiledLiveDensityFunctional(
                model, row, r, self.shared, ctx.p0, live_overlap=live_overlap,
                grid=None if tape is None else tape.grid, j_geometry=None if tape is None else tape.j_geometry,
                ao_cache=cache, cell_grid=live_j_grid, cell_cache=cell_cache,
                # the kept graph's S_grid of the cell J's grid (ao charge mode): not formed a second time
                s_grid=None if tape is None else getattr(tape, "s_grid", None))
            ip = ctx.ip if hasattr(ctx.ip, "overlap_of_positions") else torch.as_tensor(ctx.ip, device=r.device)
            k = tape.k if tape is not None else model.k_context(row, r, ctx.overlap, ip, ctx.owner, self.shared)
            self.k = k if k_context_dtype(k) == k_dtype else k_context_to(k, k_dtype)
            from scripts.qm9_k_thc_linear import share_coupling_values
            full = self.k
            index = getattr(ctx, "_k_pair_index", None)
            if index is not None:
                # pair-screened ground-state exchange (GeometryContext._maybe_screen_pairs): the ground functional of
                # the Lagrangian on the SCF's pair subset (the same topology object: shared coupling values), the TDA
                # quadratic on the full list
                scf_k = getattr(ctx, "k", None)
                self.k = full.pair_subset(index, topology=getattr(scf_k, "topology", None))
                share_coupling_values(self.k, scf_k)
                share_coupling_values(full, getattr(ctx, "k_full", None))
            else:
                share_coupling_values(self.k, getattr(ctx, "k", None))
            # the TDA kernel's far-field rule (MLES_K_FAR_FIELD_TDA; the same context unless it differs from the ground's)
            from scripts.qm9_k_thc_linear import tda_far_field_context
            self.k_tda = tda_far_field_context(full, r, model.config)
            from scripts.qm9_cs_runtime import k_context_range, tda_pair_cutoff
            if tda_pair_cutoff(model) is not None:      # the excitation kernel's longer THC pair range (live)
                k_tda = k_context_range(model, tda_pair_cutoff(model), row, r, ctx.overlap, ip, ctx.owner, self.shared,
                                        base=k)
                self.k_tda = k_tda if k_context_dtype(k_tda) == k_dtype else k_context_to(k_tda, k_dtype)
            return
        _, _, (b97, _) = model.topology(row)
        params = {"grid.controller." + n: v for n, v in model.master.named_parameters()}
        with _reparametrize_module(b97, params):
            self.prepared = b97.grid.prepare_density_batch(
                r[None], detach_geometry=False, evaluate_ao=True, precomputed_controller_features=self.shared[0])
        b97.grid.set_reference_center_densities(None, None)
        self.grid = b97.grid
        # ML-J and the cell J read the same live grid; their geometry is built once per context.
        self.j_geometry = model.j.geometry(row, r, self.shared, prepared=self.prepared) if model.j is not None else None
        self.live_overlap = None
        # Only a neutralized or K-chart cell J reads the live overlap (the accepted B97-point cell J does not).
        if model.j_cell is not None and (model.j_cell.neutralize or model.j_cell.points != "b97"):
            if hasattr(ctx.ip, "overlap_of_positions"):          # block-sparse LocalOverlap
                self.live_overlap = ctx.ip.overlap_of_positions(r, ctx.overlap)
            else:
                from model.integrals.one_electron import overlap_of_positions
                owner = torch.as_tensor(ctx.owner, device=r.device, dtype=torch.long)
                self.live_overlap = overlap_of_positions(r[None], ctx.overlap[None],
                                                         torch.as_tensor(ctx.ip, device=r.device)[None], owner,
                                                         len(row["numbers"]))[0]
        from scripts.qm9_k_thc_linear import k_context_dtype, k_context_to
        ip = ctx.ip if hasattr(ctx.ip, "overlap_of_positions") else torch.as_tensor(ctx.ip, device=r.device)
        k = model.k_context(row, r, ctx.overlap, ip, ctx.owner, self.shared)
        # K precision in the Lagrangian (see k_dtype above); dense or linear THC context.
        if k_context_dtype(k) != k_dtype:
            k = k_context_to(k, k_dtype)
        self.k = k

    def density_energy(self, density):
        """E_B97 + E_J (the density-only learned functionals) at total density P."""
        if self.tiled is not None:
            return self.tiled(density)
        e = self.grid.xc_energies_from_prepared_batch(density[None] * 0.5, density[None] * 0.5,
                                                      self.prepared).sum()
        model = self.ctx.model
        if model.j is not None:
            e = e + model.j.energy(self.ctx.row, self.positions, density, self.ctx.p0, self.shared,
                                   geometry=self.j_geometry)
            if model.j_cell is not None:
                ctx = self.ctx
                ip = ctx.ip if hasattr(ctx.ip, "overlap_of_positions") else torch.as_tensor(
                    ctx.ip, device=self.positions.device)
                e = e + model.j_cell.energy(model, ctx.row, self.positions, density, ctx.p0, ctx.overlap, ip, ctx.owner,
                                            self.shared, live_overlap=self.live_overlap,
                                            prepared=self.prepared if model.j_cell.points == "b97" else None)
        return e

    def k_operator(self, density):
        from scripts.qm9_k_thc_linear import k_context_dtype, k_spin_operator
        delta = ((density - self.ctx.p0) * 0.5).to(k_context_dtype(self.k))
        return k_spin_operator(self.k, delta)


def cphf_action(tda, ctx):
    """Exact symmetric orbital Hessian (A+B) z for the singlet ground state.

    The exchange part C_o^T K1(T + T^T) C_v (T = C_o z C_v^T) of a linear THC context runs in the MO chart
    (scripts.qm9_k_thc_mo_tda, symmetric mode) instead of an AO operator build per action: the same operator
    (FP64-action error 1.0e-6 both ways), 137 -> 43 ms per action and z-vector 2.26 -> 1.03 s at the same 12 CG
    iterations on a 97-atom TM complex (H200).  MLES_CPHF_K_MO=0 restores the AO operator."""
    co, cv = tda.occupied, tda.virtual
    exchange = []                     # the MO-chart tables, built on the first action

    def mo_exchange():
        if not exchange:
            exchange.append(None)
            from scripts.qm9_k_thc_linear import is_linear_context
            if os.environ.get("MLES_CPHF_K_MO", "1") == "1" and is_linear_context(ctx.k):
                from scripts.qm9_k_thc_mo_tda import AOTDAExchange, MOChartTDAExchange, action_form, with_far_field
                k = ctx.k
                k = k if not any(t.requires_grad for t in (k.chart, k.dual)) else k.detached()
                # MO chart or AO form by size (MLES_CPHF_K_FORM; the AO form with FP32 transforms); the THC far field's
                # MO-chart action added (with_far_field; the AO form applies the context's operator, far pairs included)
                if action_form(k, co.shape[1], cv.shape[1], symmetric=True) == "mo":
                    exchange[0] = with_far_field(MOChartTDAExchange(k, co.detach(), cv.detach()), k, co.detach(),
                                                 cv.detach())
                else:
                    exchange[0] = AOTDAExchange(k, co.detach(), cv.detach())
        return exchange[0]

    fused = []

    def action(z):
        mo = mo_exchange()
        if not fused:
            # the AO-form exchange and the tiled B97 + J kernel on one AO transition density (FusedAOKernel)
            from scripts.qm9_cs_tda import fused_ao_kernel
            fused.append(fused_ao_kernel(tda.b97, mo, symmetric=True, b97_scale=2.0) if mo is not None else None)
        if fused[0] is not None:
            value = tda.gaps * z + fused[0](z).to(z)
            if tda.j is not None:
                value = value + 2 * tda.j(z).to(z)
            return value
        if mo is not None:
            kz = mo.symmetric(z).to(co)
        else:
            d = co @ (z.to(co) @ cv.mT)
            d = d + d.mT
            kz = co.mT @ ctx.k._single_operator_energy(d.float(), operator=True)[1].to(co) @ cv
        value = tda.gaps * z + 2 * tda.b97(z).to(z) + kz
        if tda.j is not None:
            value = value + 2 * tda.j(z).to(z)
        return value
    # every CG iteration applies the same-shape action: replayed as a CUDA graph from the second call on
    # (scripts/cuda_graph_replay; MLES_GRAPH_REPLAY=0: eager)
    from scripts.cuda_graph_replay import ReplayCache, cphf_replay_enabled
    if not cphf_replay_enabled():
        return action
    # capture-safe only with the fused MO-chart exchange and the MO-point kernel (QM9TDA.capture_safe)
    from scripts.qm9_k_thc_linear import is_linear_context
    safe = (os.environ.get("MLES_CPHF_K_MO", "1") == "1" and is_linear_context(ctx.k) and tda.capture_safe(True))
    return ReplayCache(action, "cphf", safe=safe, enabled=True)


def cphf_preconditioner(tda):
    """Diagonal of the z-vector PCG: the orbital gaps (MLES_CPHF_DIAGONAL=gaps, default) or "k": the TDA's Davidson
    diagonal (gaps plus the exact one-sided exchange diagonal, QM9TDA.preconditioner_diagonal), floored at
    MLES_CPHF_DIAGONAL_FLOOR (default 0.5) x the gaps so that it stays positive.  A preconditioner only: the same
    z-vector to the CG tolerance."""
    mode = os.environ.get("MLES_CPHF_DIAGONAL", "gaps")
    if mode == "gaps":
        return tda.gaps
    if mode != "k":
        raise ValueError(f"MLES_CPHF_DIAGONAL={mode!r}")
    floor = float(os.environ.get("MLES_CPHF_DIAGONAL_FLOOR", "0.5"))
    return torch.maximum(tda.preconditioner_diagonal().to(tda.gaps), floor * tda.gaps)


def excited_force(ctx, scf, tda, amplitude, *, check=True, z_tolerance=1e-5):
    """(excitation force Ha/bohr [natm,3] = -d omega/dR, timings, diagnostics) for one TDA root."""
    from scripts.qm9_cs_force_terms import pcg
    from scripts.qm9_cs_force_terms import known_stationary_force_terms
    timing, diagnostics = {}, {}
    _sync(); tick = time.perf_counter()
    live = LiveGeometry(ctx)
    _sync(); timing["live_preparation_ms"] = 1000 * (time.perf_counter() - tick)
    nocc = ctx.mol.nelectron // 2
    refs = ctx.references
    part = time.perf_counter()
    with torch.enable_grad():
        coeff = scf.coefficients.to(ctx.h).detach().requires_grad_(True)
        static = (ctx.h + refs.constant).detach().requires_grad_(True)
        co, cv = coeff[:, :nocc], coeff[:, nocc:]
        density = 2 * co @ co.mT
        x = full_virtual_amplitude(ctx, tda, amplitude, cv).to(coeff)
        potential, = torch.autograd.grad(live.density_energy(density), density, create_graph=True)
        fock = static + potential + live.k_operator(density).to(static)
        fock = 0.5 * (fock + fock.mT)
        omega = gap_rayleigh(fock, co, cv, x)
        transition = co @ x @ cv.mT
        symmetric = 0.5 * (transition + transition.mT)
        u = density.new_zeros((), requires_grad=True)
        first, = torch.autograd.grad(live.density_energy(density + 2 * u * symmetric), u, create_graph=True)
        second, = torch.autograd.grad(first, u, create_graph=True)
        omega = omega + 0.5 * second
        from scripts.qm9_k_thc_linear import k_tda_quadratic
        omega = omega + k_tda_quadratic(getattr(live, "k_tda", live.k), co, cv, x).to(omega)
        _sync(); timing["rayleigh_and_fock_ms"] = 1000 * (time.perf_counter() - part)
        if check:
            diagnostics["fock_vs_cached_max_ha"] = float((fock.detach() - scf.fock).abs().max())
        part = time.perf_counter()
        with density_adjoints_only():          # orbital gradient only: no geometry passes (scripts/adjoint_scope)
            gc_omega, = torch.autograd.grad(omega, coeff, retain_graph=True)
        rhs = orbital_rotation_gradient(coeff, gc_omega, nocc).detach()
        _sync(); timing["orbital_rhs_ms"] = 1000 * (time.perf_counter() - part)
        part = time.perf_counter()
        z, z_metrics = pcg(cphf_action(tda.full, ctx), rhs / 4, tda.full.gaps, tolerance=z_tolerance)
        _sync(); timing["z_vector_ms"] = 1000 * (time.perf_counter() - part)
        diagnostics["z_iterations"] = z_metrics["iterations"]
        part = time.perf_counter()
        fov = co.mT @ fock @ cv
        lagrangian = omega - 4 * (z * fov).sum()
        nuclear, gc_lag, static_adjoint = torch.autograd.grad(lagrangian, (live.positions, coeff, static))
        _sync(); timing["lagrangian_backward_ms"] = 1000 * (time.perf_counter() - part)
    part = time.perf_counter()
    w = overlap_multiplier(coeff.detach(), gc_lag.detach())
    relaxed = 0.5 * (static_adjoint + static_adjoint.mT)
    if getattr(ctx, "smooth", None) is not None:
        w = ctx.smooth.pulay(w.detach(), relaxed.detach())
    pd, wn = relaxed.detach().cpu().numpy(), w.detach().cpu().numpy()
    if getattr(refs, "local", None) is not None:
        # ctx.h = T + V_NA already holds V_J0: one_electron + j0 = -d/dR Tr(pd (T + V_NA)) (no P0, no nuclei)
        local = refs.local.forces(relaxed.detach(), w.detach(), ground=False)
        fh, fp, j0 = local["core"].cpu().numpy(), local["pulay"].cpu().numpy(), 0.0
    else:
        fh, fp, _, _ = known_stationary_force_terms(ctx.cpu, pd, wn)
        j0 = refs.j0.force(pd)
        j0 = j0.get() if hasattr(j0, "get") else np.asarray(j0)
    k0 = refs.k0_operator_force(pd)
    reference = torch.as_tensor(fh + fp + j0 + k0, device=nuclear.device, dtype=torch.float64)
    force = -nuclear.detach().double() + reference
    _sync(); timing["one_electron_reference_ms"] = 1000 * (time.perf_counter() - part)
    timing["total_ms"] = 1000 * (time.perf_counter() - tick)
    diagnostics["omega_ha"] = float(omega.detach())
    diagnostics["lagrangian_stationarity_relative"] = float(
        orbital_rotation_gradient(coeff.detach(), gc_lag.detach(), nocc).norm() / rhs.norm().clamp_min(1e-30))
    return force, timing, diagnostics


def ground_and_excited_forces(ctx, scf, tda, amplitudes, *, z_tolerance=1e-5, k_dtype=None, z_guess=None,
                              release_caches=False):
    """ground_and_excited_forces_once with FP32 K; if the FP32 CPHF residual floor is not reached
    (ill-conditioned overlap), the same forces are recomputed once with FP64 K.  ``z_guess``: per root a start
    vector of the z-vector CG ([nocc, nvir] in the SCF orbitals, e.g. the previous MD step's ``z_vector`` output
    projected onto these orbitals); the same tolerance, fewer iterations.  ``release_caches``: once the z-vectors are
    solved, drop the TDA kernels and the context's SCF caches (THC context and block cache, fused tiled engine, cached
    cell J), which the rest of the Lagrangian never reads: GiBs below the backward and K0-force peaks.  Only for a
    caller that uses neither ``tda`` nor ``ctx``'s SCF machinery afterwards (an MD step)."""
    from scripts.qm9_cs_runtime import force_geometry_cache_scope
    with force_geometry_cache_scope(ctx.mol.natm):           # large systems: a small force geometry cache
        try:
            return ground_and_excited_forces_once(ctx, scf, tda, amplitudes, z_tolerance=z_tolerance, k_dtype=k_dtype,
                                                  z_guess=z_guess, release_caches=release_caches)
        except ValueError as error:
            if k_dtype is not None or "CPHF residual" not in str(error):
                raise
            out, timing = ground_and_excited_forces_once(ctx, scf, tda, amplitudes, z_tolerance=z_tolerance,
                                                         k_dtype=torch.float64, release_caches=release_caches)
            timing["fp64_k_retry"] = True
            return out, timing


def ground_and_excited_forces_once(ctx, scf, tda, amplitudes, *, z_tolerance=1e-5, k_dtype=None, z_guess=None,
                                   release_caches=False):
    # FP32 K/J kernels put the true CPHF residual floor near 1-2e-5; pcg accepts <= 5 * tolerance.
    """Total forces (Ha/bohr) of the ground state and of each TDA root, sharing one live geometry.

    E_ground(C, R) = h:P + V_ref:(P - P0/2) + E_B97 + E_J + E_K (learned, live) and, per root,
    L_n = omega_n - 4 z_n : F_ov.  One backward of E_ground + L_n gives the learned nuclear
    terms, the overlap multiplier (ground Pulay included) and separate h / reference
    adjoints; the one-electron, J0 and K0 derivatives are linear in those adjoints.
    Nuclear repulsion and CHG dispersion are added once.  amplitudes: [roots, nocc, nvir].
    """
    from scripts.qm9_cs_force_terms import pcg
    timing = {}
    _sync(); tick = time.perf_counter()
    if len(amplitudes) > 0 and split_force_lagrangian(ctx, release_caches):
        split = _split_point_lagrangian_forces(ctx, scf, tda, amplitudes, timing, tick, z_tolerance=z_tolerance,
                                               k_dtype=k_dtype, z_guess=z_guess, release_caches=release_caches)
        if split is not None:
            return split
    if release_caches and len(amplitudes) > 0:
        _release_before_rebuild(ctx, tda, scf, timing)
    live = LiveGeometry(ctx, k_dtype=k_dtype)
    _sync(); timing["live_preparation_ms"] = 1000 * (time.perf_counter() - tick)
    if (live.tiled is not None and live.tiled.supports_points
            and os.environ.get("MLES_EXCITED_POINT_LAGRANGIAN", "1") != "0"):
        return _point_lagrangian_forces(ctx, scf, tda, amplitudes, live, timing, tick, z_tolerance=z_tolerance,
                                        z_guess=z_guess, release_caches=release_caches)
    nocc = ctx.mol.nelectron // 2
    refs = ctx.references
    p0 = ctx.p0
    part = time.perf_counter()
    with torch.enable_grad():
        coeff = scf.coefficients.to(ctx.h).detach().requires_grad_(True)
        h_leaf = ctx.h.detach().clone().requires_grad_(True)
        ref_leaf = refs.constant.detach().clone().requires_grad_(True)
        co, cv = coeff[:, :nocc], coeff[:, nocc:]
        density = 2 * co @ co.mT
        e_density = live.density_energy(density)
        potential, = torch.autograd.grad(e_density, density, create_graph=True)
        from scripts.qm9_k_thc_linear import k_context_dtype, k_spin_operator, k_tda_quadratic
        kdt = k_context_dtype(live.k)
        k_op = k_spin_operator(live.k, ((density - p0) * 0.5).to(kdt))      # operator only (no energy pass)
        # The ground energy enters at a detached density: it contributes learned nuclear and
        # h/reference terms but no orbital gradient.  Its Pulay weight is the occupied-space
        # 1/2 P F P (as in forces()), never C C^T = S^-1, which amplifies FP32 noise in dL/dC
        # by |C_v|^2 for near-linearly-dependent diffuse AOs (cond(S) ~ 1e6).
        frozen = density.detach()
        readout = _precise_readout(ctx, frozen)
        points = live.density_energy(frozen)
        ground = ((h_leaf * frozen).sum() + (ref_leaf * (frozen - 0.5 * p0)).sum() + points
                  + 2.0 * live.k._single_operator_energy(((frozen - p0) * 0.5).to(kdt), operator=False)[0].double())
        fock = h_leaf + ref_leaf + potential + k_op.to(potential)
        fock = 0.5 * (fock + fock.mT)
        k_tables = k_tda_quadratic(getattr(live, "k_tda", live.k), co, cv, None)     # dense: chart-projected orbitals; linear: None
        _sync(); timing["shared_forward_ms"] = 1000 * (time.perf_counter() - part)
        cphf = cphf_action(tda.full, ctx)     # ground-state orbital Hessian: the full SCF orbital space
        results = []
        # One root: a single backward of ground + L.  Several roots: the ground backward once,
        # then each root's Lagrangian alone (its terms are added to the shared ground terms).
        separate_ground = len(amplitudes) != 1
        ground_terms = None
        if separate_ground:
            part = time.perf_counter()
            nuclear, h_adj, ref_adj = torch.autograd.grad(ground, (live.positions, h_leaf, ref_leaf),
                                                          retain_graph=len(amplitudes) > 0)
            ground_terms = (nuclear, h_adj, ref_adj)
            _sync(); timing["ground_backward_ms"] = 1000 * (time.perf_counter() - part)
            if len(amplitudes) == 0:   # ground state only (validation of the shared Lagrangian)
                results.append((nuclear, torch.zeros_like(coeff), h_adj, ref_adj, 0.0, {}, 0))
        for n, amplitude in enumerate(amplitudes):
            state_timing = {}
            part = time.perf_counter()
            x = full_virtual_amplitude(ctx, tda, amplitude, cv).to(coeff)
            omega = gap_rayleigh(fock, co, cv, x)
            transition = co @ x @ cv.mT
            symmetric = 0.5 * (transition + transition.mT)
            u = density.new_zeros((), requires_grad=True)
            first, = torch.autograd.grad(live.density_energy(density + 2 * u * symmetric), u, create_graph=True)
            second, = torch.autograd.grad(first, u, create_graph=True)
            omega = omega + 0.5 * second + k_tda_quadratic(getattr(live, "k_tda", live.k), co, cv, x, tables=k_tables).to(omega)
            with density_adjoints_only():      # orbital gradient only: no geometry passes (scripts/adjoint_scope)
                gc_omega, = torch.autograd.grad(omega, coeff, retain_graph=True)
            rhs = orbital_rotation_gradient(coeff, gc_omega, nocc).detach()
            _sync(); state_timing["rayleigh_rhs_ms"] = 1000 * (time.perf_counter() - part)
            part = time.perf_counter()
            z, z_metrics = pcg(cphf, rhs / 4, cphf_preconditioner(tda.full), tolerance=z_tolerance)
            _sync(); state_timing["z_vector_ms"] = 1000 * (time.perf_counter() - part)
            part = time.perf_counter()
            lagrangian = omega - 4 * (z * (co.mT @ fock @ cv)).sum()
            nuclear, gc_lag, h_adj, ref_adj = torch.autograd.grad(
                lagrangian if separate_ground else ground + lagrangian,
                (live.positions, coeff, h_leaf, ref_leaf), retain_graph=n + 1 < len(amplitudes))
            if separate_ground:
                nuclear, h_adj, ref_adj = (nuclear + ground_terms[0], h_adj + ground_terms[1],
                                           ref_adj + ground_terms[2])
            _sync(); state_timing["backward_ms"] = 1000 * (time.perf_counter() - part)
            results.append((nuclear, gc_lag, h_adj, ref_adj, float(omega.detach()), state_timing,
                            int(z_metrics["iterations"])))
    return _assemble_forces(ctx, coeff, density, fock, ground, results, timing, tick,
                            energy_correction=_readout_correction(readout, points, timing))


def _point_lagrangian_forces(ctx, scf, tda, amplitudes, live, timing, tick, *, z_tolerance, z_guess=None,
                             release_caches=False):
    """ground_and_excited_forces_once on the tiled runtime with every density derivative taken at the grid points.

    The density functionals (B97, J correction, cell J) are point functionals Phi(f) of features f(D) that are linear
    in the AO matrix D (TiledLiveDensityFunctional.point_features).  With v = dPhi/df at f(P):
      Fock-linear terms   <V_xc[P], D> = <v, f(D)>,
      omega_xc            1/2 d^2/du^2 E(P + 2uT) = 2 <H f(T), f(T)>,  H f(T) = d<v, f(T)>/df(P),
    so the Lagrangian needs f(P), f(P frozen), f(T) and f(D_x + D_z) only (D_x: gap Rayleigh density, D_z = -4 sym
    C_o z C_v^T), each in one batched tiled pass, and its backward one adjoint pass with the geometry for all of them
    (instead of nested TiledRows / TiledOperator derivatives with one geometry pass per node).  Same Lagrangian,
    same outputs as the AO-matrix path (MLES_EXCITED_POINT_LAGRANGIAN=0 restores it)."""
    from scripts.qm9_cs_force_terms import pcg
    from scripts.qm9_k_thc_linear import k_context_dtype, k_ground_and_operator, k_spin_operator, k_tda_quadratic
    functional = live.tiled
    nocc = ctx.mol.nelectron // 2
    p0 = ctx.p0
    refs = ctx.references
    if len(amplitudes) == 0 and getattr(ctx, "fused", None) is not None and os.environ.get(
            "MLES_S0_SCF_FOCK", "1") != "0":
        return _ground_point_forces(ctx, scf, live, timing, tick, tda=tda if release_caches else None)

    def features(stack):
        """Point features of a list of AO matrices (detached ones need no density cotangent)."""
        rho, grad, cell = functional.point_features(torch.stack(stack), needs=[m.requires_grad for m in stack])
        return [(rho[i], grad[i], None if cell is None else cell[i]) for i in range(len(stack))]

    def potential(fp):
        """v = dPhi/df at fp (differentiable) and Phi(fp)."""
        leaves = [t for t in fp if t is not None]
        energy = functional.point_energy(*fp)
        grads = torch.autograd.grad(energy, leaves, create_graph=True, allow_unused=True)
        return [torch.zeros_like(t) if g is None else g for g, t in zip(grads, leaves)], energy

    def pair(v, f):
        return sum((a * b).sum() for a, b in zip(v, [t for t in f if t is not None]))

    def xc_quadratic(fp, v, ft):
        """1/2 d^2/du^2 Phi(fp + 2u ft) = 2 <H ft, ft>."""
        leaves = [t for t in fp if t is not None]
        hv = torch.autograd.grad(pair(v, ft), leaves, create_graph=True, allow_unused=True)
        return 2.0 * pair([torch.zeros_like(t) if g is None else g for g, t in zip(hv, leaves)], ft)

    def sym(m):
        return 0.5 * (m + m.mT)

    part = time.perf_counter()
    # MLES_FORCE_ANALYTIC_ADJOINTS (default 1; TM family 0): h and the reference operator enter the Lagrangian linearly
    # (h : P_frozen, ref : (P_frozen - P0/2) and <h + ref, D_x + D_z>), so their adjoints are those densities, formed
    # directly instead of through two cloned nao^2 leaves and their autograd gradients (exact; 4 dense matrices less
    # at the force peak: 9.6 GB at 17k AOs)
    analytic = os.environ.get("MLES_FORCE_ANALYTIC_ADJOINTS", "1") != "0"
    with torch.enable_grad():
        coeff = scf.coefficients.to(ctx.h).detach().requires_grad_(True)
        if analytic:
            h_leaf, ref_leaf = ctx.h.detach(), refs.constant.detach()
        else:
            h_leaf = ctx.h.detach().clone().requires_grad_(True)
            ref_leaf = refs.constant.detach().clone().requires_grad_(True)
        co, cv = coeff[:, :nocc], coeff[:, nocc:]
        density = 2 * co @ co.mT
        frozen = density.detach()
        readout = _precise_readout(ctx, frozen)          # (before release_caches drops the SCF caches)
        kdt = k_context_dtype(live.k)
        # the ground THC energy (at the frozen density: geometry derivative only) and the live operator in one pass,
        # one geometry backward: 97-atom S1 force 7.23 -> 6.96 s, H200 (MLES_K_GROUND_OPERATOR=0: separate passes)
        merged = k_ground_and_operator(live.k, ((density - p0) * 0.5).to(kdt))
        if merged is not None:
            k_energy, k_op = merged
            k_ground = 2.0 * k_energy.double()
        else:
            k_op = k_spin_operator(live.k, ((density - p0) * 0.5).to(kdt))  # operator only (no energy pass)
            k_ground = 2.0 * live.k._single_operator_energy(((frozen - p0) * 0.5).to(kdt), operator=False)[0].double()
        fock_linear = h_leaf + ref_leaf + sym(k_op.to(h_leaf))                # Fock minus V_xc (V_xc at the points)
        k_tables = k_tda_quadratic(getattr(live, "k_tda", live.k), co, cv, None)
        xs = [full_virtual_amplitude(ctx, tda, amplitude, cv).to(coeff) for amplitude in amplitudes]
        # nocc-wide intermediates (C_o (X C_v^T), (C_v X^T)(C_v X^T)^T): nao^2 nocc instead of nao^2 nvir per term
        ts = [sym(co @ (x @ cv.mT)) for x in xs]
        dxs = [(cv @ x.mT) @ (cv @ x.mT).mT - co @ (x @ x.mT) @ co.mT for x in xs]   # gap Rayleigh: <F, D_x>
        # omega and its orbital gradient: f(P), f(T_n), f(D_x,n) in one pass
        fa = features([density] + ts + dxs)
        va, ea = potential(fa[0])
        from scripts.qm9_tiled_fock import density_slice_hint
        with density_adjoints_only(), density_slice_hint([0]):     # ea reads slice 0 (P) of the batch only
            v_xc, = torch.autograd.grad(ea, density, retain_graph=True)
        fock = (fock_linear + sym(v_xc)).detach()                               # numeric Fock (ground Pulay weight)
        _sync(); timing["shared_forward_ms"] = 1000 * (time.perf_counter() - part)
        cphf = cphf_action(tda.full, ctx)     # ground-state orbital Hessian: the full SCF orbital space
        roots = len(amplitudes)
        omegas, zs, results = [], [], []
        # the THC quadratic of each root once: omega's retained graph serves the Lagrangian too (the same value; its
        # geometry adjoint is formed by the final backward); MLES_REUSE_KQ=0 recomputes it there
        reuse_kq = os.environ.get("MLES_REUSE_KQ", "1") != "0"
        kqs = []
        for n, x in enumerate(xs):
            state_timing = {}
            part = time.perf_counter()
            kq = k_tda_quadratic(getattr(live, "k_tda", live.k), co, cv, x, tables=k_tables).to(h_leaf)
            kqs.append(kq if reuse_kq else None)
            omega = ((fock_linear * dxs[n]).sum() + pair(va, fa[1 + roots + n])
                     + xc_quadratic(fa[0], va, fa[1 + n]) + kq)
            with density_adjoints_only():      # orbital gradient only: no geometry passes (scripts/adjoint_scope)
                gc_omega, = torch.autograd.grad(omega, coeff, retain_graph=True)
            rhs = orbital_rotation_gradient(coeff, gc_omega, nocc).detach()
            _sync(); state_timing["rayleigh_rhs_ms"] = 1000 * (time.perf_counter() - part)
            part = time.perf_counter()
            z, z_metrics = pcg(cphf, rhs / 4, cphf_preconditioner(tda.full), tolerance=z_tolerance,
                               initial=None if z_guess is None else z_guess[n])
            _sync(); state_timing["z_vector_ms"] = 1000 * (time.perf_counter() - part)
            state_timing["cphf_graph_replays"] = getattr(cphf, "replays", 0)
            if getattr(cphf, "error", None):
                state_timing["cphf_graph_error"] = cphf.error
            omegas.append(float(omega.detach())); zs.append(z.to(coeff))
            results.append([None, None, None, None, omegas[-1], state_timing, int(z_metrics["iterations"])])
        # the last root's omega keeps the first feature pass's graph (its saved density stack) alive: dropped here, before
        # the Lagrangian pass and its backward (the reused THC quadratics keep only their own graphs)
        omega = gc_omega = rhs = None
        del fa, va, cphf, omega, gc_omega, rhs
        if release_caches:            # z-vectors done: the TDA kernels and the SCF caches are not read again
            _release_caches(ctx, tda, scf)
        # Lagrangians: one root -> one backward of ground + L; several -> the ground backward once, then each root
        part = time.perf_counter()
        separate_ground = roots != 1
        ground_terms = None

        ground_points = []                       # the runtime-precision point energy of the reported ground energy

        def ground_energy(f_frozen):
            points = functional.point_energy(*f_frozen)
            ground_points.append(points.detach())
            return ((h_leaf * frozen).sum() + (ref_leaf * (frozen - 0.5 * p0)).sum() + points + k_ground)

        def ground_adjoints():
            return frozen, frozen - 0.5 * p0

        if separate_ground:
            ground = ground_energy(features([frozen])[0])
            if analytic:
                nuclear, = torch.autograd.grad(ground, (live.positions,), retain_graph=roots > 0)
                h_adj, ref_adj = ground_adjoints()
            else:
                nuclear, h_adj, ref_adj = torch.autograd.grad(ground, (live.positions, h_leaf, ref_leaf),
                                                              retain_graph=roots > 0)
            ground_terms = (nuclear, h_adj, ref_adj)
            _sync(); timing["ground_backward_ms"] = 1000 * (time.perf_counter() - part)
            if roots == 0:
                results.append([nuclear, torch.zeros_like(coeff), h_adj, ref_adj, 0.0, {}, 0])
        for n, x in enumerate(xs):
            part = time.perf_counter()
            dz_half = co @ (zs[n] @ cv.mT)
            dz = -2.0 * (dz_half + dz_half.mT)                                   # -4 z : C_o^T F C_v = <F, D_z>
            del dz_half
            linear_density = dxs[n] + dz                                          # D_x + D_z
            del dz
            stack = [density, ts[n], linear_density] + ([] if separate_ground else [frozen])
            fb = features(stack)
            del stack
            vb, _ = potential(fb[0])
            kq = kqs[n]
            if kq is None:
                kq = k_tda_quadratic(getattr(live, "k_tda", live.k), co, cv, x, tables=k_tables).to(h_leaf)
            lagrangian = (fock_linear * linear_density).sum() + pair(vb, fb[2]) + xc_quadratic(fb[0], vb, fb[1]) + kq
            if not separate_ground:
                ground = ground_energy(fb[3])
            if analytic:
                nuclear, gc_lag = torch.autograd.grad(lagrangian if separate_ground else ground + lagrangian,
                                                      (live.positions, coeff), retain_graph=n + 1 < roots)
                h_adj = linear_density.detach()
                ref_adj = h_adj
                if not separate_ground:
                    h_g, r_g = ground_adjoints()
                    h_adj, ref_adj = h_adj + h_g, h_adj + r_g
            else:
                nuclear, gc_lag, h_adj, ref_adj = torch.autograd.grad(
                    lagrangian if separate_ground else ground + lagrangian,
                    (live.positions, coeff, h_leaf, ref_leaf), retain_graph=n + 1 < roots)
            del linear_density, lagrangian
            if separate_ground:
                nuclear, h_adj, ref_adj = (nuclear + ground_terms[0], h_adj + ground_terms[1],
                                           ref_adj + ground_terms[2])
            del fb, vb
            _sync(); results[n][5]["backward_ms"] = 1000 * (time.perf_counter() - part)
            results[n][:4] = [nuclear, gc_lag, h_adj, ref_adj]
    out, timing = _assemble_forces(ctx, coeff, density, fock, ground, [tuple(r) for r in results], timing, tick,
                                   energy_correction=_readout_correction(readout, ground_points[-1], timing))
    for n, z in enumerate(zs):              # the z-vectors (SCF orbitals), e.g. the next MD step's CG start
        out[n]["z_vector"] = z.detach()
    return out, timing


def split_force_lagrangian(ctx, release_caches):
    """MLES_FORCE_SPLIT: the excited-state force of a context without a kept geometry graph (the live-geometry rebuild
    regime, above force_graph_max_atoms) in two phases (_split_point_lagrangian_forces): every orbital derivative of the
    point Lagrangian (RHS, z-vector, dL/dC) on the SCF context, which is then released, and the live geometry rebuilt
    for one geometry-only backward.  "auto" (default): with release_caches from MLES_FORCE_LARGE_ATOMS atoms on (the
    141 GB H200 ran out of memory in the point Lagrangian's RHS pass after the rebuild at 1344-1536 atoms); "1": every
    context without a kept graph (checks at small sizes); "0": off.  The TM family pins 0."""
    mode = os.environ.get("MLES_FORCE_SPLIT", "auto").strip().lower()
    if mode == "0" or getattr(ctx, "tape", None) is not None or getattr(ctx, "b97_tiled", None) is None:
        return False
    if os.environ.get("MLES_EXCITED_POINT_LAGRANGIAN", "1") == "0":
        return False
    if mode == "1":
        return True
    from scripts.qm9_cs_runtime import force_graph_max_atoms, large_force_atoms
    natm = ctx.mol.natm
    return bool(release_caches) and natm >= large_force_atoms() and natm > force_graph_max_atoms()


def _scf_point_functional(ctx):
    """The point functional of the Lagrangian (TiledLiveDensityFunctional) on the SCF context's detached tiled grids,
    their AO caches and the cached cell J's ao-charge terms: the same values as the live functional at this geometry,
    with density derivatives only (no geometry graph, no rebuild)."""
    from scripts.qm9_tiled_fock import TiledLiveDensityFunctional
    grid, cell_grid = ctx.b97_tiled, getattr(ctx, "j_tiled", None)
    cell = getattr(ctx, "j_cell", None)
    terms = None
    if getattr(cell, "error", None) is not None and getattr(cell, "s_diag", None) is not None:
        terms = (cell.error, cell.s_diag)
    return TiledLiveDensityFunctional(
        ctx.model, ctx.row, ctx.positions, None, ctx.p0, live_overlap=ctx.overlap, grid=grid,
        ao_cache=getattr(grid, "ao_cache", None), cell_grid=cell_grid,
        cell_cache=None if cell_grid is None else getattr(cell_grid, "ao_cache", None), ao_terms=terms)


class _PointTerms:
    """The point-Lagrangian pieces of _point_lagrangian_forces for one point functional (see there)."""

    def __init__(self, functional):
        self.functional = functional

    def features(self, stack):
        rho, grad, cell = self.functional.point_features(torch.stack(stack), needs=[m.requires_grad for m in stack])
        return [(rho[i], grad[i], None if cell is None else cell[i]) for i in range(len(stack))]

    def detached_features(self, stack):
        """features() of detached matrices (a geometry-only pass) from one stack symmetrized and cast to the grids'
        GEMM precision slice by slice and saved once for both grids (TiledLiveDensityFunctional.presymmetric_stack;
        bit for bit the stack the batched passes save from an FP64 stack, without the FP64 stack, its symmetrized
        copy and the J grid's second copy; MLES_FORCE_SPLIT_STACK=0: the FP64 stack as features())."""
        stacked = None
        if os.environ.get("MLES_FORCE_SPLIT_STACK", "1") != "0" and hasattr(self.functional, "presymmetric_stack"):
            stacked = self.functional.presymmetric_stack(stack)
        if stacked is None:
            return self.features(stack)
        rho, grad, cell = self.functional.point_features(stacked, needs=[False] * len(stack), out_dtype=stack[0].dtype)
        return [(rho[i], grad[i], None if cell is None else cell[i]) for i in range(len(stack))]

    def potential(self, fp):
        leaves = [t for t in fp if t is not None]
        energy = self.functional.point_energy(*fp)
        grads = torch.autograd.grad(energy, leaves, create_graph=True, allow_unused=True)
        return [torch.zeros_like(t) if g is None else g for g, t in zip(grads, leaves)], energy

    @staticmethod
    def pair(v, f):
        return sum((a * b).sum() for a, b in zip(v, [t for t in f if t is not None]))

    def xc_quadratic(self, fp, v, ft):
        leaves = [t for t in fp if t is not None]
        hv = torch.autograd.grad(self.pair(v, ft), leaves, create_graph=True, allow_unused=True)
        return 2.0 * self.pair([torch.zeros_like(t) if g is None else g for g, t in zip(hv, leaves)], ft)


def _split_point_lagrangian_forces(ctx, scf, tda, amplitudes, timing, tick, *, z_tolerance, k_dtype=None, z_guess=None,
                                   release_caches=False):
    """_point_lagrangian_forces in two phases for contexts without a kept geometry graph (split_force_lagrangian).

    Phase 1, on the SCF context (its detached grids, AO caches and THC contexts; no live geometry): the numeric Fock,
    omega_n, the orbital RHS, the z-vectors and the orbital gradient dL_n/dC of each root's Lagrangian, all density
    derivatives (the point functional's derivatives in P are those of the live one at the same geometry).  Then the
    TDA kernels and SCF caches are released (release_caches) and the live geometry is rebuilt.  Phase 2: the same
    Lagrangian at fixed (detached) C, z and X, one geometry-only backward: no density cotangents, no orbital graph, and
    the ground density is the Lagrangian's density slice itself.  Same Lagrangian and outputs as the one-pass form up
    to FP32 rounding.  None (nothing changed) when the configuration has no point form."""
    from scripts.qm9_cs_force_terms import pcg
    from scripts.qm9_k_thc_linear import (k_context_dtype, k_context_to, k_ground_and_operator, k_spin_operator,
                                          k_tda_quadratic)
    from scripts.qm9_tiled_fock import density_slice_hint
    if not _point_form_supported(ctx):
        return None
    if k_dtype is None:
        k_dtype = getattr(torch, os.environ.get("MLES_EXCITED_K_DTYPE", "float32"))

    def as_dtype(k):
        return k if k is None or k_context_dtype(k) == k_dtype else k_context_to(k, k_dtype)

    def sym(m):
        return 0.5 * (m + m.mT)
    nocc = ctx.mol.nelectron // 2
    p0, refs = ctx.p0, ctx.references
    h, ref = ctx.h.detach(), refs.constant.detach()
    timing["force_split"] = True
    part = time.perf_counter()
    with torch.enable_grad():
        coeff = scf.coefficients.to(ctx.h).detach().requires_grad_(True)
        co, cv = coeff[:, :nocc], coeff[:, nocc:]
        density = 2 * co @ co.mT
        frozen = density.detach()
        readout = _precise_readout(ctx, frozen)              # (the SCF caches are still there)
        if release_caches:
            _release_before_presolve(ctx, tda, scf, timing)
        static = _scf_point_functional(ctx)
        terms = _PointTerms(static)
        k_ground = as_dtype(ctx.k)
        k_tda = getattr(ctx, "k_tda", None)
        k_tda = as_dtype(ctx.k if k_tda is None else k_tda)
        kdt = k_context_dtype(k_ground)
        k_op = k_spin_operator(k_ground, ((density - p0) * 0.5).to(kdt))           # differentiable in P
        fock_linear = h + ref + sym(k_op.to(h))
        k_tables = k_tda_quadratic(k_tda, co, cv, None)
        xs = [full_virtual_amplitude(ctx, tda, amplitude, cv).to(coeff) for amplitude in amplitudes]
        ts = [sym(co @ (x @ cv.mT)) for x in xs]
        dxs = [(cv @ x.mT) @ (cv @ x.mT).mT - co @ (x @ x.mT) @ co.mT for x in xs]
        roots = len(xs)
        fa = terms.features([density] + ts + dxs)
        va, ea = terms.potential(fa[0])
        with density_adjoints_only(), density_slice_hint([0]):
            v_xc, = torch.autograd.grad(ea, density, retain_graph=True)
        fock = (fock_linear + sym(v_xc)).detach()
        del v_xc
        _sync(); timing["shared_forward_ms"] = 1000 * (time.perf_counter() - part)
        cphf = cphf_action(tda.full, ctx)
        omegas, zs, kqs, results = [], [], [], []
        # MLES_FORCE_SPLIT_REUSE_RHS (default 1): L_n - omega_n = <F_lin, D_z> + pair(v, f(D_z))
        # (point features linear in the density, pair bilinear; the xc quadratic and the THC quadratic K_q are the same
        # terms in both), so dL_n/dC = d omega_n/dC (the right-hand side's gradient, kept) + d(that difference)/dC: the
        # orbital-gradient pass no longer re-differentiates K_q (a THC scalar backward) and the xc quadratic
        reuse_rhs = os.environ.get("MLES_FORCE_SPLIT_REUSE_RHS", "1") != "0"
        gc_omegas = []
        for n, x in enumerate(xs):
            state_timing = {}
            part = time.perf_counter()
            kq = k_tda_quadratic(k_tda, co, cv, x, tables=k_tables).to(h)
            kqs.append(None if reuse_rhs else kq)
            omega = ((fock_linear * dxs[n]).sum() + terms.pair(va, fa[1 + roots + n])
                     + terms.xc_quadratic(fa[0], va, fa[1 + n]) + kq)
            with density_adjoints_only():
                gc_omega, = torch.autograd.grad(omega, coeff, retain_graph=True)
            if reuse_rhs:
                gc_omegas.append(gc_omega.detach())
                del kq
            rhs = orbital_rotation_gradient(coeff, gc_omega, nocc).detach()
            _sync(); state_timing["rayleigh_rhs_ms"] = 1000 * (time.perf_counter() - part)
            part = time.perf_counter()
            z, z_metrics = pcg(cphf, rhs / 4, cphf_preconditioner(tda.full), tolerance=z_tolerance,
                               initial=None if z_guess is None else z_guess[n])
            _sync(); state_timing["z_vector_ms"] = 1000 * (time.perf_counter() - part)
            state_timing["cphf_graph_replays"] = getattr(cphf, "replays", 0)
            if getattr(cphf, "error", None):
                state_timing["cphf_graph_error"] = cphf.error
            omegas.append(float(omega.detach())); zs.append(z.to(coeff))
            results.append([None, None, None, None, omegas[-1], state_timing, int(z_metrics["iterations"])])
        omega = gc_omega = rhs = None
        del ea, cphf, omega, gc_omega, rhs
        if not reuse_rhs:
            del fa, va
        # dL_n/dC at the SCF geometry: L_n = <F_lin, D_x + D_z> + <v, f(D_x + D_z)> + 2 <H f(T), f(T)> + K_q (the ground
        # energy enters at the frozen density: no orbital gradient)
        linear_densities = []
        for n, x in enumerate(xs):
            part = time.perf_counter()
            dz_half = co @ (zs[n] @ cv.mT)
            dz = (-2.0) * (dz_half + dz_half.mT)
            linear_density = dxs[n] + dz
            del dz_half
            if reuse_rhs:
                fz = terms.features([dz])
                delta = (fock_linear * dz).sum() + terms.pair(va, fz[0])
                with density_adjoints_only():
                    gc_delta, = torch.autograd.grad(delta, coeff, retain_graph=n + 1 < roots)
                results[n][1] = (gc_omegas[n] + gc_delta).detach()
                gc_omegas[n] = None
                linear_densities.append(linear_density.detach())
                del fz, delta, gc_delta, dz
                _sync(); results[n][5]["orbital_gradient_ms"] = 1000 * (time.perf_counter() - part)
                continue
            fb = terms.features([density, ts[n], linear_density])
            vb, _ = terms.potential(fb[0])
            lagrangian = ((fock_linear * linear_density).sum() + terms.pair(vb, fb[2])
                          + terms.xc_quadratic(fb[0], vb, fb[1]) + kqs[n])
            with density_adjoints_only():
                gc_lag, = torch.autograd.grad(lagrangian, coeff, retain_graph=n + 1 < roots)
            results[n][1] = gc_lag.detach()
            linear_densities.append(linear_density.detach())
            del fb, vb, lagrangian, gc_lag
            _sync(); results[n][5]["orbital_gradient_ms"] = 1000 * (time.perf_counter() - part)
        if reuse_rhs:
            del fa, va
    ts = [t.detach() for t in ts]
    del k_op, fock_linear, k_tables, kqs, dxs, density, terms, static, k_ground, k_tda
    coeff = coeff.detach()
    co, cv = coeff[:, :nocc], coeff[:, nocc:]
    xs = [x.detach() for x in xs]
    # h and the reference operator enter phase 2 as geometry constants (their nuclear derivatives are the assembly's
    # local one-electron and K0 forces): their energy terms once here, so that release_caches can drop both nao^2
    # matrices before the live rebuild (MLES_FORCE_SPLIT_RELEASE_STATIC, default 1; 6 GiB at 20k AOs: W512 ran out of
    # memory by 4 GiB in the trunk recomputation of the geometry backward)
    static_ground = ((h * frozen).sum() + (ref * (frozen - 0.5 * p0)).sum()).detach()
    static_linear = [((h + ref) * d).sum().detach() for d in linear_densities]
    if release_caches:                # z-vectors and orbital gradients done: the SCF side is not read again
        _release_caches(ctx, tda, scf)
        if os.environ.get("MLES_FORCE_SPLIT_RELEASE_STATIC", "1") != "0":
            from scripts.qm9_cs_runtime import energy_constant
            ctx._energy_constant = energy_constant(ctx)    # (reads h: kept for the assembly's reported energy)
            h = ref = None
            ctx.h = ctx.h.new_empty(0)                     # (dtype / device for .to(ctx.h); no matrix reads remain)
            for name in ("constant", "v_k0"):
                if torch.is_tensor(getattr(refs, name, None)):
                    setattr(refs, name, getattr(refs, name).new_empty(0))
        import gc
        gc.collect()
    # Phase 2: the live geometry, one geometry-only backward per root (C, z, X fixed)
    part = time.perf_counter()
    live = LiveGeometry(ctx, k_dtype=k_dtype)
    _sync(); timing["live_preparation_ms"] = 1000 * (time.perf_counter() - part)
    if live.tiled is None or not live.tiled.supports_points:
        raise RuntimeError("split force Lagrangian: the live functional has no point form")
    terms = _PointTerms(live.tiled)
    part = time.perf_counter()
    separate_ground = roots != 1
    ground_points = []
    with torch.enable_grad():
        kdt = k_context_dtype(live.k)
        merged = k_ground_and_operator(live.k, ((frozen - p0) * 0.5).to(kdt))
        if merged is not None:
            k_energy, k_op = merged
            k_ground = 2.0 * k_energy.double()
        else:
            k_op = k_spin_operator(live.k, ((frozen - p0) * 0.5).to(kdt))
            k_ground = 2.0 * live.k._single_operator_energy(((frozen - p0) * 0.5).to(kdt), operator=False)[0].double()
        k_linear = sym(k_op.to(frozen))                  # the live part of the Fock-linear terms (h, ref: constants)
        live_k_tda = getattr(live, "k_tda", live.k)
        live_tables = k_tda_quadratic(live_k_tda, co, cv, None)

        def ground_energy(points):
            ground_points.append(points.detach())
            return static_ground + points + k_ground
        ground_terms = ground = None
        if separate_ground:
            fg = terms.detached_features([frozen])[0]
            ground = ground_energy(static_point_energy(terms, fg))
            nuclear, = torch.autograd.grad(ground, (live.positions,), retain_graph=roots > 0)
            ground_terms = (nuclear, frozen, frozen - 0.5 * p0)
            del fg
            _sync(); timing["ground_backward_ms"] = 1000 * (time.perf_counter() - part)
        for n, x in enumerate(xs):
            part = time.perf_counter()
            linear_density = linear_densities[n]
            fb = terms.detached_features([frozen, ts[n], linear_density])
            vb, eb = terms.potential(fb[0])
            kq = k_tda_quadratic(live_k_tda, co, cv, x, tables=live_tables).to(frozen)
            lagrangian = (static_linear[n] + (k_linear * linear_density).sum() + terms.pair(vb, fb[2])
                          + terms.xc_quadratic(fb[0], vb, fb[1]) + kq)
            if not separate_ground:
                ground = ground_energy(eb)
                lagrangian = ground + lagrangian
            nuclear, = torch.autograd.grad(lagrangian, (live.positions,), retain_graph=n + 1 < roots)
            h_adj = ref_adj = linear_density
            if separate_ground:
                nuclear, h_adj, ref_adj = (nuclear + ground_terms[0], h_adj + ground_terms[1],
                                           ref_adj + ground_terms[2])
            else:
                h_adj, ref_adj = h_adj + frozen, ref_adj + (frozen - 0.5 * p0)
            del fb, vb, eb, kq, lagrangian
            linear_densities[n] = None
            _sync(); results[n][5]["backward_ms"] = 1000 * (time.perf_counter() - part)
            results[n][0], results[n][2], results[n][3] = nuclear, h_adj, ref_adj
    out, timing = _assemble_forces(ctx, coeff, frozen, fock, ground, [tuple(r) for r in results], timing, tick,
                                   energy_correction=_readout_correction(readout, ground_points[-1], timing))
    for n, z in enumerate(zs):
        out[n]["z_vector"] = z.detach()
    return out, timing


def static_point_energy(terms, f):
    """Phi(f) of a point-feature triple (the ground energy's point term)."""
    return terms.functional.point_energy(*f)


def _point_form_supported(ctx):
    """TiledLiveDensityFunctional.supports_points for the context's model, without building the functional: no
    Equiformer ML-J readout, a cell J on the B97 points or on its own learned grid (ao charge) and not neutralized."""
    model = ctx.model
    if model.j is not None and hasattr(model.j, "inner"):
        return False
    cell = model.j_cell
    if cell is None:
        return True
    if cell.points != "b97":
        return False
    ao_charge = getattr(cell, "charge", None) == "ao"
    if ao_charge:
        return getattr(ctx, "j_tiled", None) is not None
    return not cell.neutralize


def _release_before_presolve(ctx, tda, scf, timing):
    """The SCF state the split force (_split_point_lagrangian_forces) reads neither in its orbital phase nor later: the
    SCF density / Fock and the deferred eigensystem, the FP64 ladder / readout engines and the Fock graph, the smooth
    penalty (in h already) and the trunk's Wigner-D matrices of the context's forward; with
    MLES_FORCE_LARGE_DROP_AO_CACHE=1 (default) also the B97 / J tile AO caches (the orbital phase and the z-vector
    then evaluate AO values on the fly), as _release_before_rebuild."""
    before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    for name in ("density", "fock"):
        if hasattr(scf, name):
            setattr(scf, name, None)
    if hasattr(scf, "release_eigensystem"):
        scf.release_eigensystem()
    for name in ("_k64", "_fused64", "_readout64"):
        if hasattr(ctx, name):
            setattr(ctx, name, None)
    if hasattr(ctx, "_drop_fock_graph"):
        ctx._drop_fock_graph()
    if getattr(ctx, "smooth", None) is not None:
        ctx.smooth.penalty = None
    model = getattr(ctx, "model", None)
    roots = [model] if isinstance(model, torch.nn.Module) else [v for v in vars(model).values()
                                                                 if isinstance(v, torch.nn.Module)] if model else []
    for root in roots:
        for module in root.modules():
            if type(module).__name__ == "SO3Rotation" and getattr(module, "wigner", None) is not None:
                module.wigner = module.wigner_inv = None
    if os.environ.get("MLES_FORCE_LARGE_DROP_AO_CACHE", "1") != "0":
        for grid in (getattr(ctx, "b97_tiled", None), getattr(ctx, "j_tiled", None)):
            if grid is not None and getattr(grid, "ao_cache", None) is not None:
                grid.ao_cache = None
        for kernel in (getattr(tda, "b97", None), getattr(tda, "b97_tiled", None), getattr(tda, "j", None)):
            if kernel is not None and getattr(kernel, "cache", None) is not None:
                kernel.cache = None
    import gc
    gc.collect()
    if torch.cuda.is_available():
        timing["released_before_presolve_gib"] = (before - torch.cuda.memory_allocated()) / 2**30


def _precise_readout(ctx, frozen):
    """The FP64 grid-term energy at the frozen density for the reported energies (qm9_cs_runtime.energy_readout_mode),
    or None (mode "runtime", or no tiled SCF caches)."""
    from scripts.qm9_cs_runtime import energy_readout_mode
    if energy_readout_mode() != "fp64" or not hasattr(ctx, "precise_point_energy"):
        return None
    return ctx.precise_point_energy(frozen.detach())


def _readout_correction(readout, points, timing):
    """Reported-energy correction readout - (the force pass's point energy); 0 without a readout."""
    if readout is None:
        return 0.0
    correction = float(readout) - float(points.detach() if hasattr(points, "detach") else points)
    timing["energy_readout_correction_ha"] = correction
    return correction


def _release_before_rebuild(ctx, tda, scf, timing):
    """Excited-state forces above force_graph_max_atoms (the live-geometry rebuild regime; MLES_FORCE_LARGE_ATOMS) with
    release_caches: before the live trunk / grids / THC context are rebuilt, free the SCF-context memory the force does
    not read again (MLES_FORCE_LARGE_RELEASE_EARLY, default 1): the SCF density / Fock and the deferred eigensystem (the
    Lagrangian forms its own from the orbitals), the FP64 precision-ladder engines and the readout engine, the smooth
    penalty (in h already), and (MLES_FORCE_LARGE_DROP_AO_CACHE, default 1) the B97 / J tile AO caches: the z-vector's
    kernels then evaluate the AO values on the fly.  The 141 GB H200 ran out of memory in the point Lagrangian's first
    feature pass at 1536 water atoms with ~70 GiB of SCF state still held (130.8 GiB + 8.9)."""
    from scripts.qm9_cs_runtime import force_graph_max_atoms, large_force_atoms
    natm = ctx.mol.natm
    if (natm < large_force_atoms() or getattr(ctx, "tape", None) is not None or natm <= force_graph_max_atoms()
            or os.environ.get("MLES_FORCE_LARGE_RELEASE_EARLY", "1") == "0"):
        return
    before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    for name in ("density", "fock"):
        if hasattr(scf, name):
            setattr(scf, name, None)
    if hasattr(scf, "release_eigensystem"):
        scf.release_eigensystem()
    for name in ("_k64", "_fused64", "_readout64"):
        if hasattr(ctx, name):
            setattr(ctx, name, None)
    if hasattr(ctx, "_drop_fock_graph"):
        ctx._drop_fock_graph()
    if getattr(ctx, "smooth", None) is not None:
        ctx.smooth.penalty = None
    # the trunk's per-edge Wigner-D matrices of the context's forward (SO3Rotation.wigner / wigner_inv: 4.4 GB at 1536
    # water atoms) are set again by the live trunk's forward
    model = getattr(ctx, "model", None)
    roots = [model] if isinstance(model, torch.nn.Module) else [v for v in vars(model).values()
                                                                 if isinstance(v, torch.nn.Module)] if model else []
    for root in roots:
        for module in root.modules():
            if type(module).__name__ == "SO3Rotation" and getattr(module, "wigner", None) is not None:
                module.wigner = module.wigner_inv = None
    if os.environ.get("MLES_FORCE_LARGE_DROP_AO_CACHE", "1") != "0":
        for grid in (getattr(ctx, "b97_tiled", None), getattr(ctx, "j_tiled", None)):
            if grid is not None and getattr(grid, "ao_cache", None) is not None:
                grid.ao_cache = None
        for kernel in (getattr(tda, "b97", None), getattr(tda, "b97_tiled", None), getattr(tda, "j", None)):
            if kernel is not None and getattr(kernel, "cache", None) is not None:
                kernel.cache = None
    import gc
    gc.collect()
    if torch.cuda.is_available():
        timing["released_before_rebuild_gib"] = (before - torch.cuda.memory_allocated()) / 2**30


def _release_caches(ctx, tda, scf=None):
    if tda is not None and hasattr(tda, "release_kernels"):
        tda.release_kernels()
    ctx.release_scf_caches()
    from scripts.qm9_cs_runtime import large_force_atoms
    if scf is not None and ctx.mol.natm >= large_force_atoms():
        # large systems: the SCF state the rest of the force never reads (the Lagrangian has its own density and Fock
        # matrix; the smooth metric's penalty matrix is in h already): 3 x nao^2 FP64, 7 GB at 17k AOs
        for name in ("density", "fock"):
            if hasattr(scf, name):
                setattr(scf, name, None)
        if hasattr(scf, "release_eigensystem"):
            scf.release_eigensystem()
        if getattr(ctx, "smooth", None) is not None:
            ctx.smooth.penalty = None


def _ground_point_forces(ctx, scf, live, timing, tick, tda=None):
    """The S0-only Lagrangian (no roots) of _point_lagrangian_forces without its excited-state machinery.

    With no roots the Lagrangian is the ground energy at the frozen density P = 2 C_o C_o^T: its learned nuclear
    term is one backward of E_B97 + E_J + E_K at fixed P, the h / reference adjoints are P and P - P0/2, and the
    ground Pulay weight 1/2 P F P needs the Fock matrix at P only numerically.  P is the SCF's converged input density
    and F its last Fock (MLES_S0_FORCE_DENSITY=input, TM family); with =output (default), P = 2 C_o C_o^T and F the context's cached
    SCF builder at P (one value-only build) instead of a live K operator and a create_graph point pass with their
    graphs (the same operator up to FP32 rounding: <= 0.01 meV/A).  MLES_S0_SCF_FOCK=0 restores the general path."""
    functional = live.tiled
    nocc = ctx.mol.nelectron // 2
    p0 = ctx.p0
    refs = ctx.references
    part = time.perf_counter()
    from scripts.qm9_k_thc_linear import k_context_dtype
    coeff = scf.coefficients.to(ctx.h).detach()
    if (os.environ.get("MLES_S0_FORCE_DENSITY", "output") == "input" and getattr(scf, "fock", None) is not None
            and tuple(scf.density.shape) == tuple(ctx.h.shape) and tuple(scf.fock.shape) == tuple(ctx.h.shape)):
        # The SCF's converged input density P_in (the one whose residual passed the tolerance) with its own Fock F(P_in),
        # already built: W = P_in F(P_in) P_in / 2 is consistent, no extra Fock build.  The output density
        # P_out = 2 C_o C_o^T (eigenvectors of F(P_in)) needs a fresh F(P_out) for its Pulay weight (F(P_in) with P_out:
        # 0.2-0.6 meV/A off).  The two differ at the SCF tolerance (TM 40-97 atoms at 5e-7: 0.12-0.35 meV/A RMS); against
        # a 1e-9 SCF, P_in is the closer one (0.08-0.15 vs 0.11-0.22 meV/A RMS; RTX 5090, MATHAT / GIJGUC / DACHEY).
        # MLES_S0_FORCE_DENSITY=input is the TM family default (scripts/runtime_model.py); M1 keeps =output.
        frozen = 0.5 * (scf.density + scf.density.mT).to(ctx.h).detach()
        fock = scf.fock.to(ctx.h)
    else:
        co = coeff[:, :nocc]
        frozen = 2 * co @ co.mT
        builds = len(ctx.fock_ms)
        fock = ctx.fock(frozen).to(ctx.h)          # numeric Fock at P (ground Pulay weight)
        del ctx.fock_ms[builds:]                   # not an SCF build
    readout = _precise_readout(ctx, frozen)        # (before the SCF caches are released)
    if tda is not None:                            # release_caches: the SCF caches are not read again
        _release_caches(ctx, tda, scf)
    kdt = k_context_dtype(live.k)
    h, ref = ctx.h.detach(), refs.constant.detach()
    _sync(); timing["shared_forward_ms"] = 1000 * (time.perf_counter() - part)
    part = time.perf_counter()
    with torch.enable_grad():
        k_ground = 2.0 * live.k._single_operator_energy(((frozen - p0) * 0.5).to(kdt), operator=False)[0].double()
        rho, grad, cell = functional.point_features(frozen[None])
        points = functional.point_energy(rho[0], grad[0], None if cell is None else cell[0])
        nuclear, = torch.autograd.grad(points + k_ground, live.positions)
    # the same value as h:P + ref:(P - P0/2) + E_B97+J[P] + E_K[P] of the general path, term order kept
    ground = (h * frozen).sum() + (ref * (frozen - 0.5 * p0)).sum() + points.detach() + k_ground.detach()
    _sync(); timing["ground_backward_ms"] = 1000 * (time.perf_counter() - part)
    results = [(nuclear, None, frozen, frozen - 0.5 * p0, 0.0, {}, 0)]
    return _assemble_forces(ctx, coeff, frozen, fock, ground, results, timing, tick,
                            energy_correction=_readout_correction(readout, points, timing))


def _defer_force_syncs(ctx):
    """MLES_FORCE_DEFER_SYNC (default 1; TM family 0): the local runtime's force assembly queues every device term
    (Pulay weight, local one-electron forces, K0 operator force) before its first host read, then does the host-only
    terms (nuclear repulsion, dispersion, energy constant) while the device runs them, and reads everything back once
    (the projector checks of the Pulay weight are evaluated then, raising as before).  The same kernels and the same
    numbers; 0: the terms one after the other, each read back before the next is queued."""
    return (os.environ.get("MLES_FORCE_DEFER_SYNC", "1") != "0"
            and getattr(ctx.references, "local", None) is not None and ctx.device.type == "cuda"
            and getattr(ctx, "smooth", None) is None)


def _assemble_forces_deferred(ctx, coeff, density, fock, ground, results, timing, tick, energy_correction=0.0):
    """_assemble_forces on the local runtime with one host read-back (see _defer_force_syncs)."""
    from scripts.qm9_cs_runtime import energy_constant, ctx_dispersion
    from model.hybrid.restricted_force_state import restricted_pulay_density_deferred
    nocc = ctx.mol.nelectron // 2
    refs = ctx.references
    p_frozen = density.detach()
    metric = getattr(ctx, "metric", ctx.overlap)
    w_ground, check = restricted_pulay_density_deferred(p_frozen, fock.detach().to(p_frozen), metric.to(p_frozen),
                                                        nocc)
    w_ground = w_ground.to(coeff)
    queued = []
    for nuclear, gc_lag, h_adj, ref_adj, omega, state_timing, z_iterations in results:
        tick_state = time.perf_counter()
        w = w_ground if gc_lag is None else overlap_multiplier(coeff.detach(), gc_lag.detach()) + w_ground
        pr_dev = (0.5 * (ref_adj + ref_adj.mT)).detach()
        local = refs.local.forces(0.5 * (h_adj + h_adj.mT).detach(), w.detach(), reference=ctx.p0,
                                  host_energies=False)
        k0 = refs.k0_operator_force(pr_dev, host=False)
        queued.append((nuclear, local, k0, omega, state_timing, z_iterations, tick_state))
    # host-only terms while the device runs the queued force terms (the local runtime's E_nn force is in the local
    # one-electron pair term: no PySCF nuclear-repulsion gradient)
    dispersion = -ctx_dispersion(ctx).gradient_ha_per_bohr
    ground_energy = float(ground.detach()) + energy_constant(ctx) + float(energy_correction)
    check()
    out = []
    for nuclear, local, k0, omega, state_timing, z_iterations, tick_state in queued:
        learned = -nuclear.detach().double().cpu().numpy()
        fh, fp = local["core"].cpu().numpy(), local["pulay"].cpu().numpy()
        k0 = k0.double().cpu().numpy()
        total = (learned + fh + fp + 0.0 + k0 + 0.0 + dispersion)
        state_timing["one_electron_reference_ms"] = 1000 * (time.perf_counter() - tick_state)
        out.append(dict(force=total, omega_ha=omega, energy_ha=ground_energy + omega, ground_energy_ha=ground_energy,
                        timing_ms=state_timing, z_iterations=z_iterations,
                        components=dict(learned=learned, one_electron=fh, pulay=fp, j0=0.0, k0=k0)))
    timing["total_ms"] = 1000 * (time.perf_counter() - tick)
    return out, timing


def _assemble_forces(ctx, coeff, density, fock, ground, results, timing, tick, energy_correction=0.0):
    """Total forces per state from the Lagrangian adjoints (nuclear, dL/dC, h and reference adjoints).
    ``energy_correction``: added to the reported ground / state energies (the FP64 grid-term readout, _precise_readout:
    readout - the force pass's FP32-GEMM point energy); the forces are unchanged."""
    if _defer_force_syncs(ctx):
        return _assemble_forces_deferred(ctx, coeff, density, fock, ground, results, timing, tick,
                                         energy_correction=energy_correction)
    from model.hybrid.d3bj_dispersion import dispersion as chg_dispersion   # the functional's dispersion
    from scripts.qm9_cs_force_terms import known_stationary_force_terms
    nocc = ctx.mol.nelectron // 2
    refs = ctx.references
    part = time.perf_counter()
    from pyscf.grad import rhf as rhf_grad
    nuclear_repulsion = -rhf_grad.grad_nuc(ctx.mol)
    dispersion = -chg_dispersion(ctx.mol.atom_charges(), ctx.positions.cpu().numpy()).gradient_ha_per_bohr
    from model.hybrid.restricted_force_state import restricted_pulay_density
    p_frozen = density.detach()
    metric = getattr(ctx, "metric", ctx.overlap)
    w_ground = restricted_pulay_density(p_frozen, fock.detach().to(p_frozen), metric.to(p_frozen), nocc).to(coeff)
    # Total energy: `ground` (h:P + ref:(P - P0/2) + E_learned at the converged P) + qm9_cs_runtime.energy_constant.
    from scripts.qm9_cs_runtime import energy_constant
    ground_energy = float(ground.detach()) + energy_constant(ctx) + float(energy_correction)
    out = []
    for nuclear, gc_lag, h_adj, ref_adj, omega, state_timing, z_iterations in results:
        tick_state = time.perf_counter()
        w = w_ground if gc_lag is None else overlap_multiplier(coeff.detach(), gc_lag.detach()) + w_ground
        if getattr(ctx, "smooth", None) is not None:      # metric / penalty derivatives back onto dS
            w = ctx.smooth.pulay(w.detach(), (0.5 * (h_adj + h_adj.mT)).detach())
        ph_dev = (0.5 * (h_adj + h_adj.mT)).detach()
        pr_dev = (0.5 * (ref_adj + ref_adj.mT)).detach()
        local_terms = getattr(refs, "local", None) is not None
        # the local runtime reads the device adjoints (no host round trip: the K0 force launches queue behind the
        # Lagrangian backward); the dense one-electron / exact J0 branch needs host arrays
        ph = ph_dev if local_terms else ph_dev.cpu().numpy()
        pr = pr_dev if local_terms else pr_dev.cpu().numpy()
        # MLES_FORCE_THREADS=1 (opt-in, default 0): the K0 operator force (pair-RI backward) in a second host thread
        # while this one forms the local one-electron forces (both launch-bound, independent, one stream).  No gain
        # measured (RTX 5090 and B200 F4 frames within +-0.3 %): the GIL serializes the two launch loops
        k0_thread = None
        if getattr(refs, "local", None) is not None and os.environ.get("MLES_FORCE_THREADS", "0") == "1":
            import threading
            k0_box = {}

            def k0_job():
                try:
                    k0_box["value"] = refs.k0_operator_force(pr)
                except BaseException as error:      # noqa: BLE001  (re-raised in the caller)
                    k0_box["error"] = error
            k0_thread = threading.Thread(target=k0_job, name="k0-force")
            k0_thread.start()
        if getattr(refs, "local", None) is not None:
            # ctx.h = T + V_NA holds V_J0 and ref_adj = h_adj - P0/2, so the h, J0 and nuclear terms are the
            # ground-state reference force at P = ph: -d/dR [Tr(ph T) + Tr((ph - P0/2) V_NA) + 1/2 Tr(P0 V_nuc) + E_nn]
            local = refs.local.forces(0.5 * (h_adj + h_adj.mT).detach(), w.detach(), reference=ctx.p0)
            fh, fp, j0, nuclear_terms = local["core"].cpu().numpy(), local["pulay"].cpu().numpy(), 0.0, 0.0
        else:
            fh, fp, _, _ = known_stationary_force_terms(ctx.cpu, ph, w.detach().cpu().numpy())
            j0 = refs.j0.force(pr)
            j0 = j0.get() if hasattr(j0, "get") else np.asarray(j0)
            nuclear_terms = nuclear_repulsion
        if k0_thread is not None:
            k0_thread.join()
            if "error" in k0_box:
                raise k0_box["error"]
            k0 = k0_box["value"]
        else:
            k0 = refs.k0_operator_force(pr)
        total = (-nuclear.detach().double().cpu().numpy() + fh + fp + j0 + k0 + nuclear_terms + dispersion)
        state_timing["one_electron_reference_ms"] = 1000 * (time.perf_counter() - tick_state)
        out.append(dict(force=total, omega_ha=omega, energy_ha=ground_energy + omega, ground_energy_ha=ground_energy,
                        timing_ms=state_timing, z_iterations=z_iterations,
                        components=dict(learned=-nuclear.detach().double().cpu().numpy(), one_electron=fh,
                                        pulay=fp, j0=j0, k0=k0)))
    timing["total_ms"] = 1000 * (time.perf_counter() - tick)
    return out, timing
