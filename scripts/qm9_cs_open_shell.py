#!/usr/bin/env python3
"""Open-shell (UKS) runtime and total-energy readout for the linear B97 + THC-K + cell-J model.

Spin resolution of the closed-shell runtime (scripts/qm9_cs_runtime.GeometryContext, tiled execution):

* B97 (full wB97X-D semilocal integrand) on (rho_alpha, rho_beta): scripts.qm9_tiled_fock.UnrestrictedFockEngine;
* learned J (Gaussian-cell J on the J grid) of the total density, added to both spins;
* learned THC exchange per spin, E_dK = E[P_a - P0/2] + E[P_b - P0/2] (closed shell: 2 E[(P - P0)/2]);
* K0 reference affine in the total density: v_K0 : (P_a + P_b - P0/2), the same operator for both spins;
* one-electron h (local mode: T + V_NA, V_NA = V_nuc + J[P0]).

Total energy E = tr(P h) + ref : (P - P0/2) + E_B97 + E_cellJ + E_dK + qm9_cs_runtime.energy_constant (E_nn,
-(P0|P0)/2 in local mode, CHG),
the same readout as scripts/qm9_cs_excited_force (ground_energy_ha).  The unrestricted SCF is DIIS in a canonical
orthonormal frame (aufbau occupations n_alpha, n_beta).

Usage (ΔSCF on the GMTKN55 H/C/N/O/F IP/EA/DIP manifest of scripts/build_gmtkn55_ipea_manifest.py):
  qm9_cs_open_shell.py <checkpoint> data/manifests/gmtkn55_ipea_hcnof_20261010.json --output rows.jsonl
"""
from __future__ import annotations

import argparse
import os
import json
import time
from pathlib import Path

import numpy as np

HA_KCAL = 627.509474


class UnrestrictedFock:
    """(E, F_alpha, F_beta) of spin densities on a tiled GeometryContext.  ``precise``: FP64 tiled B97 / J point
    passes without the AO cache and FP64 THC K (as GeometryContext.fock_precise): the energy readout of finite-difference
    checks and the Fock of the force's Pulay density."""

    def __init__(self, ctx, precise=False):
        import torch
        from scripts.qm9_tiled_fock import UnrestrictedFockEngine
        if getattr(ctx, "b97_tiled", None) is None:
            raise ValueError("the open-shell runtime needs the tiled B97 execution (linear runtime)")
        self.ctx, self.torch = ctx, torch
        kw = dict(gemm_dtype=None, use_cache=False, reference_fp64=True) if precise else {}
        self.engine = UnrestrictedFockEngine(ctx.b97_tiled, ml_j=ctx.j, cell_j=ctx.j_cell, reference=ctx.p0, **kw)
        self.k, self.k_dtype = ctx.k, torch.float32
        if precise:
            from scripts.qm9_k_thc_linear import k_context_to
            self.k, self.k_dtype = k_context_to(ctx.k, torch.float64), torch.float64
        from scripts.qm9_cs_runtime import energy_constant
        self.constant = energy_constant(ctx)
        # no learned J (comparison mode, e.g. a TM model with j_mode="exact"): exact J[P_a + P_b] on both spins and
        # E_J = (P|P)/2, as the closed-shell GeometryContext.fock (h is then the bare T + V_nuc)
        self.exact_j = ctx.j is None and getattr(ctx, "j_cell", None) is None
        self.builds = 0

    def __call__(self, alpha, beta):
        torch, ctx = self.torch, self.ctx
        with torch.no_grad():
            alpha, beta = 0.5 * (alpha + alpha.mT), 0.5 * (beta + beta.mT)
            e_points, v_a, v_b = self.engine(alpha, beta)
            half = 0.5 * ctx.p0
            spins = torch.stack((alpha - half, beta - half)).to(self.k_dtype)
            e_k, v_k = self.k._single_operator_energy(spins, operator=True)
            ref = ctx.references.constant
            total = alpha + beta
            parts = dict(one_electron=float((total * ctx.h).sum()), reference=float((ref * (total - half)).sum()),
                         k_learned=float(e_k.double().sum()), constant=self.constant, **self.engine.last_parts)
            self.last_parts = parts
            energy = (parts["one_electron"] + parts["reference"] + float(e_points) + parts["k_learned"]
                      + self.constant)
            base = ctx.h + ref
            if self.exact_j:
                j = ctx.references.coulomb(total).to(base)
                parts["j_exact"] = 0.5 * float((total.to(j) * j).sum())
                energy += parts["j_exact"]
                base = base + j
            fa = base + v_a.to(base) + v_k[0].to(base)
            fb = base + v_b.to(base) + v_k[1].to(base)
        self.builds += 1
        return energy, 0.5 * (fa + fa.mT), 0.5 * (fb + fb.mT)


def closed_shell_energy(ctx, density):
    """Total energy of a closed-shell AO density through the open-shell path (P_alpha = P_beta = P/2)."""
    fock = UnrestrictedFock(ctx)
    return fock(0.5 * density, 0.5 * density)[0]


class UKSState:
    def __init__(self, energy, densities, coefficients, energies, occupations, iterations, converged, residual):
        self.lindep = {}
        self.energy, self.densities, self.coefficients = energy, densities, coefficients
        self.energies, self.occupations = energies, occupations
        self.iterations, self.converged, self.residual = iterations, converged, residual


def uks_scf(ctx, nalpha, nbeta, *, tolerance=3e-5, energy_tolerance=2e-8, maximum_iterations=200,
            lindep_threshold=None, diis_start=2, diis_history=8, damping=0.3, damping_steps=4, guess=None,
            stall_window=40, precise=False):
    """Unrestricted SCF with the learned operators: DIIS in an orthonormal frame of the SCF metric, aufbau
    occupations (n_alpha, n_beta).  ``precise``: FP64 operators (UnrestrictedFock precise=True) instead of the
    runtime's FP32 ones, for states whose FP32 residual floor (~1e-6) leaves a soft orbital rotation unconverged
    (checks).

    Near-null overlap directions ("auto" semantics of the closed-shell GeometryContext.scf):
      * ``lindep_threshold`` a number: hard canonical cutoff X = U s^-1/2 over s > threshold;
      * None ("auto"): full basis (s > 1e-10) below AUTO_LINDEP_MIN_ATOMS atoms; from there on, with
        MLES_LINDEP_MODE=smooth (the default), the smooth metric of scripts/smooth_metric.py through
        GeometryContext.enable_smooth_metric (from MLES_SMOOTH_MIN_ATOMS atoms on, default 30, as the closed shell):
        S~ = f(S) is the metric (X = U f(s)^-1/2, full dimension) and
        lambda(S) joins the one-electron operator, so both spin Fock matrices carry it and the energy contains
        Tr[(P_a + P_b) lambda]; the tau ladder MLES_SMOOTH_TAUS is the closed-shell one (sticky per composition,
        the next tau when the SCF stalls: no residual improvement by 10% over ``stall_window`` iterations, or no
        convergence); with MLES_LINDEP_MODE=hard the cutoff AUTO_LINDEP_THRESHOLD (1e-4).
    The state's ``lindep`` dict records the treatment (threshold or "smooth", removed directions, tau, softened
    directions, smallest overlap eigenvalue, tau restarts).
    UKS forces in smooth mode: uks_forces (SmoothMetric.pulay of W = sum_sigma P_sigma F_sigma P_sigma)."""
    import torch
    from scripts.qm9_cs_dense_scf import _fallback_settings
    from scripts.qm9_cs_runtime import (AUTO_LINDEP_MIN_ATOMS, AUTO_LINDEP_THRESHOLD, _SMOOTH_TAUS, lindep_mode,
                                        smooth_min_atoms, smooth_tau_ladder)
    fock = UnrestrictedFock(ctx, precise=precise)
    counts = (int(nalpha), int(nbeta))
    loop = dict(tolerance=tolerance, energy_tolerance=energy_tolerance, maximum_iterations=maximum_iterations,
                diis_start=diis_start, diis_history=diis_history, damping=damping, damping_steps=damping_steps)
    if lindep_threshold is None:
        # an explicit MLES_LINDEP_THRESHOLD (a number, e.g. 1e-3 for the TM hard cut) is the hard cutoff here too, as
        # for the closed-shell SCF through check_qm9_cs_linear_runtime.configure
        value = os.environ.get("MLES_LINDEP_THRESHOLD", "auto").strip().lower()
        if value not in ("", "auto", "none"):
            lindep_threshold = float(value)
    if lindep_threshold is None and lindep_mode() == "smooth" and ctx.mol.natm >= smooth_min_atoms():
        key = tuple(int(z) for z in ctx.mol.atom_charges())
        taus = _SMOOTH_TAUS.get(key) or smooth_tau_ladder()
        start, restarts = guess, 0
        for index, tau in enumerate(taus):
            last = index == len(taus) - 1
            smooth = ctx.enable_smooth_metric(tau)
            x = smooth.u / smooth.f.sqrt()[None, :]          # S~-orthonormal frame (S~ = U f(s) U^T)
            state = _uks_loop(fock, ctx, x, ctx.metric.double(), counts, start,
                              stall_window=None if last else stall_window,
                              fallback_window=_fallback_settings()[0] if last else None, **loop)
            if last:
                state = _uks_fallback(fock, ctx, x, ctx.metric.double(), counts, state, loop)
                state = _uks_stall_fallback(ctx, x, ctx.metric.double(), counts, state, loop)
            if state.converged or last:
                _SMOOTH_TAUS[key] = taus[index:]
                break
            restarts += 1
            start = state.densities
        state.lindep = dict(lindep_threshold="smooth", lindep_removed=0, smooth_tau=smooth.tau,
                            smooth_softened=smooth.softened, smooth_smin=smooth.smin, smooth_restarts=restarts,
                            **getattr(state, "fallback", {}))
        return state
    ctx.disable_smooth_metric()
    if lindep_threshold is None:
        from scripts.qm9_cs_runtime import auto_lindep_threshold
        lindep_threshold = auto_lindep_threshold(ctx.mol.natm) or 1e-10      # (MLES_AUTO_LINDEP_THRESHOLD)
    s_mat = ctx.overlap.double()
    s, u = torch.linalg.eigh(s_mat)
    keep = s > lindep_threshold
    x = u[:, keep] / s[keep].sqrt()
    state = _uks_loop(fock, ctx, x, s_mat, counts, guess, stall_window=None,
                      fallback_window=_fallback_settings()[0], **loop)
    state = _uks_fallback(fock, ctx, x, s_mat, counts, state, loop)
    state = _uks_stall_fallback(ctx, x, s_mat, counts, state, loop)
    state.lindep = dict(lindep_threshold=float(lindep_threshold), lindep_removed=int((~keep).sum()),
                        smin=float(s[0]), **getattr(state, "fallback", {}))
    return state


def _uks_loop(fock, ctx, x, s_mat, counts, guess, *, tolerance, energy_tolerance, maximum_iterations, diis_start,
              diis_history, damping, damping_steps, stall_window=None, fallback_window=None, fallback_floor=5e-5,
              shift=0.0, handoff=None):
    """DIIS UKS iterations in the frame ``x`` (x^T S x = I for the metric ``s_mat``); with ``stall_window`` the loop
    gives up (unconverged) when the residual has not improved by 10% for that many iterations, with
    ``fallback_window`` likewise but only while the residual is above ``fallback_floor``.  ``shift`` (Ha): virtual
    level shift F_s + shift (S - S P_s S) in the Fock matrices that are diagonalized and extrapolated (the residual
    is the unshifted one); ``handoff``: stop (unconverged) once the residual is below it.  The state carries the
    lowest-residual densities (``best_densities``) and why it stopped (``trigger``)."""
    import torch

    def occupy(fa, fb):
        out = []
        for f, n in zip((fa, fb), counts):
            e, v = torch.linalg.eigh(x.mT @ f @ x)
            c = x @ v
            out.append((e, c, c[:, :n] @ c[:, :n].mT))
        return out
    if guess is None:
        half = 0.5 * ctx.p0.double()
        _, fa, fb = fock(half, half)
        (_, _, pa), (_, _, pb) = occupy(fa, fb)
    else:
        pa, pb = guess
    focks, errors = [], []
    previous, energy, residual, converged = None, None, None, False
    best, best_iteration = float("inf"), 0
    lowest, best_densities, trigger = float("inf"), None, "max_iterations"
    iteration = 0
    for iteration in range(1, maximum_iterations + 1):
        energy, fa, fb = fock(pa, pb)
        err = [x.mT @ (f @ p @ s_mat - s_mat @ p @ f) @ x for f, p in ((fa, pa), (fb, pb))]
        residual = float(max(e.abs().max() for e in err))
        if previous is not None and residual < tolerance and abs(energy - previous) < energy_tolerance:
            converged = True
            trigger = None
            break
        if residual < lowest:
            lowest, best_densities = residual, (pa.clone(), pb.clone())
        if handoff is not None and residual < handoff:
            trigger = "handoff"
            break
        if residual < 0.9 * best:
            best, best_iteration = residual, iteration
        elif stall_window is not None and iteration - best_iteration >= stall_window:
            trigger = "stall"
            break
        elif (fallback_window is not None and lowest >= fallback_floor
              and iteration - best_iteration >= fallback_window):
            # (only while the residual has never reached the FP32 floor: a state that did, and fails only the
            # FP32-noisy energy-change criterion, keeps iterating as before the fallback existed)
            trigger = "no_improvement"
            break
        if shift:
            # level-shifted Fock matrices (the commutator with an idempotent P_s is unchanged by the shift)
            fa = fa + shift * (s_mat - s_mat @ pa @ s_mat)
            fb = fb + shift * (s_mat - s_mat @ pb @ s_mat)
        previous = energy
        focks.append((fa, fb))
        errors.append(torch.cat([e.reshape(-1) for e in err]))
        focks, errors = focks[-diis_history:], errors[-diis_history:]
        if iteration >= diis_start and len(focks) > 1:
            m = len(errors)
            b = torch.empty(m + 1, m + 1, dtype=torch.float64, device=fa.device)
            b[:m, :m] = torch.stack(errors) @ torch.stack(errors).mT
            b[m, :m] = b[:m, m] = -1.0
            b[m, m] = 0.0
            rhs = torch.zeros(m + 1, dtype=torch.float64, device=fa.device)
            rhs[m] = -1.0
            coef = torch.linalg.lstsq(b, rhs[:, None]).solution[:m, 0]
            fa = sum(c * f[0] for c, f in zip(coef, focks))
            fb = sum(c * f[1] for c, f in zip(coef, focks))
        (ea, ca, na), (eb, cb, nb) = occupy(fa, fb)
        if iteration <= damping_steps:
            pa, pb = (1 - damping) * na + damping * pa, (1 - damping) * nb + damping * pb
        else:
            pa, pb = na, nb
    (ea, ca, _), (eb, cb, _) = occupy(fa, fb)
    occ = [torch.zeros(len(ea), dtype=torch.float64, device=ea.device) for _ in range(2)]
    occ[0][:counts[0]] = 1.0
    occ[1][:counts[1]] = 1.0
    state = UKSState(energy, (pa, pb), (ca, cb), (ea, eb), occ, iteration, converged, residual)
    state.best_densities, state.best_residual, state.trigger = best_densities, lowest, trigger
    return state


def _uks_fallback(fock, ctx, x, s_mat, counts, state, loop):
    """The non-convergence fallback of the dense SCFs (qm9_cs_dense_scf, MLES_SCF_FALLBACK) for UKS: from the
    lowest-residual densities, a level-shifted (MLES_SCF_FALLBACK_SHIFT, Ha), damped then DIIS iteration down to the
    hand-off residual, then the ordinary unshifted iteration (same fixed point and energy).  Converged states are
    returned unchanged."""
    import os
    from scripts.qm9_cs_dense_scf import _fallback_settings
    if (state.converged or state.best_densities is None or os.environ.get("MLES_SCF_FALLBACK", "1") != "1"
            or state.best_residual < 5e-5):     # converged residual (FP32 energy noise) / FP32-floor plateau: not this
        return state
    window, shift, damping, damped, iterations, handoff = _fallback_settings()
    # bounded: the shifted phase gives up after 40 iterations without a 10% improvement, the final one after `window`
    # (open-shell states that plateau near 1e-4, e.g. the dSCF triplets of ZAHBUF / LOLROT, are not helped by it)
    shifted = _uks_loop(fock, ctx, x, s_mat, counts, state.best_densities,
                        **dict(loop, maximum_iterations=iterations, diis_start=damped + 1, damping=damping,
                               damping_steps=damped), shift=shift, handoff=max(handoff, loop["tolerance"]),
                        stall_window=40)
    final = _uks_loop(fock, ctx, x, s_mat, counts, shifted.densities, **loop, fallback_window=window)
    final.fallback = dict(scf_fallback=1, scf_fallback_trigger=state.trigger,
                          scf_fallback_first_iterations=state.iterations, scf_fallback_best_rms=state.best_residual,
                          scf_fallback_shifted_iterations=shifted.iterations,
                          scf_fallback_handoff_rms=shifted.residual, scf_fallback_final_iterations=final.iterations)
    final.iterations = state.iterations + shifted.iterations + final.iterations
    return final


def _uks_stall_fallback(ctx, x, s_mat, counts, state, loop):
    """Stall fallback (MLES_UKS_STALL_FALLBACK=1, the default), the UKS counterpart of the restricted stability
    fallback: a state that is still unconverged after the iteration budget and the shifted fallback above restarts once
    from its lowest-residual densities with FP64 operators and a descending iteration: a level-shifted
    (MLES_UKS_STALL_SHIFT Ha, default 0.3), damped then DIIS phase down to the tolerance, then the unshifted FP64
    iteration (the same fixed point and energy; shifts never enter the residual or the energy).  The result is kept only
    if it converges and is the same state reached by descent: <S^2> within 0.05 of the stalled state's, each spin's
    occupied space overlapping the stalled one by at least 0.95 (Tr(P S P' S) / n), energy not above the stalled
    state's by more than 0.1 mHa.  Otherwise the stalled state is returned (reported unconverged).  Converged states
    never enter it, so their results do not change."""
    import os
    if state.converged or os.environ.get("MLES_UKS_STALL_FALLBACK", "1") != "1":
        return state
    start = state.best_densities if state.best_densities is not None else state.densities
    shift = float(os.environ.get("MLES_UKS_STALL_SHIFT", "0.3"))
    fock = UnrestrictedFock(ctx, precise=True)
    shifted = _uks_loop(fock, ctx, x, s_mat, counts, start,
                        **dict(loop, maximum_iterations=150, diis_start=6, damping=0.5, damping_steps=5),
                        shift=shift, handoff=loop["tolerance"], stall_window=40)
    final = shifted if shifted.converged else _uks_loop(fock, ctx, x, s_mat, counts, shifted.densities, **loop,
                                                        stall_window=60)

    def s2(densities):
        pa, pb = (p.double() for p in densities)
        sz = 0.5 * (counts[0] - counts[1])
        return sz * (sz + 1) + counts[1] - float((pa @ s_mat @ pb @ s_mat).trace())

    overlaps = [float((p_new.double() @ s_mat @ p_old.double() @ s_mat).trace()) / max(n, 1)
                for p_new, p_old, n in zip(final.densities, state.densities, counts) if n]
    info = dict(uks_stall_fallback=1, uks_stall_start_rms=float(state.best_residual if state.best_densities is not None
                                                                else state.residual),
                uks_stall_iterations=int(shifted.iterations + (0 if final is shifted else final.iterations)),
                uks_stall_rms=float(final.residual), uks_stall_s2_change=abs(s2(final.densities) - s2(state.densities)),
                uks_stall_overlap_min=min(overlaps) if overlaps else 1.0,
                uks_stall_energy_change_mha=1000 * (float(final.energy) - float(state.energy)))
    accepted = bool(final.converged and info["uks_stall_s2_change"] <= 0.05 and info["uks_stall_overlap_min"] >= 0.95
                    and info["uks_stall_energy_change_mha"] <= 0.1)
    info["uks_stall_accepted"] = int(accepted)
    if not accepted:
        state.fallback = {**getattr(state, "fallback", {}), **info}
        return state
    final.fallback = {**getattr(state, "fallback", {}), **info}
    final.iterations = state.iterations + info["uks_stall_iterations"]
    return final


def uks_force_densities(state):
    """(P_alpha, P_beta) = C_sigma,occ C_sigma,occ^T of the state's final orbitals: exact projectors of the SCF
    metric (C^T S~ C = I in the retained frame), which a damped last step's input densities need not be; they differ
    from the converged input densities by O(residual)."""
    out = []
    for c, occ in zip(state.coefficients, state.occupations):
        n = int(occ.sum())
        co = c[:, :n].double()
        out.append(co @ co.mT)
    return tuple(out)


def uks_pulay_density(ctx, densities, focks):
    """W = sum_sigma P_sigma F_sigma P_sigma (= sum_sigma C_sigma,occ eps C_sigma,occ^T for idempotent spin
    projectors P_sigma S~ P_sigma = P_sigma of the SCF metric S~), the overlap multiplier of the UKS energy, with
    (F_alpha, F_beta) at these densities.  Each spin goes through restricted_pulay_density (P = 2 P_sigma,
    nocc = n_sigma), which checks the projector."""
    import torch
    from model.hybrid.restricted_force_state import restricted_pulay_density
    metric = getattr(ctx, "metric", ctx.overlap).double()
    w = torch.zeros_like(densities[0], dtype=torch.float64)
    for p, f in zip(densities, focks):
        n = int(round(float((p.double() * metric).sum())))
        if n:
            w = w + 0.5 * restricted_pulay_density(2.0 * p.double(), f.detach().double(), metric, n)
    return w


def uks_forces(ctx, state, *, densities=None, focks=None, precise_fock=True):
    """Total nuclear force (Ha/bohr, [natm, 3] tensor) of a converged uks_scf state, and its dispersion part.

    E = tr(P h) + ref:(P - P0/2) + E_B97[P_a, P_b] + E_J[P] + E_dK[P_a - P0/2] + E_dK[P_b - P0/2] + const
    (module docstring, P = P_a + P_b).  The SCF is variational in the orbitals, so the force is -dE/dR at fixed AO
    P_a, P_b plus the Pulay term with W = sum_sigma P_sigma F_sigma P_sigma:
      * learned terms: one backward through the live geometry (scripts.qm9_b97_tiled.tiled_force_energy with
        spin=(P_a, P_b): spin-resolved B97 on the live B97 grid, ML-J / cell J of P; the THC exchange per spin with
        the live K context), as qm9_cs_runtime.forces' fused path;
      * references, affine in the total density: the local one-electron / nuclear / J0 terms and the Pulay
        contraction (refs.local.forces with P and W), K0 (refs.k0_force(P)), the semilocal reference if present;
        the smooth near-null metric through SmoothMetric.pulay(W, P) (linear in both, so the spin sum is the
        total); dispersion.
    ``densities``: (P_alpha, P_beta) to differentiate at (default: uks_force_densities(state), the projectors of the
    final orbitals); ``focks``: (F_alpha, F_beta) of the Pulay density (default: one Fock build at the densities, FP64
    with ``precise_fock``).  The production linear runtime only (fused force path, local one-electron references)."""
    import torch
    from model.hybrid.d3bj_dispersion import dispersion as chg_dispersion
    from scripts.qm9_b97_tiled import tiled_force_energy
    from scripts.qm9_cs_runtime import _fused_force, _learned_j, _live_overlap, _torch
    model, refs = ctx.model, ctx.references
    if not _fused_force(model, ctx.j_mode) or getattr(refs, "local", None) is None:
        raise NotImplementedError("UKS forces: the linear runtime's fused force path with local references only")
    pa, pb = (d.detach().double() for d in (densities or uks_force_densities(state)))
    p = pa + pb
    learned_j = _learned_j(model, ctx.j_mode)
    with torch.enable_grad():
        r = ctx.positions.detach().clone().requires_grad_(True)
        shared = model.features(ctx.row, r)
        grid = model.b97_grid(ctx.row, r, shared)
        live_overlap = (_live_overlap(ctx, r) if learned_j and model.j_cell is not None and model.j_cell.neutralize
                        else None)
        cell_grid = None
        if learned_j and model.j_cell is not None and getattr(model, "j_grid_master", None) is not None:
            cell_grid = model.j_tiled(ctx.row, r, shared)
        energy = tiled_force_energy(model, ctx.row, r, grid, p, ctx.p0, shared, live_overlap, learned_j=learned_j,
                                    cell_grid=cell_grid, spin=(pa, pb))
        k_context = model.k_context(ctx.row, r, ctx.overlap, _torch(ctx.ip, ctx.device), ctx.owner, shared)
        if getattr(ctx, "_k_pair_index", None) is not None:      # pair-screened ground-state exchange
            k_context = k_context.pair_subset(ctx._k_pair_index)
        half = 0.5 * ctx.p0.double()
        for ps in (pa, pb):
            energy = energy + k_context.energy((ps - half).to(model.k_execution.dtype)).double()
        learned = -torch.autograd.grad(energy, r)[0].double()
        del k_context, grid, cell_grid, shared
    if focks is None:
        _, fa, fb = UnrestrictedFock(ctx, precise=precise_fock)(pa, pb)
        focks = (fa, fb)
    w = uks_pulay_density(ctx, (pa, pb), focks)
    if getattr(ctx, "smooth", None) is not None:
        w = ctx.smooth.pulay(w.detach(), p)
    local_terms = refs.local.forces(p, w, reference=ctx.p0)
    terms = dict(core=local_terms["core"].cpu().numpy(), pulay=local_terms["pulay"].cpu().numpy(),
                 k0=refs.k0_force(p))
    if refs.semilocal:
        terms["sl0"] = refs.semilocal_force(p)
    dispersion = -chg_dispersion(ctx.mol.atom_charges(), ctx.positions.cpu().numpy()).gradient_ha_per_bohr
    terms["dispersion"] = dispersion
    total = learned + _torch(sum(terms.values()), ctx.device)
    return total, _torch(dispersion, ctx.device)


def species_energy(model, options, numbers, positions_ang, charge, unpaired, **scf_kwargs):
    """UKS total energy (Ha) of one species with the linear runtime's learned operators; closed shells through
    the same unrestricted path (n_alpha = n_beta)."""
    from scripts.qm9_cs_runtime import GeometryContext
    ctx = GeometryContext(model, numbers, positions_ang, k0_mode="pair_ri", one_electron=options["one_electron"],
                          charge=charge, spin=unpaired)
    nelectron = ctx.mol.nelectron
    nalpha, nbeta = (nelectron + unpaired) // 2, (nelectron - unpaired) // 2
    tick = time.perf_counter()
    state = uks_scf(ctx, nalpha, nbeta, **scf_kwargs)
    seconds = time.perf_counter() - tick
    s_mat = ctx.overlap.double()
    pa, pb = state.densities
    # <S^2> of the determinant: S_z (S_z + 1) + n_beta - tr(P_a S P_b S)
    sz = 0.5 * (nalpha - nbeta)
    s2 = sz * (sz + 1) + nbeta - float((pa @ s_mat @ pb @ s_mat).trace())
    homo = float(max(state.energies[0][nalpha - 1], state.energies[1][nbeta - 1] if nbeta else -1e9))
    lumo = float(min(state.energies[0][nalpha], state.energies[1][nbeta]))
    return dict(energy_ha=state.energy, converged=state.converged, iterations=state.iterations,
                residual=state.residual, s2=s2, homo_ha=homo, lumo_ha=lumo, seconds=seconds)


def teacher_energy(numbers, positions_ang, charge, unpaired, conv_tol=1e-9):
    """GPU4PySCF wB97X-D/def2-SVPD RKS/UKS (grid 4) + CHG: (total energy Ha, converged); timing reference."""
    import cupy as cp
    from gpu4pyscf import dft
    from model.hybrid.chg_dispersion import chg_dispersion
    from model.integrals.one_electron import build_mol
    mol = build_mol(tuple(numbers), np.asarray(positions_ang) / 0.529177210903, "def2-svpd", charge=charge,
                    spin=unpaired)
    mf = (dft.RKS if unpaired == 0 else dft.UKS)(mol, xc="wb97xd")
    mf.grids.level = 4
    mf.conv_tol = conv_tol
    mf.max_cycle = 200
    mf.verbose = 0
    mf.kernel()
    disp = float(chg_dispersion(mol.atom_charges(), mol.atom_coords()).energy_ha) if mol.natm > 1 else 0.0
    cp.cuda.Device().synchronize()
    return float(mf.e_tot) + disp, bool(mf.converged)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("manifest", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--teacher-timing", action="store_true",
                   help="also run the GPU4PySCF teacher on each species in this job (same GPU): cost ratio")
    p.add_argument("--warm-each", action="store_true",
                   help="time the second evaluation of every species (both engines): steady-state cost without the "
                        "first-composition setup (lazy K0 element-pair tables, compilation)")
    a = p.parse_args()
    from gpu4pyscf import dft as _gpu  # noqa: F401  (before torch: shared cuSOLVER)
    from scripts.check_qm9_cs_dense_scf import load_model
    from scripts.check_qm9_cs_linear_runtime import configure
    from scripts.qm9_cs_contract import BOHR_ANG  # noqa: F401
    from pyscf.data.elements import charge as atomic_number
    model = load_model(a.checkpoint)
    options = configure(model, "linear")
    manifest = json.loads(a.manifest.read_text())
    done = set()
    if a.output.exists():
        done = {json.loads(line)["species"] for line in a.output.read_text().splitlines() if line.strip()}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    import torch
    warm = True
    with a.output.open("a") as log:
        for name, sp in manifest["species"].items():
            if name in done or (a.only and name not in a.only):
                continue
            numbers = [atomic_number(s) for s in sp["symbols"]]
            row = dict(species=name, charge=sp["charge"], unpaired=sp["unpaired"], atoms=len(numbers))
            try:
                if warm or a.warm_each:   # compilation / per-composition tables (or every species), untimed
                    species_energy(model, options, numbers, sp["positions_ang"], sp["charge"], sp["unpaired"])
                    if a.teacher_timing:
                        teacher_energy(numbers, sp["positions_ang"], sp["charge"], sp["unpaired"])
                    warm = False
                torch.cuda.synchronize(); tick = time.perf_counter()
                row.update(species_energy(model, options, numbers, sp["positions_ang"], sp["charge"], sp["unpaired"]))
                if not row["converged"]:      # stalled at the FP32 residual floor (the F+ atom): FP64 operators
                    row.update(species_energy(model, options, numbers, sp["positions_ang"], sp["charge"],
                                              sp["unpaired"], precise=True))
                    row["precise"] = True
                torch.cuda.synchronize(); row["total_seconds"] = time.perf_counter() - tick   # context + SCF
                if a.teacher_timing:
                    tick = time.perf_counter()
                    row["teacher_energy_ha"], row["teacher_converged"] = teacher_energy(
                        numbers, sp["positions_ang"], sp["charge"], sp["unpaired"])
                    row["teacher_seconds"] = time.perf_counter() - tick
                    row["gpu"] = torch.cuda.get_device_name(0)
            except Exception as exc:      # SCF failures: record and continue
                row["error"] = f"{type(exc).__name__}: {exc}"
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
