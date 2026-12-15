#!/usr/bin/env python3
"""Full M2 runtime (S0 SCF + forces, analytic polarizability, ROKS S1 + forces) under quadrature swaps and system
transformations, against the exact PBEh(40)-rVV10 references (controls A1/A3/B2 full-runtime columns, C1
invariances, C4 egg-box, C5/C6 extras).

One record (exact S0: energy_total_ha, forces_total_ha_per_bohr) and optionally the exact ROKS S1 result of the same
geometry (scripts/pbeh40_exact_roks.py output: energy, forces_ha_per_bohr, orbitals c).  For each case:
  * semilocal / exchange quadratures: ``--xc-spec`` / ``--x-spec`` (names in ``--specs``, scripts.controls_m2_fixed_density
    grammar; default: the production grids);
  * transform: "none"; "cubic:<k>" (k-th of the 48 cubic-group operations about the cell origin, applied to the
    system: positions q R wrapped, start orbitals U C); "translate:x,y,z" (bohr, rigid shift of all atoms);
    "mesh:fx,fy,fz" (rigid shift by fractions of a 161^3 mesh spacing); "grid:<rotation>" (only the angular
    directions of both learned grids rotated: "random:<seed>:<k>" or "cubic:<k>"; ``--grid-copies M`` averages M
    rotated copies of both grids with weights 1/M);
  * outputs: S0 energy and its parts, S0 forces rotated back to the original frame, net force, the analytic
    polarizability rotated back (q^T alpha q), the Berry dipole, S1 energy / forces / vertical, timings, and the errors
    against the exact references; with --observables (control D) the frontier orbitals, per-water multipoles, the cell
    dipole and the ROKS hole / particle orbitals against the exact ones.

Usage: controls_m2_runtime.py RECORD [--exact-s1 PT] --transforms none cubic:1 ... --output out.jsonl [--s1] [--alpha]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

BOHR_ANG = 0.529177210903
MEV = 27211.386245988 / BOHR_ANG
HA_EV = 27.211386245988


class AveragedGrid:
    """M rotated copies of one provider merged into a single quadrature (weights / M): group averaging."""

    def __init__(self, provider, rotations):
        from scripts.controls_m2_grids import set_rotation
        self.provider, self.rotations, self._set = provider, [np.asarray(q) for q in rotations], set_rotation
        self.base_table, self.points, self.point_mask = provider.base_table, provider.points, None
        self.global_rotation = None
        self.functional = provider.functional     # the AO-exchange backend's shell table (same basis for every copy)

    def _rotations(self):
        g = None if self.global_rotation is None else np.asarray(self.global_rotation)
        return [q if g is None else g @ q for q in self.rotations]

    def grid(self, positions, cell, numbers, topology=None):
        from scripts.controls_m2_grids import topology_for
        if topology is None:            # one image list covering the points of every copy
            with torch.no_grad():
                pts = []
                for q in self._rotations():
                    self._set(self.provider, q)
                    pts.append(self.provider.grid(positions.detach(), cell, numbers)[0])
            reach = max(self.provider.ao_reach, getattr(getattr(self.provider, "options", None),
                                                        "becke_cutoff_bohr", 10.0))
            topology = topology_for(positions, cell, torch.cat(pts), reach)
        cs, ws, ext = [], [], None
        for q in self._rotations():
            self._set(self.provider, q)
            c, w, e, _ = self.provider.grid(positions, cell, numbers, topology)
            ext = e
            cs.append(c); ws.append(w / len(self.rotations))
        return torch.cat(cs), torch.cat(ws), ext, topology


def make_provider(spec, rec, basis, args, kind):
    from scripts.controls_m2_fixed_density import build_provider
    ns = argparse.Namespace(integrand="pbeh40-semilocal", ao_threshold=args.ao_threshold[1 if kind == "xc" else 2],
                            architecture_config=args.architecture_config, pseudo=args.pseudo,
                            equiformer_root=args.equiformer_root, fp64_becke=False)
    prov = build_provider(spec, rec, None, basis, ns, Path(args.work_dir) / f"{kind}_{spec['name']}")
    if not hasattr(prov, "functional"):
        # the AO-exchange backend (runtime default since 19 Oct) builds its shell table from
        # chart.functional.template.basis; a standard grid used as the exchange chart carries the basis only
        prov.functional = argparse.Namespace(template=argparse.Namespace(basis=basis))
    return prov


def apply_transform(name, positions_bohr, lattice, mesh_n):
    """(positions, 3x3 operation q or None, description) of one transform of the physical system."""
    from scripts.controls_m2_grids import cubic_group
    lengths = lattice.diagonal()
    if name == "none" or name.startswith("grid:"):
        return positions_bohr.clone(), None
    kind, value = name.split(":", 1)
    if kind == "cubic":
        q = torch.as_tensor(cubic_group()[int(value)], dtype=torch.float64, device=positions_bohr.device)
        r = positions_bohr @ q.mT
        return r - torch.floor(r / lengths) * lengths, q
    if kind in ("translate", "mesh"):
        t = torch.as_tensor([float(v) for v in value.split(",")], dtype=torch.float64, device=positions_bohr.device)
        if kind == "mesh":
            t = t * lengths / mesh_n
        r = positions_bohr + t
        return r - torch.floor(r / lengths) * lengths, None
    raise ValueError(name)


def exact_exchange_class():
    """FastPBEh40 with the learned exchange (K0 + point exchange) replaced by the exact FFT truncated-Coulomb exchange
    of the reference (scripts/periodic_truncated_exx_fast.FastTruncatedExchange, 150 Ha mesh; ACE in the SCF, exact
    fixed-P force): the A3 self-consistent exchange swap (closed-shell S0 only)."""
    from scripts.pbeh40_fast_scf import ALPHA, FastPBEh40

    class FastPBEh40ExactX(FastPBEh40):
        def prepare(self, positions_bohr):
            import cupy as cp
            from scripts.pbeh40_rvv10_periodic import Contract, build_cell, mesh_for_cutoff
            from scripts.periodic_truncated_exx_fast import FastTruncatedExchange
            g = super().prepare(positions_bohr)
            contract = Contract(pseudo=str(self.pseudo_path))
            pos = (positions_bohr.detach().cpu().numpy() * BOHR_ANG)
            cell = build_cell(self.numbers, pos, np.asarray(self.record["cell_angstrom"]), contract)
            lattice = np.asarray(cell.lattice_vectors())
            self._ex = FastTruncatedExchange(cell, mesh_for_cutoff(lattice, contract.exx_ke_cutoff_ha),
                                             contract.exx_rcut_angstrom / BOHR_ANG, cp,
                                             pair_budget_gb=contract.pair_budget_gb)
            self._ex_state = None
            return g

        @torch.no_grad()
        def fock(self, c_occ, density=None, rvv10_fresh=True, semilocal=True):
            import cupy as cp
            fock, p, energy, parts = super().fock(None, density=2.0 * c_occ @ c_occ.mT if density is None else density,
                                                  rvv10_fresh=rvv10_fresh, semilocal=semilocal)
            # remove the learned K0 part, add the exact exchange of the occupied orbitals (ACE)
            g = self.g
            fock = fock - (-0.5 * ALPHA * g["k0"])
            g["fock_nonpoint"] = g["fock_nonpoint"] - (-0.5 * ALPHA * g["k0"])
            energy -= parts.pop("exchange_k0") + parts.pop("exchange_points", 0.0)
            with self.timer("exchange_exact"):
                c = cp.asarray(c_occ.detach().contiguous())
                state = self._ex.apply_occupied(c, np.full(c.shape[1], 2.0))
                kace = torch.as_tensor(cp.asarray(self._ex.ace_matrix(state)), device=self.dev, dtype=torch.float64)
            self._ex_state = state
            v_x = -0.5 * ALPHA * kace
            parts["exchange_exact"] = ALPHA * float(state.energy_unit_fraction)
            return fock + 0.5 * (v_x + v_x.mT), p, energy + parts["exchange_exact"], parts

        def forces(self, c_occ, mo_energy_occ):
            import cupy as cp
            from scripts.qm9_b97_tiled import features_pass, vjp_pass
            g, t, m = self.g, self.timer, self.mesh
            r0 = g["r"]
            p = 2.0 * c_occ @ c_occ.mT
            w = 2.0 * (c_occ * mo_energy_occ) @ c_occ.mT
            out = {}
            cpu_future, pool = self._core_forces(g["cell"], p, w)
            _, _, a_bar = vjp_pass(m.plan, p[None], m.points, g["m_ext"], (m.dv * g["v_tot"])[None],
                                   want_density=False, want_geometry=True, dtype=torch.float32)
            rho, _ = features_pass(m.plan, p[None], m.points, g["m_ext"], gradient=False, dtype=torch.float32,
                                   cache=g["m_cache"])
            out["mesh"] = torch.zeros_like(r0).index_add_(0, m.parent, a_bar.double()) + \
                m.local_pp_structure_gradient(rho[0], r0)
            out["grid"] = self._grid_force(r0, p, c_occ, semilocal=True, exchange=False)
            with t("force_exchange_exact"):
                state = self._ex.apply_occupied(cp.asarray(c_occ.detach().contiguous()), np.full(c_occ.shape[1], 2.0))
                f_x = np.asarray(self._ex.fixed_p_force(state, alpha=ALPHA))
            out["exchange_exact"] = -torch.as_tensor(f_x, dtype=torch.float64, device=self.dev)
            core, pulay, nuclear = cpu_future.result() if pool is not None else cpu_future
            if pool is not None:
                pool.shutdown()
            # the core terms come back as NumPy arrays (CPU core) or CUDA tensors (core_backend "local", the runtime
            # default since 20 Oct)
            T = lambda v: (v.to(self.dev, torch.float64) if torch.is_tensor(v)  # noqa: E731
                           else torch.as_tensor(np.asarray(v), dtype=torch.float64, device=self.dev))
            out["core_cpu"], out["pulay"], out["nuclear"] = T(core), T(pulay), T(nuclear)
            return -sum(out.values()), {k: -v for k, v in out.items()}

    return FastPBEh40ExactX


def budget(model, rec, r, T):
    """Fixed-density error budget at the record's own (exact) density and orbital energies: every model component's
    energy and fixed-P force against the record's exact component; their sum is the model's total error at that
    density (no self-consistency)."""
    from scripts.pbeh40_fast_scf import ALPHA
    from scripts.qm9_b97_tiled import features_pass, vjp_pass
    nocc = model.nocc
    mo = T(rec["mo_coeff"])
    c_occ = mo[:, :nocc]
    eps = T(rec["mo_energy"])[:nocc]
    model.prepare(r)
    fock, p, energy, parts = model.fock(c_occ)
    g, m = model.g, model.mesh
    w = 2.0 * (c_occ * eps) @ c_occ.mT
    cpu_future, pool = model._core_forces(g["cell"], p, w)
    _, _, a_bar = vjp_pass(m.plan, p[None], m.points, g["m_ext"], (m.dv * g["v_tot"])[None], want_density=False,
                           want_geometry=True, dtype=torch.float32)
    mesh = torch.zeros_like(r).index_add_(0, m.parent, a_bar.double())
    rho, _ = features_pass(m.plan, p[None], m.points, g["m_ext"], gradient=False, dtype=torch.float32,
                           cache=g["m_cache"])
    mesh = mesh + m.local_pp_structure_gradient(rho[0], r)
    sl = model._grid_force(r, p, c_occ, semilocal=True, exchange=False)
    xp = model._grid_force(r, p, c_occ, semilocal=False, exchange=True)
    model.k0_force_begin(-0.25 * ALPHA * (2.0 * p - model.p0))
    k0 = model.k0_force_end()
    core, pulay, nuclear = cpu_future.result() if pool is not None else cpu_future
    if pool is not None:
        pool.shutdown()
    TT = lambda v: v.double() if torch.is_tensor(v) else T(v)  # noqa: E731  (core_backend 'local' returns tensors)
    core, pulay, nuclear = TT(core), TT(pulay), TT(nuclear)
    # Pulay term with the model's own occupied block (as in the SCF force) instead of the record's orbital energies
    f_oo = c_occ.mT @ (0.5 * (fock + fock.mT)) @ c_occ
    d_oo = f_oo - torch.diag(eps)
    w_model = 2.0 * c_occ @ f_oo @ c_occ.mT
    fut, pool_m = model._core_forces(g["cell"], p, w_model)
    pulay_model = TT((fut.result() if pool_m is not None else fut)[1])
    if pool_m is not None:
        pool_m.shutdown()
    f = {k: -v for k, v in dict(semilocal=sl, exchange=xp + k0, exchange_points=xp, exchange_k0=k0,
                                 mesh_core=mesh + core, pulay=pulay, nuclear=nuclear).items()}
    ref = dict(semilocal=T(rec["force_semilocal_fixed_p_ha_per_bohr"]),
               exchange=T(rec["force_exchange_weighted_fixed_p_ha_per_bohr"]),
               mesh_core=T(rec["force_core_fixed_p_ha_per_bohr"]) + T(rec["force_hartree_fixed_p_ha_per_bohr"])
               + T(rec["force_rvv10_fixed_p_ha_per_bohr"]),
               pulay=T(rec["force_pulay_ha_per_bohr"]), nuclear=T(rec["force_nuclear_ha_per_bohr"]))
    rms = lambda x: float((x * MEV).square().mean().sqrt())  # noqa: E731
    err = {k: f[k] - ref[k] for k in ref}
    total = sum(err.values())
    e_ref = dict(semilocal=float(np.asarray(rec["energy_semilocal_xc_ha"])),
                 exchange=float(np.asarray(rec["energy_exact_exchange_weighted_ha"])),
                 hartree=float(np.asarray(rec["energy_hartree_ha"])), rvv10=float(np.asarray(rec["energy_rvv10_ha"])),
                 core=float(np.asarray(rec["energy_one_electron_ha"])),
                 nuclear=float(np.asarray(rec["energy_nuclear_repulsion_ha"])))
    e_mod = dict(semilocal=parts["semilocal"], exchange=parts["exchange_k0"] + parts["exchange_points"],
                 hartree=parts["hartree"], rvv10=parts["rvv10"], core=parts["one_electron"] + parts["local_pp1"],
                 nuclear=parts["nuclear"])
    ref_total = T(rec["forces_total_ha_per_bohr"])
    model_total = sum(f[k] for k in ref)
    # error correlations between the two learned components (cancellation diagnostics)
    a_, b_ = err["semilocal"].reshape(-1), err["exchange"].reshape(-1)
    corr = float((a_ * b_).sum() / (a_.norm() * b_.norm()))
    pulay_oo = -pulay_model - f["pulay"]
    # OV block of the model Fock at the record density (the record's is zero): raw and divided by the record's
    # orbital-energy gap (first-order rotation error, which drives the SCF density error and relaxation forces)
    c_vir, e_vir = mo[:, nocc:], T(rec["mo_energy"])[nocc:]
    f_ov = 1000.0 * c_vir.mT @ (0.5 * (fock + fock.mT)) @ c_occ
    gap = e_vir[:, None] - eps[None, :]
    kappa = f_ov / (1000.0 * gap)
    low = e_vir - eps[-1] < 0.5
    ov_stats = dict(ov_rmse_mha=float(f_ov.square().mean().sqrt()), ov_low_rmse_mha=float(f_ov[low].square().mean().sqrt()),
                    kappa_rms=float(kappa.square().mean().sqrt()), kappa_norm=float(kappa.norm()),
                    kappa_low_norm=float(kappa[low].norm()), n_low_virtuals=int(low.sum()))
    return dict(force_error_rmse={k: rms(v) for k, v in err.items()},
                pulay_model_oo_force_rmse=rms(pulay_oo), force_error_total_model_w=rms(total + pulay_oo), **ov_stats,
                oo_error_mha=dict(rms=1000.0 * float(d_oo.square().mean().sqrt()),
                                  diag_mean=1000.0 * float(d_oo.diagonal().mean()),
                                  diag_sd=1000.0 * float(d_oo.diagonal().std()),
                                  homo=1000.0 * float(d_oo[-1, -1])),
                model_force_rms=dict(exchange_points=rms(f["exchange_points"]), exchange_k0=rms(f["exchange_k0"])),
                net_force_error_by_component={k: float((v.sum(0) * MEV).norm()) for k, v in err.items()},
                force_error_total=rms(total), force_error_total_check=rms(model_total - ref_total),
                force_error_learned_sum=rms(err["semilocal"] + err["exchange"]),
                force_error_quadrature_sum=float(np.sqrt(sum(rms(v) ** 2 for v in err.values()))),
                semilocal_exchange_error_correlation=corr,
                component_force_rms={k: rms(v) for k, v in ref.items()},
                energy_error_mha={k: 1000.0 * (e_mod[k] - e_ref[k]) for k in e_ref},
                energy_error_total_mha=1000.0 * sum(e_mod[k] - e_ref[k] for k in e_ref),
                record_total_energy_check_mha=1000.0 * (sum(e_ref.values()) - float(np.asarray(rec["energy_total_ha"]))),
                net_force_model_mev_per_ang=float((model_total.sum(0) * MEV).norm()),
                net_force_record_mev_per_ang=float((ref_total.sum(0) * MEV).norm()))


def lowest_hessian_eigenvalues(model, c_occ, k=4, max_iter=25, tol=1e-3):
    """Lowest k eigenvalues of the closed-shell (real, singlet) electronic Hessian of the learned functional
    (scripts.pbeh40_dielectric.LinearResponse, the CPKS operator of the polarizability) by block Davidson with the
    orbital-energy-difference preconditioner; all positive = no real RKS -> RKS instability.  Returns the eigenvalues
    as theta / 4 in eV (orbital-energy-difference units), the lowest diagonal entries, iterations and residuals."""
    from scripts.pbeh40_dielectric import LinearResponse
    lr = LinearResponse(model, c_occ)
    d = lr.denominator
    flat = d.reshape(-1)
    order = torch.argsort(flat)[: 2 * k]
    basis, hv = [], []

    def add(vectors):
        new = []
        for v in vectors:
            for b in basis + new:
                v = v - (b * v).sum() * b
            n = float(v.norm())
            if n > 1e-8:
                new.append(v / n)
        if new:
            basis.extend(new)
            hv.extend(lr.hessian(new))
    seeds = []
    for i in order:
        e = torch.zeros_like(flat)
        e[i] = 1.0
        seeds.append(e.reshape(d.shape))
    add(seeds)
    theta, res = None, None
    for it in range(max_iter):
        m = len(basis)
        a = torch.tensor([[float((basis[i] * hv[j]).sum()) for j in range(m)] for i in range(m)], dtype=torch.float64)
        a = 0.5 * (a + a.T)
        w, s = torch.linalg.eigh(a)
        theta = w[:k]
        s = s.to(d.device)
        xs = [sum(s[j, i] * basis[j] for j in range(m)) for i in range(k)]
        rs = [sum(s[j, i] * hv[j] for j in range(m)) - float(theta[i]) * xs[i] for i in range(k)]
        res = [float(r.norm()) / max(abs(float(t)), 1e-12) for r, t in zip(rs, theta)]
        if max(res) < tol:
            break
        add([r / (d - float(t)).abs().clamp_min(1e-3) for r, t, rr in zip(rs, theta, res) if rr >= tol])
    return dict(hessian_lowest_ev=[float(t) / 4.0 * HA_EV for t in theta],
                hessian_diagonal_lowest_ev=[float(v) / 4.0 * HA_EV for v in torch.sort(flat)[0][:k]],
                hessian_iterations=it + 1, hessian_residuals=res, hessian_basis=len(basis))


def density_error(model, p_model, rec, T):
    """|rho_model - rho_exact| on the 161^3 mesh (the record density through the same AO collocation)."""
    from scripts.qm9_b97_tiled import features_pass
    g, m = model.g, model.mesh
    p_ref = T(rec["density_matrix"])
    rho, _ = features_pass(m.plan, torch.stack([p_model, p_ref]), m.points, g["m_ext"], gradient=False,
                           dtype=torch.float32, cache=g["m_cache"])
    diff = (rho[0] - rho[1]).abs()
    return dict(density_abs_error_integral=float(diff.sum() * m.dv), density_electrons_model=float(rho[0].sum() * m.dv),
                density_electrons_exact=float(rho[1].sum() * m.dv), density_abs_error_max=float(diff.max()))


DEBYE = 2.541746473                     # e bohr -> D


def frontier_orbitals(model, s0, rec, T, k=8):
    """S0 orbitals against the exact record (control D): HOMO / LUMO energies and overlaps, the k highest occupied and
    k lowest virtual levels (energies, subspace overlap = mean squared singular value of C_model^T S C_exact), the
    occupied band width and the whole occupied subspace."""
    s, nocc = model.g["s"], model.nocc
    cm, em = s0["mo_coeff"], s0["mo_energy"] * HA_EV
    ce, ee = T(rec["mo_coeff"]), T(rec["mo_energy"]) * HA_EV

    def overlap(lo, hi):
        return float(torch.linalg.svdvals(cm[:, lo:hi].mT @ s @ ce[:, lo:hi]).square().mean())
    top, low = slice(nocc - k, nocc), slice(nocc, nocc + k)
    return dict(homo_ev=float(em[nocc - 1]), homo_exact_ev=float(ee[nocc - 1]), lumo_ev=float(em[nocc]),
                lumo_exact_ev=float(ee[nocc]),
                gap_error_ev=float((em[nocc] - em[nocc - 1]) - (ee[nocc] - ee[nocc - 1])),
                occ_top_mae_ev=float((em[top] - ee[top]).abs().mean()),
                vir_low_mae_ev=float((em[low] - ee[low]).abs().mean()),
                occ_band_width_error_ev=float((em[nocc - 1] - em[0]) - (ee[nocc - 1] - ee[0])),
                homo_overlap=float((cm[:, nocc - 1] @ s @ ce[:, nocc - 1]).abs()),
                lumo_overlap=float((cm[:, nocc] @ s @ ce[:, nocc]).abs()),
                occ_top_subspace_overlap=overlap(nocc - k, nocc), vir_low_subspace_overlap=overlap(nocc, nocc + k),
                occupied_subspace_overlap=overlap(0, nocc), frontier_k=k)


@torch.no_grad()
def point_exchange_block(model, c_occ, left, right):
    """left^T V_pts right for the model's deformation (point) exchange operator V_pts = -(alpha/2) Phi^T M Phi (M: the
    point-pair kernel times the deformation pair density of c_occ, as in the SCF), for arbitrary orbital sets: the SCF
    applies V_pts only through ACE on the occupied orbitals (MO backend; the AO backend builds V_pts itself)."""
    from scripts import periodic_point_exchange as ppx
    from scripts.pbeh40_fast_scf import ALPHA
    if getattr(model, "exchange_backend", "mo") == "ao":
        from scripts.periodic_ao_exchange import ao_exchange
        _, (v,) = ao_exchange(model.g["x_grid"]["ao_plan"], [2.0 * c_occ @ c_occ.mT - model.p0], model.ao_options())
        block = left.to(torch.float64).mT @ v @ right.to(torch.float64)
        return 0.5 * (block + block.mT) if left is right else block
    gx, o = model.g["x_grid"], model.options
    plan, dt = gx["pair"], o["dtype"]
    tables = [ppx.point_tables(gx["coords"], gx["extended"], gx["plan"], c, cache=gx["cache"])
              for c in (math.sqrt(2.0) * c_occ, left, right)]
    xs, ws = ppx._sorted(gx["coords"], plan, dt), ppx._sorted(gx["weights"], plan, dt)
    ms = ppx._sorted(gx["y_minus"], plan, dt) if gx["y_minus"] is not None else None
    ys, vs = ppx._sorted(tables[0], plan, dt), ppx._sorted(tables[2], plan, dt)
    lengths, kernel = plan.lengths.to(dt), ppx._kernel("m")
    select = ppx._reference_selection(ms, plan, o.get("reference_threshold", 0.0))
    action = torch.zeros_like(vs)
    for r in range(plan.blocks):
        rows = slice(r * plan.block, (r + 1) * plan.block)
        idx, factor, sl = ppx._column_index(plan, r)
        rho = ppx._rho(ys, ms, rows, idx, select[r], None, sl=sl)
        m, _ = kernel(xs[rows], ppx._take(xs, idx, sl), ws[rows], ppx._take(ws, idx, sl), rho, lengths, o["width"],
                      o["rc"], o["cutoff"], o["taper"])
        action[rows] += m @ ppx._take(vs, idx, sl)
        off = factor > 1.5
        if bool(off.any()):
            action.index_add_(0, idx[off], m[:, off].mT @ vs[rows])
    out = torch.zeros(plan.points + 1, vs.shape[1], dtype=dt, device=vs.device)
    out.index_add_(0, plan.order, action)
    block = -0.5 * ALPHA * (tables[1].to(torch.float64).mT @ out[:plan.points].to(torch.float64))
    return 0.5 * (block + block.mT) if left is right else block


def full_operator_virtual_levels(model, s0, k=256, levels=8):
    """Virtual levels of the model's full generalized-KS operator (control D).  The SCF Fock carries the point
    exchange as ACE, exact on the occupied orbitals only, so its virtual eigenvalues are not GKS levels; here the
    ACE block is replaced by the operator's own block on the k lowest ACE virtuals and the levels come from
    Rayleigh-Ritz in that subspace (both operators leave the occupied space invariant).  The same construction on an
    exact record (full exchange, ACE virtuals) gives the full-K LUMO to 0.015 eV at k = 256, 0.054 eV at k = 64.
    Check: the occupied block of V_pts against the ACE Fock's (equal by construction)."""
    g, nocc = model.g, model.nocc
    c_occ = s0["c_occ"]
    fock, *_ = model.fock(c_occ)                           # the converged Fock and its non-point part, at c_occ
    cv = s0["mo_coeff"][:, nocc:nocc + k]
    f_vv = cv.mT @ g["fock_nonpoint"] @ cv + point_exchange_block(model, c_occ, cv, cv)
    eps = torch.linalg.eigvalsh(0.5 * (f_vv + f_vv.mT)) * HA_EV
    probe = c_occ[:, -8:]                                  # the 8 highest occupied orbitals
    ace = probe.mT @ (fock - g["fock_nonpoint"]) @ probe
    check = float((point_exchange_block(model, c_occ, probe, probe) - ace).abs().max() * HA_EV)
    return dict(full_operator_levels_ev=eps[:levels].cpu().numpy().round(4).tolist(), full_operator_subspace=k,
                full_operator_occupied_check_ev=check)


def water_multipoles(model, p_model, rec, T, positions_bohr, chunk=262144):
    """Per-water charge, dipole and traceless quadrupole (control D): mesh electron density and valence nuclear
    charges assigned to the nearest O (minimum image), moments about that O; model against the exact record density
    through the same AO collocation.  Molecules of a frame with ions (H3O+ / OH-) carry their charge."""
    from scripts.qm9_b97_tiled import features_pass
    g, m = model.g, model.mesh
    rho, _ = features_pass(m.plan, torch.stack([p_model, T(rec["density_matrix"])]), m.points, g["m_ext"],
                           gradient=False, dtype=torch.float32, cache=g["m_cache"])
    length = model.lattice.diagonal()
    numbers = torch.as_tensor(model.numbers, device=model.dev)
    oxygens = positions_bohr[numbers == 8]
    nmol = oxygens.shape[0]
    eye = torch.eye(3, dtype=torch.float64, device=model.dev)

    def mic(d):
        return d - length * torch.round(d / length)

    def accumulate(weights, d, owner, q, mu, theta):       # weights [2, C] (charge), d [C, 3] about the owner's O
        q.index_add_(1, owner, weights)
        mu.index_add_(1, owner, weights[..., None] * d)
        quad = 1.5 * d[:, :, None] * d[:, None, :] - 0.5 * d.square().sum(-1)[:, None, None] * eye
        theta.index_add_(1, owner, weights[..., None, None] * quad)
    q = torch.zeros(2, nmol, dtype=torch.float64, device=model.dev)
    mu, theta = q.new_zeros(2, nmol, 3), q.new_zeros(2, nmol, 3, 3)
    z = torch.as_tensor([g["cell"].atom_charge(i) for i in range(len(model.numbers))], dtype=torch.float64,
                        device=model.dev)
    d = mic(positions_bohr[:, None] - oxygens[None])
    owner = d.norm(dim=-1).argmin(1)
    accumulate(z.expand(2, -1), d[torch.arange(len(owner)), owner], owner, q, mu, theta)
    points = m.points.double()
    for lo in range(0, points.shape[0], chunk):
        d = mic(points[lo:lo + chunk, None] - oxygens[None])
        owner = d.norm(dim=-1).argmin(1)
        accumulate(-rho[:, lo:lo + chunk] * m.dv, d[torch.arange(len(owner)), owner], owner, q, mu, theta)
    dmu = (mu[0] - mu[1]).norm(dim=-1) * DEBYE
    mag = mu.norm(dim=-1) * DEBYE
    dtheta = (theta[0] - theta[1]) * DEBYE * BOHR_ANG                # D A
    return dict(water_dipole_mean_d=float(mag[0].mean()), water_dipole_exact_mean_d=float(mag[1].mean()),
                water_dipole_error_rms_d=float(dmu.square().mean().sqrt()), water_dipole_error_max_d=float(dmu.max()),
                water_dipole_magnitude_mae_d=float((mag[0] - mag[1]).abs().mean()),
                water_charge_error_rms_e=float((q[0] - q[1]).square().mean().sqrt()),
                water_charge_exact_range_e=[float(q[1].min()), float(q[1].max())],
                water_quadrupole_error_rms_d_ang=float(dtheta.square().mean().sqrt()),
                water_quadrupole_exact_rms_d_ang=float((theta[1] * DEBYE * BOHR_ANG).square().mean().sqrt()),
                water_dipoles_d=(mu[0] * DEBYE).cpu().numpy().round(4).tolist(),
                water_dipoles_exact_d=(mu[1] * DEBYE).cpu().numpy().round(4).tolist())


def cell_dipole_error(model, c_occ, rec, T, positions_bohr, z):
    """Berry-phase cell dipole of the model against the exact occupied orbitals (difference wrapped by the dipole
    quantum of a doubly occupied band, 2 L per direction)."""
    from scripts.pbeh40_dielectric import electronic_dipole, ionic_dipole
    length = model.lattice.diagonal()
    ionic = ionic_dipole(model, positions_bohr)
    dm = ionic + electronic_dipole(model, c_occ, z)
    de = ionic + electronic_dipole(model, T(rec["occupied_coeff"]), z)
    diff = dm - de
    diff = diff - 2 * length * torch.round(diff / (2 * length))
    return dict(cell_dipole_error_d=float(diff.norm() * DEBYE), cell_dipole_error_vector_d=(diff * DEBYE).tolist())


def s1_orbitals(model, s1, ex, T, z):
    """ROKS S1 hole (lower SOMO) and particle (upper SOMO) orbitals against the exact ROKS state (control D; the single
    NTO pair of the S1 configuration): overlaps, integrated |orbital-density difference| on the mesh, and the
    Berry-phase centroids (minimum-image distance model - exact, and the hole-particle separation of each)."""
    from scripts.qm9_b97_tiled import features_pass
    g, m, s = model.g, model.mesh, model.g["s"]
    nc = model.nocc - 1
    cm, ce = s1["c"], T(ex["c"])
    length = model.lattice.diagonal()

    def centroid(v):
        return torch.stack([length[d] / (2 * math.pi) * torch.angle(v.to(z[d].dtype) @ z[d] @ v.to(z[d].dtype))
                            for d in range(3)])

    def mic(d):
        return d - length * torch.round(d / length)
    out, cents = {}, {}
    for name, j in (("hole", nc), ("particle", nc + 1)):
        a, b = cm[:, j], ce[:, j]
        rho, _ = features_pass(m.plan, torch.stack([torch.outer(a, a), torch.outer(b, b)]), m.points, g["m_ext"],
                               gradient=False, dtype=torch.float32, cache=g["m_cache"])
        cents[name] = (centroid(a), centroid(b))
        out.update({f"{name}_overlap": float((a @ s @ b).abs()),
                    f"{name}_density_abs_error": float((rho[0] - rho[1]).abs().sum() * m.dv),
                    f"{name}_centroid_shift_ang": float(mic(cents[name][0] - cents[name][1]).norm() * BOHR_ANG)})
    out.update(hole_particle_distance_ang=float(mic(cents["particle"][0] - cents["hole"][0]).norm() * BOHR_ANG),
               hole_particle_distance_exact_ang=float(mic(cents["particle"][1] - cents["hole"][1]).norm() * BOHR_ANG))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("record", type=Path, nargs="?", default=None)
    p.add_argument("--task-list", type=Path, default=None,
                   help="lines '<record (rel. to $RECORDS)> <exact S1 .pt (rel. to $ROKS_REF) or -> <xc spec or -> "
                        "<x spec or -> [transforms...]'; with --task K: run line K")
    p.add_argument("--task", type=int, default=None)
    p.add_argument("--exact-s1", type=Path, default=None)
    p.add_argument("--transforms", nargs="*", default=["none"])
    p.add_argument("--specs", type=Path, default=None)
    p.add_argument("--xc-spec", default=None)
    p.add_argument("--x-spec", default=None)
    p.add_argument("--grid-copies", type=int, default=1, help="group averaging over M rotated grid copies")
    p.add_argument("--copies-seed", type=int, default=1000)
    p.add_argument("--s1", action="store_true")
    p.add_argument("--alpha", action="store_true")
    p.add_argument("--s1-every", type=int, default=1, help="ROKS / alpha only for every k-th transform")
    p.add_argument("--tol", type=float, default=1e-5)
    p.add_argument("--s1-tol", type=float, default=1e-4)
    p.add_argument("--cpks-tol", type=float, default=1e-5)
    p.add_argument("--cold-start", action="store_true", help="S0 from F(P0) instead of the record orbitals")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", default="${M2_XC}")
    p.add_argument("--exchange-checkpoint", default="${M2_X}")
    p.add_argument("--exchange-drops", type=int, nargs=2, default=[2, 1], metavar=("O", "H"),
                   help="innermost O / H shells left out of the production exchange chart: 2 1 (default) is the rule "
                        "the M2 chart was trained with and the production runtime's (scripts.pbeh40_fast_scf "
                        "exchange_drops); 0 0 reproduces the runs of the retired M2 before 21 Oct 2026 (unpruned chart)")
    p.add_argument("--k0-tables", default="${K0_TABLES}")
    p.add_argument("--rvv10-kernel", default="${RVV10_KERNEL}")
    p.add_argument("--architecture-config", type=Path, required=True)
    p.add_argument("--pseudo", type=Path, default=Path("data/pseudopotentials/GTH_PBE0_UZH_H_O"))
    p.add_argument("--equiformer-root", type=Path, default=Path("third_party/equiformer_v3"))
    p.add_argument("--ao-threshold", type=float, nargs=3, default=[1e-5, 1e-5, 1e-8],
                   help="mesh / XC / exchange (XC 1e-6 before 26 Oct 2026; the AO-exchange tiles use the runtime's 1e-4)")
    p.add_argument("--work-dir", default="/tmp/rev_m2_rt")
    p.add_argument("--save-forces", action="store_true")
    p.add_argument("--budget", action="store_true", help="fixed-density component error budget at the record density first")
    p.add_argument("--exact-exchange", action="store_true",
                   help="A3: exact FFT truncated exchange in place of K0 + point exchange (S0 only; no S1 / alpha)")
    p.add_argument("--stability", type=int, default=0, help="lowest k electronic-Hessian eigenvalues (untransformed system)")
    p.add_argument("--density-error", action="store_true", help="|rho_model - rho_exact| on the mesh (untransformed system)")
    p.add_argument("--observables", action="store_true",
                   help="control D (untransformed system): frontier orbitals, per-water multipoles and the cell dipole "
                        "against the exact record; with --s1 and an exact S1 the ROKS hole / particle orbitals")
    a = p.parse_args()
    import os
    if a.task_list is not None:
        lines = [l.split() for l in a.task_list.read_text().splitlines() if l.strip() and not l.startswith("#")]
        fields = lines[a.task]
        a.record = Path(os.environ.get("RECORDS", ".")) / fields[0]
        a.exact_s1 = None if fields[1] == "-" else Path(os.environ.get("ROKS_REF", ".")) / fields[1]
        a.xc_spec = a.xc_spec if fields[2] == "-" else fields[2]          # command-line spec kept for "-"
        a.x_spec = a.x_spec if fields[3] == "-" else fields[3]
        if len(fields) > 4:
            a.transforms = fields[4:]
    for key in ("checkpoint", "exchange_checkpoint", "k0_tables", "rvv10_kernel"):
        setattr(a, key, os.path.expandvars(getattr(a, key)))
    import gpu4pyscf  # noqa: F401  (GPU core terms; before the grid loader)
    from model.grids.ao import extract_basis
    from scripts.pbeh40_dielectric import analytic_polarizability, berry_matrices, electronic_dipole, ionic_dipole
    from scripts.pbeh40_fast_roks import FastPBEh40ROKS
    from scripts.controls_m2_grids import ao_rotation_matrix, build_learned, random_rotations, set_rotation, cubic_group
    from scripts.w64_records import load_record
    rec = dict(load_record(str(a.record)))
    rec["basis_id"] = np.asarray("gth-dzvp")
    small = torch.cuda.get_device_properties(0).total_memory < 30e9 \
        or os.environ.get("CONTROLS_SMALL_CACHES") == "1"            # 24 GB cards / shared desktop GPU
    model_class = FastPBEh40ROKS
    if a.exact_exchange:
        model_class = exact_exchange_class()
        a.s1 = a.alpha = a.budget = False
    model = model_class(rec, mesh_cache_gb=3.0 if small else 8.0, xc_cache_gb=2.5 if small else 6.0,
                           checkpoint=a.checkpoint, k0_tables=a.k0_tables, rvv10_kernel=a.rvv10_kernel,
                           exchange_checkpoint=a.exchange_checkpoint, exchange_rule=(8, 4, 50),
                           architecture_config=a.architecture_config, pseudo=a.pseudo,
                           work_dir=Path(a.work_dir) / "model", ao_thresholds=tuple(a.ao_threshold))
    dev = model.dev
    T = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float64, device=dev)  # noqa: E731
    lattice = model.lattice
    r0 = T(rec["positions_angstrom"]) / BOHR_ANG
    from model.periodic.periodic_cell import build_periodic_cell
    cell0 = build_periodic_cell(rec, a.pseudo, precision=1e-10)
    basis = extract_basis(cell0, device="cuda")
    from scripts.controls_m2_fixed_density import load_specs
    specs = {s["name"]: s for s in load_specs(a.specs)} if a.specs else {}
    # quadratures: production grids rebuilt as rotatable providers unless a spec replaces them
    if a.xc_spec:
        model.tiled = make_provider(specs[a.xc_spec], rec, basis, a, "xc")
    else:
        model.tiled = build_learned(rec, checkpoint=a.checkpoint, rule=(12, 5, 146), drops=(3, 1),
                                    architecture_config=a.architecture_config, pseudo=a.pseudo,
                                    equiformer_root=a.equiformer_root, work_dir=Path(a.work_dir) / "xc",
                                    ao_threshold=a.ao_threshold[1])
    if a.x_spec:
        model.tiled_x = make_provider(specs[a.x_spec], rec, basis, a, "x")
    else:
        model.tiled_x = build_learned(rec, checkpoint=a.exchange_checkpoint, rule=(8, 4, 50),
                                      drops=tuple(a.exchange_drops), architecture_config=a.architecture_config,
                                      pseudo=a.pseudo,
                                      equiformer_root=a.equiformer_root, work_dir=Path(a.work_dir) / "x",
                                      ao_threshold=a.ao_threshold[2])
    if a.grid_copies > 1:
        rots = [np.eye(3)] + random_rotations(a.grid_copies - 1, seed=a.copies_seed)
        model.tiled = AveragedGrid(model.tiled, rots)
        model.tiled_x = AveragedGrid(model.tiled_x, rots)
    ref_e0 = float(np.asarray(rec["energy_total_ha"]))
    ref_f0 = T(rec["forces_total_ha_per_bohr"])
    ex = torch.load(a.exact_s1, map_location="cpu", weights_only=False) if a.exact_s1 else None
    mo0 = T(rec["mo_coeff"])
    nocc = model.nocc
    numbers = torch.as_tensor(model.numbers, device=dev)
    charges = None
    a.output.parent.mkdir(parents=True, exist_ok=True)
    log = a.output.open("a")
    if a.budget:
        t0 = time.perf_counter()
        row = dict(record=str(a.record), mode="budget", xc_spec=a.xc_spec or "production", x_spec=a.x_spec or "production",
                   **budget(model, rec, r0, T), seconds=round(time.perf_counter() - t0, 2))
        log.write(json.dumps(row) + "\n"); log.flush()
        print(json.dumps(row), flush=True)
    for index, name in enumerate(a.transforms):
        tick = time.perf_counter()
        r, q = apply_transform(name, r0, lattice, model.mesh.mesh[0])
        grot = None
        if name.startswith("grid:"):
            spec = name.split(":", 1)[1]
            kind, *rest = spec.split(":")
            grot = cubic_group()[int(rest[0])] if kind == "cubic" else \
                random_rotations(int(rest[1]) + 1, seed=int(rest[0]))[int(rest[1])]
        for prov in (model.tiled, model.tiled_x):
            if isinstance(prov, AveragedGrid):
                prov.global_rotation = grot
            else:
                set_rotation(prov, grot)
        u = None
        if q is not None:
            u = T(ao_rotation_matrix(cell0, q.cpu().numpy()))
        mo = mo0 if u is None else u @ mo0
        model.timer.seconds.clear()
        model.prepare(r)
        if a.cold_start:
            c_start = model.cold_orbitals()
        elif hasattr(model, "predict"):
            c_start = model.predict(mo)[:, :nocc]
        else:                                    # closed-shell class (--exact-exchange): Loewdin-orthonormal occupied
            c_start = mo[:, :nocc]
            lam, vec = torch.linalg.eigh(c_start.mT @ model.g["s"] @ c_start)
            c_start = c_start @ (vec / lam.sqrt()) @ vec.mT
        t0 = time.perf_counter()
        s0 = model.scf(c_start, tol_grad=a.tol, tol_energy=1e-6, max_cycle=60)
        solver = "cdiis"
        if not s0["converged"] and hasattr(model, "scf_direct"):
            # the production MD policy (scripts.pbeh40_fast_md): where the S0 gap nearly closes (post-hop ESMD frames)
            # CDIIS with aufbau occupations can run away; direct minimization from the same start
            s0 = model.scf_direct(c_start, tol_grad=a.tol, max_iter=200)
            solver = "direct (CDIIS not converged)"
        t_scf = time.perf_counter() - t0
        c_occ = s0["c_occ"]
        row = dict(record=str(a.record), transform=name, xc_spec=a.xc_spec or "production",
                   x_spec="exact" if a.exact_exchange else (a.x_spec or "production"), grid_copies=a.grid_copies,
                   xc_points=int(model.g["coords"].shape[0]), x_points=int(model.g["x_grid"]["coords"].shape[0]),
                   s0_energy=s0["energy"], s0_parts=s0["parts"], s0_cycles=s0["cycles"], s0_solver=solver,
                   s0_converged=bool(s0["converged"]), s0_first_error=s0["history"][0]["error"],
                   s0_energy_error_mha=1000.0 * (s0["energy"] - ref_e0),
                   s0_energy_error_mha_per_water=1000.0 * (s0["energy"] - ref_e0) / int((numbers == 8).sum()),
                   gap_ev=s0["gap_ev"], scf_seconds=round(t_scf, 2))
        do_extra = index % a.s1_every == 0
        if name == "none" and a.density_error:
            row.update(density_error(model, s0["density"], rec, T))
        if name == "none" and a.stability:
            t0 = time.perf_counter()
            row.update(lowest_hessian_eigenvalues(model, c_occ, k=a.stability))
            row["hessian_seconds"] = round(time.perf_counter() - t0, 2)
        z = berry_matrices(model)
        dip = (ionic_dipole(model, r) + electronic_dipole(model, c_occ, z))
        row["dipole_raw"] = dip.cpu().tolist()
        if name == "none" and a.observables:
            row.update(frontier_orbitals(model, s0, rec, T))
            if not a.exact_exchange:
                full = full_operator_virtual_levels(model, s0)
                ee = np.asarray(rec["mo_energy"]) * HA_EV
                lev = np.asarray(full["full_operator_levels_ev"])
                full.update(lumo_full_ev=float(lev[0]), lumo_full_error_ev=float(lev[0] - ee[nocc]),
                            gap_full_error_ev=float((lev[0] - row["homo_ev"]) - (ee[nocc] - ee[nocc - 1])),
                            vir_low_full_mae_ev=float(np.abs(lev - ee[nocc:nocc + len(lev)]).mean()))
                row.update(full)
            row.update(water_multipoles(model, s0["density"], rec, T, r))
            row.update(cell_dipole_error(model, c_occ, rec, T, r, z))
        if a.alpha and do_extra:
            t0 = time.perf_counter()
            alpha, iters, resid, _ = analytic_polarizability(model, c_occ, z, tol=a.cpks_tol, max_iter=60)
            alpha = alpha.to(dev)
            if q is not None:
                alpha = q.mT @ alpha @ q
            row.update(alpha=alpha.cpu().tolist(), cpks_iterations=iters, alpha_seconds=round(time.perf_counter() - t0, 2))
        t0 = time.perf_counter()
        f0, pieces = model.forces(c_occ, s0["mo_energy"][:nocc])
        t_f0 = time.perf_counter() - t0
        net = f0.sum(0)
        f0b = f0 if q is None else f0 @ q
        d0 = (f0b - ref_f0) * MEV
        row.update(s0_force_rmse_mev_per_ang=float(d0.square().mean().sqrt()),
                   s0_force_max_mev_per_ang=float(d0.abs().max()),
                   s0_net_force_mev_per_ang=float((net * MEV).norm()), s0_force_seconds=round(t_f0, 2),
                   s0_net_force_parts={k: float((v.sum(0) * MEV).norm()) for k, v in pieces.items()})
        if a.save_forces:
            row["s0_forces"] = f0b.cpu().numpy().round(9).tolist()
        if a.s1 and do_extra:
            model.prepare(r)
            c1 = T(ex["c"]) if ex is not None else s0["mo_coeff"]
            if ex is not None and u is not None:
                c1 = u @ c1
            c1 = model.predict(c1)
            t0 = time.perf_counter()
            s1 = model.roks(c1, tol=a.s1_tol, max_iter=150)
            f1, _ = model.roks_forces()
            t_s1 = time.perf_counter() - t0
            f1b = f1 if q is None else f1 @ q
            row.update(s1_energy=s1["energy"], s1_evaluations=s1["iterations"], s1_converged=bool(s1["converged"]),
                       vertical_ev=(s1["energy"] - s0["energy"]) * HA_EV, s1_seconds=round(t_s1, 2),
                       s1_net_force_mev_per_ang=float((f1.sum(0) * MEV).norm()),
                       s1_minus_s0_net=float(((f1 - f0).sum(0) * MEV).norm()))
            if ex is not None:
                ref_f1 = T(ex["forces_ha_per_bohr"])
                d1 = (f1b - ref_f1) * MEV
                dd = ((f1b - f0b) - (ref_f1 - ref_f0)) * MEV
                row.update(s1_energy_error_mha=1000.0 * (s1["energy"] - float(ex["energy"])),
                           vertical_exact_ev=(float(ex["energy"]) - ref_e0) * HA_EV,
                           vertical_error_ev=((s1["energy"] - s0["energy"]) - (float(ex["energy"]) - ref_e0)) * HA_EV,
                           s1_force_rmse_mev_per_ang=float(d1.square().mean().sqrt()),
                           s1_force_max_mev_per_ang=float(d1.abs().max()),
                           s1_minus_s0_force_rmse_mev_per_ang=float(dd.square().mean().sqrt()))
                if name == "none" and a.observables:
                    row.update(s1_orbitals(model, s1, ex, T, z))
            if a.save_forces:
                row["s1_forces"] = f1b.cpu().numpy().round(9).tolist()
        row["seconds"] = round(time.perf_counter() - tick, 2)
        row["timers"] = {k: round(v, 3) for k, v in model.timer.seconds.items()}
        log.write(json.dumps(row) + "\n"); log.flush()
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()
                          if k not in ("s0_forces", "s1_forces", "timers", "s0_parts", "water_dipoles_d",
                                       "water_dipoles_exact_d")}), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
