#!/usr/bin/env python3
"""Cell dipole (Berry phase) and electronic polarizability (finite periodic field) of W64 water with the fast
PBEh(40)-rVV10 runtime (scripts/pbeh40_fast_scf.py): the inputs of IR and Raman spectra.

Berry phase (Resta; King-Smith & Vanderbilt), Gamma point, orthorhombic cell, closed shell:
  Z^d_mn = <m| exp(i G_d . r) |n>, G_d = 2 pi e_d / L_d   (AO matrices from one batched pass on the uniform mesh),
  M_d = sum_A Z_A R_A,d - (L_d / pi) Im ln det(C^T Z^d C)   (e bohr; valence charges Z_A of the GTH cores).
M is defined modulo the polarization quantum 2 L_d (two electrons per orbital); time series are unwrapped.

Analytic polarizability (default for Raman): CPKS with the model's electronic Hessian and the Berry-phase field
perturbation (LinearResponse, analytic_polarizability).  Finite field, kept as a check (Umari & Pasquarello, PRL 89, 157602 (2002); Souza, Iniguez & Vanderbilt, PRL 89, 117602 (2002)):
  E(eps) = E_0 - eps . M[C].  Its orbital action, F_field C = 1/4 dE/dC = sum_d (eps_d L_d / 2 pi) Im[Z^d C A_d^-1],
  A_d = C^T Z^d C, enters the SCF through the occupied-projected operator (exact in the OO and OV blocks; the OO
  block vanishes because M is invariant under occupied rotations).  Polarizability by central differences:
  alpha_dd' = [M_d(+eps e_d') - M_d(-eps e_d')] / (2 eps)  (bohr^3).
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


def berry_matrices(model):
    """[3] complex AO matrices Z^d = <m|exp(i G_d r)|n> (FP32 mesh quadrature, FP64 result) at the prepared geometry."""
    from scripts.qm9_b97_tiled import vjp_pass
    g, m = model.g, model.mesh
    lengths = model.lattice.diagonal()
    phase = (2.0 * math.pi) * m.points / lengths.to(m.points)            # [P, 3]
    fields = torch.cat([torch.cos(phase).mT, torch.sin(phase).mT]) * m.dv  # [6, P]
    dummy = torch.zeros(6, model.nao, model.nao, dtype=torch.float64, device=model.dev)
    ops, _, _ = vjp_pass(m.plan, dummy, m.points, g["m_ext"], fields.to(torch.float32), want_density=True,
                         want_geometry=False, dtype=torch.float32, cache=g["m_cache"])
    ops = [0.5 * (o + o.mT) for o in ops]
    return [torch.complex(ops[d], ops[d + 3]) for d in range(3)]


def ionic_dipole(model, positions_bohr):
    charges = torch.as_tensor([model.g["cell"].atom_charge(i) for i in range(len(model.numbers))],
                              dtype=torch.float64, device=model.dev)
    return (charges[:, None] * positions_bohr).sum(0)


def electronic_dipole(model, c_occ, z):
    lengths = model.lattice.diagonal()
    out = []
    for d in range(3):
        a = c_occ.mT.to(z[d].dtype) @ z[d] @ c_occ.to(z[d].dtype)
        sign, _ = torch.linalg.slogdet(a)
        out.append(-(lengths[d] / math.pi) * torch.angle(sign))
    return torch.stack(out)


def field_hook(model, z, field):
    """fock_extra for a homogeneous field eps (a.u., 3-vector): (occupied-projected F_field, -eps . M_el)."""
    from scripts.periodic_point_exchange import occupied_operator
    lengths = model.lattice.diagonal()

    def hook(c_occ):
        cz = c_occ.to(z[0].dtype)
        x = torch.zeros_like(c_occ)
        energy = 0.0
        for d in range(3):
            if field[d] == 0.0:
                continue
            a = cz.mT @ z[d] @ cz
            x = x + (field[d] * lengths[d] / (2.0 * math.pi)) * torch.imag(z[d] @ cz @ torch.linalg.inv(a))
            sign, _ = torch.linalg.slogdet(a)
            energy += float(field[d] * (lengths[d] / math.pi) * torch.angle(sign))     # -eps_d M_el,d
        return occupied_operator(x, c_occ, model.g["s"]), energy
    return hook


def polarizability(model, c_occ, z, eps=1e-3, tol=1e-5, max_cycle=40, tol_energy=1e-5):
    """3x3 electronic polarizability (bohr^3) by central differences of the Berry dipole in +-eps fields; the
    field SCFs start from the zero-field orbitals c_occ."""
    alpha = torch.zeros(3, 3, dtype=torch.float64)
    cycles = []
    for col in range(3):
        m_pm = []
        for sign in (1.0, -1.0):
            field = [0.0, 0.0, 0.0]
            field[col] = sign * eps
            model.fock_extra = field_hook(model, z, field)
            try:
                res = model.scf(c_occ, tol_grad=tol, tol_energy=tol_energy, max_cycle=max_cycle, fp32_eigh=False)
            finally:
                model.fock_extra = None
            cycles.append(res["cycles"])
            m_pm.append(electronic_dipole(model, res["c_occ"], z))
        alpha[:, col] = ((m_pm[0] - m_pm[1]) / (2.0 * eps)).cpu()
    return alpha, cycles


def _semilocal_first(rho, grad, weights):
    """Closed-shell 0.6 PBE-x + PBE-c first derivatives on the points (w dE/drho, w dE/dgrad rho), differentiable
    (the runtime's PBEh40SemilocalPoints.point_terms without its detach)."""
    from model.xc.pbe_torch import (_KAPPA, _pbe_exchange_density_and_first_derivatives,
                                         pbe_energy_density_and_first_derivatives)
    sigma = grad.square().sum(0)
    _, v_rho, v_sigma = pbe_energy_density_and_first_derivatives(rho, sigma)
    _, vx_rho, vx_sigma = _pbe_exchange_density_and_first_derivatives(rho, sigma, kappa=_KAPPA)
    return weights * (v_rho - 0.4 * vx_rho), 2.0 * weights * (v_sigma - 0.4 * vx_sigma) * grad


class LinearResponse:
    """Closed-shell CPKS of the fast runtime at a converged ground state: the electronic Hessian of the learned
    functional applied to occupied-virtual rotations kappa (C_occ -> C_occ + C_vir kappa).

      H kappa = 4 [C_v^T F B - kappa F_oo + C_v^T dF[dP] C_o],   B = C_v kappa,  dP = 2 (B C_o^T + C_o B^T),
    F the full model Fock (its point-exchange part applied to B by a ground-state sweep: ACE is exact on the occupied
    space only), dF the response of Hartree (mesh), semilocal xc (kernel by forward-mode AD on the learned grid) and the
    point exchange (response sweep); K0 and GTH have no response, rVV10 is held fixed (as in the lagged SCF).
    Occupied orbitals are the pivoted-Cholesky LMOs (localized point tables)."""

    def __init__(self, model, c_occ, response_mesh=None):
        from scripts.periodic_point_exchange import cholesky_orbitals, point_tables
        from scripts.qm9_b97_tiled import TiledAOCache, features_pass
        self.model = model
        g = model.g
        # Hartree response on its own (coarser) mesh: the response density of a homogeneous field is a smooth valence
        # polarization
        self.rmesh, self.r_ext, self.r_cache = model.mesh, g["m_ext"], g["m_cache"]
        if response_mesh is not None and response_mesh != model.mesh.mesh[0]:
            from model.grids.ao import extract_basis
            from scripts.periodic_mesh_hartree import MeshHartree
            rm = MeshHartree(extract_basis(g["cell"], device="cuda"), model.lattice.cpu().numpy(), response_mesh,
                             ao_threshold=model.mesh.table.threshold)
            self.r_ext = rm.prepare(g["r"]).detach()
            self.r_cache = TiledAOCache(rm.plan, rm.points, self.r_ext, 4e9, dtype=torch.float32, gradients=False,
                                        eval_dtype=torch.float32)
            self.rmesh = rm
        fock, _, _, _ = model.fock(c_occ, rvv10_fresh=False)       # g state (fock_nonpoint, mesh) at this density
        s = g["s"]
        self.lmo = cholesky_orbitals(c_occ)
        # virtual space: S-orthonormal complement of the occupied space, canonical in the full Fock
        x = g["x"]
        q = x.mT @ s @ self.lmo
        proj = torch.eye(q.shape[0], dtype=q.dtype, device=q.device) - q @ q.mT
        ev, ub = torch.linalg.eigh(proj)
        cv = x @ ub[:, ev > 0.5]
        fvv = cv.mT @ fock @ cv
        e_v, u = torch.linalg.eigh(0.5 * (fvv + fvv.mT))
        self.cv, self.e_v = cv @ u, e_v
        self.f_oo = self.lmo.mT @ fock @ self.lmo
        self.f_oo = 0.5 * (self.f_oo + self.f_oo.mT)
        self.fock_nonpoint = g["fock_nonpoint"]
        gx = g["x_grid"]
        if model.exchange_backend == "ao":      # AO-basis point exchange: the ground-state operator itself
            self.v_pts = g["v_pts"]
        else:
            self.y_occ = point_tables(gx["coords"], gx["extended"], gx["plan"], self.lmo, cache=gx["cache"])
            self.y_plus = math.sqrt(2.0) * self.y_occ
        p = 2.0 * self.lmo @ self.lmo.mT
        rho, grad = features_pass(g["plan"], p[None], g["coords"], g["extended"], gradient=True, dtype=torch.float32,
                                  cache=g["cache"])
        self.rho0, self.grad0 = rho[0].double(), grad[0].double()
        self.w = g["weights"].double()
        self.denominator = 4.0 * (self.e_v[:, None] - self.f_oo.diagonal()[None, :])

    def hessian(self, kappas):
        """[H kappa_k] for a list of [nvir, nocc] trial rotations (one batched response build)."""
        from scripts.periodic_point_exchange import point_exchange_response, point_table_adjoint, point_tables
        from scripts.pbeh40_fast_scf import ALPHA
        from scripts.qm9_b97_tiled import features_pass, vjp_pass
        model, g, m = self.model, self.model.g, self.rmesh
        lmo, cv = self.lmo, self.cv
        bs = [cv @ k for k in kappas]
        dps = torch.stack([2.0 * (b @ lmo.mT + lmo @ b.mT) for b in bs])
        # Hartree response on the mesh
        drho, _ = features_pass(m.plan, dps, m.points, self.r_ext, gradient=False, dtype=torch.float32,
                                cache=self.r_cache)
        pot = torch.stack([m.potential(r) for r in drho])
        op_j, _, _ = vjp_pass(m.plan, dps, m.points, self.r_ext, m.dv * pot, want_density=True, want_geometry=False,
                              dtype=torch.float32, cache=self.r_cache)
        # semilocal kernel on the learned grid (forward-mode AD of the first derivatives)
        drx, dgx = features_pass(g["plan"], dps, g["coords"], g["extended"], gradient=True, dtype=torch.float32,
                                 cache=g["cache"])
        da, db = [], []
        for k in range(len(kappas)):
            _, (ta, tb) = torch.func.jvp(lambda r, gr: _semilocal_first(r, gr, self.w), (self.rho0, self.grad0),
                                         (drx[k].double(), dgx[k].double()))
            da.append(ta); db.append(tb)
        op_xc, _, _ = vjp_pass(g["plan"], dps, g["coords"], g["extended"], torch.stack(da).float(),
                               torch.stack(db).float(), want_density=True, want_geometry=False, dtype=torch.float32,
                               cache=g["cache"])
        # point exchange: ground-state action on B, response action on the occupied orbitals
        gx = g["x_grid"]
        if model.exchange_backend == "ao":
            # AO basis: K[dP] B from the ground-state operator, K[delta P_k] C from one multi-density sweep; in the
            # layout of the MO adjoint below (-(alpha/2) adj = operator action)
            from scripts.periodic_ao_exchange import ao_exchange
            _, focks = ao_exchange(gx["ao_plan"], list(dps), model.ao_options())
            adj = torch.cat([self.v_pts @ b for b in bs] + [fk @ lmo for fk in focks], 1) / (-0.5 * ALPHA)
        else:
            ybs = [point_tables(gx["coords"], gx["extended"], gx["plan"], b, cache=gx["cache"]) for b in bs]
            act_a, act_r = point_exchange_response(gx["coords"], gx["weights"], self.y_plus, gx["y_minus"],
                                                   self.y_occ, ybs, gx["pair"], model.options)
            adj = point_table_adjoint(gx["plan"], torch.cat(act_a + act_r, 1), gx["coords"], gx["extended"],
                                      model.nao, cache=gx["cache"])
        n = lmo.shape[1]
        out = []
        for k, (kap, b) in enumerate(zip(kappas, bs)):
            fb = self.fock_nonpoint @ b - 0.5 * ALPHA * adj[:, k * n:(k + 1) * n]
            df_occ = 0.5 * (op_j[k] + op_j[k].mT + op_xc[k] + op_xc[k].mT) @ lmo \
                - 0.5 * ALPHA * adj[:, (len(kappas) + k) * n:(len(kappas) + k + 1) * n]
            out.append(4.0 * (cv.mT @ fb - kap @ self.f_oo + cv.mT @ df_occ))
        return out

    def kappa_from_density(self, dp):
        """Trial rotation of an AO density response dP = 2 (B C^T + C B^T): kappa = C_v^T S dP S C / 2 (warm start
        from the previous MD frame)."""
        s = self.model.g["s"]
        return 0.5 * (self.cv.mT @ s @ dp @ s @ self.lmo)

    def density(self, kappa):
        b = self.cv @ kappa
        return 2.0 * (b @ self.lmo.mT + self.lmo @ b.mT)

    def solve(self, rhs, tol=1e-4, max_iter=40, guess=None):
        """Preconditioned CG for H x_k = rhs_k (all k together; optional starting rotations ``guess``, which end the
        solve without an iteration if they already meet ``tol``); returns (solutions, iterations, relative residual
        norms, residual vectors r_k = rhs_k - H x_k)."""
        d = self.denominator.abs().clamp_min(1e-3)
        if guess is None:
            x = [torch.zeros_like(r) for r in rhs]
            r = [b.clone() for b in rhs]
        else:
            x = [gk.clone() for gk in guess]
            r = [b - h for b, h in zip(rhs, self.hessian(x))]
        norms = [float(b.norm()) for b in rhs]

        def relative():
            return [float(ri.norm()) / nb for ri, nb in zip(r, norms)]
        active = [k for k, v in enumerate(relative()) if v > tol]
        z = [ri / d for ri in r]
        pdir = [zi.clone() for zi in z]
        rz = [float((ri * zi).sum()) for ri, zi in zip(r, z)]
        it = 0
        while active and it < max_iter:
            it += 1
            hp = self.hessian([pdir[k] for k in active])
            for j, k in enumerate(active):
                step = rz[k] / float((pdir[k] * hp[j]).sum())
                x[k] = x[k] + step * pdir[k]
                r[k] = r[k] - step * hp[j]
            res = relative()
            active = [k for k in active if res[k] > tol]
            for k in active:
                z[k] = r[k] / d
                rz_new = float((r[k] * z[k]).sum())
                pdir[k] = z[k] + (rz_new / rz[k]) * pdir[k]
                rz[k] = rz_new
        return x, it, relative(), r


def extrapolate_responses(history):
    """Warm start for the next frame from the AO density responses of the last frames (newest first, equally spaced
    in time): constant, linear or quadratic extrapolation."""
    coefficients = {1: (1.0,), 2: (2.0, -1.0), 3: (3.0, -3.0, 1.0)}[len(history)]
    return [sum(c * frame[d] for c, frame in zip(coefficients, history)) for d in range(len(history[0]))]


def analytic_polarizability(model, c_occ, z, tol=1e-4, max_iter=40, previous=None, response_mesh=None):
    """3x3 electronic polarizability (bohr^3) by CPKS with the Berry-phase field perturbation:
    alpha_dd' = b_d . H^-1 b_d',  b_d = dM_d/dkappa = 4 C_v^T X_d,  X_d = (L_d / 2 pi) Im[Z_d C (C^T Z_d C)^-1],
    evaluated by its variational (Hylleraas) form b_d . x_d' + x_d . (b_d' - H x_d'), whose error is second order in
    the solution error (b . x alone is first order: at a 4e-3 relative residual 0.007 vs 0.08 bohr^3 on W64).
    ``previous``: the AO density responses returned for the previous frame (warm start), or a list of those of the
    last frames, newest first (extrapolate_responses).  Returns (alpha, iterations, residuals, density responses)."""
    lr = LinearResponse(model, c_occ, response_mesh)
    lengths = model.lattice.diagonal()
    lc = lr.lmo.to(z[0].dtype)
    rhs = []
    for d in range(3):
        xd = (lengths[d] / (2.0 * math.pi)) * torch.imag(z[d] @ lc @ torch.linalg.inv(lc.mT @ z[d] @ lc))
        rhs.append(4.0 * (lr.cv.mT @ xd))
    if previous is not None and len(previous) and isinstance(previous[0], (list, tuple)):
        previous = extrapolate_responses(previous)
    guess = None if previous is None else [lr.kappa_from_density(dp) for dp in previous]
    sol, iterations, residuals, r = lr.solve(rhs, tol, max_iter, guess)
    alpha = torch.tensor([[float((rhs[i] * sol[j]).sum() + (sol[i] * r[j]).sum()) for j in range(3)]
                          for i in range(3)], dtype=torch.float64)
    return alpha, iterations, residuals, [lr.density(k) for k in sol]


def unwrap(series, quanta):
    """Continuous dipole time series: remove jumps by the polarization quanta [3]."""
    out = np.array(series, dtype=float)
    for t in range(1, len(out)):
        delta = out[t] - out[t - 1]
        out[t:] -= np.round(delta / quanta) * quanta
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("trajectory", type=Path, help="extended XYZ from scripts/pbeh40_fast_md.py (or one record .npz)")
    p.add_argument("--record", type=Path, required=True,
                   help="PBEh(40) record of the same cell (setup, first orbitals), or a packed ESMD SI file with --si-id")
    p.add_argument("--si-id", type=int, default=None,
                   help="--record is a packed SI file (scripts/hydrated_electron_vertical.py --pack): use this trajectory's "
                        "cell and atom order; the first frame starts from the reference-atom density")
    p.add_argument("--work-dir", type=Path, default=None, help="model build directory (default: next to --output)")
    p.add_argument("--output", type=Path, required=True, help="jsonl: per frame dipole (and polarizability)")
    p.add_argument("--every", type=int, default=1, help="use every k-th frame")
    p.add_argument("--polarizability", choices=["none", "analytic", "field"], default="none")
    p.add_argument("--eps", type=float, default=1e-3)
    p.add_argument("--cpks-tol", type=float, default=1e-4)
    p.add_argument("--response-mesh", type=int, default=None, help="mesh of the Hartree response (default: the SCF mesh)")
    p.add_argument("--tol-grad", type=float, default=1e-5)
    p.add_argument("--shift-bohr", type=float, default=0.0, help="test: translate every atom along x")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=None)
    p.add_argument("--checkpoint", default="runs/m2_joint/c2oo_s4000/best_xc.pt")
    p.add_argument("--k0-tables", default="runs/pbeh40_k0/pair_ri_k0_gth_dzvp_b17.pt")
    p.add_argument("--rvv10-kernel", default="runs/pbeh40_k0/rVV10_kernel_table.dat")
    p.add_argument("--exchange-checkpoint", default="runs/m2_joint/c2oo_s4000/best_x.pt")
    p.add_argument("--exchange-rule", type=int, nargs=3, default=(8, 4, 50))
    p.add_argument("--architecture-config", default=None)
    a = p.parse_args()
    from scripts.pbeh40_fast_scf import FastPBEh40
    from scripts.w64_records import load_record
    if a.si_id is not None:            # as scripts/pbeh40_fast_md.py: one trajectory of the packed SI file
        with np.load(a.record) as zf:
            packed = {k: np.asarray(zf[k]) for k in zf.files}
        k_si = int(np.nonzero(packed["ids"] == a.si_id)[0][0])
        rec = dict(atomic_numbers=packed["numbers"], positions_angstrom=packed["x0"][k_si],
                   cell_angstrom=packed["cell_angstrom"], cell_bohr=packed["cell_angstrom"] / BOHR_ANG,
                   basis_id=np.asarray("gth-dzvp"))
    else:
        rec = dict(load_record(a.record))
    kw = dict(checkpoint=a.checkpoint, k0_tables=a.k0_tables, rvv10_kernel=a.rvv10_kernel,
              exchange_checkpoint=a.exchange_checkpoint, exchange_rule=tuple(a.exchange_rule),
              work_dir=a.work_dir or a.output.parent / (a.output.stem + "_build"))
    if a.architecture_config:
        kw["architecture_config"] = a.architecture_config
    model = FastPBEh40(rec, **kw)
    dev = model.dev
    if a.trajectory.suffix == ".npz":
        frames = [(np.asarray(rec["positions_angstrom"]), None)]
    else:
        from ase.io import iread
        frames = ((atoms.get_positions(), atoms.info.get("step"))
                  for atoms in iread(str(a.trajectory), index=f"{a.start}:{a.stop or ''}:{a.every}"))
    c_occ = None
    if "mo_coeff" in rec:
        c_occ = torch.as_tensor(np.asarray(rec["mo_coeff"])[:, :model.nocc], dtype=torch.float64, device=dev)
    lengths = model.lattice.diagonal().cpu().numpy()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    log = a.output.open("a")
    response = None
    for k, (pos, md_step) in enumerate(frames):
        tick = time.perf_counter()
        r = torch.as_tensor(np.asarray(pos) / BOHR_ANG, dtype=torch.float64, device=dev)
        r[:, 0] += a.shift_bohr
        model.prepare(r)
        if c_occ is None:              # bare geometry: reference-atom (P0) cold start
            c_occ = model.cold_orbitals()
        s = model.g["s"]
        lam, u = torch.linalg.eigh(c_occ.mT @ s @ c_occ)
        c_occ = c_occ @ (u / lam.sqrt()) @ u.mT
        res = model.scf(c_occ, tol_grad=a.tol_grad, tol_energy=1e-5, max_cycle=60)
        c_occ = res["c_occ"]
        z = berry_matrices(model)
        m_el = electronic_dipole(model, c_occ, z)
        row = dict(frame=a.start + k * a.every, energy_ha=res["energy"], scf_cycles=res["cycles"],
                   dipole_electronic=m_el.cpu().tolist(), dipole_ionic=ionic_dipole(model, r).cpu().tolist(),
                   quantum=(2.0 * lengths).tolist())
        if md_step is not None:
            row["step"] = int(md_step)
        if a.polarizability == "field":
            alpha, cycles = polarizability(model, c_occ, z, a.eps, a.tol_grad)
            row.update(polarizability=alpha.tolist(), field_cycles=cycles)
        elif a.polarizability == "analytic":
            t_lr = time.perf_counter()
            alpha, iterations, residuals, response = analytic_polarizability(
                model, c_occ, z, tol=a.cpks_tol, previous=response, response_mesh=a.response_mesh)
            row.update(polarizability=alpha.tolist(), cpks_iterations=iterations, cpks_residuals=residuals,
                       cpks_seconds=round(time.perf_counter() - t_lr, 2))
        row["seconds"] = round(time.perf_counter() - tick, 2)
        log.write(json.dumps(row) + "\n"); log.flush()
        print(json.dumps({k_: row[k_] for k_ in ("frame", "scf_cycles", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
