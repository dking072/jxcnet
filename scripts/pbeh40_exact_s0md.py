#!/usr/bin/env python3
"""Exact-component S0 dynamics (the teacher's functional, every term exact) under the fast S0 MD's warm-start policy:
the denominator of the S0 MD-step speed-up (scripts/pbeh40_fast_md.py --state s0).

Same protocol as scripts/pbeh40_fast_md.py --state s0 --si-id N --masses ase (defaults): x0 and v0 from the deposited
frames 0 and 1, velocity Verlet with 0.5 fs, no thermostat; every step starts from the occupied space of the Kolafa
ASPC-extrapolated density (order --aspc of the last K + 2 densities, Loewdin-orthonormal in the new overlap) and runs
the same CDIIS (orthonormal basis, 8 vectors, max commutator < --tol-grad and |dE| < --tol-energy; rVV10 potential of
the first cycle kept in the loop, re-evaluated at the final density) to convergence, or ``--scf-cycles N`` fixed
cycles; forces at the final orbitals.  Exact terms (scripts/pbeh40_rvv10_periodic.PBEh40RVV10 with the fast truncated
exchange of scripts/pbeh40_exact_roks.ExactPBEh40ROKS): kinetic + GTH, Hartree, rVV10, semilocal (RKS multigrid),
exchange (ACE of the FFT truncated Coulomb on the 150 Ha mesh); forces as scripts/generate_periodic_pbeh40_rvv10_record
(fixed-P terms + Pulay + nuclear).  The first step starts from the fast model's converged S0 orbitals at x0 and is
converged fully.  ``step_s`` is the step's whole wall time (cell and mesh setup, guess, SCF, forces).

  --validate record.npz: energy and forces at a record's occupied orbitals against the record's exact components.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from gpu4pyscf import dft as _gpu  # noqa: F401  (before torch)
import cupy as cp
import torch

from scripts.pbeh40_exact_roks import ExactPBEh40ROKS

BOHR_ANG = 0.529177210903
HA_EV = 27.211386245988
FS_AU = 1.0 / 0.024188843265857
AMU_ME = 1822.888486209
KB_HA = 3.166811563e-6
MASS_ASE = {1: 1.008, 8: 15.999}


class ExactPBEh40RKS(ExactPBEh40ROKS):
    """Closed-shell exact S0 at one geometry (the record generator's conventions)."""

    def fock(self, c, vdw=None):
        """Energy, the symmetric Fock matrix (torch) and the rVV10 component of the density 2 c c^T; ``vdw``: a
        kept rVV10 component (lagged in the SCF loop)."""
        cs = self._c(c)
        p = 2.0 * cs @ cs.T
        ev = self.ev
        with self.timer("spin_independent"):
            core, hart = ev.core(p), ev.hartree(p)
            if vdw is None:
                vdw = ev.rvv10(p)
        with self.timer("semilocal"):
            sl = ev.semilocal(p)
        with self.timer("exchange"):
            state = ev.exchange_state(coeff=cs, weights=np.full(cs.shape[1], 2.0))
            kx = ev.exchange_ace(state)
            ev.last_exchange_state = None
            del state
            self.cp.get_default_memory_pool().free_all_blocks()
        f = core.operator + hart.operator + vdw.operator + sl.operator + kx.operator
        parts = dict(one_electron=core.energy, hartree=hart.energy, rvv10=vdw.energy, semilocal=sl.energy,
                     exchange=kx.energy, nuclear=self.e_nuc)
        return sum(parts.values()), self._t(0.5 * (f + f.T)), vdw, parts

    def orthogonal_basis(self):
        if "x" not in self.g:
            lam, u = torch.linalg.eigh(self.g["s"])
            self.g["s_eigh"] = (lam, u)
            self.g["x"] = (u / lam.sqrt()) @ u.mT
        return self.g["x"]

    def scf(self, c_occ, *, max_cycle=60, tol_grad=1e-5, tol_energy=1e-5, diis_space=8, lagged_rvv10=True):
        """CDIIS in the orthonormal basis, as scripts.pbeh40_fast_scf.FastPBEh40.scf (FP64 eigensolver)."""
        x, s = self.orthogonal_basis(), self.g["s"]
        fs, es = [], []
        energy_prev, vdw, converged = None, None, False
        for cycle in range(max_cycle):
            energy, fock, vdw_c, parts = self.fock(c_occ, vdw=vdw if lagged_rvv10 else None)
            vdw = vdw_c
            with self.timer("diis_diag"):
                fo_new = x.mT @ fock @ x
                u = x.mT @ (s @ c_occ)
                a_ = fo_new @ u
                comm = 2.0 * (a_ @ u.mT - u @ a_.mT)
                err = float(comm.abs().max())
                fs.append(fo_new)
                es.append(comm)
                if len(fs) > diis_space:
                    fs.pop(0)
                    es.pop(0)
                n = len(fs)
                b = torch.zeros(n + 1, n + 1, dtype=torch.float64, device=self.dev)
                for i in range(n):
                    for j in range(i + 1):
                        b[i, j] = b[j, i] = (es[i] * es[j]).sum()
                b[n, :n] = b[:n, n] = -1.0
                rhs = torch.zeros(n + 1, dtype=torch.float64, device=self.dev)
                rhs[n] = -1.0
                scale = b[:n, :n].diagonal().abs().max().clamp_min(1e-300)
                b[:n, :n] /= scale
                coef = torch.linalg.lstsq(b.cpu(), rhs.cpu()).solution[:n].to(self.dev)
                fo = sum(cf * f for cf, f in zip(coef, fs))
                _, v = torch.linalg.eigh(fo)
                c_new = x @ v[:, :self.nocc]
            converged = err < tol_grad and energy_prev is not None and abs(energy - energy_prev) < tol_energy
            energy_prev = energy
            if converged:
                break
            c_occ = c_new
        if lagged_rvv10:
            with self.timer("rvv10_final"):
                cs = self._c(c_occ)
                vdw_new = self.ev.rvv10(2.0 * cs @ cs.T)
                energy += vdw_new.energy - parts["rvv10"]
                parts["rvv10"] = vdw_new.energy
        eps, v = torch.linalg.eigh(fs[-1])
        c_all = x @ v
        return dict(energy=energy, parts=parts, converged=converged, cycles=cycle + 1, error=err,
                    c_occ=c_all[:, :self.nocc], mo_energy=eps)

    def forces(self, c_occ, mo_energy_occ):
        """-dE/dR (Ha/bohr) at the orbitals c_occ with orbital energies mo_energy_occ (fixed-P terms + Pulay)."""
        cs = self._c(c_occ)
        p = 2.0 * cs @ cs.T
        ev, out = self.ev, {}
        with self.timer("force_spin_independent"):
            out["core"] = ev.core(p, with_gradient=True).gradient
            out["hartree"] = ev.hartree(p, with_gradient=True).gradient
            out["rvv10"] = ev.rvv10(p, with_gradient=True).gradient
        with self.timer("force_semilocal"):
            out["semilocal"] = ev.semilocal(p, with_gradient=True).gradient
        with self.timer("force_exchange"):
            state = ev.exchange_state(coeff=cs, weights=np.full(cs.shape[1], 2.0))
            out["exchange"] = -np.asarray(self.ex.fixed_p_force(state, alpha=self.alpha))
            ev.last_exchange_state = None
            del state
            self.cp.get_default_memory_pool().free_all_blocks()
        with self.timer("force_pulay"):
            out["pulay"], _ = ev.pulay_gradient(self._c(mo_energy_occ), cs, np.full(cs.shape[1], 2.0))
        out["nuclear"] = np.asarray(self.g_nuc)
        grad = sum(np.asarray(v) for v in out.values())
        return -grad, {k: -np.asarray(v) for k, v in out.items()}


def validate(path, a):
    z = np.load(path)
    nocc = int((z["mo_occ"] > 0).sum())
    from scripts.pbeh40_rvv10_periodic import Contract
    ex = ExactPBEh40RKS(z["atomic_numbers"], z["positions_angstrom"], z["cell_angstrom"],
                        contract=Contract(rvv10_kernel=str(a.rvv10_kernel)))
    c = torch.as_tensor(z["occupied_coeff"], dtype=torch.float64, device=ex.dev)
    eps = torch.as_tensor(z["mo_energy"][:nocc], dtype=torch.float64, device=ex.dev)
    energy, _, _, parts = ex.fock(c)
    force, pieces = ex.forces(c, eps)
    ref = {"one_electron": "energy_one_electron_ha", "hartree": "energy_hartree_ha", "semilocal": "energy_semilocal_xc_ha",
           "exchange": "energy_exact_exchange_weighted_ha", "rvv10": "energy_rvv10_ha",
           "nuclear": "energy_nuclear_repulsion_ha"}
    fref = {"core": "force_core_fixed_p_ha_per_bohr", "hartree": "force_hartree_fixed_p_ha_per_bohr",
            "semilocal": "force_semilocal_fixed_p_ha_per_bohr", "exchange": "force_exchange_weighted_fixed_p_ha_per_bohr",
            "rvv10": "force_rvv10_fixed_p_ha_per_bohr", "pulay": "force_pulay_ha_per_bohr",
            "nuclear": "force_nuclear_ha_per_bohr"}
    mev = HA_EV * 1000.0 / BOHR_ANG
    out = dict(record=str(path), energy_ha=energy, energy_ref_ha=float(z["energy_total_ha"]),
               energy_diff_uha=(energy - float(z["energy_total_ha"])) * 1e6,
               parts_diff_uha={k: (parts[k] - float(z[v])) * 1e6 for k, v in ref.items()},
               force_rms_mev_ang=float(np.sqrt(((force - z["forces_total_ha_per_bohr"]) ** 2).mean())) * mev,
               force_parts_rms_mev_ang={k: float(np.sqrt(((pieces[k] - z[v]) ** 2).mean())) * mev
                                        for k, v in fref.items()},
               seconds=ex.seconds)
    print(json.dumps(out), flush=True)


def fast_start(numbers, x0_ang, cell_ang, a):
    """The fast model's converged S0 orbitals at x0 (the exact SCF's first guess)."""
    from scripts.pbeh40_fast_scf import FastPBEh40
    rec = dict(atomic_numbers=numbers, positions_angstrom=x0_ang, cell_angstrom=cell_ang,
               cell_bohr=cell_ang / BOHR_ANG, basis_id=np.asarray("gth-dzvp"))
    model = FastPBEh40(rec, checkpoint=a.checkpoint, k0_tables=a.k0_tables, rvv10_kernel=a.rvv10_kernel,
                       architecture_config=a.architecture_config, exchange_checkpoint=a.exchange_checkpoint,
                       work_dir=a.output / "build", mesh=a.mesh[0] if len(a.mesh) == 1 else list(a.mesh))
    model.prepare(torch.as_tensor(x0_ang / BOHR_ANG, dtype=torch.float64, device=model.dev))
    res = model.scf(model.cold_orbitals(), tol_grad=1e-5, max_cycle=80)
    c = res["c_occ"].detach().cpu()
    del model
    torch.cuda.empty_cache()
    return c


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("si_npz", type=Path, nargs="?")
    p.add_argument("--validate", type=Path, nargs="*", default=[])
    p.add_argument("--mesh", type=int, nargs="+", default=[161],
                   help="uniform mesh of the fast model that supplies the start orbitals and the t = 0 forces (one size, "
                        "cubic, or three for a supercell)")
    p.add_argument("--si-id", type=int)
    p.add_argument("--output", type=Path)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--dt-fs", type=float, default=0.5)
    p.add_argument("--tol-grad", type=float, default=1e-5)
    p.add_argument("--tol-energy", type=float, default=1e-5)
    p.add_argument("--scf-cycles", type=int, default=0, help="fixed DIIS cycles from the ASPC prediction (0: converge)")
    p.add_argument("--aspc", type=int, default=2, help="Kolafa ASPC predictor order K (uses K + 2 past densities)")
    p.add_argument("--rvv10-kernel", type=Path, default=Path("runs/pbeh40_k0/rVV10_kernel_table.dat"))
    p.add_argument("--checkpoint", type=Path, default=Path("runs/m2_joint/c2oo_s4000/best_xc.pt"))
    p.add_argument("--k0-tables", type=Path, default=Path("runs/pbeh40_k0/pair_ri_k0_gth_dzvp_b17.pt"))
    p.add_argument("--exchange-checkpoint", type=Path, default=Path("runs/m2_joint/c2oo_s4000/best_x.pt"))
    p.add_argument("--architecture-config", type=Path,
                   default=Path("runs/w64_spherical_transport_pilot_20261006/parent/w64-qualify-o16-h8-a110.json"))
    a = p.parse_args()
    if a.validate:
        for path in a.validate:
            validate(path, a)
        return
    from scripts.pbeh40_fast_md import aspc_coefficients
    from scripts.pbeh40_rvv10_periodic import Contract
    a.output.mkdir(parents=True, exist_ok=True)
    z = np.load(a.si_npz)
    k = int(np.nonzero(z["ids"] == a.si_id)[0][0])
    numbers = np.asarray(z["numbers"])
    cell = np.asarray(z["cell_angstrom"])
    lengths = np.diag(cell) / BOHR_ANG
    masses = np.array([MASS_ASE[int(q)] for q in numbers])[:, None] * AMU_ME
    dt = a.dt_fs * FS_AU
    contract = Contract(rvv10_kernel=str(a.rvv10_kernel))
    log_path = a.output / "md.jsonl"
    history = []                                     # converged densities (host), newest first

    def guess(c_prev, s_new, dev):
        """fast_md.guess: the occupied space of the ASPC-predicted density, Loewdin-orthonormal in s_new."""
        c = c_prev.to(dev)
        if history:
            order = min(a.aspc, len(history) - 2)
            p_ext = sum(b * q.to(dev) for b, q in zip(aspc_coefficients(order), history)) if order >= 0 \
                else history[0].to(dev)
            lam, u = torch.linalg.eigh(s_new)
            sh = (u * lam.sqrt()) @ u.mT
            ish = (u / lam.sqrt()) @ u.mT
            _, zv = torch.linalg.eigh(0.5 * sh @ p_ext @ sh)
            c = ish @ zv[:, -c.shape[1]:]
        m = c.mT @ s_new @ c
        lam_m, u_m = torch.linalg.eigh(m)
        return c @ (u_m / lam_m.sqrt()) @ u_m.mT

    def evaluate(x_bohr, c_prev, first):
        torch.cuda.synchronize()
        t_step = time.perf_counter()
        x_ang = (x_bohr % lengths) * BOHR_ANG
        exact = ExactPBEh40RKS(numbers, x_ang, cell, contract=contract)
        cp.cuda.get_current_stream().synchronize()
        t0 = time.perf_counter()
        c0 = guess(c_prev, exact.g["s"], exact.dev)
        fixed = a.scf_cycles > 0 and not first and len(history) >= a.aspc + 2
        res = exact.scf(c0, max_cycle=a.scf_cycles if fixed else 60, tol_grad=0.0 if fixed else a.tol_grad,
                        tol_energy=0.0 if fixed else a.tol_energy)
        cp.cuda.get_current_stream().synchronize()
        t_scf = time.perf_counter() - t0
        force, _ = exact.forces(res["c_occ"], res["mo_energy"][:exact.nocc])
        cp.cuda.get_current_stream().synchronize()
        now = time.perf_counter()
        c = res["c_occ"].detach()
        history.insert(0, (2.0 * c @ c.mT).cpu())
        del history[a.aspc + 2:]
        out = dict(energy=float(res["energy"]), converged=bool(res["converged"]), cycles=int(res["cycles"]),
                   error=res["error"], scf_s=t_scf, force_s=now - t0 - t_scf, setup_s=t0 - t_step,
                   step_s=now - t_step, seconds={kk: round(v, 3) for kk, v in exact.seconds.items()})
        del exact, res
        cp.get_default_memory_pool().free_all_blocks()
        torch.cuda.empty_cache()
        return np.asarray(force), c.cpu(), out

    def log(step, x, v, energy, info):
        ekin = 0.5 * float((masses * v ** 2).sum())
        row = dict(step=step, time_fs=step * a.dt_fs, potential_ha=energy, kinetic_ha=ekin, conserved_ha=energy + ekin,
                   temperature_k=2.0 * ekin / ((3 * len(numbers) - 3) * KB_HA), **info)
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({kk: (round(vv, 6) if isinstance(vv, float) else vv) for kk, vv in row.items()}), flush=True)

    x0 = np.asarray(z["x0"][k]) / BOHR_ANG
    x1 = np.asarray(z["x1"][k]) / BOHR_ANG
    c = fast_start(numbers, (x0 % lengths) * BOHR_ANG, cell, a)
    x, step = x0, 0
    force, c, info = evaluate(x, c, True)
    v = (x1 - x0 - lengths * np.round((x1 - x0) / lengths)) / dt - 0.5 * dt * force / masses
    log(step, x, v, info.pop("energy"), info)
    while step < a.steps:
        v_half = v + 0.5 * dt * force / masses
        x = x + dt * v_half
        step += 1
        force, c, info = evaluate(x, c, False)
        v = v_half + 0.5 * dt * force / masses
        log(step, x, v, info.pop("energy"), info)


if __name__ == "__main__":
    main()
