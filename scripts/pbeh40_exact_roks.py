#!/usr/bin/env python3
"""Exact-component ROKS S1 reference for periodic PBEh(40)-rVV10 water (validates scripts/pbeh40_fast_roks.py).

E_S1 = 2 E[M] - E[T] (CP2K LOW_SPIN_ROKS), the same orbital optimizer (scripts.pbeh40_fast_roks.ROKSMixin) with every
term exact (scripts/pbeh40_rvv10_periodic.PBEh40RVV10, the record contract):
  kinetic + GTH, Hartree, rVV10 at P_tot = P_alpha + P_beta (GPU4PySCF multigrid);
  semilocal 0.6 PBE-x + PBE-c per determinant, UKS multigrid (nr_uks, get_veff_ip1 with two spin densities);
  exchange (FFT truncated Coulomb, scripts/periodic_truncated_exx_fast.FastTruncatedExchange on the 150 Ha mesh):
    "channels" (as CP2K: every spin density of both determinants) E_s = -(a/2) P_s:K[P_s] = 2 a e_unit(C_s, w = 1),
      F_s = -a K_ACE[P_s]; the four exchange states are ~10 GB each on W64, so only their ACE matrices are kept;
    "shared" (the fastest exact form; scripts/pbeh40_fast_roks.py uses it on its points): the core-core pairs once,
      sum_(det,s) w E_s = -(a/2) sum_ij M_ij (ij|ji) with M = 2 (core-core), 1 (core-a, core-b, aa, bb), -1 (ab);
      one pass over [core, a, b] with weights (2, 1, 1) gives G_c^x C_core = -a K[2 P_c + P_a + P_b] C_core, two
      single-row passes the open actions -a K[P_c + P_a - P_b] a and -a K[P_c - P_a + P_b] b and the pair sums.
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

from scripts.pbeh40_fast_roks import ROKSMixin

BOHR_ANG = 0.529177210903


class ExactPBEh40ROKS(ROKSMixin):
    """Exact ROKS S1 at one geometry (positions in Angstrom)."""

    def __init__(self, numbers, positions_angstrom, cell_angstrom, *, contract=None, nocc=None, exchange="shared"):
        from scripts.pbeh40_rvv10_periodic import Contract, PBEh40RVV10, build_cell
        from scripts.periodic_truncated_exx_fast import FastTruncatedExchange
        self.cp, self.torch = cp, torch
        self.contract = contract or Contract()
        self.cell = build_cell(numbers, positions_angstrom, cell_angstrom, self.contract)
        self.ev = PBEh40RVV10(self.cell, self.contract)
        self.ex = FastTruncatedExchange(self.cell, self.ev.exx_mesh, self.contract.exx_rcut_angstrom / BOHR_ANG,
                                        cp, pair_budget_gb=self.contract.pair_budget_gb)
        self.ev.exx = self.ev._exx_production = self.ex           # one exchange mesh / AO evaluator
        cp.fft.config.get_plan_cache().set_memsize(-1)            # the exchange caps it; UKS multigrid plans exceed that
        self.alpha = self.contract.exx_fraction
        self.exchange_mode = exchange
        self.nocc = nocc or int(self.cell.nelectron) // 2
        self.dev = torch.device("cuda")
        self.seconds = {}
        self.g = {"s": self._t(self.ev.overlap())}
        self.e_nuc, self.g_nuc = self.ev.nuclear()

    # ---------------------------------------------------------------- helpers
    def _t(self, x):
        return self.torch.as_tensor(self.cp.asarray(x), device=self.dev, dtype=self.torch.float64)

    def _c(self, x):
        return self.cp.asarray(x.detach().contiguous())

    def timer(self, name):
        model = self

        class _T:
            def __enter__(self):
                model.cp.cuda.get_current_stream().synchronize()
                self.t0 = time.perf_counter()

            def __exit__(self, *exc):
                model.cp.cuda.get_current_stream().synchronize()
                model.seconds[name] = model.seconds.get(name, 0.0) + time.perf_counter() - self.t0
        return _T()

    def _semilocal_uks(self, dm2, with_gradient=False):
        from gpu4pyscf.pbc.dft import multigrid_v2
        cp = self.cp
        n, exc, vxc = self.ev.ni.nr_uks(self.cell, None, self.contract.semilocal_xc, cp.asarray(dm2), 0, 1, None,
                                        None, with_j=False)
        vxc = cp.asarray(vxc).reshape(2, *dm2.shape[-2:])
        grad = None
        if with_gradient:
            grad = multigrid_v2.get_veff_ip1(self.ev.ni, self.contract.semilocal_xc, cp.asarray(dm2), with_j=False,
                                             with_pseudo_vloc_orbital_derivative=False)
            grad = np.asarray(grad.get() if hasattr(grad, "get") else grad)
        return float(exc), vxc, grad

    def _exchange(self, cs):
        """E_s and the ACE operator -a K[P_s] of one spin channel (occupied orbitals cs, cupy)."""
        state = self.ex.apply_occupied(cs, np.ones(cs.shape[1]))
        energy = 2.0 * self.alpha * state.energy_unit_fraction
        op = -self.alpha * self.ex.ace_matrix(state)
        del state
        self.cp.get_default_memory_pool().free_all_blocks()
        return energy, op

    def _open_rows(self, psi, nc):
        """u_x = sum_j M_xj psi_j v_xj for x = a, b (M_a = (1 core, 1, -1), M_b = (1 core, -1, 1)) and the pair
        integrals (xj|jx) [2, n] (rectangular pair FFTs: 2 n of them)."""
        cp, ex = self.cp, self.ex
        n = psi.shape[0]
        chunk = max(1, min(n, ex.block_size(n) ** 2))
        us, pairs = [], []
        for x, (wa, wb) in ((nc, (1.0, -1.0)), (nc + 1, (-1.0, 1.0))):
            w = cp.ones(n)
            w[nc], w[nc + 1] = wa, wb
            u = cp.zeros(psi.shape[1])
            pair = cp.zeros(n)
            for j0 in range(0, n, chunk):
                j1 = min(n, j0 + chunk)
                rho = psi[x][None] * psi[j0:j1]
                v = ex._convolve(rho)
                u += ((w[j0:j1, None] * psi[j0:j1]) * v).sum(0)
                pair[j0:j1] = (rho * v).sum(1) * ex.dvol
                del rho, v
            us.append(u)
            pairs.append(pair)
        return cp.stack(us), cp.stack(pairs)

    def _exchange_shared(self, core, opn):
        """{det: sum_s E_s}, the weighted actions [G_c^x C_core, G_a^x a, G_b^x b] (AO) and (psi, u^M, coeff)."""
        cp, ex = self.cp, self.ex
        nc = core.shape[1]
        coeff = cp.concatenate([core, opn], 1)
        state = ex.apply_occupied(coeff, np.r_[np.full(nc, 2.0), 1.0, 1.0])
        u_open, pair = self._open_rows(state.psi, nc)
        m = (state.psi[:nc] * state.u[:nc]).sum(1) * ex.dvol          # sum_j w_j (ij|ji), i in the core
        s_ca, s_aa, s_ab = float(pair[0, :nc].sum()), float(pair[0, nc]), float(pair[0, nc + 1])
        s_cb, s_bb = float(pair[1, :nc].sum()), float(pair[1, nc + 1])
        s_cc = 0.5 * (float(m.sum()) - s_ca - s_cb)
        a = self.alpha
        energy = {"T": -0.5 * a * ((s_cc + 2 * s_ca + 2 * s_cb + s_aa + s_bb + 2 * s_ab) + s_cc),
                  "M": -0.5 * a * ((s_cc + 2 * s_ca + s_aa) + (s_cc + 2 * s_cb + s_bb))}
        u = cp.concatenate([state.u[:nc], u_open], 0)
        action = -a * ex.ao.project(u, ex.dvol)
        psi = state.psi
        del state
        return energy, action, (psi, u, coeff)

    # ---------------------------------------------------------------- energy and Fock matrices
    def determinant_energy(self, ca, cb):
        """Exact UKS energy of one determinant (validation: closed shell ca = cb reproduces the RKS record)."""
        cp = self.cp
        pa, pb = ca @ ca.T, cb @ cb.T
        p = pa + pb
        e = self.ev.core(p).energy + self.ev.hartree(p).energy + self.ev.rvv10(p).energy + self.e_nuc
        e += self._semilocal_uks(cp.stack([pa, pb]))[0]
        e += self._exchange(ca)[0] + self._exchange(cb)[0]
        return e

    def roks_fock(self, c, rvv10_fresh=True):
        cp = self.cp
        dets = {d: tuple(self._c(x) for x in v) for d, v in self.determinants(c).items()}
        ca, cb = dets["T"]
        p_tot = ca @ ca.T + cb @ cb.T
        with self.timer("spin_independent"):
            core, hart, vdw = self.ev.core(p_tot), self.ev.hartree(p_tot), self.ev.rvv10(p_tot)
            f_si = core.operator + hart.operator + vdw.operator
            parts = dict(one_electron=core.energy, hartree=hart.energy, rvv10=vdw.energy, nuclear=self.e_nuc)
        weights = {"T": -1.0, "M": 2.0}
        shared = self.exchange_mode == "shared"
        if shared:
            nc = self.nocc - 1
            with self.timer("exchange"):
                e_x, x_act, _ = self._exchange_shared(cb, ca[:, nc:nc + 2])
        focks, energy = {}, sum(parts.values())
        for det, (c_a, c_b) in dets.items():
            with self.timer("semilocal"):
                e_sl, vxc, _ = self._semilocal_uks(cp.stack([c_a @ c_a.T, c_b @ c_b.T]))
            if shared:
                k_a = k_b = 0.0
                e_xd = e_x[det]
            else:
                with self.timer("exchange"):
                    (e_xa, k_a), (e_xb, k_b) = self._exchange(c_a), self._exchange(c_b)
                e_xd = e_xa + e_xb
            parts[f"semilocal_{det}"], parts[f"exchange_{det}"] = e_sl, e_xd
            energy += weights[det] * (e_sl + e_xd)
            focks[det] = tuple(self._t(0.5 * (f + f.T)) for f in (f_si + vxc[0] + k_a, f_si + vxc[1] + k_b))
        terms = self.terms_from_focks(focks)
        if shared:
            from scripts.periodic_point_exchange import occupied_operator
            nc = self.nocc - 1
            core, x_act = self._t(cb), self._t(x_act)
            terms["exchange"] = (core, x_act[:, :nc], x_act[:, nc:])
            terms["average"] = terms["average"] + occupied_operator(0.5 * x_act[:, :nc], core, self.g["s"])
        return energy, terms, parts

    # ---------------------------------------------------------------- forces
    def roks_forces(self):
        """-dE_S1/dR (Ha/bohr) at the converged orbitals (fixed-density terms + Pulay)."""
        from gpu4pyscf.pbc.grad.rhf import contract_h1e_dm
        from gpu4pyscf.pbc.gto import int1e
        cp = self.cp
        st = self._roks_state
        c = st["c"]
        dets = {d: tuple(self._c(x) for x in v) for d, v in self.determinants(c).items()}
        ca, cb = dets["T"]
        p_tot = ca @ ca.T + cb @ cb.T
        out = {}
        with self.timer("force_spin_independent"):
            out["core"] = self.ev.core(p_tot, with_gradient=True).gradient
            out["hartree"] = self.ev.hartree(p_tot, with_gradient=True).gradient
            out["rvv10"] = self.ev.rvv10(p_tot, with_gradient=True).gradient
        weights = {"T": -1.0, "M": 2.0}
        out["semilocal"] = 0.0
        out["exchange"] = 0.0
        for det, (c_a, c_b) in dets.items():
            with self.timer("force_semilocal"):
                out["semilocal"] = out["semilocal"] + weights[det] * self._semilocal_uks(
                    cp.stack([c_a @ c_a.T, c_b @ c_b.T]), with_gradient=True)[2]
            if self.exchange_mode == "shared":
                continue
            with self.timer("force_exchange"):
                for cs in (c_a, c_b):
                    state = self.ex.apply_occupied(cs, np.ones(cs.shape[1]))
                    out["exchange"] = out["exchange"] - weights[det] * 2.0 * self.ex.fixed_p_force(state, self.alpha)
                    del state
                    cp.get_default_memory_pool().free_all_blocks()
        if self.exchange_mode == "shared":       # -(a/4) sum (2M)_ij (ij|ji): twice the fixed-P force of u^M
            from scripts.periodic_truncated_exx import ExchangeState
            nc = self.nocc - 1
            with self.timer("force_exchange"):
                _, _, (psi, u, coeff) = self._exchange_shared(cb, ca[:, nc:nc + 2])
                state = ExchangeState(0.0, u, psi, np.ones(coeff.shape[1]), coeff, 0, 0.0)
                out["exchange"] = -2.0 * self.ex.fixed_p_force(state, self.alpha)
                del state, psi, u
                cp.get_default_memory_pool().free_all_blocks()
        w_mat = self._c(self.energy_weighted_density(c, st["terms"]))
        pulay = contract_h1e_dm(self.cell, int1e.int1e_ipovlp(self.cell), w_mat, hermi=1)
        out["pulay"] = np.asarray(pulay.get() if hasattr(pulay, "get") else pulay)
        out["nuclear"] = np.asarray(self.g_nuc)
        grad = sum(np.asarray(v) for v in out.values())
        return -grad, {k: -np.asarray(v) for k, v in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("start", type=Path, nargs="+",
                   help="torch .pt with positions_angstrom, numbers, cell_angstrom and the fast model's converged ROKS "
                        "orbitals c")
    p.add_argument("--output", type=Path, required=True, help="directory: <start stem>_exact.pt per start file")
    p.add_argument("--tol", type=float, default=3e-5)
    p.add_argument("--max-iter", type=int, default=40)
    p.add_argument("--check-closed-shell", action="store_true",
                   help="first check determinant_energy(C_occ, C_occ) of the start file's record against its energy")
    p.add_argument("--record-root", type=Path, default=None, help="find the start files' records by name here")
    p.add_argument("--rvv10-kernel", type=Path, default=None, help="CP2K rVV10 kernel table (default: the contract's)")
    p.add_argument("--exchange", choices=["shared", "channels"], default="shared")
    p.add_argument("--compare-modes", action="store_true",
                   help="validation: E_S1, gradient and seconds of both exchange modes at the start orbitals first")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    for path in a.start:
        run(path, a.output / f"{path.stem}_exact.pt", a)


def run(path, output, a):
    start = torch.load(path, weights_only=False)
    from scripts.pbeh40_rvv10_periodic import Contract
    contract = Contract(rvv10_kernel=str(a.rvv10_kernel)) if a.rvv10_kernel is not None else Contract()
    model = ExactPBEh40ROKS(np.asarray(start["numbers"]), np.asarray(start["positions_angstrom"]),
                            np.asarray(start["cell_angstrom"]), contract=contract, exchange=a.exchange)
    result = dict(start=str(path))
    record = Path(start["record"])
    if a.record_root is not None:                           # cluster copy of the records (with orbitals)
        record = next(a.record_root.rglob(record.name), None)
    if a.check_closed_shell and record is not None and record.exists():
        from scripts.w64_records import load_record
        rec = dict(load_record(record))
        c_occ = model.cp.asarray(np.asarray(rec["mo_coeff"])[:, :model.nocc])
        e = model.determinant_energy(c_occ, c_occ)
        result["closed_shell_check"] = dict(energy=e, record=float(rec["energy_total_ha"]),
                                            error_ha=e - float(rec["energy_total_ha"]))
        print(json.dumps(result["closed_shell_check"]), flush=True)
    t0 = time.perf_counter()
    c = model.predict(torch.as_tensor(start["c"], dtype=torch.float64, device=model.dev))
    if a.compare_modes:
        occ, mask, out = model.occupations(c.shape[1]), model._rotation_mask(c.shape[1]), {}
        for mode in ("shared", "channels"):
            model.exchange_mode = mode
            model.seconds.clear()
            cp.cuda.get_current_stream().synchronize()
            t0 = time.perf_counter()
            e, terms, _ = model.roks_fock(c)
            cp.cuda.get_current_stream().synchronize()
            out[mode] = (e, model._gradient(c, terms, occ, mask)[0], time.perf_counter() - t0, dict(model.seconds))
            del terms
        (e1, g1, t1, s1), (e2, g2, t2, s2) = out["shared"], out["channels"]
        result["compare_modes"] = dict(energy_shared=e1, energy_channels=e2, energy_diff=e1 - e2,
                                       gradient_max_diff=float((g1 - g2).abs().max()),
                                       gradient_max=float(g2.abs().max()), seconds_shared=t1, seconds_channels=t2,
                                       timers_shared=s1, timers_channels=s2)
        print(json.dumps(result["compare_modes"]), flush=True)
        model.exchange_mode = a.exchange
        t0 = time.perf_counter()
    res = model.roks(c, tol=a.tol, max_iter=a.max_iter, lagged_rvv10=False, verbose=True)
    t_scf = time.perf_counter() - t0
    t0 = time.perf_counter()
    force, parts = model.roks_forces()
    t_force = time.perf_counter() - t0
    result.update(energy=res["energy"], parts=res["parts"], converged=res["converged"], evaluations=res["iterations"],
                  gradient=res["gradient"], scf_seconds=t_scf, force_seconds=t_force,
                  seconds_per_evaluation=t_scf / res["iterations"], timers=model.seconds)
    if "model_s1_forces" in start:          # optional: the fast model's forces, for the comparison below
        to_mev = 27211.386245988 / BOHR_ANG
        d1 = np.asarray(start["model_s1_forces"]) - force
        dd = (np.asarray(start["model_s1_forces"]) - np.asarray(start["model_s0_forces"])) - \
            (force - np.asarray(start["record_s0_forces"]))
        m = start["model"]
        result["comparison"] = dict(
            s1_force_rmse_mev_per_ang=float(np.sqrt((d1 ** 2).mean())) * to_mev,
            s1_force_max_mev_per_ang=float(np.abs(d1).max()) * to_mev,
            s1_minus_s0_force_rmse_mev_per_ang=float(np.sqrt((dd ** 2).mean())) * to_mev,
            vertical_ev_model=(m["s1_energy"] - m["s0_energy"]) * 27.211386245988,
            vertical_ev_exact=(res["energy"] - float(start["record_s0_energy"])) * 27.211386245988,
            exact_s1_force_rms_mev_per_ang=float(np.sqrt((force ** 2).mean())) * to_mev)
        print(json.dumps(result["comparison"]), flush=True)
    torch.save(dict(result, forces_ha_per_bohr=force, force_parts=parts, c=res["c"].cpu()), output)
    print(json.dumps({k: v for k, v in result.items() if k not in ("parts", "comparison")}), flush=True)
    del model
    cp.get_default_memory_pool().free_all_blocks()


if __name__ == "__main__":
    main()
