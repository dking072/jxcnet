#!/usr/bin/env python3
"""NVE / NVT molecular dynamics of periodic water with the fast PBEh(40)-rVV10 runtime (scripts/pbeh40_fast_scf.py).

Velocity Verlet (CP2K masses), optional Bussi (CSVR) or Nose-Hoover chain thermostat; every step is self-consistent
(or, with --scf-cycles N, N DIIS corrector cycles from the ASPC prediction), warm-started from the
previous step's occupied orbitals (Loewdin re-orthonormalized in the new overlap; with --extrapolate, projected onto
the occupied space of the ASPC-predicted density, Kolafa order --aspc, from the last K + 2 converged densities).  The starting frame is a PBEh(40)-rVV10
record (its converged orbitals seed the first SCF).  --state s1: ROKS S1 (scripts/pbeh40_fast_roks.py) from the S0
HOMO -> LUMO; later steps start from the previous S1 orbitals projected onto the Kolafa-extrapolated core / a / b
projectors and the L-BFGS pairs of the previous step seed the optimizer (both restarted when an open orbital changes
character).  Output per run directory: md.jsonl (energies, temperature,
drift, SCF cycles, per-component seconds), trajectory.xyz (extended XYZ with forces) and checkpoint.pt (restart).

Usage: pbeh40_fast_md.py <record.npz> --output DIR [--steps 2000 --dt-fs 0.5 --temperature 330 --thermostat none]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

BOHR_ANG = 0.529177210903
FS_AU = 1.0 / 0.024188843265857
AMU_ME = 1822.888486209
KB_HA = 3.166811563e-6
MASS = {1: 1.00794, 8: 15.9994}          # CP2K default masses
MASS_ASE = {1: 1.008, 8: 15.999}         # ASE (the deposited hydrated-electron ESMD driver)


def minimum_image(d, lengths):
    return d - lengths * np.round(d / lengths)


def electron_analysis(model, c, positions_bohr, numbers, exclude_angstrom=1.5):
    """Electron centre and gyration radius (Angstrom) as in Diaz Miron et al. (Nat. Commun. 2026): spin density
    |a|^2 + |b|^2 of the open orbitals on the uniform mesh, minus a sphere of 1.5 A around the O of the HO radical;
    periodic (circular-mean) centroid, minimum-image radius of gyration.  The radical O is the O nearest the hole
    orbital's centroid (the paper's "longest O-H" picks an H3O or a stretched water on the H3O pathway; it is kept as
    ``longest_oh_oxygen``).  The electron and hole orbitals' own centroids and radii are returned as well."""
    from scripts.periodic_point_exchange import point_tables
    g, m = model.g, model.mesh
    nc = model.nocc - 1
    with torch.no_grad():
        y = point_tables(m.points, g["m_ext"], m.plan, c[:, nc:nc + 2], cache=g["m_cache"]).double()
    rho = (y * y).sum(1)
    lengths = model.lattice.diagonal()
    pos = torch.as_tensor(positions_bohr, dtype=torch.float64, device=rho.device)
    oxygens = torch.nonzero(torch.as_tensor(numbers, device=rho.device) == 8).flatten()
    hydrogens = torch.nonzero(torch.as_tensor(numbers, device=rho.device) == 1).flatten()
    d_oh = pos[hydrogens][:, None, :] - pos[oxygens][None]
    d_oh = (d_oh - lengths * torch.round(d_oh / lengths)).norm(dim=-1)            # [H, O]
    owner = d_oh.argmin(1)
    bond = d_oh.gather(1, owner[:, None]).squeeze(1)
    k = int(bond.argmax())
    pts = m.points.double()
    theta = 2.0 * math.pi * pts / lengths

    def centroid(weight):
        centre = (torch.atan2((weight[:, None] * torch.sin(theta)).sum(0), (weight[:, None] * torch.cos(theta)).sum(0))
                  % (2.0 * math.pi)) * lengths / (2.0 * math.pi)
        d_c = pts - centre
        d_c = d_c - lengths * torch.round(d_c / lengths)
        return centre, torch.sqrt((weight * (d_c * d_c).sum(1)).sum() / weight.sum())

    # the orbitals separately (the spin density mixes them, hence the paper's sphere): electron b and hole a
    centre_b, rg_b = centroid(y[:, 1].double() ** 2)
    centre_a, rg_a = centroid(y[:, 0].double() ** 2)
    d_ho = pos[oxygens] - centre_a
    o_rad = oxygens[int((d_ho - lengths * torch.round(d_ho / lengths)).norm(dim=-1).argmin())]
    d_pt = pts - pos[o_rad]
    d_pt = (d_pt - lengths * torch.round(d_pt / lengths)).norm(dim=-1)
    w = torch.where(d_pt < exclude_angstrom / BOHR_ANG, torch.zeros_like(rho), rho)
    centre, rg = centroid(w)
    return dict(electron_centre_angstrom=(centre * BOHR_ANG).cpu().tolist(), electron_rg_angstrom=float(rg) * BOHR_ANG,
                longest_oh_angstrom=float(bond[k]) * BOHR_ANG, radical_oxygen=int(o_rad),
                longest_oh_oxygen=int(oxygens[owner[k]]),
                excluded_spin_fraction=float(1.0 - w.sum() / rho.sum()),
                electron_orbital_centre_angstrom=(centre_b * BOHR_ANG).cpu().tolist(),
                electron_orbital_rg_angstrom=float(rg_b) * BOHR_ANG,
                hole_orbital_centre_angstrom=(centre_a * BOHR_ANG).cpu().tolist(),
                hole_orbital_rg_angstrom=float(rg_a) * BOHR_ANG)


def aspc_coefficients(order):
    """Kolafa (J. Comput. Chem. 25, 335 (2004)) always-stable predictor: x(t+dt) ~ sum_j B_j x(t - (j-1) dt)."""
    k = order
    return [(-1) ** (j + 1) * j * math.comb(2 * k + 4, k + 2 - j) / math.comb(2 * k + 2, k + 1)
            for j in range(1, k + 3)]


def bussi(kinetic, target, dof, tau_steps, rng):
    """Bussi-Donadio-Parrinello velocity rescaling factor (one full thermostat step)."""
    c = math.exp(-1.0 / tau_steps) if tau_steps > 0 else 0.0
    r1 = rng.normal()
    sum_r = float((rng.normal(size=dof - 1) ** 2).sum())
    new = kinetic + (1 - c) * (target * (sum_r + r1 * r1) / dof - kinetic) + 2 * r1 * math.sqrt(c * (1 - c) * kinetic * target / dof)
    return math.sqrt(max(new, 0.0) / kinetic)


class NoseHooverChain:
    """Nose-Hoover chain (Martyna, Klein, Tuckerman, J. Chem. Phys. 97, 2635 (1992)); applied as two half steps per MD
    step around velocity Verlet, like the Bussi thermostat.  Masses Q_1 = N_f kT tau^2, Q_j = kT tau^2."""

    def __init__(self, dof, kt, tau_au, length=3):
        self.dof, self.kt, self.length = dof, kt, length
        self.q = np.array([dof * kt * tau_au ** 2] + [kt * tau_au ** 2] * (length - 1))
        self.xi = np.zeros(length)
        self.vxi = np.zeros(length)

    def half_step(self, kinetic, h):
        """Propagate the chain over time h at kinetic energy ``kinetic``; returns the velocity scale factor."""
        q, v, m = self.q, self.vxi, self.length
        force = lambda j, k: ((2.0 * k - self.dof * self.kt) if j == 0 else (q[j - 1] * v[j - 1] ** 2 - self.kt)) / q[j]  # noqa: E731
        v[m - 1] += 0.5 * h * force(m - 1, kinetic)
        for j in range(m - 2, -1, -1):
            v[j] *= math.exp(-0.25 * h * v[j + 1])
            v[j] += 0.5 * h * force(j, kinetic)
            v[j] *= math.exp(-0.25 * h * v[j + 1])
        scale = math.exp(-h * v[0])
        kinetic *= scale * scale
        self.xi += h * v
        for j in range(m - 1):
            v[j] *= math.exp(-0.25 * h * v[j + 1])
            v[j] += 0.5 * h * force(j, kinetic)
            v[j] *= math.exp(-0.25 * h * v[j + 1])
        v[m - 1] += 0.5 * h * force(m - 1, kinetic)
        return scale

    def energy(self):
        return float(0.5 * (self.q * self.vxi ** 2).sum() + self.dof * self.kt * self.xi[0] + self.kt * self.xi[1:].sum())

    def state(self):
        return dict(xi=self.xi.copy(), vxi=self.vxi.copy())

    def load(self, state):
        self.xi, self.vxi = np.asarray(state["xi"]).copy(), np.asarray(state["vxi"]).copy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("record", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--dt-fs", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=330.0)
    p.add_argument("--thermostat", choices=["none", "bussi", "nhc"], default="none")
    p.add_argument("--nhc-length", type=int, default=3)
    p.add_argument("--tau-fs", type=float, default=100.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--extrapolate", type=int, default=1, help="0: previous orbitals only")
    p.add_argument("--aspc", type=int, default=2, help="Kolafa ASPC predictor order K (uses K + 2 past densities)")
    p.add_argument("--warm-metric", type=int, default=1, choices=[0, 1],
                   help="S1: the previous step's L-BFGS pairs seed the ROKS metric (0: a fresh metric every step)")
    p.add_argument("--host-predict", type=int, default=-1, choices=[-1, 0, 1, 2, 3],
                   help="the start orbitals' FP64 linear algebra (S1 class projections / Loewdin steps, S0 ASPC "
                        "guess and its eigh of S) from a worker thread overlapping the GPU setup of the step: 1 on a "
                        "side CUDA stream, 2 on the host (MKL), 3 the GEMMs on a side CUDA stream and the "
                        "eigensolvers on the host; 0: on the GPU after the setup (the same algorithm); "
                        "-1 (default): 0 on data-centre GPUs (full-rate FP64; with the fused K0 the shorter setup no "
                        "longer hides the host work of a server CPU), 3 elsewhere (RTX 5090, FP64 at 1/64 rate: S1 "
                        "4-evaluation step 1.39 -> 1.30 s against 2, the predictor wait 0.10 -> 0.00 s)")
    p.add_argument("--host-threads", type=int, default=0,
                   help="host_predict 2 / 3: CPU threads of the host linear algebra (0: the process default)")
    p.add_argument("--tol-grad", type=float, default=1e-5)
    p.add_argument("--polarizability-every", type=int, default=0,
                   help="S0: analytic (CPKS) polarizability every N steps, warm-started from the previous one (Raman)")
    p.add_argument("--cpks-tol", type=float, default=3e-3,
                   help="relative CPKS residual; alpha is the variational estimate (error second order in it)")
    p.add_argument("--cpks-extrapolate", type=int, default=2, choices=[1, 2, 3],
                   help="warm start from the last 1-3 polarizability frames (constant / linear / quadratic)")
    p.add_argument("--response-mesh", type=int, default=81)
    p.add_argument("--dipole-every", type=int, default=0,
                   help="S0: Berry-phase cell dipole (scripts/pbeh40_dielectric.py) every N steps, for IR spectra")
    p.add_argument("--aspc-mix", type=int, default=0,
                   help="with --scf-cycles: Kolafa corrector mixing of the history (W64: 2 cycles diverge either way; "
                        "with 3 cycles mixing drifts more, -13 vs +0.6 mHa/ps)")
    p.add_argument("--scf-cycles", type=int, default=0,
                   help="S0: fixed number of DIIS corrector cycles from the ASPC prediction (0: converge to --tol-grad)")
    p.add_argument("--tol-roks", type=float, default=1e-4,
                   help="S1: max orbital-rotation gradient (FP32 noise floor ~3e-5; ~1 meV/A force error at 1e-4)")
    p.add_argument("--checkpoint-every", type=int, default=20)
    p.add_argument("--wall-limit-hours", type=float, default=1e9)
    p.add_argument("--checkpoint", type=Path, default=Path("runs/m2_joint/c2oo_s4000/best_xc.pt"))
    p.add_argument("--k0-tables", type=Path, default=Path("runs/pbeh40_k0/pair_ri_k0_gth_dzvp_b17.pt"))
    p.add_argument("--rvv10-kernel", type=Path, default=Path("runs/pbeh40_k0/rVV10_kernel_table.dat"))
    p.add_argument("--architecture-config", type=Path,
                   default=Path("runs/w64_spherical_transport_pilot_20261006/parent/w64-qualify-o16-h8-a110.json"))
    p.add_argument("--mesh", type=int, nargs="+", default=[161],
                   help="uniform mesh: one size (cubic, the W64 161^3) or three (a supercell, e.g. 323 161 161 for W128)")
    p.add_argument("--vdw-mesh", type=int, default=None, help="separate (finer) mesh for the rVV10 density")
    p.add_argument("--rvv10-carry", type=int, default=0,
                   help="1: every SCF cycle of a step uses the previous step's final rVV10 potential (one rVV10 per "
                        "step). The density is then self-consistent with a potential one step old, a lagged force "
                        "error that heats NVE by ~7 mHa/ps per W64 cell at any SCF tolerance; 0 (default): the "
                        "potential of the ASPC-predicted density (two rVV10 per step, +3%%)")
    p.add_argument("--ao-thresholds", type=float, nargs=3, default=[1e-5, 1e-5, 1e-8],
                   help="AO screening bounds of the mesh, the XC grid and the exchange chart")
    p.add_argument("--width", type=float, default=0.25)
    p.add_argument("--pair-cutoff", type=float, default=8.0)
    p.add_argument("--exchange-checkpoint", type=Path, default=Path("runs/m2_joint/c2oo_s4000/best_x.pt"),
                   help="trained exchange chart (none: exchange on the XC grid)")
    p.add_argument("--exchange-rule", type=int, nargs=3, default=[8, 4, 50])
    p.add_argument("--si-id", type=int, default=None,
                   help="record = a packed ESMD SI file (scripts/hydrated_electron_vertical.py --pack): start from this "
                        "trajectory's frame 0, v0 from frames 0 and 1 and the t = 0 forces")
    p.add_argument("--masses", choices=["cp2k", "ase"], default="cp2k")
    p.add_argument("--s0-gap", action="store_true", help="S1: S0 SCF energy every step and the S1 - S0 gap")
    p.add_argument("--gap-stop-ev", type=float, default=None, help="S1: stop once the gap is at or below this (eV)")
    p.add_argument("--gap-mark-ev", type=float, default=None,
                   help="S1: record the first step at or below this gap (CROSSED_MARK, electron analysis) and go on to "
                        "--gap-stop-ev (e.g. mark 0.2 = the reference criterion on the raw gap, stop 0.0 = the same "
                        "criterion after the S0 model's -0.2 eV gap offset)")
    p.add_argument("--s0-gap-adaptive", type=float, nargs=3, default=None, metavar=("SLOPE", "MARGIN", "MAX"),
                   help="S1: the S0 SCF only monitors the gap, so with the gap g it is next evaluated after "
                        "clamp(floor((g - MARGIN) / SLOPE), 1, MAX) steps: with |dgap/dstep| <= SLOPE eV (observed "
                        "<= 0.54) the gap cannot fall below MARGIN unseen (e.g. 0.6 1.0 8)")
    p.add_argument("--electron-every", type=int, default=0, help="S1: electron centre / gyration radius every N steps")
    p.add_argument("--exchange-backend", choices=("ao", "mo"), default="ao",
                   help="point exchange in the AO basis (default, linear scaling) or the historical orbital form")
    p.add_argument("--ao-exchange-threshold", type=float, default=None,
                   help="AO screening bound of the AO-exchange tiles (default: the runtime's, 1e-4)")
    p.add_argument("--ao-exchange-backward", choices=("auto", "split", "fused"), default="auto",
                   help="AO-exchange backward kernels: auto (default: fused on data-centre GPUs, whose dots run in "
                        "3xTF32; split elsewhere), split (tuned with FP32 dots on the RTX 5090) or fused")
    p.add_argument("--k0-kernel", choices=("fused", "batch"), default="fused",
                   help="K0 contraction and tables: fused (default, scripts/periodic_k0_fused.py and "
                        "periodic_k0_tables.py) or batch (the per-centre batch contraction on the eager tables)")
    p.add_argument("--mesh-kernels", choices=("auto", "triton", "torch"), default="auto",
                   help="SCF mesh density / operator passes (FastPBEh40 mesh_kernels): auto (default: torch / cuBLAS on "
                        "data-centre GPUs, triton elsewhere); triton / torch force one (the cuBLAS density carries a "
                        "+1.5e-5 e accumulation bias at W64, ~-18 uHa, that the triton kernels do not: a numerics "
                        "change on data-centre GPUs)")
    p.add_argument("--cache-gb", nargs=2, default=("auto", "6.0"), metavar=("MESH", "XC"),
                   help="AO tile caches of the mesh and the XC grid (GB); smaller on a shared GPU")
    p.add_argument("--state", choices=["s0", "s1"], default="s0",
                   help="s1: ROKS S1 dynamics (E_S1 = 2 E_mixed - E_T, scripts/pbeh40_fast_roks.py) from the S0 HOMO -> LUMO")
    a = p.parse_args()
    if str(a.exchange_checkpoint).lower() == "none":
        a.exchange_checkpoint = None
    from scripts.pbeh40_fast_roks import FastPBEh40ROKS
    from scripts.pbeh40_fast_scf import FastPBEh40
    start = time.perf_counter()
    with np.load(a.record) as z:
        rec = {k: np.asarray(z[k]) for k in z.files}
    si_next = None
    if a.si_id is not None:            # packed ESMD SI file: one trajectory's initial frames
        k_si = int(np.nonzero(rec["ids"] == a.si_id)[0][0])
        si_next = rec["x1"][k_si] / BOHR_ANG
        rec = dict(atomic_numbers=rec["numbers"], positions_angstrom=rec["x0"][k_si], cell_angstrom=rec["cell_angstrom"],
                   reference_gap_ev=rec["reference_gap_ev"][k_si])
        si_x0 = rec["positions_angstrom"] / BOHR_ANG
    rec.setdefault("cell_bohr", rec["cell_angstrom"] / BOHR_ANG)
    rec.setdefault("basis_id", np.asarray("gth-dzvp"))
    lat = rec["cell_angstrom"]
    frac = rec["positions_angstrom"] @ np.linalg.inv(lat)
    rec["positions_angstrom"] = (frac - np.floor(frac)) @ lat
    model = (FastPBEh40ROKS if a.state == "s1" else FastPBEh40)(rec, checkpoint=a.checkpoint, k0_tables=a.k0_tables, rvv10_kernel=a.rvv10_kernel, mesh=a.mesh[0] if len(a.mesh) == 1 else list(a.mesh),
                       width=a.width, pair_cutoff=a.pair_cutoff, architecture_config=a.architecture_config,
                       work_dir=a.output / "build", exchange_checkpoint=a.exchange_checkpoint,
                       exchange_rule=a.exchange_rule, vdw_mesh=a.vdw_mesh, ao_thresholds=tuple(a.ao_thresholds),
                       mesh_cache_gb=a.cache_gb[0] if a.cache_gb[0] == "auto" else float(a.cache_gb[0]),
                       xc_cache_gb=float(a.cache_gb[1]), exchange_backend=a.exchange_backend,
                       ao_exchange=dict(backward=a.ao_exchange_backward,
                                        **({"ao_threshold": a.ao_exchange_threshold} if a.ao_exchange_threshold else {})),
                       k0_kernel=a.k0_kernel, mesh_kernels=a.mesh_kernels)
    dev = model.dev
    model.rvv10_carry = a.rvv10_carry
    numbers = np.asarray(rec["atomic_numbers"])
    masses = np.array([(MASS_ASE if a.masses == "ase" else MASS)[int(z)] for z in numbers])[:, None] * AMU_ME
    dof = 3 * len(numbers) - 3
    dt = a.dt_fs * FS_AU
    a.output.mkdir(parents=True, exist_ok=True)
    ckpt_path = a.output / "checkpoint.pt"
    rng = np.random.default_rng(a.seed)
    nhc = NoseHooverChain(dof, KB_HA * a.temperature, a.tau_fs * FS_AU, a.nhc_length) if a.thermostat == "nhc" else None
    ck = None
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, weights_only=False)
        x, v, step0, e0, heat = ck["x"], ck["v"], ck["step"], ck["e0"], ck["heat"]
        c_prev, rng = ck["c_occ"].to(dev), ck["rng"]
        history = [q.to(dev) for q in ck.get("history", [])]
        if nhc is not None and ck.get("nhc") is not None:
            nhc.load(ck["nhc"])
        print(json.dumps(dict(event="restart", step=step0)), flush=True)
    else:
        x = np.asarray(rec["positions_angstrom"]) / BOHR_ANG
        v = rng.normal(size=x.shape) * np.sqrt(KB_HA * a.temperature / masses)
        v -= (masses * v).sum(0) / masses.sum()
        v *= math.sqrt(a.temperature / (float((masses * v ** 2).sum()) / (dof * KB_HA)))
        step0, e0, heat = 0, None, 0.0
        if "mo_coeff" in rec:       # PBEh(40) record: its converged orbitals seed the first SCF
            c_prev = torch.as_tensor(np.asarray(rec["mo_coeff"])[:, :model.nocc], dtype=torch.float64, device=dev)
        else:                       # bare geometry: reference-atom (P0) cold start
            model.prepare(torch.as_tensor(x, dtype=torch.float64, device=dev))
            c_prev = model.cold_orbitals()
        history = []                # converged densities, newest first
    # keep the log consistent with the checkpoint (drop lines past it)
    log_path, xyz_path = a.output / "md.jsonl", a.output / "trajectory.xyz"
    if log_path.exists():
        lines = [l for l in log_path.read_text().splitlines() if l and json.loads(l).get("step", -1) < step0]
        log_path.write_text("".join(l + "\n" for l in lines))
    log = log_path.open("a")
    xyz = xyz_path.open("a")
    symbols = np.where(numbers == 8, "O", "H")
    lattice = np.asarray(rec["cell_angstrom"])

    predicted = {}
    from concurrent.futures import ThreadPoolExecutor
    from scripts.pbeh40_fast_roks import predict_orbitals
    if a.host_predict < 0:
        from scripts.cuda_graph_replay import datacentre_gpu
        a.host_predict = 0 if datacentre_gpu(dev) else 3
    host_pool = ThreadPoolExecutor(max_workers=1) if a.host_predict else None
    side = torch.cuda.Stream(device=dev) if a.host_predict in (1, 3) else None

    def host_eigh(m):
        """torch.linalg.eigh of a device matrix on the host (FP64 LAPACK), the factors back on the device."""
        lam, u = torch.linalg.eigh(m.cpu())
        return lam.to(m.device), u.to(m.device)
    eigh = host_eigh if a.host_predict == 3 else torch.linalg.eigh
    # the worker thread off the main thread's core: the runtime environment binds OpenMP (OMP_PROC_BIND=close,
    # OMP_PLACES=cores), which pins the main thread to one core, and a new thread inherits that mask, so the host
    # linear algebra shared the core of the launch-bound main thread (13 % slower main thread in a synthetic test)
    from scripts.periodic_k0_planner import allowed_cpus
    main_mask = os.sched_getaffinity(0)
    worker_mask = allowed_cpus() - main_mask

    def offload(fn, *tensors):
        """fn(*tensors) in the worker: on the side stream (host_predict 1: the inputs are ready on the current stream
        first, the results are handed back to it in join) or on host copies (2)."""
        if side is None:
            def host(*args):
                if worker_mask and os.sched_getaffinity(0) != worker_mask:
                    os.sched_setaffinity(0, worker_mask)
                if a.host_threads > 0:
                    torch.set_num_threads(a.host_threads)
                return fn(*args)
            return host_pool.submit(host, *[None if v is None else v.cpu() for v in tensors])
        side.wait_stream(torch.cuda.current_stream())

        def run():
            if a.host_predict == 3:             # host eigensolvers: off the main thread's core, as host_predict 2
                if worker_mask and os.sched_getaffinity(0) != worker_mask:
                    os.sched_setaffinity(0, worker_mask)
                if a.host_threads > 0:
                    torch.set_num_threads(a.host_threads)
            with torch.cuda.stream(side):
                return fn(*tensors)
        return host_pool.submit(run)

    def join(future):
        out = future.result()
        if side is not None:
            main = torch.cuda.current_stream()
            main.wait_stream(side)
            for v in (out if isinstance(out, tuple) else (out,)):
                if torch.is_tensor(v):
                    v.record_stream(main)
        return out

    def extrapolated_density(history):
        """The ASPC-predicted density of guess (None without extrapolation)."""
        if not (a.extrapolate and history):
            return None
        order = min(a.aspc, len(history) - 2)
        return sum(b * q for b, q in zip(aspc_coefficients(order), history)) if order >= 0 else history[0]

    def guess_host(c, s_new, p_ext):
        """guess's algorithm for host tensors (or device tensors with the host eigensolver, --host-predict 3); also
        returns the eigendecomposition of S it formed (or Nones)."""
        lam = u = None
        if p_ext is not None:
            lam, u = eigh(s_new)
            sh = (u * lam.sqrt()) @ u.mT
            ish = (u / lam.sqrt()) @ u.mT
            w, z = eigh(0.5 * sh @ p_ext @ sh)
            c = ish @ z[:, -c.shape[1]:]
        m = c.mT @ s_new @ c
        lam_m, u_m = eigh(m)
        return c @ (u_m / lam_m.sqrt()) @ u_m.mT, lam, u

    def guess(c, history, s_new):
        """Orbitals of the ASPC-predicted density (occupied space of S^1/2 P S^1/2 / 2), else the previous orbitals;
        Loewdin-orthonormal in s_new."""
        predicted["p"] = None
        if a.extrapolate and history:
            order = min(a.aspc, len(history) - 2)
            if order >= 0:
                coef = aspc_coefficients(order)
                p_ext = sum(b * q for b, q in zip(coef, history))
            else:
                p_ext = history[0]
            # the overlap's eigendecomposition the model keeps for its orthogonal basis (the same eigh of the same S)
            lam, u = model.g["s_eigh"] if s_new is model.g["s"] else torch.linalg.eigh(s_new)
            sh = (u * lam.sqrt()) @ u.mT
            ish = (u / lam.sqrt()) @ u.mT
            w, z = torch.linalg.eigh(0.5 * sh @ p_ext @ sh)
            c = ish @ z[:, -c.shape[1]:]
            predicted["p"] = p_ext
        m = c.mT @ s_new @ c
        lam, u = torch.linalg.eigh(m)
        return c @ (u / lam.sqrt()) @ u.mT

    roks_orbitals = {"history": []}
    polar_state = {}
    if ck is not None and ck.get("roks_c") is not None:
        roks_orbitals = {"c": ck["roks_c"].to(dev), "history": [q.to(dev) for q in ck.get("roks_history", [])]}

    def evaluate(x, c_guess, history, restart=False):
        """``restart``: the checkpoint geometry itself, whose orbitals are stored: no extrapolation (the history already
        holds this step, so ASPC would predict the next one and can land in another S1 basin)."""
        model.timer.seconds.clear()
        xt = torch.as_tensor(x, dtype=torch.float64, device=dev)
        job = {}
        if a.state == "s1":
            c_full, hist = roks_orbitals.get("c"), roks_orbitals["history"]
            if restart:
                hist = hist[1:]
            order = min(a.aspc, len(hist) - 2) if a.extrapolate and not restart else -1
            coef = aspc_coefficients(order) if order >= 0 else None
            early = None
            if c_full is not None and host_pool is not None:
                def early(g, c_full=c_full, hist=hist, coef=coef):
                    # previous S1 orbitals projected on the ASPC-extrapolated class projectors, on the host while the
                    # GPU sets up the grids, mesh, K0 and exchange
                    q = sum(b * h for b, h in zip(coef, hist)) if coef is not None and hist else None
                    job["f"] = offload(lambda c_, s_, q_: predict_orbitals(c_, s_, q_, model.nocc - 1, eigh=eigh),
                                       c_full, g["s"], q)
            model.prepare(xt, early=early)
            if c_full is None:              # vertical excitation: S0 SCF, then ROKS from its HOMO / LUMO
                s0 = model.scf(guess(c_guess, history, model.g["s"]), tol_grad=a.tol_grad, max_cycle=60)
                c_full = s0["mo_coeff"]
                roks_orbitals["s0"] = s0["c_occ"]
            elif "f" in job:
                with model.timer("predict"):
                    c_full = join(job["f"]).to(dev)
            else:                           # previous S1 orbitals projected on the ASPC-extrapolated class projectors
                with model.timer("predict"):
                    c_full = model.predict(c_full, hist, coef)
            c_prev = roks_orbitals.get("c")
            # the previous step's L-BFGS pairs seed the quasi-Newton metric (smooth steps: 10 -> 4 evaluations)
            res = model.roks(c_full, tol=a.tol_roks, pairs=roks_orbitals.get("pairs") if a.warm_metric else None)
            nc = model.nocc - 1
            jump, pairs = None, res["pairs"]
            if c_prev is not None:          # the hole or electron changed character: restart extrapolation and metric
                ov = (c_prev[:, nc:nc + 2].mT @ model.g["s"] @ res["c"][:, nc:nc + 2]).diagonal().abs()
                jump = float(ov.min())
                if jump < 0.9:
                    hist, pairs = [], None
            roks_orbitals["c"], roks_orbitals["pairs"] = res["c"], pairs
            roks_orbitals["history"] = ([model.projectors(res["c"])] + hist)[:a.aspc + 2]
            force, _ = model.roks_forces()
            extra = {}
            if a.electron_every > 0 and step_counter["next"] % a.electron_every == 0:
                with model.timer("electron_analysis"):
                    extra.update(electron_analysis(model, res["c"], x, numbers))
            gap = float("nan")
            s0_due = a.s0_gap and (a.s0_gap_adaptive is None or step_counter["next"] >= roks_orbitals.get("s0_next", 0))
            if s0_due:                      # after the S1 forces: the S0 SCF overwrites the mesh state
                with model.timer("s0_scf"):
                    rvv10_s1 = model._rvv10_last            # the S1 rVV10 carry survives the S0 SCF
                    c_core = res["c"][:, :model.nocc]       # ROKS core + hole: the S0 configuration of the S1 orbitals
                    c0 = roks_orbitals.get("s0")
                    if c0 is None:
                        c0 = c_core
                    s0_hist = roks_orbitals.get("s0_history", [])     # ASPC predictor for the S0 state too
                    if roks_orbitals.get("s0_step") is not None and step_counter["next"] - roks_orbitals["s0_step"] > 1:
                        s0_hist = []            # uneven spacing (adaptive schedule): the last S0 orbitals as they are
                    if roks_orbitals.get("s0_direct"):     # once CDIIS has failed near the seam, stay direct
                        s0 = model.scf_direct(guess(c0, s0_hist, model.g["s"]), tol_grad=a.tol_grad, max_iter=200)
                    else:
                        s0 = model.scf(guess(c0, s0_hist, model.g["s"]), tol_grad=a.tol_grad, max_cycle=40)
                    attempts = 1
                    # near the S1 / S0 gap minimum the S0 HOMO-LUMO gap closes and CDIIS with aufbau occupations can
                    # run away (3 Ha, gap -78 eV; level shifts do not cure it): direct minimization (OT-like) from the
                    # last S0, then from the S1 core
                    for start in (c0, c_core):
                        if s0["converged"]:
                            break
                        s0 = model.scf_direct(guess(start, [], model.g["s"]), tol_grad=a.tol_grad, max_iter=200)
                        attempts += 1
                        roks_orbitals["s0_direct"] = True
                    model._rvv10_last = rvv10_s1
                    if s0["converged"]:
                        roks_orbitals["s0"] = s0["c_occ"]
                        roks_orbitals["s0_history"] = ([2.0 * s0["c_occ"] @ s0["c_occ"].mT] + s0_hist)[:a.aspc + 2]
                        gap = (res["energy"] - s0["energy"]) * 27.211386245988
                        roks_orbitals["s0_step"] = step_counter["next"]
                        if a.s0_gap_adaptive is not None:
                            slope, margin, most = a.s0_gap_adaptive
                            roks_orbitals["s0_next"] = step_counter["next"] + int(
                                min(max((gap - margin) // slope, 1), most))
                    else:                       # no gap (and no gap stop) from an unconverged S0
                        roks_orbitals.pop("s0", None); roks_orbitals["s0_history"] = []
                    converged = s0["converged"] if s0["converged"] == "plateau" else bool(s0["converged"])
                    extra.update(s0_energy_ha=s0["energy"], s0_cycles=s0["cycles"], s0_converged=converged,
                                 s0_attempts=attempts)
                limits = [v for v in (a.gap_stop_ev, a.gap_mark_ev) if v is not None]
                if limits and gap <= max(limits) and "electron_centre_angstrom" not in extra:
                    with model.timer("electron_analysis"):      # the crossing geometry decides HAT vs PCET
                        extra.update(electron_analysis(model, res["c"], x, numbers))
            res = dict(res, cycles=res["iterations"], c_occ=res["c"][:, :model.nocc], gap_ev=gap,
                       open_overlap=jump, **extra)
            return res, force.cpu().numpy(), dict(model.timer.seconds)
        hist0 = [] if restart else history
        if host_pool is not None:
            def early(g):
                # guess's FP64 linear algebra (and the eigh of S the orthogonal basis reuses) on the host while the GPU
                # sets up the grids, mesh, K0 and exchange
                p_ext = extrapolated_density(hist0)
                job["p"] = p_ext
                job["f"] = offload(guess_host, c_guess, g["s"], p_ext)
            model.prepare(xt, early=early)
            with model.timer("guess"):
                c0, lam, u = join(job["f"])
                c0 = c0.to(dev)
                if lam is not None:
                    model.g["s_eigh"] = (lam.to(dev), u.to(dev))
                predicted["p"] = job["p"]
        else:
            model.prepare(xt)
            c0 = guess(c_guess, hist0, model.g["s"])
        dipole_due = a.dipole_every > 0 and step_counter["next"] % a.dipole_every == 0
        polar_due = a.polarizability_every > 0 and step_counter["next"] % a.polarizability_every == 0
        if a.scf_cycles > 0 and len(history) >= a.aspc + 2 and not restart:
            # ASPC-style: a fixed number of corrector cycles, forces at the last orbitals (full SCF until the
            # predictor history is filled, so the start, and the drift reference, are converged)
            res = model.scf(c0, tol_grad=0.0, tol_energy=0.0, max_cycle=a.scf_cycles)
        else:
            res = model.scf(c0, tol_grad=a.tol_grad, max_cycle=60)
        force, _ = model.forces(res["c_occ"], res["mo_energy"][:model.nocc])
        if dipole_due or polar_due:
            from scripts.pbeh40_dielectric import (analytic_polarizability, berry_matrices, electronic_dipole,
                                                   ionic_dipole)
            with model.timer("dipole"):
                z = berry_matrices(model)
                res = dict(res, dipole_electronic=electronic_dipole(model, res["c_occ"], z).cpu().tolist(),
                           dipole_ionic=ionic_dipole(model, torch.as_tensor(x, dtype=torch.float64, device=dev)).cpu().tolist())
            if polar_due:
                with model.timer("polarizability"):
                    alpha, iterations, _, response = analytic_polarizability(
                        model, res["c_occ"], z, tol=a.cpks_tol, previous=polar_state.get("responses"),
                        response_mesh=a.response_mesh)
                polar_state["responses"] = ([response] + polar_state.get("responses", []))[:a.cpks_extrapolate]
                res = dict(res, polarizability=alpha.tolist(), cpks_iterations=iterations)
        return res, force.cpu().numpy(), dict(model.timer.seconds)

    def remember(history, c):
        p = 2.0 * c @ c.mT
        if a.scf_cycles > 0 and a.aspc_mix and predicted.get("p") is not None:
            # Kolafa's always-stable corrector: store w P_corrected + (1 - w) P_predicted, w = (K + 2) / (2K + 3)
            w = (a.aspc + 2.0) / (2.0 * a.aspc + 3.0)
            p = w * p + (1.0 - w) * predicted["p"]
        return ([p] + history)[:a.aspc + 2]

    step_counter = {"next": step0}
    tick = time.perf_counter()
    res, force, seconds = evaluate(x, c_prev, history, restart=ck is not None)
    step_s = time.perf_counter() - tick
    c_prev = res["c_occ"]
    history = remember(history[1:] if ck is not None else history, c_prev)
    if si_next is not None and ck is None:
        # x1 = x0 + v0 dt + F0 dt^2 / 2m (velocity Verlet of the reference run): v0 from the deposited frames 0, 1
        v = minimum_image(si_next - si_x0, np.diag(rec["cell_angstrom"]) / BOHR_ANG) / dt - 0.5 * dt * force / masses
    print(json.dumps(dict(event="setup", seconds=round(time.perf_counter() - start, 1), core_backend=model.core_backend)),
          flush=True)
    step = step0
    while True:
        kinetic = 0.5 * float((masses * v ** 2).sum())
        total = res["energy"] + kinetic + (nhc.energy() if nhc is not None else 0.0)
        if e0 is None:
            e0 = total
        row = dict(step=step, time_fs=round(step * a.dt_fs, 4), potential_ha=res["energy"], kinetic_ha=kinetic,
                   conserved_ha=total + heat, drift_mha=1000 * (total + heat - e0),
                   temperature_k=2 * kinetic / (dof * KB_HA), cycles=res["cycles"], converged=res["converged"],
                   gap_ev=round(res["gap_ev"], 3), step_s=round(step_s, 2), open_overlap=res.get("open_overlap"),
                   dipole_electronic=res.get("dipole_electronic"), dipole_ionic=res.get("dipole_ionic"),
                   polarizability=res.get("polarizability"), cpks_iterations=res.get("cpks_iterations"),
                   **{k_: res[k_] for k_ in ("s0_energy_ha", "s0_cycles", "s0_converged", "s0_attempts", "electron_centre_angstrom",
                                             "electron_rg_angstrom", "longest_oh_angstrom", "radical_oxygen",
                                             "excluded_spin_fraction", "electron_orbital_centre_angstrom",
                                             "electron_orbital_rg_angstrom", "hole_orbital_centre_angstrom",
                                             "hole_orbital_rg_angstrom") if k_ in res},
                   seconds={k: round(s, 2) for k, s in seconds.items()})
        log.write(json.dumps(row) + "\n"); log.flush()
        print(json.dumps({k: row[k] for k in ("step", "potential_ha", "drift_mha", "temperature_k", "cycles", "step_s")}),
              flush=True)
        xyz.write(f"{len(numbers)}\nLattice=\"{' '.join(f'{q:.6f}' for q in lattice.reshape(-1))}\" "
                  f"Properties=species:S:1:pos:R:3:forces:R:3 step={step} energy={res['energy']:.10f} pbc=\"T T T\"\n")
        for sym, pos, f in zip(symbols, x * BOHR_ANG, force * 27.211386245988 / BOHR_ANG):
            xyz.write(f"{sym} {pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f} {f[0]:.6f} {f[1]:.6f} {f[2]:.6f}\n")
        xyz.flush()
        crossed = a.gap_stop_ev is not None and res.get("gap_ev") is not None and res["gap_ev"] <= a.gap_stop_ev
        if a.gap_mark_ev is not None and res.get("gap_ev") is not None and res["gap_ev"] <= a.gap_mark_ev \
                and not (a.output / "CROSSED_MARK").exists():
            (a.output / "CROSSED_MARK").write_text(json.dumps(dict(step=step, gap_ev=res["gap_ev"])) + "\n")
        done = crossed or step >= a.steps or (time.perf_counter() - start) / 3600 > a.wall_limit_hours
        if step % a.checkpoint_every == 0 or done:
            torch.save(dict(x=x, v=v, step=step, e0=e0, heat=heat, c_occ=c_prev.cpu(),
                            nhc=nhc.state() if nhc is not None else None,
                            history=[q.cpu() for q in history], rng=rng,
                            roks_c=None if roks_orbitals.get("c") is None else roks_orbitals["c"].cpu(),
                            roks_history=[q.cpu() for q in roks_orbitals["history"]]),
                       str(ckpt_path) + ".tmp")
            Path(str(ckpt_path) + ".tmp").replace(ckpt_path)
        if done:
            if crossed:
                (a.output / "CROSSED").write_text(json.dumps(dict(step=step, gap_ev=res["gap_ev"])) + "\n")
            break
        if a.thermostat == "bussi":
            k_now = 0.5 * float((masses * v ** 2).sum())
            lam = bussi(k_now, 0.5 * dof * KB_HA * a.temperature, dof, 2.0 * a.tau_fs / a.dt_fs, rng)
            heat += k_now * (1 - lam * lam)
            v = v * lam
        elif nhc is not None:
            v = v * nhc.half_step(0.5 * float((masses * v ** 2).sum()), 0.5 * dt)
        v = v + 0.5 * dt * force / masses
        x = x + dt * v
        step_counter["next"] = step + 1
        tick = time.perf_counter()
        res, force, seconds = evaluate(x, c_prev, history)
        step_s = time.perf_counter() - tick
        c_prev = res["c_occ"]
        history = remember(history, c_prev)
        v = v + 0.5 * dt * force / masses
        if a.thermostat == "bussi":
            k_now = 0.5 * float((masses * v ** 2).sum())
            lam = bussi(k_now, 0.5 * dof * KB_HA * a.temperature, dof, 2.0 * a.tau_fs / a.dt_fs, rng)
            heat += k_now * (1 - lam * lam)
            v = v * lam
        elif nhc is not None:
            v = v * nhc.half_step(0.5 * float((masses * v ** 2).sum()), 0.5 * dt)
        step += 1


if __name__ == "__main__":
    main()
