#!/usr/bin/env python3
"""Curvature-driven surface hopping (kappa-TSH) of a small organic molecule: model vs teacher.

Adiabatic energies of S0..Sn and the force of the active state come from either
  model   : the linear QM9 runtime (accepted checkpoint, J grid, no ML-J): SCF + TDA roots, analytic state forces;
  teacher : GPU4PySCF wB97X-D/def2-SVPD RKS / TDA (grid 4) with the same CHG dispersion.
Electronic amplitudes are propagated with the curvature-driven time-derivative couplings of Shu, Zhang, Mai, Sun,
Truhlar and Gonzalez (J. Phys. Chem. Lett. 11, 1135 (2020)):
  sigma_ij(t) = 1/2 sqrt( (d^2 dV_ij / dt^2) / dV_ij )   (0 where the radicand is negative),  dV_ij = |V_i - V_j|,
with d^2 dV/dt^2 from the last three steps; Tully fewest-switches hops; velocity rescaling along the velocity on
a hop (frustrated hops keep the velocity); energy-based decoherence (Granucci-Persico, C = 0.1 Ha).
Initial conditions: ground-state Wigner sampling of the harmonic normal modes at the teacher S0 minimum (shared by
both engines); the initial active state is the brightest of the first --roots excited states.

Subcommands:
  prepare  : teacher S0 optimization + finite-difference Hessian + Wigner samples -> conditions.npz
  run      : trajectories --start .. --start + --count for one engine -> <output>/<engine>_<i>.jsonl; several jobs
             may share one output directory (lock files <engine>_<i>.lock, heartbeat each step) and every step
             writes a restart point <engine>_<i>.state.npz, so preempted or time-limited jobs continue (a
             "restart" event row marks the point; the warm SCF continues from the saved density)
  summarize: population curves of both engines (mean active-state and |c|^2 populations)

Usage: nonadiabatic_ktsh.py prepare --smiles c1cnccn1 --output DIR
       nonadiabatic_ktsh.py run --engine model --checkpoint m1_joint_6k.pt --output DIR [--count 10 --steps 200]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

HA_EV = 27.211386245988
BOHR_ANG = 0.529177210903
FS_AU = 1.0 / 0.024188843265857
AMU_ME = 1822.888486209
MASS = {1: 1.00794, 6: 12.0107, 7: 14.0067, 8: 15.9994, 9: 18.9984}


class ModelEngine:
    def __init__(self, checkpoint, roots, warm=False, tda_tolerance=1e-5, warm_tda=False,
                 warm_tda_mode="subspace_extrapolate", charge=0, warm_z=False):
        """Any ML-B97K+J checkpoint (scripts/runtime_model.py: the model's runtime settings; the organic M1 or the
        transition-metal model) on the production runtime.  ``charge``: total charge of the systems run."""
        import torch
        from scripts.runtime_model import load_runtime_model
        self.torch, self.roots, self.warm, self.tda_tolerance = torch, roots, warm, tda_tolerance
        self.charge = int(charge)
        # warm_tda: start Davidson from the previous step's eigenvectors projected onto the new MOs
        # (X_new = C_occ^T S C_occ' X' C_vir'^T S C_vir, then orthonormalized by the solver, plus its default
        # diagonal supplements); the converged roots are unchanged, only the iteration count
        # modes: project (projected previous eigenvectors + the solver's diagonal supplements), bare (projected
        # eigenvectors only), extrapolate (linear extrapolation from the two previous steps, sign-aligned),
        # subspace (the previous step's lowest roots + 4 Ritz vectors of its final subspace, projected; no
        # diagonal supplements), subspace_extrapolate (subspace with the root vectors extrapolated)
        self.warm_tda, self.last_tda, self.prev_tda, self.warm_tda_mode = warm_tda, None, None, warm_tda_mode
        # warm_z (opt-in): the excited-state force's z-vector CG starts from the previous step's z of the same active
        # state on the new orbitals (C_occ^T S C_occ' z' C_vir'^T S C_vir); the same tolerance, fewer iterations
        # (97-atom TM S1 step: 12 -> 7-8, z-vector 2.3 -> 1.7 s on an H200), forces within the run-to-run scatter
        self.warm_z, self.last_z = bool(warm_z), None
        self.model, self.settings, self.options = load_runtime_model(checkpoint)
        self.last_density = None

    def __call__(self, numbers, positions_ang, active):
        """(energies [roots + 1] Ha, active force [N, 3] Ha/bohr, oscillator strengths or None)."""
        # MLES_FRAME_GC=0: Python's cyclic garbage collector paused during the frame (the frame allocates ~10^5
        # short-lived tensor / autograd objects; a collection runs after every 700); collected after the frame
        import gc
        if os.environ.get("MLES_FRAME_GC", "1") != "0" or not gc.isenabled():
            return self._call(numbers, positions_ang, active)
        gc.disable()
        try:
            return self._call(numbers, positions_ang, active)
        finally:
            gc.enable()

    def _call(self, numbers, positions_ang, active):
        from scripts.qm9_cs_excited_force import ground_and_excited_forces
        from scripts.qm9_cs_runtime import GeometryContext, force_graph_max_atoms
        from scripts.qm9_cs_tda import QM9TDA
        torch = self.torch
        torch.cuda.synchronize(); t0 = time.perf_counter()
        # The force Lagrangian reuses the context's live geometry graph (trunk, tiled grids, THC K) instead of
        # rebuilding it: S1 frame 11.0 -> 10.4 s at 76 atoms (RTX 5090), same peak memory.  MLES_FORCE_GRAPH=0 or
        # more than MLES_FORCE_GRAPH_MAX_ATOMS (default 600) atoms: rebuilt in the force (as check_qm9_cs_linear_runtime).
        keep = (os.environ.get("MLES_FORCE_GRAPH", "1") == "1"
                and len(numbers) <= force_graph_max_atoms())
        ctx = GeometryContext(self.model, numbers, positions_ang, k0_mode=self.options["k0_mode"],
                              one_electron=self.options["one_electron"], keep_force_graph=keep, charge=self.charge)
        torch.cuda.synchronize(); t1 = time.perf_counter()
        guess = self.last_density if self.warm and self.last_density is not None else None
        scf = ctx.scf(tolerance=5e-7, solver=self.options["solver"], lindep_threshold=self.options.get("lindep"),
                      guess=guess)
        if self.warm:
            self.last_density = scf.density.detach().clone()
        torch.cuda.synchronize(); t2 = time.perf_counter()
        tda = QM9TDA(ctx, scf)
        guess = {}

        def project(stored):
            occ0, vir0, x0 = stored
            s = ctx.overlap.to(occ0.dtype)
            po = tda.occupied.to(occ0.dtype).mT @ s @ occ0          # new occ x old occ
            pv = tda.virtual.to(vir0.dtype).mT @ s @ vir0           # new vir x old vir
            return torch.einsum("ij,kjb,ab->kia", po, x0, pv)
        subspace = self.warm_tda_mode.startswith("subspace")
        if self.warm_tda and self.last_tda is not None:
            x1 = project(self.last_tda)
            if self.warm_tda_mode.endswith("extrapolate") and self.prev_tda is not None:
                n = min(self.roots, x1.shape[0])
                x2 = project(self.prev_tda)[:n]
                sign = torch.sign((x1[:n] * x2).sum(dim=(1, 2)))             # per-root sign alignment
                sign[sign == 0] = 1
                x1 = torch.cat((2 * x1[:n] - sign[:, None, None] * x2, x1[n:]))
            guess = dict(initial_vectors=x1.to(tda.gaps.dtype))
            if self.warm_tda_mode in ("bare", "extrapolate"):
                guess["initial_dimension"] = self.roots
            elif subspace:
                guess["initial_dimension"] = int(x1.shape[0])
        sol = tda.solve(roots=self.roots, tolerance=self.tda_tolerance, maximum_subspace=200,
                        return_ritz_block=self.roots + 4 if subspace else 0, **guess)
        if self.warm_tda:
            vectors = sol.diagnostics.get("ritz_block", sol.eigenvectors) if subspace else sol.eigenvectors
            self.prev_tda = self.last_tda
            self.last_tda = (tda.occupied.detach().double(), tda.virtual.detach().double(), vectors.detach().double())
        omegas = np.array([float(w) for w in sol.eigenvalues])
        amplitudes = sol.eigenvectors[[active - 1]] if active > 0 else self.torch.zeros(0, 1, 1, device=ctx.device)
        torch.cuda.synchronize(); t3 = time.perf_counter()
        z_guess = None
        if self.warm_z and active > 0 and self.last_z is not None and self.last_z[0] == active:
            _, occ0, vir0, z0 = self.last_z
            s = ctx.overlap.to(occ0.dtype)
            z_guess = [(tda.full.occupied.to(occ0.dtype).mT @ s @ occ0) @ z0
                       @ (tda.full.virtual.to(vir0.dtype).mT @ s @ vir0).mT]
        # the TDA kernels and SCF caches are not read after the z-vectors (lower force peak); the context ends here
        out, _ = ground_and_excited_forces(ctx, scf, tda, amplitudes, release_caches=True, z_guess=z_guess)
        if self.warm_z:
            self.last_z = None if active == 0 or "z_vector" not in out[0] else (
                active, tda.full.occupied.detach().double(), tda.full.virtual.detach().double(),
                out[0]["z_vector"].detach().double())
        torch.cuda.synchronize(); t4 = time.perf_counter()
        self.last_timing = dict(context_s=t1 - t0, scf_s=t2 - t1, tda_s=t3 - t2, force_s=t4 - t3,
                                fock_builds=int(ctx.timings.get("fock_builds", 0)),
                                tda_iterations=int(sol.iterations), tda_warm=bool(guess),
                                z_iterations=int(out[0].get("z_iterations", 0)), z_warm=z_guess is not None,
                                tda_vectors=int(sum(sol.diagnostics.get("action_block_sizes", []))),
                                tda_initial_residual=float(max(sol.diagnostics["iteration_history"][0]["residual_norms"])),
                                lindep=ctx.timings.get("lindep_threshold"),
                                lindep_removed=int(ctx.timings.get("lindep_removed", 0)),
                                smooth_tau=ctx.timings.get("smooth_tau"), smooth_softened=ctx.timings.get("smooth_softened"),
                                scf_restarts=int(ctx.timings.get("smooth_restarts", 0) + ctx.timings.get("lindep_restarts", 0)),
                                near_null_virtual_weight=max(ctx.timings.get("near_null_virtual_weight") or [0.0]),
                                scf_graph_replays=int(ctx.timings.get("scf_fock_graph_replays", 0)),
                                tda_graph_replays=int(getattr(tda, "graph_replays", 0)),
                                cphf_graph_replays=int(out[0].get("timing_ms", {}).get("cphf_graph_replays", 0)),
                                graph_errors=[e for e in (ctx.timings.get("scf_fock_graph_error"),
                                                          getattr(tda, "graph_error", None),
                                                          out[0].get("timing_ms", {}).get("cphf_graph_error")) if e])
        ground = float(out[0]["ground_energy_ha"])
        force = np.asarray(out[0]["force"])        # Ha/bohr of the active state (S0 when amplitudes are empty)
        return np.concatenate([[ground], ground + omegas]), force, None


class TeacherEngine:
    def __init__(self, roots, basis="def2-svpd", xc="wb97xd", grid=4, warm=False, density_fit=None, all_roots=False):
        """``density_fit``: auxiliary basis for density-fitted J and K (e.g. "def2-universal-jkfit"); None = the
        teacher's direct (exact) J and K.  ``all_roots``: keep TDA roots at or below GPU4PySCF's
        positive_eig_threshold (1e-3 Ha, dropped by default; the model keeps them), i.e. near-zero or negative roots
        of a closed-shell reference at a singlet instability."""
        self.roots, self.basis, self.xc, self.grid, self.warm = roots, basis, xc, grid, warm
        self.density_fit, self.all_roots = density_fit, all_roots
        self.last_density = None

    def scf(self, numbers, positions_ang):
        from gpu4pyscf import dft
        from model.integrals.one_electron import build_mol
        mol = build_mol(tuple(int(z) for z in numbers), np.asarray(positions_ang) / BOHR_ANG, self.basis)
        mf = dft.RKS(mol, xc=self.xc)
        if self.density_fit:
            mf = mf.density_fit(auxbasis=self.density_fit)
        mf.grids.level = self.grid
        mf.conv_tol = 1e-10
        mf.verbose = 0
        if self.warm and self.last_density is not None:
            mf.kernel(dm0=self.last_density)
        else:
            mf.kernel()
        if self.warm:
            self.last_density = mf.make_rdm1()
        return mol, mf

    def __call__(self, numbers, positions_ang, active):
        import cupy as cp
        from model.hybrid.chg_dispersion import chg_dispersion
        sync = cp.cuda.Device().synchronize
        t0 = time.perf_counter()
        mol, mf = self.scf(numbers, positions_ang)
        sync(); t1 = time.perf_counter()
        td = mf.TDA()
        td.nstates = self.roots
        td.verbose = 0
        if self.all_roots:
            td.positive_eig_threshold = -np.inf
        td.kernel()
        omegas = cp.asnumpy(cp.asarray(td.e))
        sync(); t2 = time.perf_counter()
        g = cp.asnumpy(td.nuc_grad_method().kernel(state=active)) if active > 0 else \
            cp.asnumpy(mf.nuc_grad_method().kernel())
        sync(); t3 = time.perf_counter()
        self.last_timing = dict(scf_s=t1 - t0, tda_s=t2 - t1, force_s=t3 - t2, scf_cycles=int(getattr(mf, "cycles", 0) or 0))
        disp = chg_dispersion(mol.atom_charges(), mol.atom_coords())
        e0 = float(mf.e_tot) + float(disp.energy_ha)
        force = -(np.asarray(g) + np.asarray(disp.gradient_ha_per_bohr))
        try:
            osc = np.asarray(cp.asnumpy(cp.asarray(td.oscillator_strength(gauge="length"))))
        except Exception:                  # noqa: BLE001  (older GPU4PySCF)
            osc = None
        return np.concatenate([[e0], e0 + omegas]), force, osc


# ---------------------------------------------------------------------------------------------- initial conditions
def mmff_geometry(smiles):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    AllChem.MMFFOptimizeMolecule(mol)
    return [at.GetAtomicNum() for at in mol.GetAtoms()], np.array(mol.GetConformer().GetPositions())


def prepare(a):
    from ase import Atoms
    from ase.optimize import BFGS
    from ase.calculators.calculator import Calculator, all_changes
    if a.geometry is not None:            # RDKit/MMFF start written by --write-geometry (no RDKit on the cluster)
        g = json.loads(a.geometry.read_text())
        numbers, x, a.smiles = g["numbers"], np.asarray(g["positions_ang"]), g["smiles"]
    else:
        numbers, x = mmff_geometry(a.smiles)
    if a.write_geometry:
        a.output.mkdir(parents=True, exist_ok=True)
        (a.output / "start_geometry.json").write_text(json.dumps(dict(smiles=a.smiles, numbers=numbers,
                                                                       positions_ang=x.tolist())))
        return
    if a.hessian_engine == "model":     # cheap Wigner set from the model's S0 minimum / Hessian (shared by both engines)
        from gpu4pyscf import dft as _gpu  # noqa: F401  (before torch, as in run)
        teacher = ModelEngine(a.checkpoint, a.roots)
    else:
        teacher = TeacherEngine(a.roots)

    class Calc(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            e, f, _ = teacher(numbers, self.atoms.get_positions(), 0)
            self.results = dict(energy=e[0] * HA_EV, forces=f * HA_EV / BOHR_ANG)
    atoms = Atoms(numbers=numbers, positions=x)
    atoms.calc = Calc()
    BFGS(atoms, logfile=None).run(fmax=1e-3, steps=300)
    x0 = atoms.get_positions()
    # Hessian by central differences of analytic gradients (bohr, Ha)
    n = len(numbers)
    h = 1e-3
    hess = np.zeros((3 * n, 3 * n))
    for k in range(3 * n):
        grads = []
        for s in (1, -1):
            xd = x0.copy().reshape(-1)
            xd[k] += s * h * BOHR_ANG
            _, f, _ = teacher(numbers, xd.reshape(n, 3), 0)
            grads.append(-f.reshape(-1))
        hess[k] = (grads[0] - grads[1]) / (2 * h)
    hess = 0.5 * (hess + hess.T)
    m = np.repeat([MASS[z] * AMU_ME for z in numbers], 3)
    mw = hess / np.sqrt(np.outer(m, m))
    w2, modes = np.linalg.eigh(mw)
    keep = w2 > (50.0 / 219474.63) ** 2                 # drop translations / rotations (< 50 cm^-1)
    omega, modes = np.sqrt(w2[keep]), modes[:, keep]
    rng = np.random.default_rng(a.seed)
    if getattr(a, "temperature", 0.0) > 0:          # classical Boltzmann normal-mode sampling at T (hot geometries)
        kt = a.temperature * 3.166811563e-6
        qs = rng.normal(size=(a.samples, len(omega))) * np.sqrt(kt) / omega
        ps = rng.normal(size=(a.samples, len(omega))) * np.sqrt(kt)
    else:
        qs = rng.normal(size=(a.samples, len(omega))) / np.sqrt(2 * omega)     # T = 0 Wigner: <q^2> = 1/(2 w)
        ps = rng.normal(size=(a.samples, len(omega))) * np.sqrt(omega / 2)
    disp = (qs @ modes.T) / np.sqrt(m)                                      # bohr
    vel = (ps @ modes.T) / np.sqrt(m)                                       # bohr / au time
    positions = x0[None] + disp.reshape(a.samples, n, 3) * BOHR_ANG
    a.output.mkdir(parents=True, exist_ok=True)
    np.savez(a.output / "conditions.npz", numbers=np.asarray(numbers), x0_ang=x0, positions_ang=positions,
             velocities_au=vel.reshape(a.samples, n, 3), frequencies_cm=omega * 219474.63, smiles=np.asarray(a.smiles))
    # initial state of every sample: the brightest of the first --roots teacher excited states (shared by both engines);
    # with the model Hessian engine (no oscillator strengths) every sample starts on S1
    starts, excitations = {}, []
    for i in range(a.samples):
        if a.hessian_engine == "model" or getattr(a, "no_start_states", False):
            starts[str(i)] = 1
            continue
        e, _, osc = teacher(numbers, positions[i], 0)
        starts[str(i)] = int(np.argmax(osc[:a.roots])) + 1
        excitations.append(((e[1:] - e[0]) * HA_EV).tolist())
    (a.output / "start_states.json").write_text(json.dumps(starts))
    print(json.dumps(dict(atoms=n, modes=int(keep.sum()), lowest_cm=float(omega.min() * 219474.63),
                          highest_cm=float(omega.max() * 219474.63), samples=a.samples,
                          start_state_counts={k: list(starts.values()).count(k) for k in sorted(set(starts.values()))},
                          mean_excitations_ev=np.mean(excitations, 0).round(3).tolist() if excitations else None)),
          flush=True)


# ---------------------------------------------------------------------------------------------- dynamics
def _log_row(log, engine, step, dt_fs, active, e, c, masses, v, x, step_seconds, save_every, numbers):
    kinetic = 0.5 * float((masses * v ** 2).sum())
    row = dict(step=step, time_fs=step * dt_fs, active=active, energies_ha=np.asarray(e).tolist(),
               populations=(np.abs(c) ** 2).tolist(), total_ha=float(e[active]) + kinetic, kinetic_ha=kinetic,
               step_seconds=step_seconds)
    timing = getattr(engine, "last_timing", None)
    if timing:
        row.update({k: timing[k] for k in ("tda_iterations", "tda_vectors", "tda_initial_residual", "tda_s", "scf_s",
                                           "force_s") if k in timing})
    if save_every and step % save_every == 0:
        row["positions_ang"] = (x * BOHR_ANG).tolist()
        if step == 0:
            row["numbers"] = [int(z) for z in numbers]
    log.write(json.dumps(row) + "\n"); log.flush()


def _engine_density(engine):
    d = getattr(engine, "last_density", None)
    if d is None:
        return None
    if hasattr(d, "detach"):
        return d.detach().double().cpu().numpy()
    try:
        import cupy as cp
        return cp.asnumpy(d)
    except Exception:                       # noqa: BLE001
        return np.asarray(d)


def save_state(path, *, step, x, v, e, f, c, active, history, rng, step_seconds, engine):
    """Restart point after the row of ``step`` (atomic replace; npz without pickles + JSON metadata)."""
    arrays = dict(x=x, v=v, e=np.asarray(e), f=np.asarray(f), c_re=c.real, c_im=c.imag,
                  history=np.asarray(history[-2:]))
    density = _engine_density(engine)
    if density is not None:
        arrays["density"] = density
    meta = dict(step=int(step), active=int(active), rng=rng.bit_generator.state, step_seconds=step_seconds,
                history_len=len(history))
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, meta=np.array(json.dumps(meta)), **arrays)
    tmp.replace(path)


def load_state(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        arrays = {k: z[k] for k in z.files if k != "meta"}
    return meta, arrays


def ktsh_trajectory(engine, numbers, x_ang, v_au, *, steps, dt_fs, roots, start, rng, log, decoherence=0.1,
                    save_every=0, state_path=None, heartbeat=None):
    """Run (or, when ``state_path`` holds a restart point, continue) one trajectory; returns the final state.

    The restart point is written after every logged step (positions, velocities, energies, active force, complex
    amplitudes, the last two energy vectors for the curvature, the generator state and the engine's last density
    for the warm SCF), so a preempted or time-limited job continues from its last step; the caller truncates the
    log to that step."""
    masses = np.array([MASS[z] * AMU_ME for z in numbers])[:, None]
    dt = dt_fs * FS_AU
    nst = roots + 1
    first_step, resumed = 0, False
    if state_path is not None and state_path.exists():
        meta, arr = load_state(state_path)
        x, v, e, f = arr["x"], arr["v"], arr["e"], arr["f"]
        c = arr["c_re"] + 1j * arr["c_im"]
        active, step_seconds = meta["active"], meta["step_seconds"]
        history = list(arr["history"])
        rng.bit_generator.state = meta["rng"]
        if "density" in arr and getattr(engine, "warm", False):
            d = arr["density"]
            if hasattr(engine, "torch"):
                d = engine.torch.as_tensor(d, device="cuda")
            else:
                import cupy as cp
                d = cp.asarray(d)
            engine.last_density = d
        first_step, resumed = meta["step"], True       # the row of this step is already in the log
        log.write(json.dumps(dict(event="restart", step=meta["step"])) + "\n"); log.flush()
        if meta["step"] >= steps:
            return active
    else:
        x = np.asarray(x_ang) / BOHR_ANG
        v = np.asarray(v_au).copy()
        e, f, osc = engine(numbers, x * BOHR_ANG, 0 if start is None else start)
        if start is None:      # brightest excited state among the first roots (teacher oscillator strengths)
            if osc is None:
                raise ValueError("an initial state is required when the engine has no oscillator strengths")
            start = int(np.argmax(osc[:roots])) + 1
            e, f, osc = engine(numbers, x * BOHR_ANG, start)
        active = start
        step_seconds = None
        c = np.zeros(nst, dtype=complex)
        c[active] = 1.0
        history = [e]
    for step in range(first_step, steps + 1):
        if not (resumed and step == first_step):
            _log_row(log, engine, step, dt_fs, active, e, c, masses, v, x, step_seconds, save_every, numbers)
            if state_path is not None:
                save_state(state_path, step=step, x=x, v=v, e=e, f=f, c=c, active=active, history=history, rng=rng,
                           step_seconds=step_seconds, engine=engine)
            if heartbeat is not None:
                heartbeat()
        if step == steps:
            break
        # nuclei: velocity Verlet on the active surface
        v_half = v + 0.5 * dt * f / masses
        x = x + dt * v_half
        tick = time.perf_counter()
        e_new, f_new, _ = engine(numbers, x * BOHR_ANG, active)
        step_seconds = time.perf_counter() - tick
        v = v_half + 0.5 * dt * f_new / masses
        history.append(e_new)
        # curvature-driven couplings from the last three adiabatic gaps
        sigma = np.zeros((nst, nst))
        if len(history) >= 3:
            e2, e1, e0 = history[-3], history[-2], history[-1]
            for i in range(nst):
                for j in range(i + 1, nst):
                    gap = abs(e0[i] - e0[j])
                    curvature = (abs(e0[i] - e0[j]) - 2 * abs(e1[i] - e1[j]) + abs(e2[i] - e2[j])) / dt ** 2
                    if gap > 1e-12 and curvature > 0:
                        sigma[i, j] = 0.5 * math.sqrt(curvature / gap)
                        sigma[j, i] = -sigma[i, j]
        # electronic propagation (midpoint energies, 20 substeps of RK4)
        ham = 0.5 * (np.asarray(e) + np.asarray(e_new))
        ham = ham - ham[active]
        # RK4 substeps: 20, more where the curvature couplings are large (near-degenerate pairs; explicit RK4 is
        # stable for |sigma| h below ~2.8, kept at <= 0.5 here)
        sub = max(20, int(math.ceil(dt * float(np.abs(sigma).max(initial=0.0)) / 0.5)))
        h = dt / sub
        p_hop = np.zeros(nst)
        for _ in range(sub):
            def deriv(cc):
                return -1j * ham * cc - sigma @ cc
            k1 = deriv(c); k2 = deriv(c + 0.5 * h * k1); k3 = deriv(c + 0.5 * h * k2); k4 = deriv(c + h * k3)
            c = c + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            c = c / max(float(np.linalg.norm(c)), 1e-300)     # the exact propagator is unitary
            # fewest switches: d|c_a|^2/dt = sum_j -2 Re(c_a* sigma_aj c_j); a negative term is flux a -> j
            pa = abs(c[active]) ** 2
            if pa > 1e-12:
                p_hop += np.maximum(0.0, 2.0 * np.real(np.conj(c[active]) * c * sigma[active, :]) * h / pa)
        p_hop[active] = 0.0
        r = rng.random()
        cumulative = np.cumsum(p_hop)
        target = int(np.searchsorted(cumulative, r)) if r < cumulative[-1] else None
        if target is not None:
            kinetic = 0.5 * float((masses * v ** 2).sum())
            need = float(e_new[target] - e_new[active])
            if kinetic > need:
                v = v * math.sqrt((kinetic - need) / kinetic)
                active = target
                e_hop, f_new, _ = engine(numbers, x * BOHR_ANG, active)
                log.write(json.dumps(dict(event="hop", step=step + 1, to=active)) + "\n")
            else:
                log.write(json.dumps(dict(event="frustrated_hop", step=step + 1, to=target)) + "\n")
        # energy-based decoherence (Granucci-Persico)
        kinetic = 0.5 * float((masses * v ** 2).sum())
        if kinetic > 0:
            for j in range(nst):
                if j != active:
                    tau = (1.0 + decoherence / kinetic) / max(abs(e_new[j] - e_new[active]), 1e-10)
                    c[j] *= math.exp(-dt / tau)
            rest = float((np.abs(c) ** 2).sum() - abs(c[active]) ** 2)
            c[active] *= math.sqrt(max(0.0, 1.0 - rest)) / max(abs(c[active]), 1e-30)
        e, f = e_new, f_new
    return active


def load_conditions(path):
    """conditions.npz of prepare, or its JSON export (test suite: lists, plus the start states)."""
    if Path(path).suffix == ".json":
        d = json.loads(Path(path).read_text())
        return {k: (np.asarray(v) if isinstance(v, list) else v) for k, v in d.items()}
    return np.load(path)


def run(a):
    cond = load_conditions(a.conditions)
    numbers = [int(z) for z in cond["numbers"]]
    from gpu4pyscf import dft as _gpu  # noqa: F401  (before torch; the model's references use it too)
    engine = ModelEngine(a.checkpoint, a.roots, warm=a.warm, warm_tda=a.warm_tda,
                         warm_tda_mode=a.warm_tda_mode, warm_z=a.warm_z) \
        if a.engine == "model" else \
        TeacherEngine(a.roots, warm=a.warm)
    a.output.mkdir(parents=True, exist_ok=True)
    starts = json.loads(a.start_states.read_text()) if a.start_states and a.start_states.exists() else {}
    if not starts and a.initial_state is None and isinstance(cond, dict) and "start_states" in cond:
        starts = cond["start_states"]           # JSON conditions carry the prepare-time start states
    first = a.start + a.task * a.count             # array jobs: task k runs trajectories start + k*count ...
    indices = list(range(first, first + a.count))
    owner = "%s_%s" % (os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID") or "pid%d" % os.getpid(),
                       os.environ.get("SLURM_ARRAY_TASK_ID", ""))
    done_marker = '"step": %d,' % a.steps

    def complete(path):
        return path.exists() and any(done_marker in l for l in path.read_text().splitlines())

    def slurm_alive(holder):
        """False when the lock's Slurm job has ended (a time-limited job's successor takes over at once);
        True when it is pending/running or when Slurm cannot be asked (then only --stale-minutes applies)."""
        job, _, task = holder.partition("_")
        if not job.isdigit():
            return True
        import subprocess
        try:
            out = subprocess.run(["squeue", "-h", "-o", "%T", "-j", f"{job}_{task}" if task else job],
                                 capture_output=True, text=True, timeout=60)
        except Exception:                          # noqa: BLE001
            return True
        if out.returncode != 0:
            return "Invalid job id" not in out.stderr
        return any(state in out.stdout for state in ("RUNNING", "COMPLETING", "CONFIGURING"))

    def claim(i):
        """Take trajectory i unless another live worker has it (shared output directory, several jobs).
        A worker is live while its lock file or log changed within --stale-minutes (older runs without locks
        are recognised by their log); a requeued job (same Slurm id) takes its own lock back."""
        path, lock = a.output / f"{a.engine}_{i:03d}.jsonl", a.output / f"{a.engine}_{i:03d}.lock"
        now = time.time()
        if lock.exists():
            try:
                holder = lock.read_text().strip()
                age = now - max(lock.stat().st_mtime, path.stat().st_mtime if path.exists() else 0)
            except FileNotFoundError:
                return claim(i)
            if holder != owner and age < 60 * a.stale_minutes and slurm_alive(holder):
                return False
            stale = lock.with_name(lock.name + ".stale.%s" % owner)
            try:
                lock.rename(stale)                 # one taker wins the rename
            except FileNotFoundError:
                return False
            stale.unlink(missing_ok=True)
        elif path.exists() and now - path.stat().st_mtime < 60 * a.stale_minutes and not complete(path):
            return False                           # a running job of the version without locks
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as fh:
            fh.write(owner + "\n")
        return True

    while True:
        state_files = {i for i in indices if (a.output / f"{a.engine}_{i:03d}.state.npz").exists()}
        order = sorted(indices, key=lambda i: (i not in state_files, i))     # resumable trajectories first
        picked = None
        for i in order:
            if complete(a.output / f"{a.engine}_{i:03d}.jsonl"):
                continue
            if claim(i):
                picked = i
                break
        if picked is None:
            break
        i = picked
        indices.remove(i)
        path = a.output / f"{a.engine}_{i:03d}.jsonl"
        lock = a.output / f"{a.engine}_{i:03d}.lock"
        state = a.output / f"{a.engine}_{i:03d}.state.npz"
        rng = np.random.default_rng(a.hop_seed_base + i)
        engine.last_density = None               # warm starts within one trajectory only
        if hasattr(engine, "last_tda"):
            engine.last_tda = engine.prev_tda = None
        if state.exists() and path.exists():     # keep the log up to the restart point
            step = load_state(state)[0]["step"]
            keep = [l for l in path.read_text().splitlines()
                    if l.strip() and json.loads(l).get("step", 0) <= step]
            path.write_text("".join(l + "\n" for l in keep))
            mode = "a"
        else:
            state.unlink(missing_ok=True)
            mode = "w"
        tick = time.perf_counter()
        with path.open(mode) as log:
            final = ktsh_trajectory(engine, numbers, cond["positions_ang"][i], cond["velocities_au"][i],
                                    steps=a.steps, dt_fs=a.dt_fs, roots=a.roots,
                                    start=starts.get(str(i), a.initial_state), rng=rng, log=log,
                                    save_every=a.save_positions_every, state_path=state,
                                    heartbeat=lambda: os.utime(lock) if lock.exists() else None)
        state.unlink(missing_ok=True)            # complete: the log is the record
        lock.unlink(missing_ok=True)
        print(json.dumps(dict(trajectory=i, engine=a.engine, final_state=final, seconds=round(time.perf_counter() - tick, 1))),
              flush=True)


def load_swarm(directory, engine, steps):
    """{index: (rows, hops)} of complete trajectories (steps + 1 rows) of one engine."""
    out = {}
    for f in sorted(Path(directory).glob(f"{engine}_*.jsonl")):
        lines = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        rows = [r for r in lines if "event" not in r]
        if steps is not None and len(rows) < steps + 1:
            continue
        hops = [r for r in lines if r.get("event") == "hop"]
        out[int(f.stem.split("_")[-1])] = (rows[:steps + 1] if steps is not None else rows, hops)
    return out


def swarm_statistics(swarm, dt_fs):
    rows0 = next(iter(swarm.values()))[0]
    steps, nst = len(rows0), len(rows0[0]["populations"])
    active = np.zeros((steps, nst))
    coherent = np.zeros((steps, nst))
    first_hop, hop_types, drift, start_states, excitations, step_s = [], {}, [], [], [], []
    for rows, hops in swarm.values():
        start = rows[0]["active"]
        start_states.append(start)
        excitations.append((np.asarray(rows[0]["energies_ha"][1:]) - rows[0]["energies_ha"][0]) * HA_EV)
        for k, r in enumerate(rows):
            active[k, r["active"]] += 1
            coherent[k] += np.asarray(r["populations"])
        # hop sequence from the active-state trace (hops at the step where the active state changes)
        previous = start
        first = None
        for r in rows[1:]:
            if r["active"] != previous:
                key = f"S{previous}->S{r['active']}"
                hop_types[key] = hop_types.get(key, 0) + 1
                if first is None:
                    first = r["time_fs"]
                previous = r["active"]
        first_hop.append(first)
        total = np.array([r["total_ha"] for r in rows])
        drift.append(float((total[-1] - total[0]) * HA_EV))
        step_s += [r["step_seconds"] for r in rows if r.get("step_seconds")]
    n = len(swarm)
    t = np.arange(steps) * dt_fs
    initial = np.array([[1.0 if s == k else 0.0 for k in range(nst)] for s in start_states]).mean(0)
    frac = active / n
    # lifetime of the initially populated (bright) states: fit N(t)/N(0) = exp(-t / tau) to the fraction of
    # trajectories still in their initial state
    survive = np.zeros(steps)
    for rows, _ in swarm.values():
        s0 = rows[0]["active"]
        stay = True
        for k, r in enumerate(rows):
            stay = stay and r["active"] == s0
            survive[k] += stay
    survive /= n
    ok = (survive > 0.02) & (t > 0)
    tau = float(-1.0 / np.polyfit(t[ok], np.log(survive[ok]), 1)[0]) if ok.sum() > 3 and survive[ok][-1] < 0.98 else None
    hopped = [h for h in first_hop if h is not None]
    exc = np.array(excitations)
    return dict(trajectories=n, start_state_fraction=initial.tolist(), time_fs=t.tolist(),
                active_fraction=frac.tolist(), coherent_population=(coherent / n).tolist(),
                initial_state_survival=survive.tolist(), initial_state_lifetime_fs=tau,
                first_hop_fs=dict(n=len(hopped), mean=float(np.mean(hopped)) if hopped else None,
                                  median=float(np.median(hopped)) if hopped else None,
                                  values=first_hop), hop_types=hop_types,
                energy_drift_ev=dict(mean_abs=float(np.mean(np.abs(drift))), max_abs=float(np.max(np.abs(drift)))),
                excitation_ev=dict(mean=exc.mean(0).tolist(), std=exc.std(0).tolist()),
                step_seconds_median=float(np.median(step_s)) if step_s else None)


def summarize(a):
    swarms = {e: load_swarm(a.output, e, a.steps) for e in ("model", "teacher")}
    if a.paired:
        common = set(swarms["model"]) & set(swarms["teacher"])
        swarms = {e: {i: v for i, v in s.items() if i in common} for e, s in swarms.items()}
    out = {e: swarm_statistics(s, a.dt_fs) for e, s in swarms.items() if s}
    common = sorted(set(swarms.get("model", {})) & set(swarms.get("teacher", {})))
    if common:
        # same initial conditions: initial excitation energies of both engines at identical geometries
        d = np.array([(np.asarray(swarms["model"][i][0][0]["energies_ha"][1:]) - swarms["model"][i][0][0]["energies_ha"][0])
                      - (np.asarray(swarms["teacher"][i][0][0]["energies_ha"][1:]) - swarms["teacher"][i][0][0]["energies_ha"][0])
                      for i in common]) * HA_EV
        same_start = float(np.mean([swarms["model"][i][0][0]["active"] == swarms["teacher"][i][0][0]["active"] for i in common]))
        out["paired"] = dict(trajectories=len(common), excitation_error_ev_mean=d.mean(0).tolist(),
                             excitation_error_ev_rms=np.sqrt((d ** 2).mean(0)).tolist(), same_start_state=same_start)
    (a.output / "ktsh_summary.json").write_text(json.dumps(out))
    for engine in ("model", "teacher"):
        if engine not in out:
            continue
        r = out[engine]
        frac = np.asarray(r["active_fraction"])
        marks = [k for k in range(0, len(r["time_fs"]), max(1, len(r["time_fs"]) // 8))]
        print(engine, r["trajectories"], "trajectories; lifetime", r["initial_state_lifetime_fs"], "fs; first hop",
              r["first_hop_fs"]["median"], "fs median; hops", r["hop_types"], "; drift", r["energy_drift_ev"],
              "; step", r["step_seconds_median"], "s")
        print("   ", "  ".join(f"t={r['time_fs'][k]:.0f}fs " + "/".join(f"{p:.2f}" for p in frac[k]) for k in marks))
    if "paired" in out:
        print("paired", out["paired"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("--smiles", default="c1cnccn1")
    q.add_argument("--output", type=Path, required=True)
    q.add_argument("--samples", type=int, default=64)
    q.add_argument("--roots", type=int, default=4)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--temperature", type=float, default=0.0,
                   help="K: classical Boltzmann normal-mode sampling instead of the T = 0 Wigner distribution")
    q.add_argument("--geometry", type=Path, default=None, help="start geometry json (numbers, positions_ang, smiles)")
    q.add_argument("--write-geometry", action="store_true", help="write the RDKit/MMFF start to OUTPUT and exit")
    q.add_argument("--hessian-engine", choices=["teacher", "model"], default="teacher",
                   help="engine of the S0 optimization and finite-difference Hessian (model: needs --checkpoint)")
    q.add_argument("--checkpoint", type=Path, default=None)
    q.add_argument("--no-start-states", action="store_true",
                   help="skip the teacher TDA at each sample: every sample starts on S1 (runs started with "
                        "--initial-state 1, e.g. methyl salicylate, do not use the start states)")
    q = sub.add_parser("run")
    q.add_argument("--engine", choices=["model", "teacher"], required=True)
    q.add_argument("--checkpoint", type=Path, default=None)
    q.add_argument("--conditions", type=Path, required=True)
    q.add_argument("--output", type=Path, required=True)
    q.add_argument("--start", type=int, default=0)
    q.add_argument("--count", type=int, default=10)
    q.add_argument("--task", type=int, default=0, help="array task index: trajectories start + task*count ...")
    q.add_argument("--steps", type=int, default=200)
    q.add_argument("--dt-fs", type=float, default=0.5)
    q.add_argument("--roots", type=int, default=4)
    q.add_argument("--initial-state", type=int, default=None, help="default: brightest (teacher) / from --start-states")
    q.add_argument("--start-states", type=Path, default=None, help="json {trajectory: initial state} (teacher picks)")
    q.add_argument("--warm", action="store_true", help="SCF from the previous step's density (both engines)")
    q.add_argument("--warm-tda", action="store_true",
                   help="model: Davidson from the previous step's eigenvectors projected onto the new MOs")
    q.add_argument("--warm-tda-mode", choices=["project", "bare", "extrapolate", "subspace", "subspace_extrapolate"],
                   default="subspace_extrapolate")
    q.add_argument("--warm-z", action="store_true",
                   help="model: z-vector CG from the previous step's z of the active state (default: from zero)")
    q.add_argument("--save-positions-every", type=int, default=0, help="log positions every N steps (force audit)")
    q.add_argument("--stale-minutes", type=float, default=20.0,
                   help="a trajectory whose lock/log has not changed for this long is taken over (restart point)")
    q.add_argument("--hop-seed-base", type=int, default=1000,
                   help="trajectory i draws its hops from default_rng(BASE + i); a second condition set continues the "
                        "numbering (e.g. 1064 after 64 trajectories) so no two sets share a random stream")
    q = sub.add_parser("summarize")
    q.add_argument("--output", type=Path, required=True)
    q.add_argument("--steps", type=int, default=None, help="complete trajectories only (steps + 1 rows)")
    q.add_argument("--dt-fs", type=float, default=0.5)
    q.add_argument("--paired", action="store_true", help="only initial conditions run by both engines")
    a = p.parse_args()
    {"prepare": prepare, "run": run, "summarize": summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
