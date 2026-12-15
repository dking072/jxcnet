"""Cached fixed-geometry SCF runtime for the component-separated QM9 B97+K+J model.

Everything that depends only on the geometry is built once per geometry: the
shared trunk features, the B97 grid with its AO values/gradients, the H2
remainder constants E_small[P0] and V_small[P0], the THC exchange context, the
J point-quadratic tape on the same grid, and the reference operators.  Each Fock
build then only re-contracts the density (aspirin's cached-executor rules).

Reference operators, all constant within an SCF:
  J0  exact atomic-Gaussian finite-source potential (one-electron integrals only).  With
      one_electron="local" (default) it is folded into h + V_J0 = T + V_NA (neutral-atom potential),
      built with S, T, the block-sparse ip and all one-electron/J0/nuclear/Pulay forces by the
      linear-scaling GPU module scripts/qm9_local_one_electron.py
  K0  integral-free pair-atomic RI from two-centre tables ("pair_ri"); exact GPU K[P0] ("exact") and
      density-fitted ("ri", fused DF force: scripts/qm9_ri_k0_force.py) are comparison modes
  V_sl[P0]  semilocal reference on a GPU4PySCF grid of the chosen level
"""
from __future__ import annotations

import os
from types import SimpleNamespace
import time

import numpy as np
import torch

from scripts.cuda_graph_replay import timing_sync
from torch.func import functional_call
from torch.nn.utils.stateless import _reparametrize_module

from scripts.qm9_cs_point_functional import ClosedShellB97, point_energy_operator


def _torch(value, device):
    """cupy/numpy -> float64 torch on device (zero-copy for cupy); a LocalOverlap passes through."""
    if hasattr(value, "overlap_of_positions"):
        return value
    if hasattr(value, "__cuda_array_interface__"):
        return torch.as_tensor(value, device=device).to(torch.float64)
    return torch.as_tensor(np.asarray(value), device=device, dtype=torch.float64)


class RemainderB97:
    """H2 remainder on the cached small grid: E[P]-E[P0]-(P-P0):V[P0] and V[P]-V[P0]."""

    def __init__(self, grid, prepared, reference_total):
        self.inner = ClosedShellB97(SimpleNamespace(b97_grid=grid, b97_prepared=prepared))
        self.reference = reference_total
        self.e0, self.v0 = self.inner(reference_total)

    def __call__(self, density):
        e, v = self.inner(density)
        delta = (density - self.reference).to(self.v0)
        return e - self.e0 - (delta * self.v0).sum(), v - self.v0


class CachedJ:
    """Learned dJ through an exact quadratic point tape around the neutral point density."""

    def __init__(self, model, row, positions, prepared, reference, shared):
        from scripts.qm9_cs_point_functional import CachedQuadraticPointFunctional
        j = model.j
        z = torch.as_tensor(row["numbers"], device=positions.device)
        if not hasattr(j, "inner"):     # GNN-free local correction (scripts/qm9_local_j.py)
            _p, owners, numbers = j.geometry(row, positions, shared, prepared=prepared)
            self.ao = prepared.ao[0].detach().float()
            reference_rows = ((self.ao @ reference.float()) * self.ao).sum(-1)
            delta_energy = j.point_energy_function(prepared, owners, positions, numbers)
            self.point_energy = lambda rows: delta_energy(rows - reference_rows)
            self.cached = CachedQuadraticPointFunctional(self.point_energy, reference_rows, quadratic=True)
            return
        clone = j.inner._clone(row["numbers"])
        features, edges = shared
        if j.trunk is not None:
            features, edges = j.trunk.hub_features_and_edges_batch(positions.float()[None], z)
        self.ao = prepared.ao[0].detach().float()
        reference_rows = ((self.ao @ reference.float()) * self.ao).sum(-1)
        params = j.inner.parameters()
        count = reference.new_tensor([float(sum(row["numbers"]) - int(row.get("charge", 0)))]).float()

        def point_energy(rows):
            result = functional_call(clone, params, (rows[None], prepared), dict(
                reference_density=reference_rows[None], total_electron_count=count,
                compute_potential=False, create_potential_graph=False,
                precomputed_features=features, precomputed_edge_scalars=edges), strict=False)
            return result.energy.sum()

        self.point_energy = point_energy
        self.cached = None
        # The library flag ignores the smooth l>=3 soft bound, which is not quadratic.
        exactly_quadratic = (bool(clone.density_hessian_is_geometry_only)
                             and float(clone.config.local_high_degree_soft_bound) == 0.0)
        if exactly_quadratic:
            self.cached = CachedQuadraticPointFunctional(point_energy, reference_rows, quadratic=True)

    def __call__(self, density):
        if self.cached is None:
            return point_energy_operator(self.ao, density, self.point_energy)
        with torch.no_grad():
            rows = ((self.ao @ density.to(self.ao)) * self.ao).sum(-1)
            e, v = self.cached(rows)
            operator = self.ao.mT @ (v.to(self.ao)[:, None] * self.ao)
            return e, 0.5 * (operator + operator.mT)


def large_force_atoms():
    """MLES_FORCE_LARGE_ATOMS: from this many atoms on the frame trades time for memory in the force (the systems whose
    force rebuilds the live geometry: "auto" (default) = force_graph_max_atoms()): no retained pair-RI K0 tables
    (_pair_ri_retain_scope), a smaller geometry cache of the force's point passes (force_geometry_cache_scope) and the
    SCF state the force no longer reads released (qm9_cs_excited_force._release_caches).  The 141 GB H200 ran out of
    memory in the S1 force at 1344-1536 atoms (132-138 GiB)."""
    value = os.environ.get("MLES_FORCE_LARGE_ATOMS", "auto").strip().lower()
    if value == "auto":
        return force_graph_max_atoms() + 1
    return int(float(value))


class _env_scope:
    """Temporarily set environment variables (None = leave unset ones unset); an explicitly set variable wins."""

    def __init__(self, values):
        self.values = {k: v for k, v in values.items() if v is not None and k not in os.environ}

    def __enter__(self):
        os.environ.update(self.values)
        return self

    def __exit__(self, *exc):
        for key in self.values:
            os.environ.pop(key, None)
        return False


def _pair_ri_retain_scope(natm):
    """Large systems (large_force_atoms): the pair-RI K0 operator keeps no tables for the force (they are evaluated
    again in its backward: seconds) instead of up to 10 % of the card for the whole frame."""
    return _env_scope({"MLES_PAIR_RI_RETAIN_GB": "0" if int(natm) >= large_force_atoms() else None})


def force_geometry_cache_scope(natm):
    """Large systems: the force's own tile geometry caches (AO values, gradients, Hessians of the live grids' backward
    passes) within MLES_FORCE_LARGE_GEOMETRY_CACHE_GB (default 2) instead of the GPU-sized budget (16 GiB on the H200),
    built while the force's memory peak is reached."""
    if int(natm) < large_force_atoms():
        return _env_scope({})
    return _env_scope({"MLES_TILED_GEOMETRY_CACHE_GB": os.environ.get("MLES_FORCE_LARGE_GEOMETRY_CACHE_GB", "2")})


class References:
    """Geometry-only reference operators; the exact-J mode is for comparisons only."""

    def __init__(self, mol, p0, device, *, sl0_level, k0_mode, j_mode, semilocal=True, local=None):
        from gpu4pyscf import dft, scf as gscf
        from scripts.atomic_gaussian_hartree_reference import PreparedGaussianReferenceGPU
        self.mol, self.device, self.j_mode = mol, device, j_mode
        p0_np = p0.detach().cpu().numpy()
        timings = {}
        tick = time.perf_counter()
        self.p0_np = p0_np
        self._p0 = p0.detach()
        # local: LocalOneElectron of the context; learned J0 then lives in h + V_J0 (GeometryContext.h)
        self.local = local if j_mode == "learned" else None
        if self.local is not None:
            self.j0 = self.v_j0 = None
        else:
            self.j0 = PreparedGaussianReferenceGPU(mol, _element_sources(mol, p0_np))
            self.v_j0 = _torch(self.j0.operator(), device)
        timing_sync(); timings["j0_ms"] = 1000 * (time.perf_counter() - tick)
        tick = time.perf_counter()
        self._mf = gscf.RHF(mol)
        self.k0_mode = k0_mode
        if k0_mode == "exact":
            from scripts.qm9_cold_scf_authority import RANGES
            k0 = sum(c * self._mf.get_k(mol, p0_np, omega=(w if w else None)) for w, c in RANGES)
        elif k0_mode == "pair_ri":
            # Integral-free: pair-atomic RI from two-centre tables (model/hybrid/pair_ri_exchange.py),
            # linear-scaling (smooth 16-bohr fit cutoff, multipole metric tails, no size limit).  operator()
            # contracts K_w = 0.222036 K_full + 0.777964 K_LR directly (one range-combined pass).  The returned
            # graph holds only the geometry plan: each force request streams a blocked backward pass.
            self._pair_ri = _pair_ri_reference(mol)
            self._positions = torch.as_tensor(mol.atom_coords(), device=device,
                                              dtype=torch.float64).requires_grad_(True)
            with torch.enable_grad(), _pair_ri_retain_scope(mol.natm):
                from model.functional_spec import current as _spec
                self._k_w = self._pair_ri.operator(self._positions, _spec().exchange_full, _spec().exchange_long_range)
            k0 = self._k_w.detach().double()
        elif k0_mode == "ri":
            # Density-fitted K0; erfc(SR) = full - erf(LR) because GPU DF accepts omega >= 0 only.
            self._df = gscf.RHF(mol).density_fit(auxbasis="def2-universal-jkfit")
            self._df.with_df.build()
            from model.functional_spec import current as _spec
            spec = _spec()
            k0 = spec.exchange_full * self._df.get_k(mol, p0_np)
            if spec.exchange_long_range:
                k0 = k0 + spec.exchange_long_range * self._df.get_k(mol, p0_np, omega=spec.omega)
        else:
            raise NotImplementedError("integral-free K0 is not implemented yet")
        self.v_k0 = -0.5 * _torch(k0, device)
        timing_sync(); timings["k0_ms"] = 1000 * (time.perf_counter() - tick)
        timings["k0_held_gib"] = torch.cuda.memory_allocated() / 2**30
        tick = time.perf_counter()
        self.semilocal = bool(semilocal)
        if self.semilocal:
            ks = dft.RKS(mol, xc="wb97xd")
            ks.grids.level = sl0_level
            ks.grids.build()
            self._ks = ks
            _, _, vsl0 = ks._numint.nr_rks(mol, ks.grids, "wb97xd", p0_np)
            self.v_sl0 = _torch(vsl0, device)
        else:
            self.v_sl0 = None          # no semilocal affine reference (full-integrand B97)
        timing_sync(); timings["sl0_ms"] = 1000 * (time.perf_counter() - tick)
        self.timings = timings
        # Sum only the references that exist; with K0 alone the constant aliases v_k0 (no dense copy).
        parts = [v for v in (self.v_k0, self.v_sl0, self.v_j0 if j_mode == "learned" else None) if v is not None]
        self.constant = parts[0] if len(parts) == 1 else sum(parts[1:], parts[0])

    def k0_force(self, density):
        """-d/dR [(P - P0/2):V_K0] at fixed AO-basis P, P0 (Ha/bohr)."""
        p = density.detach().cpu().numpy() if self.k0_mode != "pair_ri" else None
        if self.k0_mode == "exact":
            from scripts.qm9_gpu_reference_authority import reference_exchange_force
            return reference_exchange_force(self._cpu, p, self.p0_np)
        if self.k0_mode == "pair_ri":
            with torch.enable_grad():
                # GPU throughout (a CPU round trip of P costs seconds at 10k AOs)
                w = (density.detach().to(self._k_w) - 0.5 * self._p0.to(self._k_w))
                energy = -0.5 * (w * self._k_w).sum()
                # retain_graph: ground and excited (relaxed) densities may each request a force.
                force = -torch.autograd.grad(energy, self._positions, retain_graph=True)[0]
            return force.double().cpu().numpy()
        if not hasattr(self, "_ri_force"):
            from scripts.qm9_ri_k0_force import RIK0Force
            self._ri_force = RIK0Force(self.mol, self._df.with_df.auxmol, self.p0_np)
        return self._ri_force(p)   # fused DF gradient; 0.05-0.11 meV/A from the exact K0 bank

    def k0_operator_force(self, weight, host=True):
        """-d/dR [weight : V_K0(R)] with V_K0 = -K_w[P0]/2 (excited-state relaxed-density term); host=False: the
        device tensor (no read-back)."""
        if self.k0_mode != "pair_ri":
            raise NotImplementedError("operator-weight K0 force is implemented for pair_ri only")
        with torch.enable_grad():
            w = torch.as_tensor(weight, device=self._k_w.device, dtype=self._k_w.dtype)
            value = (w * (-0.5 * self._k_w)).sum()
            force = -torch.autograd.grad(value, self._positions, retain_graph=True)[0]
        if not host:
            return force
        return force.double().cpu().numpy()

    def semilocal_force(self, density, epsilon=1e-3):
        """-d/dR [E_sl[P0] + (P-P0):V_sl[P0]] at fixed AO-basis P, P0 (GPU XC gradients)."""
        from gpu4pyscf.grad.rks import get_exc_full_response
        p = density.detach().cpu().numpy()
        delta = p - self.p0_np

        def gradient(d):
            return np.asarray(get_exc_full_response(self._ks._numint, self.mol, self._ks.grids, "wb97xd", d)[0])
        # One-sided directional derivative: 2 gradient calls, O(eps) = 2e-6 Ha/bohr from the central form.
        base = gradient(self.p0_np)
        return -(base + (gradient(self.p0_np + epsilon * delta) - base) / epsilon)

    def coulomb(self, density):
        """Exact J[P] (comparison mode only: two-electron integrals every build)."""
        return _torch(self._mf.get_j(self.mol, density.detach().cpu().numpy()), self.device)


class GeometryContext:
    """One geometry: cached learned components + references -> Fock(P)."""

    def __init__(self, model, numbers, positions_ang, *, sl0_level=2, k0_mode="exact", j_mode="learned",
                 guess="p0", one_electron="local", keep_force_graph=False, charge=0, spin=None):
        """``charge``: total molecular charge.  P0 stays the neutral free-atom superposition, so tr(S dP) = -charge:
        the cell-J charge constraint and the ML-J electron count follow the actual system.  ``spin`` (2S, default
        the electron-count parity) only enters the PySCF molecule; open-shell SCFs run in
        scripts/qm9_cs_open_shell.py (the closed-shell solvers here use nelectron // 2)."""
        from pyscf import scf
        from model.integrals.one_electron import build_mol
        from scripts.qm9_cs_contract import BOHR_ANG
        self.device = model.device
        timings = {}
        tick = time.perf_counter()
        numbers = [int(z) for z in numbers]
        from scripts.qm9_b97_tiled import set_system_atoms
        set_system_atoms(len(numbers))           # work_scale's small-system rule (MLES_WORK_SCALE_SMALL_ATOMS)
        positions = np.asarray(positions_ang, dtype=np.float64) / BOHR_ANG
        # the device copy of the positions before any device work is queued: a pageable host-to-device copy waits for
        # the queue (6 ms at 38 atoms on the H200 behind the one-electron and K0 passes); MLES_EARLY_POSITIONS=0: later
        r_early = (torch.as_tensor(positions, device=self.device, dtype=torch.float64)
                   if os.environ.get("MLES_EARLY_POSITIONS", "1") != "0" else None)
        self.row = dict(numbers=numbers, positions_ang=np.asarray(positions_ang).tolist(), charge=int(charge))
        if spin is None:
            spin = (sum(numbers) - int(charge)) % 2
        self.mol = build_mol(tuple(numbers), positions, getattr(model, "basis", "def2-svpd"), charge=int(charge),
                             spin=int(spin))
        self.mol.max_memory = 4000
        cpu = scf.RHF(self.mol)
        owner = np.concatenate([[a] * (e - s) for a, (_, _, s, e) in enumerate(self.mol.aoslice_by_atom())])
        learned_j = _learned_j(model, j_mode)
        self.local = self.live_overlap = None
        if one_electron == "local":
            # Linear-scaling GPU references (scripts/qm9_local_one_electron.py): screened S, T and
            # h + V_J0 = T + V_NA, P0 from per-element blocks, block-sparse <grad mu|nu>.
            from scripts.qm9_local_one_electron import LocalOneElectron, free_atom_reference
            self.p0, sources = free_atom_reference(self.mol, device=self.device)
            self.local = LocalOneElectron(self.mol, sources=sources, device=self.device)
            mats = self.local.matrices(overlap_ip=True)
            self.overlap = mats["S"].to_dense()
            # learned J: V_J0 is part of h here and not of References.constant; the exact-J comparison
            # mode needs the bare h = T + V_nuc (long-ranged: dense CPU authority)
            kinetic = mats["T"].to_dense()
            self.h = (kinetic + mats["V"].to_dense() if learned_j
                      else _torch(cpu.get_hcore(self.mol), self.device))
            # Tr(P0 T) for energy_constant (P0 is atom-block diagonal: on-site kinetic blocks only)
            self._p0_kinetic = float((kinetic * self.p0).sum())
            del kinetic
            self.live_overlap = mats["live_overlap"]
            # K chart / cell J: the LocalOverlap itself once the boundary accepts it in the ip_s slot
            # (live S = ip_s.overlap_of_positions(positions, S)); until then its dense ip (GPU, O(N^2) memory)
            ip = (self.live_overlap if getattr(model, "accepts_local_overlap", False)
                  else self.live_overlap.dense_ip())
            del mats
        else:
            self.overlap = _torch(self.mol.intor_symmetric("int1e_ovlp"), self.device)
            self.h = _torch(cpu.get_hcore(self.mol), self.device)
            ip = self.mol.intor("int1e_ipovlp", comp=3)
            self.p0 = _torch(_free_atom_reference(self.mol, numbers), self.device)
        # The free-atom P0 is a superposition-of-atoms guess already in hand; MINAO costs ~60 ms.
        self.guess = (self.p0 if guess == "p0"           # never modified in place by the solvers
                      else _torch(cpu.get_init_guess(self.mol, key="minao"), self.device))
        timings["one_electron_ms"] = 1000 * (time.perf_counter() - tick)
        timings["one_electron_held_gib"] = torch.cuda.memory_allocated() / 2**30
        # The reference operators first: the K0 build (pair-RI, GiBs of transient tables for def2-TZVP metal
        # complexes) then runs before the learned geometry's caches and graph are resident.
        self.references = References(self.mol, self.p0, self.device, sl0_level=sl0_level,
                                     k0_mode=k0_mode, j_mode=j_mode if learned_j else "exact",
                                     semilocal=model.b97_mode == "remainder", local=self.local if learned_j else None)
        self.references._cpu = cpu
        if k0_mode == "pair_ri" and not keep_force_graph:
            # K0 is built; without a kept force graph no K0 force is expected (a later one rebuilds the tables): drop
            # device tables above MLES_PAIR_RI_RELEASE_GB (default 1; the TM def2-TZVP tables are GiBs per complex,
            # the organic ones stay)
            evaluator = self.references._pair_ri
            if evaluator.device_table_bytes() > float(os.environ.get("MLES_PAIR_RI_RELEASE_GB", "1")) * 2**30:
                evaluator.release_device_tables()
        self.metric, self.smooth = self.overlap, None          # SCF metric (enable_smooth_metric replaces it)
        r = r_early if r_early is not None else torch.as_tensor(positions, device=self.device, dtype=torch.float64)
        timing_sync(); tick = time.perf_counter()
        self.tiled = getattr(model, "b97_execution", None) is not None
        self.tape = None
        if keep_force_graph and _fused_force(model, j_mode):
            # Force graph: trunk, live tiled B97 grid, ML-J geometry and live THC K context are built once, with
            # the geometry graph kept; the SCF runs on detached views and forces() backpropagates this graph
            # instead of rebuilding it (the rebuild was ~30% of a mid-size force pass).
            live = r.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                live_shared = model.features(self.row, live)
                live_grid = model.b97_grid(self.row, live, live_shared)
                live_k = model.k_context(self.row, live, self.overlap, _torch(ip, self.device), owner, live_shared)
                j_geometry = (model.j.geometry(self.row, live, live_shared, prepared=live_grid)
                              if j_mode == "learned" and model.j is not None else None)
                # learned J grid: the cell J's own live points (None: the cell J reads the B97 points)
                live_j_grid = (model.j_tiled(self.row, live, live_shared)
                               if j_mode == "learned" and model.j_cell is not None
                               and getattr(model, "j_grid_master", None) is not None else None)
                s_grid = None
                # the force pass's AO caches built once, at the detached geometry, and shared with the SCF / TDA
                # (TiledB97Grid.shared_force_cache): the B97 grid with Hessians, the J grid with gradients
                scf_grid = live_grid.detached()
                b97_cache = scf_grid.shared_force_cache(hessian=True)
                scf_j_grid = j_cache = None
                if live_j_grid is not None:
                    scf_j_grid = live_j_grid.detached()
                    j_cache = scf_j_grid.shared_force_cache(hessian=False)
                if j_mode == "learned" and getattr(model.j_cell, "charge", None) == "ao":
                    # ao cell charges: S_grid = sum_g w_g phi phi^T once, live (forces) and detached (SCF)
                    from scripts.qm9_tiled_fock import TiledWeightedOverlap, _TiledSpec
                    cell_grid = live_grid if live_j_grid is None else live_j_grid
                    cell_cache = b97_cache if live_j_grid is None else j_cache
                    # MLES_SHARED_SGRID=0: S_grid from an uncached pass (AO values evaluated in FP32, as before the
                    # shared caches) instead of the shared cache's FP64-evaluated values (1e-9 relative in E)
                    if os.environ.get("MLES_SHARED_SGRID", "1") == "0":
                        cell_cache = None
                    s_grid = TiledWeightedOverlap.apply(cell_grid.coordinates, cell_grid.positions,
                                                        _TiledSpec(cell_grid, cache=cell_cache),
                                                        cell_grid.weights.double())
            self.tape = SimpleNamespace(positions=live, shared=live_shared, grid=live_grid, k=live_k,
                                        j_geometry=j_geometry, s_grid=s_grid, j_grid=live_j_grid,
                                        scf_grid=scf_grid if b97_cache is not None else None,
                                        scf_j_grid=scf_j_grid if j_cache is not None else None)
        with torch.no_grad():
            shared = model.features(self.row, r) if self.tape is None else _detached(self.tape.shared)
            if self.tiled:
                # Tiled B97 (scripts/qm9_b97_tiled.py): no [points, nao] AO tensors.  The same learned
                # points serve B97, ML-J and the Gaussian-cell J through tiled point densities; the
                # cell J selects its stored kernel or the linear range-split plan exactly as
                # CachedGaussianCellJ (MLES_CELL_J_LINEAR_MIN_POINTS), built once per geometry.
                from scripts.qm9_b97_tiled import TiledCachedCellJ, TiledCachedMLJ
                from scripts.qm9_tiled_fock import TiledCachedLocalJ, TiledFockEngine
                tape = self.tape
                if tape is not None and getattr(tape, "scf_grid", None) is not None:
                    self.b97_tiled = tape.scf_grid         # its AO cache built with the tape (shared_force_cache)
                else:
                    self.b97_tiled = (model.b97_tiled(self.row, r, shared, live=False) if tape is None
                                      else tape.grid.detached())
                    self.b97_tiled.enable_ao_cache()       # budget: MLES_TILED_AO_CACHE_GB (default 4)
                self.b97 = self.b97_tiled.energy_operator
                self.k = (model.k_context(self.row, r, self.overlap, _torch(ip, self.device), owner, shared)
                          if tape is None else tape.k.detached())
                learned_j = _learned_j(model, j_mode)
                if learned_j and model.j is not None and not hasattr(model.j, "inner"):      # GNN-free LocalJ
                    self.j = TiledCachedLocalJ(model, self.row, self.b97_tiled, self.p0)
                else:
                    geometry = None if tape is None or tape.j_geometry is None else (
                        None, tape.j_geometry[1], *_detached(tuple(tape.j_geometry[2:])))
                    self.j = TiledCachedMLJ(model, self.row, r, self.b97_tiled, self.p0, shared,
                                            geometry=geometry) if learned_j and model.j is not None else None
                self.j_tiled = None
                if learned_j and model.j_cell is not None and getattr(model, "j_grid_master", None) is not None:
                    # learned J grid: value-only passes, so its AO cache holds no gradients
                    if tape is not None and getattr(tape, "scf_j_grid", None) is not None:
                        self.j_tiled = tape.scf_j_grid
                    else:
                        self.j_tiled = (model.j_tiled(self.row, r, shared, live=False) if tape is None
                                        else tape.j_grid.detached())
                        self.j_tiled.enable_ao_cache(gradients=False)
                self.j_cell = TiledCachedCellJ(
                    model, self.b97_tiled if self.j_tiled is None else self.j_tiled, self.p0, self.overlap,
                    s_grid=None if tape is None or tape.s_grid is None else tape.s_grid.detach()) if (
                    learned_j and model.j_cell is not None) else None
                # One density pass + one operator pass per Fock build for B97 + J correction + cell J.
                self.fused = TiledFockEngine(self.b97_tiled, ml_j=self.j, cell_j=self.j_cell, reference=self.p0)
            else:
                _, _, (b97, _) = model.topology(self.row)
                params = {"grid.controller." + n: v for n, v in model.master.named_parameters()}
                with _reparametrize_module(b97, params):
                    prepared = b97.grid.prepare_density_batch(
                        r[None], detach_geometry=True, evaluate_ao=True,
                        precomputed_controller_features=shared[0])
                b97.grid.set_reference_center_densities(None, None)
                if model.b97_mode == "full":
                    self.b97 = ClosedShellB97(SimpleNamespace(b97_grid=b97.grid, b97_prepared=prepared))
                elif model.b97_mode == "remainder":
                    self.b97 = RemainderB97(b97.grid, prepared, self.p0)
                else:
                    raise NotImplementedError("core-localized B97 is not supported by the cached runtime")
                self.k = model.k_context(self.row, r, self.overlap, _torch(ip, self.device), owner, shared)
                self.j = CachedJ(model, self.row, r, prepared, self.p0, shared) if (
                    j_mode == "learned" and model.j is not None) else None
                self.j_cell = None
                if j_mode == "learned" and model.j is not None and model.j_cell is not None:
                    from scripts.qm9_gaussian_cell_j import CachedGaussianCellJ
                    self.j_cell = CachedGaussianCellJ(model.j_cell, model.j_cell.cells(
                        model, self.row, r, self.overlap, _torch(ip, self.device), owner, shared), self.p0)
        timing_sync(); timings["learned_geometry_ms"] = 1000 * (time.perf_counter() - tick)
        timings["learned_geometry_held_gib"] = torch.cuda.memory_allocated() / 2**30
        timings.update(self.references.timings)
        self.timings = timings
        self.fock_ms = []
        self.model, self.positions, self.ip, self.owner, self.cpu = model, r, ip, owner, cpu
        self.positions_np = positions                   # (host copy of r: dispersion without a device read)
        # excitation kernel with a longer THC pair range (built on first TDA use; see tda_pair_cutoff)
        self._k_tda, self._k_tda_args = None, None
        if tda_pair_cutoff(model) is not None:
            self._k_tda_args = (self.row, r, self.overlap, _torch(ip, self.device), owner, _detached(shared))
        self.j_mode = j_mode

    @torch.no_grad()
    def fock(self, density, *, create_graph=False):
        if create_graph:
            raise ValueError("value-only SCF executor")
        timing_sync(); tick = time.perf_counter()
        self._maybe_screen_pairs(density)
        graph = getattr(self, "_fock_graph", None)
        if graph is not None and graph.matches(self, density):
            fock = graph(self, density)
            self._overlap_host_work()
            timing_sync(); self.fock_ms.append(1000 * (time.perf_counter() - tick))
            return fock
        fock = self._fock_build(density, factor=not getattr(self, "_graph_scf", False))
        timing_sync(); self.fock_ms.append(1000 * (time.perf_counter() - tick))
        return fock

    def _maybe_screen_pairs(self, density):
        """Density-bounded THC pair screening of the ground-state exchange (qm9_k_thc_linear.pair_screen_settings,
        MLES_K_PAIR_SCREEN; off by default).  At the SCF's MLES_K_PAIR_SCREEN_AFTER-th Fock build (default 4) the
        per-pair exchange energies of the current deformation density decide which THC pairs the ground-state
        functional keeps for the rest of this geometry (SCF, CPHF orbital Hessian, ground force: one consistent
        functional); the TDA kernel keeps the full pair list (``k_full``, ``k_tda``).  The dropped pairs' energy sum is
        recorded (``k_pair_screen_dropped_ha``)."""
        state = self.__dict__.setdefault("_pair_screen_state", {"builds": 0})
        if state.get("done") or getattr(self, "k", None) is None:
            return
        from scripts.qm9_k_thc_linear import is_linear_context, pair_screen_index, pair_screen_settings
        settings = state.get("settings", "unset")
        if settings == "unset":
            settings = state["settings"] = (pair_screen_settings(self.mol.natm) if is_linear_context(self.k)
                                            else None)
        if settings is None:
            state["done"] = True
            return
        state["builds"] += 1
        if state["builds"] < int(os.environ.get("MLES_K_PAIR_SCREEN_AFTER", "4")):
            return
        state["done"] = True
        sym = 0.5 * (density + density.mT)
        index, energies = pair_screen_index(self.k, ((sym - self.p0) * 0.5).float(), self.positions, *settings)
        kept = torch.zeros_like(energies, dtype=torch.bool)
        kept[index] = True
        self.timings["k_pairs_total"] = int(energies.numel())
        self.timings["k_pairs_kept"] = int(index.numel())
        self.timings["k_pair_screen_dropped_ha"] = float(energies[~kept].sum())
        self.k_full = self.k
        self.k = self.k.pair_subset(index)
        self._k_pair_index = index
        self._fock_graph = None                 # (captured with the full pair list: recaptured by the builder)
        if getattr(self, "_k64", None) is not None:      # the precision ladder's FP64 K: rebuilt from the screened K
            self._k64 = None

    def _overlap_host_work(self):
        """MLES_HOST_OVERLAP (default 1): the geometry-only host work of the force (the dispersion energy and gradient,
        ctx_dispersion) done once, right after a replayed Fock build is queued, while the device runs it (the SCF
        waits for that build anyway); the force reads the same result later."""
        if getattr(self, "_host_work_done", False):
            return
        self._host_work_done = True
        if os.environ.get("MLES_HOST_OVERLAP", "1") != "0":
            ctx_dispersion(self)

    def _fock_build(self, density, *, factor=True):
        """One Fock build (the tiled fused path or the dense-grid branch); ``factor=False``: no low-rank THC factor (its
        host-synchronizing randomized factorization cannot be captured in a CUDA graph)."""
        density = 0.5 * (density + density.mT)
        delta = (density - self.p0) * 0.5
        _, v_k = self.k._single_operator_energy(delta.float(), operator=True,
                                                **(self._k_factor(delta) if factor else {}))
        del delta
        if getattr(self, "fused", None) is not None:          # tiled: B97 + J correction + cell J fused
            _, v_points = self.fused(density)
            # in place below: large-n FP64 temporaries.  contiguous(): an exact (CuPy, column-major) K0 reference makes
            # the sum column-major, and the symmetrization below would then read its own output (no copy otherwise)
            fock = (self.h + self.references.constant).contiguous()
            fock.add_(v_points)
            del v_points
            fock.add_(v_k)
            del v_k
            if getattr(self, "j", None) is None and getattr(self, "j_cell", None) is None:
                # no learned J (comparison mode, or a TM model before its J stage): exact J, as the dense branch
                fock.add_(self.references.coulomb(density).to(fock))
            return fock.add_(fock.mT.contiguous()).mul_(0.5)
        _, v_b97 = self.b97(density)
        fock = self.h + self.references.constant + v_b97.to(self.h) + v_k.to(self.h)
        if self.j is not None:
            fock = fock + self.j(density)[1].to(self.h)
            if self.j_cell is not None:
                fock = fock + self.j_cell(density)[1].to(self.h)
        else:
            fock = fock + self.references.coulomb(density)
        return 0.5 * (fock + fock.mT)

    def _scf_fock_builder(self):
        """The SCF's Fock builder: ``fock``, through a CUDA graph of the build from the second build on
        (MLES_SCF_FOCK_GRAPH: auto = data-centre GPUs (default), 1, 0 = eager builds).  The builds of one geometry have the same shapes and no
        host synchronization (the low-rank THC factor is not used in graph mode), so the graph replays the same
        kernels on a copied input: the CPU launch cost of ~1-2k kernels per build is paid twice (first eager build,
        capture) instead of once per build.  Tiled runtime only; the graph and its memory pool live for this SCF."""
        from scripts.cuda_graph_replay import launch_bound_default
        if (not launch_bound_default("MLES_SCF_FOCK_GRAPH", self.device) or getattr(self, "fused", None) is None
                or not self.device.type == "cuda" or getattr(self, "j", None) is None
                and getattr(self, "j_cell", None) is None):
            return self.fock
        state = {"builds": 0}
        # every build of this SCF takes the captured path (no low-rank THC factor), the first one eagerly: the lazily
        # built tables of the path are then formed outside the capture
        self._graph_scf = True

        def builder(density):
            state["builds"] += 1
            graph = getattr(self, "_fock_graph", None)
            if graph is None and state["builds"] >= 2 and not state.get("failed"):
                try:
                    self._fock_graph = _FockGraph(self, density)
                except Exception as error:      # noqa: BLE001  (capture unsupported here: eager builds)
                    self._fock_graph = None
                    state["failed"] = True
                    self.timings["scf_fock_graph_error"] = f"{type(error).__name__}: {str(error)[:200]}"
            return self.fock(density)
        return builder

    def _drop_fock_graph(self):
        self._graph_scf = False
        graph = getattr(self, "_fock_graph", None)
        if graph is not None:
            self.timings["scf_fock_graph_replays"] = self.timings.get("scf_fock_graph_replays", 0) + graph.replays
        self._fock_graph = None

    def _k_factor(self, delta):
        """{"factor": (W, lam)} of the SCF deformation density delta = (P - P0)/2 for the low-rank THC build
        (scripts/qm9_k_thc_linear.lowrank_k), else {}.  rank(delta) <= rank(P) + rank(P0) <= 2 nocc + rank(P0) (the
        damped iterations mix two projectors); used only below 0.6 of the THC chart width."""
        from scripts.qm9_k_thc_linear import lowrank_k, lowrank_symmetric
        k = getattr(self, "k", None)
        if k is None or not hasattr(k, "_single_operator_energy") or not lowrank_k(k):
            return {}
        if getattr(self, "_k_rank_bound", None) is None:
            rank0 = 0                                   # P0 is atom-block diagonal: the sum of its element block ranks
            for atom, (_, _, a0, a1) in enumerate(self.mol.aoslice_by_atom()):
                symbol = self.mol.atom_symbol(atom)
                if symbol not in _P0_RANK:
                    block = self.p0[a0:a1, a0:a1].double()
                    _P0_RANK[symbol] = int((torch.linalg.eigvalsh(block) > 1e-9 * float(block.abs().max())).sum())
                rank0 += _P0_RANK[symbol]
            self._k_rank_bound = 2 * (self.mol.nelectron // 2) + rank0
        if self._k_rank_bound > 0.6 * k.topology.L6:
            return {}
        factor = lowrank_symmetric(delta.double(), self._k_rank_bound)
        self.timings["k_lowrank_builds"] = self.timings.get("k_lowrank_builds", 0) + (factor is not None)
        return {} if factor is None else {"factor": factor}

    @property
    def k_tda(self):
        """THC context of the TDA exchange kernel: ``self.k`` unless a longer excitation pair range is set (the full pair
        list when the ground-state exchange is pair-screened, _maybe_screen_pairs)."""
        if self._k_tda_args is None:
            base = getattr(self, "k_full", None) or self.k
            if base is None:
                return base
            # MLES_K_FAR_FIELD_TDA: the excitation kernel's own far-field rule (scripts/qm9_k_thc_farfield.py)
            cached = getattr(self, "_k_tda_far", None)
            if cached is None or cached[0] is not base:
                from scripts.qm9_k_thc_linear import tda_far_field_context
                with torch.no_grad():
                    cached = (base, tda_far_field_context(base, self.positions, self.model.config))
                self._k_tda_far = cached
            return cached[1]
        if self._k_tda is None:
            with torch.no_grad():
                self._k_tda = k_context_range(self.model, tda_pair_cutoff(self.model), *self._k_tda_args,
                                              base=getattr(self, "k", None))
        return self._k_tda

    def release_scf_caches(self):
        """Drop the fixed-geometry SCF caches (tile AO cache, fused engine, cached J tapes, SCF THC context).

        The force pass builds its own live graph; TDA and excited-state forces need these caches, so release
        them only for a ground-state run (large systems: the caches are several GiB)."""
        for name in ("fused", "j", "j_cell", "k", "k_full", "b97", "b97_tiled", "j_tiled", "_k64", "_fused64", "_k_tda",
                     "_readout64", "_k_tda_far"):
            if hasattr(self, name):
                setattr(self, name, None)
        # MLES_RELEASE_EMPTY_CACHE: return the freed blocks to the driver (1), or leave them in the caching allocator
        # for the force pass's own temporaries (0: no cudaFree synchronizations, ~14 ms per M1 S1 frame on the
        # data-centre nodes; peak allocated memory unchanged, reserved higher); auto (default) = 0 on data-centre GPUs
        mode = os.environ.get("MLES_RELEASE_EMPTY_CACHE", "auto")
        if mode == "1" or (mode == "auto" and not _datacentre(self.device)):
            torch.cuda.empty_cache()

    def fock_precise(self, density):
        """Fock build with FP64 THC K and FP64 tiled B97 (no AO cache): the end phase of large-system SCFs, where
        FP32 operator noise amplified by the near-redundant diffuse subspace exceeds the residual tolerance."""
        from scripts.qm9_k_thc_linear import k_context_to
        from scripts.qm9_tiled_fock import TiledFockEngine
        if getattr(self, "_k64", None) is None:
            self._k64 = k_context_to(self.k, torch.float64)
            # MLES_PRECISE_PARTS: "k,b97" (default) or "k" (FP64 K, cached FP32 B97 + J point pass)
            precise_b97 = "b97" in os.environ.get("MLES_PRECISE_PARTS", "k,b97")
            self._fused64 = (TiledFockEngine(self.b97_tiled, ml_j=self.j, cell_j=self.j_cell, reference=self.p0,
                                             gemm_dtype=None, use_cache=False) if precise_b97 else self.fused)
        torch.cuda.synchronize(); tick = time.perf_counter()
        density = 0.5 * (density + density.mT)
        _, v_k = self._k64._single_operator_energy(((density - self.p0) * 0.5).double(), operator=True)
        _, v_points = self._fused64(density)
        fock = (self.h + self.references.constant).contiguous()      # (column-major K0 reference: see fock())
        fock.add_(v_points)
        fock.add_(v_k)
        if getattr(self, "j", None) is None and getattr(self, "j_cell", None) is None:
            fock.add_(self.references.coulomb(density).to(fock))           # exact J (no learned J), as fock()
        fock = fock.add_(fock.mT.contiguous()).mul_(0.5)
        torch.cuda.synchronize(); self.fock_ms.append(1000 * (time.perf_counter() - tick))
        self.timings["precise_fock_builds"] = self.timings.get("precise_fock_builds", 0) + 1
        return fock

    def precise_point_energy(self, density):
        """E_B97 + E_J (learned J correction, Gaussian-cell J) of the AO density with FP64 AO values and FP64 GEMMs
        (no tile AO cache): the energy readout of the reported energies (energy_readout_mode).  None without the tiled
        SCF caches (released, or a dense-grid context)."""
        from scripts.qm9_tiled_fock import TiledFockEngine
        if getattr(self, "b97_tiled", None) is None or getattr(self, "fused", None) is None:
            return None
        engine = getattr(self, "_readout64", None)
        if engine is None:
            # its own FP64 engine (not the SCF precision ladder's: that one keeps the cell J reference rows of P0 in
            # the grid's FP32 GEMMs, whose cached / uncached rounding differs by ~1e-5 Ha at 192 water atoms)
            engine = TiledFockEngine(self.b97_tiled, ml_j=self.j, cell_j=self.j_cell, reference=self.p0,
                                     gemm_dtype=None, use_cache=False, reference_fp64=True)
            self._readout64 = engine
        timing_sync(); tick = time.perf_counter()
        value = float(engine.energy(0.5 * (density + density.mT)))
        timing_sync()
        self.timings["energy_readout_ms"] = self.timings.get("energy_readout_ms", 0.0) + 1000 * (time.perf_counter()
                                                                                                 - tick)
        return value

    def enable_smooth_metric(self, tau=None):
        """Smooth near-null treatment (scripts/smooth_metric.py) instead of the hard canonical cutoff: the SCF metric
        becomes S~ = f(S) (full dimension) and the penalty lambda(S) joins the one-electron operator h (Fock, energy,
        TDA and the relaxed density of the forces see it); forces map the Pulay term back with SmoothMetric.pulay.
        Built once per geometry and tau (a new tau replaces the penalty)."""
        if self.smooth is None or (tau is not None and float(tau) != self.smooth.tau):
            from scripts.smooth_metric import SmoothMetric
            eigensystem = None
            if self.smooth is not None:
                self.h = self.h_bare
                eigensystem = (self.smooth.s, self.smooth.u)       # the same overlap: no second eigh for a new tau
            self.smooth = SmoothMetric(self.overlap, tau=tau, eigensystem=eigensystem)
            self.h_bare = self.h
            self.h = (self.h + self.smooth.penalty.to(self.h)).contiguous()
            self.metric = self.smooth.metric.to(self.overlap)
            self.timings["smooth_tau"] = self.smooth.tau
            self.timings["smooth_softened"] = self.smooth.softened
            self.timings["smooth_smin"] = self.smooth.smin
        return self.smooth

    def disable_smooth_metric(self):
        """Back to the true overlap as the SCF metric and the bare one-electron operator (a hard-cutoff or full-basis
        SCF on a context that ran a smooth one)."""
        if self.smooth is not None:
            self.h = self.h_bare
            self.metric = self.overlap
            self.smooth = None
            for key in ("smooth_tau", "smooth_softened", "smooth_smin"):
                self.timings.pop(key, None)

    def _smooth_scf(self, guess, tolerance, maximum_iterations, precise, tick):
        from scripts.qm9_cs_dense_scf import DenseRestrictedSCF, SCFNotConverged, SCFStall
        ladder = (self.fock_precise if precise == "auto" and getattr(self, "fused", None) is not None
                  and hasattr(self.k, "to_dtype") else None)
        key = tuple(int(z) for z in self.mol.atom_charges())
        taus = _SMOOTH_TAUS.get(key) or smooth_tau_ladder()
        original = self.guess if guess is None else guess
        start, index, fresh_retry = original, 0, False
        while index < len(taus):
            tau = taus[index]
            last = index == len(taus) - 1
            self.enable_smooth_metric(tau)
            dense = DenseRestrictedSCF(self.metric, self.mol.nelectron // 2, tolerance=tolerance,
                                       maximum_iterations=maximum_iterations, lindep_threshold=None,
                                       precise_builder=ladder if last else None, stall="precise" if last else "raise",
                                       precise_switch_below=precise_switch_below(self.mol.natm),
                                       **warm_start_options(guess))
            self.timings["lindep_removed"] = 0
            self.timings["lindep_threshold"] = "smooth"
            try:
                try:
                    state = dense.converge(start, self._scf_fock_builder())
                finally:
                    self._drop_fock_graph()
                    self.timings.update(dense.fallback_info or {})
                    if dense.adiis_iterations:
                        self.timings["scf_adiis_iterations"] = dense.adiis_iterations
            except SCFStall as stall:
                self.timings["smooth_restarts"] = self.timings.get("smooth_restarts", 0) + 1
                start = stall.density
                index += 1
                continue
            except SCFNotConverged:
                # An SCF that stops improving far above the FP32 floor (3-hydroxyflavone in 168 waters, 532 atoms:
                # residual 9e-3 at tau 1e-4; at tau 1e-3 from P0 it converges in 9 Fock builds) moves on to the next
                # tau, started again from the original guess; the last tau, if it was started from a plateau density,
                # is started again from the original guess once.  An SCF that fails from there too fails as before.
                self.timings["smooth_fresh_restarts"] = self.timings.get("smooth_fresh_restarts", 0) + 1
                if not last:
                    start, index = original, index + 1
                    continue
                if fresh_retry or start is original:
                    raise
                fresh_retry, start = True, original
                continue
            _SMOOTH_TAUS[key] = taus[index:]
            break
        self.timings["near_null_virtual_weight"] = smooth_near_null_weights(self.smooth, state,
                                                                            self.mol.nelectron // 2)
        timing_sync()
        self.timings["scf_ms"] = 1000 * (time.perf_counter() - tick)
        self.timings["fock_builds"] = len(self.fock_ms)
        self.timings["fock_median_ms"] = float(np.median(self.fock_ms))
        return state

    def scf(self, *, guess=None, tolerance=5e-7, maximum_iterations=100, solver="cdiis", lindep_threshold=None,
            precise="auto"):
        """solver: "cdiis" (accepted state machine, model SCFSolver) or "dense"
        (scripts/qm9_cs_dense_scf.py: the same state machine with a cached Cholesky frame,
        orthonormal-frame DIIS and FP32 eigh + FP64 refinement above 3000 AOs)."""
        self.fock_ms.clear()
        for key in [k for k in self.timings if k.startswith(("scf_fallback", "scf_adiis"))]:
            del self.timings[key]                    # telemetry of this SCF only
        timing_sync(); tick = time.perf_counter()
        thresholds = [lindep_threshold]
        if lindep_threshold == "auto":
            thresholds = auto_lindep_thresholds(self.mol.natm)
        # MLES_LINDEP_MODE=smooth: from MLES_SMOOTH_MIN_ATOMS atoms on (default AUTO_LINDEP_MIN_ATOMS = where "auto"
        # would cut) use the smooth metric instead (no dimension changes along a trajectory); smaller systems keep
        # the full basis as before.  MLES_SMOOTH_MIN_ATOMS=0: the smooth metric at every size (no 30-atom switch).
        smooth = (lindep_threshold == "auto" and lindep_mode() == "smooth"
                  and (self.smooth is not None or self.mol.natm >= smooth_min_atoms()))
        if smooth and solver == "dense":
            return self._smooth_scf(guess, tolerance, maximum_iterations, precise, tick)
        if smooth:
            self.enable_smooth_metric()
            thresholds = [None]
        if solver == "dense":
            from scripts.qm9_cs_dense_scf import DenseRestrictedSCF, SCFStall
            ladder = (self.fock_precise if precise == "auto" and getattr(self, "fused", None) is not None
                      and hasattr(self.k, "to_dtype") else None)
            start = self.guess if guess is None else guess
            index = 0
            while index < len(thresholds):
                threshold = thresholds[index]
                index += 1
                last = index == len(thresholds)
                # Earlier thresholds give up at an FP32 plateau (stall="raise") and the next, larger one restarts from
                # the last density; the last threshold keeps the FP64 precision ladder.
                dense = DenseRestrictedSCF(self.metric, self.mol.nelectron // 2, tolerance=tolerance,
                                           maximum_iterations=maximum_iterations, lindep_threshold=threshold,
                                           precise_builder=ladder if last else None,
                                           stall="precise" if last else "raise",
                                           precise_switch_below=precise_switch_below(self.mol.natm),
                                           **warm_start_options(guess))
                self.timings["lindep_removed"] = getattr(dense.frame, "removed", 0)
                self.timings["lindep_threshold"] = "smooth" if self.smooth is not None else threshold
                try:
                    try:
                        state = dense.converge(start, self._scf_fock_builder())
                    finally:
                        self._drop_fock_graph()
                        self.timings.update(dense.fallback_info or {})
                        if dense.adiis_iterations:
                            self.timings["scf_adiis_iterations"] = dense.adiis_iterations
                except SCFStall as stall:
                    self.timings["lindep_restarts"] = self.timings.get("lindep_restarts", 0) + 1
                    start = stall.density
                    continue
                # "auto", full basis (below AUTO_LINDEP_MIN_ATOMS): a low virtual living in the near-null overlap
                # subspace is a learned-operator artefact amplified by 1/s, not a state (QUEST anthracene: model LUMO
                # -4.6 eV vs teacher -0.3 eV).  Then converge again with the large-system thresholds.
                if lindep_threshold == "auto" and threshold is None and last and self.smooth is None:
                    flagged, weights = spurious_low_virtuals(self.overlap, state, self.mol.nelectron // 2)
                    self.timings["near_null_virtual_weight"] = weights
                    if flagged:
                        self.timings["spurious_virtual_restart"] = flagged
                        start = state.density
                        if lindep_mode() == "smooth":
                            # the large-system smooth path: the sticky MLES_SMOOTH_TAUS ladder with the stall
                            # fallback (a bare enable_smooth_metric() took MLES_SMOOTH_TAU = 1e-4 with no escape)
                            return self._smooth_scf(start, tolerance, maximum_iterations, precise, tick)
                        else:
                            thresholds.extend([AUTO_LINDEP_THRESHOLD, AUTO_LINDEP_FALLBACK])
                        continue
                break
            timing_sync()
            self.timings["scf_ms"] = 1000 * (time.perf_counter() - tick)
            self.timings["fock_builds"] = len(self.fock_ms)
            self.timings["fock_median_ms"] = float(np.median(self.fock_ms))
            return state
        from model.hybrid.restricted_force_state import converge_restricted_force_state
        from model.pbe_operator.scf_solver import SCFSolver, SCFSolverConfig
        solver = SCFSolver(SCFSolverConfig(
            nocc=self.mol.nelectron // 2, damping=0.5, diis_start_iteration=2, diis_history=8,
            diis_regularization=1e-12, residual_tolerance_ha=tolerance, maximum_iterations=maximum_iterations))
        state = converge_restricted_force_state(solver, self.guess if guess is None else guess, self.metric,
                                                self.fock)
        torch.cuda.synchronize()
        self.timings["scf_ms"] = 1000 * (time.perf_counter() - tick)
        self.timings["fock_builds"] = len(self.fock_ms)
        self.timings["fock_median_ms"] = float(np.median(self.fock_ms))
        return state


class _FockGraph:
    """CUDA graph of one GeometryContext Fock build (GeometryContext._scf_fock_builder): a static input density, the
    captured build (no low-rank THC factor) and its output, valid while the context's operands (h, the reference
    constant, the THC and tiled engines) are the tensors it was captured with."""

    def __init__(self, ctx, density):
        self.key = self._key(ctx, density)
        self.operands = (ctx.h, ctx.references.constant)          # held: the graph reads their memory
        self.static = density.detach().clone()
        self.graph = torch.cuda.CUDAGraph()
        from scripts.cuda_graph_replay import graph_capture
        with graph_capture(self.graph):          # (synchronizes first; no allocator cache flush)
            self.out = ctx._fock_build(self.static, factor=False)
        self.replays = 0

    @staticmethod
    def _key(ctx, density):
        return (id(ctx.h), id(ctx.references.constant), id(ctx.k), id(getattr(ctx, "fused", None)),
                tuple(density.shape), density.dtype)

    def matches(self, ctx, density):
        return self._key(ctx, density) == self.key

    def __call__(self, ctx, density):
        self.static.copy_(density)
        self.graph.replay()
        self.replays += 1
        return self.out.clone()


_SMOOTH_TAUS = {}     # composition -> remaining tau ladder: an MD run keeps the tau its first geometry needed
_P0_RANK = {}         # element -> rank of its free-atom P0 block (low-rank THC bound)


def force_graph_max_atoms(device=None):
    """Largest system (atoms) whose context keeps its geometry graph for the force (keep_force_graph; above it the
    force rebuilds the live trunk, grids and THC context: 43 s at 768 water atoms on an H200, two thirds of it the
    Richardson duals and the tiled grids again).  MLES_FORCE_GRAPH_MAX_ATOMS: a number, or "auto" (default) = 600 on
    GPUs below 64 GiB (the former default: memory-bound on 32 GB), 1000 on larger ones."""
    value = os.environ.get("MLES_FORCE_GRAPH_MAX_ATOMS", "auto")
    if value != "auto":
        return int(value)
    if not torch.cuda.is_available():
        return 600
    total = torch.cuda.get_device_properties(torch.device("cuda") if device is None else device).total_memory
    return 1000 if total >= 64 * 2**30 else 600


def _datacentre(device):
    from scripts.cuda_graph_replay import datacentre_gpu
    return datacentre_gpu(device)


def warm_start_options(guess):
    """DenseRestrictedSCF options of an SCF started from a supplied density (the previous MD step's): with
    MLES_SCF_WARM_DIIS=1, DIIS from the first iteration without damping (the two damped mixing steps of the default
    exist for the free-atom start).  Same fixed point and tolerance; no effect on a cold start."""
    if guess is None or os.environ.get("MLES_SCF_WARM_DIIS", "0") != "1":
        return {}
    return dict(diis_start=0, damping=0.0)


def smooth_min_atoms():
    """MLES_SMOOTH_MIN_ATOMS: the smooth metric from this many atoms on (default AUTO_LINDEP_MIN_ATOMS = 30, the size
    where "auto" cuts; 0 = every size, no switch)."""
    return int(os.environ.get("MLES_SMOOTH_MIN_ATOMS", str(AUTO_LINDEP_MIN_ATOMS)))


def smooth_near_null_weights(smooth, state, nocc, count=4):
    """Weights of the lowest ``count`` virtuals of a smooth-metric state on the overlap directions below
    SPURIOUS_NEAR_NULL, in the S~-orthonormal frame (S and S~ = f(S) share eigenvectors: x_u = sqrt(f_u) u^T c)
    (diagnostic only: the smooth path has no spurious-virtual restart)."""
    near = smooth.s < SPURIOUS_NEAR_NULL
    if not bool(near.any()):
        return []
    c = state.coefficients[:, nocc:nocc + count].double().to(smooth.u)
    x = smooth.f.sqrt()[:, None] * (smooth.u.mT @ c)
    return [float(w) for w in x[near].square().sum(0)]


def smooth_tau_ladder():
    """MLES_SMOOTH_TAUS: comma-separated tau ladder of the smooth metric (default 1e-4,1e-3): the next tau is tried
    only when the SCF stalls at the FP32 floor, and the tau that converged stays for the composition (sticky), so a
    trajectory never switches back and forth."""
    return [float(v) for v in os.environ.get("MLES_SMOOTH_TAUS", "1e-4,1e-3").split(",") if v.strip()]


def lindep_mode():
    """MLES_LINDEP_MODE: "smooth" (default from 14 Oct 2026: scripts/smooth_metric.py, constant dimension, smooth
    energy and exact forces) or "hard" (the canonical-orthogonalization cutoff used for every result before then;
    the test suite's common/env.sh pins it so the existing expected files reproduce).  Only systems where "auto"
    cuts (>= AUTO_LINDEP_MIN_ATOMS atoms, or a flagged spurious virtual) are affected."""
    return os.environ.get("MLES_LINDEP_MODE", "smooth").strip().lower()


def energy_readout_mode():
    """MLES_ENERGY_READOUT: precision of the grid terms (B97, learned J, Gaussian-cell J) in the reported ground /
    state energies.  "fp64" (default): re-evaluated once per frame at the converged density with FP64 AO values and
    GEMMs (GeometryContext.precise_point_energy); the force is unchanged.  "runtime": the force pass's FP32-GEMM value
    (TM family pin, scripts/runtime_model.py).  The FP32 readout carries a geometry-random 1e-7 relative error of the
    ~400 Ha B97 term (290-atom alkane at a fixed density: fit residual 3.2e-5 Ha FP32 vs 7.9e-9 FP64; cell J 1.5e-5 vs
    2.4e-7), which buries the line slope of finite-difference checks and the energy drift of NVE runs."""
    mode = os.environ.get("MLES_ENERGY_READOUT", "fp64").strip().lower()
    if mode not in ("fp64", "runtime"):
        raise ValueError(f"MLES_ENERGY_READOUT={mode!r}: fp64 or runtime")
    return mode


def ground_energy_readout(ctx, density, mode=None, parts=False):
    """The reported ground-state energy (Ha) of the closed-shell context at the AO density (the converged one), as
    the force Lagrangian reports it: h:P + ref:(P - P0/2) + E_B97+J[P] + E_K[P] + energy_constant, the grid terms in
    the ``mode`` precision (default energy_readout_mode(); "runtime" = the SCF engine's cached FP32-GEMM pass).  For
    energy-only callers (line scans, energy checks): no force pass.  ``parts``: (total, dict of the terms)."""
    from scripts.qm9_k_thc_linear import k_context_dtype
    mode = energy_readout_mode() if mode is None else mode
    p = 0.5 * (density + density.mT).to(ctx.h)
    with torch.no_grad():
        one = float((ctx.h.double() * p.double()).sum())
        ref = float((ctx.references.constant.double() * (p.double() - 0.5 * ctx.p0.double())).sum())
        points = ctx.precise_point_energy(p) if mode == "fp64" else None
        if points is None:
            points = float(ctx.fused.energy(p))
        kdt = k_context_dtype(ctx.k)
        k = 2.0 * float(ctx.k._single_operator_energy(((p - ctx.p0) * 0.5).to(kdt), operator=False)[0])
    constant = energy_constant(ctx)
    total = one + ref + points + k + constant
    if parts:
        return total, dict(one_electron=one, reference=ref, points=points, k=k, constant=constant)
    return total


class bare_one_electron:
    """Context manager: the context's bare one-electron operator (without the smooth metric's penalty lambda(S))
    while it is active, e.g. to evaluate the model functional at a teacher density (fixed-density errors), where
    the penalty is a property of the SCF frame, not of the functional."""

    def __init__(self, ctx):
        self.ctx = ctx

    def __enter__(self):
        self.saved = None
        if getattr(self.ctx, "smooth", None) is not None:
            self.saved = self.ctx.h
            self.ctx.h = self.ctx.h_bare
        return self.ctx

    def __exit__(self, *exc):
        if self.saved is not None:
            self.ctx.h = self.saved
        return False


def lindep_telemetry(ctx):
    """The near-null treatment of the context's last closed-shell SCF (for evaluation rows)."""
    keys = ("lindep_threshold", "lindep_removed", "lindep_restarts", "smooth_tau", "smooth_softened", "smooth_smin",
            "smooth_restarts", "smooth_fresh_restarts", "spurious_virtual_restart")
    out = {k: ctx.timings[k] for k in keys if k in ctx.timings}
    out.update({k: v for k, v in ctx.timings.items() if k.startswith(("scf_fallback", "scf_adiis"))})   # fallback, ADIIS
    return out


AUTO_LINDEP_MIN_ATOMS = 30          # QM9 molecules have at most 29 atoms
AUTO_LINDEP_THRESHOLD = 1e-4


AUTO_LINDEP_FALLBACK = 1e-3
SPURIOUS_NEAR_NULL = 1e-4       # overlap eigenvalues spanning the near-null subspace (= AUTO_LINDEP_THRESHOLD)
SPURIOUS_WEIGHT = 0.5           # a low virtual with more than this weight there is an artefact


def energy_constant(ctx):
    """Geometry-only part of the total energy (Ha) added to h:P + ref:(P - P0/2) + E_learned(P): CHG dispersion,
    E_nn and, with the local one-electron references (h = T + V_NA, V_NA = V_nuc + J[P0]), -(P0|P0)/2 from
    E_nn + tr(P V_nuc) + (P|P)/2 = tr(P V_NA) - (P0|P0)/2 + (Delta|Delta)/2 + E_nn.  Without them h = T + V_nuc and
    the J0 term (P - P0/2):J[P0] sits in ref, so only E_nn remains.  A value stored as ctx._energy_constant (the split
    force before it releases h, qm9_cs_excited_force) is returned as it is."""
    stored = getattr(ctx, "_energy_constant", None)
    if stored is not None:
        return stored
    local = getattr(ctx.references, "local", None)
    if (local is not None and getattr(ctx, "_p0_kinetic", None) is not None
            and os.environ.get("MLES_ENERGY_CONSTANT_LOCAL", "1") != "0"):
        # E_nn - Tr(P0 V_NA)/2 + Tr(P0 V_nuc)/2 on the GPU: the local screened pair term is E_nn + Tr(P0 V_nuc)/2
        # (validated to 1e-9 Ha against the dense integrals) and Tr(P0 V_NA) = Tr(P0 h) - Tr(P0 T); the dense CPU
        # T and V_nuc integrals of the reference form below take seconds at def2-TZVP sizes (MLES_ENERGY_CONSTANT_LOCAL=0)
        pair, _ = local.pair_term()
        h_bare = getattr(ctx, "h_bare", ctx.h)                                    # (without a smooth-metric penalty)
        constant = pair - 0.5 * (float((ctx.p0.double() * h_bare.double()).sum()) - ctx._p0_kinetic)
    elif local is not None:
        constant = float(ctx.mol.energy_nuc())
        t, v_nuc = ctx.mol.intor_symmetric("int1e_kin"), ctx.mol.intor_symmetric("int1e_nuc")
        v_na = getattr(ctx, "h_bare", ctx.h).double().cpu().numpy() - t      # (without a smooth-metric penalty)
        constant -= 0.5 * float(np.vdot(ctx.p0.double().cpu().numpy(), v_na - v_nuc))
    else:
        constant = float(ctx.mol.energy_nuc())
    constant += float(ctx_dispersion(ctx).energy_ha)
    return constant


def ctx_dispersion(ctx):
    """The functional's dispersion (energy and gradient) of the context's geometry, computed once per context (the
    energy constant and the force read the same result; positions from the context's host copy, no device read)."""
    from model.hybrid.d3bj_dispersion import dispersion
    cached = getattr(ctx, "_dispersion", None)
    if cached is None:
        positions = getattr(ctx, "positions_np", None)
        if positions is None:
            positions = ctx.positions.cpu().numpy()
        cached = dispersion(ctx.mol.atom_charges(), positions)
        try:
            ctx._dispersion = cached
        except AttributeError:
            pass
    return cached


def spurious_low_virtuals(overlap, state, nocc, count=4):
    """(flagged, weights): the lowest ``count`` virtuals of a converged state and their weight on the near-null overlap
    subspace (eigenvectors with s < SPURIOUS_NEAR_NULL), in the orthonormal S^1/2 frame; flagged = indices above
    SPURIOUS_WEIGHT.  A genuine low virtual has little weight on these high-kinetic-energy combinations of diffuse
    functions; one dominated by them is a learned-operator error amplified by 1/s."""
    import torch
    s, u = torch.linalg.eigh(overlap.double())
    near = s < SPURIOUS_NEAR_NULL
    if not bool(near.any()):
        return [], []
    c = state.coefficients[:, nocc:nocc + count].double()
    x = (u.mT @ overlap.double() @ c) / s.clamp_min(1e-300).sqrt()[:, None]     # columns: S^1/2 c, unit norm
    weights = x[near].square().sum(0)
    return [int(i) for i in torch.nonzero(weights > SPURIOUS_WEIGHT).flatten()], [float(w) for w in weights]


def auto_lindep_threshold(natm):
    """Canonical-orthogonalization threshold of the linear runtime: None (full basis, as trained and as the
    references) below AUTO_LINDEP_MIN_ATOMS atoms, AUTO_LINDEP_THRESHOLD from there on (MLES_AUTO_LINDEP_THRESHOLD
    overrides it: a per-model setting, scripts/runtime_model.py)."""
    if int(natm) < AUTO_LINDEP_MIN_ATOMS:
        return None
    value = os.environ.get("MLES_AUTO_LINDEP_THRESHOLD")
    return float(value) if value else AUTO_LINDEP_THRESHOLD


PRECISE_SWITCH_LARGE_ATOMS = 150


def precise_switch_below(natm):
    """Residual below which an SCF plateau counts as the FP32 operator floor (FP64 precision ladder, or the lindep
    restart): 5e-5, and 2e-4 from PRECISE_SWITCH_LARGE_ATOMS atoms on, where the FP32 floor itself can sit above 5e-5
    (W64 cluster 001207 plateaued at 6.5-7e-5 and never reached the ladder).  MLES_PRECISE_SWITCH_BELOW overrides."""
    value = os.environ.get("MLES_PRECISE_SWITCH_BELOW")
    if value:
        return float(value)
    return 2e-4 if int(natm) >= PRECISE_SWITCH_LARGE_ATOMS else 5e-5


def auto_lindep_thresholds(natm):
    """The "auto" sequence: [None] below AUTO_LINDEP_MIN_ATOMS; otherwise [1e-4, 1e-3]: the SCF restarts at 1e-3
    from its last density when the 1e-4 frame plateaus at the FP32 operator floor (192-atom water clusters:
    32 directions in [1e-4, 1e-3) amplify the FP32 ML-J / cell-J noise above the residual tolerance)."""
    first = auto_lindep_threshold(natm)
    return [first] if first is None or first >= AUTO_LINDEP_FALLBACK else [first, AUTO_LINDEP_FALLBACK]


def k_context_range(model, cutoff_ang, *args, base=None):
    """model.k_context(*args) with the THC pair range ``cutoff_ang`` (the pair couplings are analytic: only the
    retained atom pairs change).  ``base``: an already built linear context of the same geometry (args[1] are its
    positions), whose chart / duals / points are reused (and, live, their graph)."""
    from scripts.qm9_k_thc_linear import is_linear_context, linear_k_context_with_pair_range
    if base is not None and is_linear_context(base):
        return linear_k_context_with_pair_range(base, args[1], cutoff_ang, model.config)
    previous = model.config["thc_pair_cutoff_angstrom"]
    model.config["thc_pair_cutoff_angstrom"] = float(cutoff_ang)
    try:
        return model.k_context(*args)
    finally:
        model.config["thc_pair_cutoff_angstrom"] = previous


def tda_pair_cutoff(model):
    """The THC pair range of the excitation kernel (model.tda_pair_cutoff_ang, Å), or None = the ground-state one.

    The TDA exchange term (ij|ab) is the electron-hole interaction: long-ranged for delocalized excitations
    (water clusters), where the ground-state 6 A pair range drops most of it."""
    value = getattr(model, "tda_pair_cutoff_ang", None)
    ground = float(model.config["thc_pair_cutoff_angstrom"])
    if value is None or float(value) == ground:
        return None
    # model.tda_pair_cutoff_exact (MLES_TDA_PAIR_CUTOFF_EXACT=1): a shorter excitation range too (far-field studies)
    if float(value) < ground and not getattr(model, "tda_pair_cutoff_exact", False):
        return None
    return float(value)


def _learned_j(model, j_mode):
    """Learned deformation J (V_J0 in h, no exact J): ML-J and / or the parameter-free cell J (the cell J alone
    on a learned J grid, model.j = None, is a supported configuration of the linear runtime)."""
    return j_mode == "learned" and (model.j is not None or (getattr(model, "j_cell", None) is not None
                                                            and getattr(model, "j_grid_master", None) is not None))


def _fused_force(model, j_mode):
    """The linear runtime's force path: tiled full-integrand B97, linear THC K, Equiformer ML-J (or no learned J);
    B97 + ML-J + cell J from one fused tile pass (scripts.qm9_b97_tiled.tiled_force_energy)."""
    learned_j = model.j is not None and j_mode == "learned"
    return (getattr(model, "b97_execution", None) is not None and model.b97_mode == "full"
            and getattr(model, "k_execution", None) is not None and (not learned_j or hasattr(model.j, "inner"))
            and os.environ.get("MLES_FUSED_FORCE", "1") == "1")


def _detached(tree):
    """Detached copy of a nested tuple/list/dict of tensors (trunk feature structures; leaves with a detach()
    method, such as sparse edge features, are detached too)."""
    from torch.utils._pytree import tree_map
    return tree_map(lambda t: t.detach() if hasattr(t, "detach") else t, tree)


def _live_overlap(context, r):
    """S(R) with its position derivative (block-sparse LocalOverlap or the dense int1e_ipovlp bridge)."""
    if hasattr(context.ip, "overlap_of_positions"):
        return context.ip.overlap_of_positions(r, context.overlap)
    from model.integrals.one_electron import overlap_of_positions
    owner = torch.as_tensor(context.owner, device=r.device, dtype=torch.long)
    return overlap_of_positions(r[None], context.overlap[None], _torch(context.ip, context.device)[None], owner,
                                len(context.row["numbers"]))[0]


def forces(context, density, fock, retained_occupied=None):
    """Total nuclear force (Ha/bohr) at a converged density with its final Fock matrix.

    Learned scalar: one backward through the live geometry at fixed P (with tiled B97 execution the
    B97 grid carries closed-form tile adjoints instead of a dense AO tape).  References:
    Gaussian J0, K0, semilocal affine reference, CPU one-electron/Pulay/nuclear, CHG
    dispersion.  Returns (force, timing dict, learned force).
    """
    from model.hybrid.d3bj_dispersion import dispersion as chg_dispersion   # the functional's dispersion
    from scripts.qm9_cold_scf_authority import stationary_known_forces
    model, timing = context.model, {}
    learned_j = _learned_j(model, context.j_mode)
    fused = _fused_force(model, context.j_mode)
    # The dense B97 path forms its operator by autograd, so P must be a graph leaf; the fused tiled force
    # energy holds P constant (no operator is formed).
    p = density.detach().clone().requires_grad_(not fused)
    tape = getattr(context, "tape", None) if fused else None
    context.tape = None              # a kept force graph is consumed (freed) by this backward
    torch.cuda.synchronize(); tick = time.perf_counter()
    with torch.enable_grad():
        if tape is not None:
            r, shared, grid = tape.positions, tape.shared, tape.grid
        else:
            r = context.positions.detach().clone().requires_grad_(True)
            shared = model.features(context.row, r)
            grid = model.b97_grid(context.row, r, shared) if model.b97_mode == "full" else None
        if fused:
            # Linear runtime: B97 + ML-J + cell J from one fused tile pass, THC K energy only (no operator).
            from scripts.qm9_b97_tiled import tiled_force_energy
            live_overlap = (_live_overlap(context, r) if learned_j and model.j_cell is not None
                            and model.j_cell.neutralize else None)
            cell_grid = None
            if learned_j and model.j_cell is not None and getattr(model, "j_grid_master", None) is not None:
                cell_grid = tape.j_grid if tape is not None else model.j_tiled(context.row, r, shared)
            energy = tiled_force_energy(model, context.row, r, grid, p, context.p0, shared, live_overlap,
                                        learned_j=learned_j, j_geometry=None if tape is None else tape.j_geometry,
                                        s_grid=None if tape is None else tape.s_grid, cell_grid=cell_grid)
            k_context = (tape.k if tape is not None else
                         model.k_context(context.row, r, context.overlap, _torch(context.ip, context.device),
                                         context.owner, shared))
            if getattr(context, "_k_pair_index", None) is not None:      # pair-screened ground-state exchange
                k_context = k_context.pair_subset(context._k_pair_index)
            delta = ((p - context.p0) * 0.5).to(model.k_execution.dtype)
            energy = energy + 2.0 * k_context.energy(delta).double()
            del k_context, tape
        else:
            if grid is not None:   # one live B97 grid for B97, ML-J and the cell J
                energy = model.b97_energy_from_grid(context.row, p, grid)
            else:
                energy = model.b97(context.row, r, p, context.p0, shared, create_graph=False)[0]
            energy = energy + model.k(context.row, r, p, context.p0, context.overlap,
                                      _torch(context.ip, context.device), context.owner, shared)[0]
            if learned_j:
                if model.j is None:
                    raise NotImplementedError("a cell J without ML-J runs in the fused (linear) force path only")
                energy = energy + model.j.energy(context.row, r, p, context.p0, shared,
                                                 geometry=model.j.geometry(context.row, r, shared, prepared=grid))
                if model.j_cell is not None and hasattr(grid, "point_features"):
                    # tiled B97 grid: cell charges from tiled point densities (GaussianCellJ.quadratic
                    # dispatches to the linear range-split kernel above MLES_CELL_J_LINEAR_MIN_POINTS)
                    from scripts.qm9_b97_tiled import tiled_cell_j_energy
                    live_overlap = _live_overlap(context, r) if model.j_cell.neutralize else None
                    energy = energy + tiled_cell_j_energy(model, grid, p, context.p0, live_overlap)
                elif model.j_cell is not None:
                    energy = energy + model.j_cell.energy(model, context.row, r, p, context.p0, context.overlap,
                                                          _torch(context.ip, context.device), context.owner, shared,
                                                          prepared=grid if model.j_cell.points == "b97" else None)
        learned = -torch.autograd.grad(energy, r)[0].double()
    torch.cuda.synchronize(); timing["learned_force_ms"] = 1000 * (time.perf_counter() - tick)
    refs = context.references
    tick = time.perf_counter()
    if refs.local is not None:
        # Linear-scaling GPU terms: one_electron + nuclear + j0 = -d/dR [Tr(P T) + Tr((P - P0/2) V_NA)
        # + 1/2 Tr(P0 V_nuc) + E_nn] at fixed AO P, P0, and Pulay d/dR Tr(W S) with W = P F P / 2.
        from model.hybrid.restricted_force_state import restricted_pulay_density
        p64 = p.detach()
        if retained_occupied is not None:
            # P = 2 C C^T with the retained occupied coefficients C (C^T S C = I): W = P F P / 2 = 2 C (C^T F C) C^T,
            # the same retained-subspace contract as restricted_pulay_density at n^2 nocc instead of n^3 cost.
            c = retained_occupied.to(p64)
            gram = c.mT @ (getattr(context, "metric", context.overlap).to(c) @ c)
            defect = float((gram - torch.eye(c.shape[1], dtype=c.dtype, device=c.device)).abs().max())
            timing["retained_s_orthonormality_defect"] = defect
            if defect > 1e-3:
                raise ValueError(f"retained occupied coefficients are not S-orthonormal ({defect:.2e})")
            if defect > 1e-10:
                # Large-mode canonical frames (FP32 eigh of S + refinement) leave ~1e-5 defects from near-degenerate
                # tiny overlap eigenvalues; Cholesky-QR restores C^T S C = I for the Pulay weight.
                c = torch.linalg.solve_triangular(torch.linalg.cholesky(0.5 * (gram + gram.mT)), c.mT, upper=False).mT
            w = (2.0 * c) @ ((c.mT @ (fock.detach().to(p64) @ c)) @ c.mT)
            w = 0.5 * (w + w.mT)
        else:
            w = restricted_pulay_density(p64, fock.detach().to(p64), getattr(context, "metric", context.overlap),
                                         context.mol.nelectron // 2)
        if getattr(context, "smooth", None) is not None:
            # smooth metric: -Tr(W dS~) + Tr(P dL) = -Tr(W_eff dS) (as qm9_cs_excited_force._assemble_forces)
            w = context.smooth.pulay(w.detach(), p64)
        local_terms = refs.local.forces(p64, w, reference=context.p0)
        terms = dict(one_electron_nuclear_j0=local_terms["core"].cpu().numpy(),
                     pulay=local_terms["pulay"].cpu().numpy())
        timing["one_electron_pulay_nuclear_ms"] = 1000 * (time.perf_counter() - tick)
        timing["j0_force_ms"] = 0.0   # included in one_electron_nuclear_j0
    else:
        p_np, f_np = p.detach().cpu().numpy(), fock.detach().cpu().numpy()
        terms = stationary_known_forces(context.cpu, p_np, f_np, include_hartree=refs.j_mode != "learned",
                                        smooth=getattr(context, "smooth", None))
        timing["one_electron_pulay_nuclear_ms"] = 1000 * (time.perf_counter() - tick)
        tick = time.perf_counter()
        if refs.j_mode == "learned":
            weight = p_np - 0.5 * refs.p0_np
            j0_force = refs.j0.force(weight)
            terms["j0"] = j0_force.get() if hasattr(j0_force, "get") else np.asarray(j0_force)
        timing["j0_force_ms"] = 1000 * (time.perf_counter() - tick)
    tick = time.perf_counter()
    terms["k0"] = refs.k0_force(p)
    timing["k0_force_ms"] = 1000 * (time.perf_counter() - tick)
    tick = time.perf_counter()
    if refs.semilocal:
        terms["sl0"] = refs.semilocal_force(p.detach())
    timing["sl0_force_ms"] = 1000 * (time.perf_counter() - tick)
    terms["dispersion"] = -chg_dispersion(context.mol.atom_charges(),
                                          context.positions.cpu().numpy()).gradient_ha_per_bohr
    total = learned + _torch(sum(terms.values()), context.device)
    return total, timing, learned


_FREE_ATOMS = None
_ELEMENT_SOURCES = {}
_PAIR_RI = {}
PAIR_RI_TABLES = "runs/audits/qm9_cs_20261007/pair_ri_k0_tables_etb17.pt"   # aug_etb beta 1.7: 0.08-0.10 mHa OV
# 25-35 bohr continuation of the auxiliary metrics (the erf metric is not yet multipolar at 25 bohr).
PAIR_RI_METRIC_EXTENSION = "runs/audits/qm9_cs_20261007/pair_ri_k0_metric_ext35_etb17.pt"
# Other teachers (the transition-metal model): MLES_PAIR_RI_TABLES names its tables (memory-mapped; full-range tables
# need no metric extension: MLES_PAIR_RI_METRIC_EXTENSION="" or unset with the override).


def _pair_ri_reference(mol):
    """Integral-free K0 evaluator for this composition (tables loaded once per process)."""
    from model.hybrid.pair_ri_exchange import PairRIExchangeReference, load_pair_ri_tables
    if "tables" not in _PAIR_RI:
        # Host copy; the evaluator builds FP32 device tables lazily per element pair (in the per-atom
        # Coulomb-orthonormal auxiliary basis) and shares them across compositions.
        override = os.environ.get("MLES_PAIR_RI_TABLES")
        from scripts.data_files import data_file
        _PAIR_RI["tables"] = (load_pair_ri_tables(data_file(PAIR_RI_TABLES), data_file(PAIR_RI_METRIC_EXTENSION))
                              if not override else
                              load_pair_ri_tables(override, os.environ.get("MLES_PAIR_RI_METRIC_EXTENSION") or None,
                                                  mmap=True))
    symbols = tuple(mol.atom_symbol(i) for i in range(mol.natm))
    # MLES_PAIR_RI_DTYPE: "fp32" (default) or "fp64" evaluation of the tables, rotations and GEMMs
    dtype = {"fp32": torch.float32, "fp64": torch.float64}[os.environ.get("MLES_PAIR_RI_DTYPE", "fp32").strip().lower()]
    key = (symbols, dtype)
    if key not in _PAIR_RI:
        # FP32 tables, rotations and GEMMs: 4e-4 mHa OV / 0.010 meV/A force RMS from FP64 arithmetic
        # on the QM9 test set (the dense FP32 evaluator: 4.6e-4 / 0.019).
        from scripts.qm9_b97_tiled import work_scale
        scale = work_scale("pair_ri")
        # 512-pair table chunks, 1 GiB contraction batches and 2 GiB metric pools: at the library defaults
        # (128 / 256 MiB) the backward is launch-bound (-25-30% K0 force time on 70-atom molecules) and dense 3D
        # clusters re-evaluate each shared metric pair block ~11x across super-blocks (W64: 302k evaluations of
        # 27k unique pairs; one super-block at >= 1 GiB, K0 + force 4.3 -> 2.5 s).
        # MLES_PAIR_RI_FIT_CUTOFF (bohr, default 16): the smooth pair-fit cutoff; tables fitted to a shorter range (the
        # transition-metal def2-TZVP tables: 14 bohr) need it at or below their fit range
        # MLES_PAIR_RI_POOL_GB / MLES_PAIR_RI_BATCH_GB override the metric-pool / fit and contraction budgets
        # (the K0 force backward holds pool + fits and their gradients: up to 4 x the pool budget)
        pool = float(os.environ.get("MLES_PAIR_RI_POOL_GB", "0") or 0) * 2 ** 30 or 2 ** 31 * scale
        # MLES_PAIR_RI_POOL_LARGE_GB (default 8; 0 = off): on cards of >= 120 GiB the super-block
        # pool budget is at least this: fewer re-evaluated metric pairs in dense 3D clusters (H200 W512 K0 forward
        # 19.7 -> 18.1 s, force 50.5 -> 40.5 s for +9 GiB; W256 8.0 -> 6.6 / 16.5 -> 14.2 s).  One super-block below
        # ~250 atoms either way
        large = float(os.environ.get("MLES_PAIR_RI_POOL_LARGE_GB", "8") or 0) * 2 ** 30
        if (large > 0 and not os.environ.get("MLES_PAIR_RI_POOL_GB") and torch.cuda.is_available()
                and torch.cuda.get_device_properties(0).total_memory >= 120 * 2 ** 30):
            pool = max(pool, large)
        batch = float(os.environ.get("MLES_PAIR_RI_BATCH_GB", "0") or 0) * 2 ** 30 or 2 ** 30 * scale
        _PAIR_RI[key] = PairRIExchangeReference(_PAIR_RI["tables"], symbols, device="cuda",
                                                    fit_cutoff=float(os.environ.get("MLES_PAIR_RI_FIT_CUTOFF", "16")),
                                                    chunk_pairs=max(32, int(512 * scale)),
                                                    batch_bytes=int(batch), pool_bytes=int(pool),
                                                    dtype=dtype)
    return _PAIR_RI[key]


def _element_sources(mol, p0):
    """Gaussian J0 sources depend only on the element's rigid P0 block: build each once per process."""
    from pyscf import gto
    from scripts.atomic_gaussian_hartree_reference import spherical_source
    sources = {}
    for z, (_, _, lo, hi) in zip(mol.atom_charges(), mol.aoslice_by_atom()):
        z = int(z)
        basis = mol.basis if isinstance(mol.basis, str) else "def2-svpd"
        if (z, basis) not in _ELEMENT_SOURCES:
            atom = gto.M(atom=[(z, (0, 0, 0))], basis=basis, spin=z % 2, verbose=0)
            _ELEMENT_SOURCES[(z, basis)] = (spherical_source(atom, p0[lo:hi, lo:hi]), p0[lo:hi, lo:hi].copy())
        source, block = _ELEMENT_SOURCES[(z, basis)]
        if not np.allclose(block, p0[lo:hi, lo:hi], atol=1e-12, rtol=0):
            raise ValueError("inequivalent P0 blocks for one element")
        sources[z] = source
    return sources


def _free_atom_reference(mol, numbers):
    """The same rigid free-atom P0 as the K0/J0/sl0 banks."""
    global _FREE_ATOMS
    from model.nao.aims_hartree import FreeAtomReferenceBank
    from scripts.qm9_local_one_electron import free_atom_bank_path
    # MLES_FREE_ATOMS: another teacher's free-atom bank (the TM model's B3LYP5/def2-TZVP P0); one bank per path
    path = free_atom_bank_path()
    if _FREE_ATOMS is None or _FREE_ATOMS[0] != path:
        _FREE_ATOMS = (path, FreeAtomReferenceBank.load(path))
    overlap = torch.from_numpy(mol.intor_symmetric("int1e_ovlp"))
    return _FREE_ATOMS[1].promolecular_density_matrix(
        torch.as_tensor(numbers), torch.from_numpy(mol.aoslice_by_atom()),
        torch.zeros_like(overlap), overlap=overlap).numpy()
