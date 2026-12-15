#!/usr/bin/env python3
"""Fast Gamma-point PBEh(40)-rVV10 SCF and forces for periodic GTH / DZVP water (FP32 GPU path for the RTX 5090).

Components (energy, Fock contribution, fixed-P force):
* core: kinetic, GTH local part 2 and nonlocal from PySCF (CPU, FP64, once per geometry); the GTH long-range local
  part, the Hartree term and rVV10 on one odd FP32-collocated uniform mesh (scripts/periodic_mesh_hartree.py): one
  density pass, one FFT Poisson / rVV10 evaluation and one operator pass per SCF cycle (AO tiles cached);
* semilocal 0.6 PBE-x + PBE-c on the learned periodic quadrature (scripts/w64_tiled_xc.py, cached tiles);
* exchange (0.4, truncated Coulomb 6 A): E = -(a/4)(2P - P0):K[P0] + E_points[P - P0] with the pair-RI K[P0]
  (scripts/periodic_pair_ri_k0.py) and the Gaussian-cell point exchange of the deformation density on the learned
  points: in the AO basis (scripts/periodic_ao_exchange.py, ``exchange_backend="ao"``, linear scaling, the full
  operator dE/dP) or, historically, through localized occupied orbitals and ACE (scripts/periodic_point_exchange.py,
  ``exchange_backend="mo"``: exact on the occupied space and in the OV block);
* ion-ion Ewald and Pulay terms from PySCF.
Any lattice (orthorhombic, monoclinic, hexagonal, triclinic): the cell is replaced by its reduced basis
(model.periodic.periodic_lattice.reduce_lattice; the identity on orthorhombic and other reduced bases), the
mesh runs along the reduced lattice vectors, and every other component (learned grids, images, minimum images, K0,
exchange, core terms) is exact in any basis.
SCF: CDIIS on the orthonormal commutator, aufbau occupations (closed shell).  Forces: analytic, -dE/dR = fixed-P
terms + Pulay (W = 2 C eps C^T), with one autograd pass through the learned grid for semilocal + point exchange.

Usage (validation on a record): pbeh40_fast_scf.py <record.npz> [--scf] [--repeat 1]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

BOHR_ANG = 0.529177210903
MEV = 27211.386245988 / BOHR_ANG
ALPHA = 0.4
# AO-basis point exchange: 64-point tiles, 64-tile row chunks, the tiles' own AO screening at 1e-5 (W64 against
# 1e-8: 3e-8 Ha, 4e-7 Ha in F C, 0.0002 meV/A), FP32 density blocks
MESH_CACHE_AUTO_SHARE = 0.2
AO_EXCHANGE_DEFAULTS = dict(tile_points=64, chunk_tiles=64, ao_threshold=1e-4, rho_precision="auto",
                            action_precision="auto")


class Timer:
    """Per-phase seconds.  MLES_TIMING_SYNC (as the M1 runtime's scripts/cuda_graph_replay.timing_sync): "1" (default)
    synchronizes the device at both ends of every phase, so the seconds are device times; "0" does not, so the host
    queues the next phase's launches (and runs its host-side setup) while the device still runs the previous phase's
    kernels: the phase seconds are then host times, the step total is unchanged in meaning."""

    def __init__(self):
        self.seconds = {}
        self.sync = os.environ.get("MLES_TIMING_SYNC", "1") != "0"

    @contextmanager
    def __call__(self, key):
        if self.sync:
            torch.cuda.synchronize()
        tick = time.perf_counter()
        yield
        if self.sync:
            torch.cuda.synchronize()
        self.seconds[key] = self.seconds.get(key, 0.0) + time.perf_counter() - tick


def load_learned_grid(record, checkpoint, *, architecture_config, pseudo, equiformer_root, work_dir,
                      oxygen_inner_drop=3, hydrogen_inner_drop=1, ao_threshold=1e-8, rule=(12, 5, 146)):
    import scripts.m2_grid_model as recipe
    from scripts.w64_tiled_xc import PeriodicTiledXC, TiledPeriodicOptions
    ns = argparse.Namespace(output=Path(work_dir), architecture_config=Path(architecture_config), pseudo=Path(pseudo),
                            equiformer_root=Path(equiformer_root), lab_frame=1, trunk_cutoff_angstrom=None,
                            oxygen_shells=rule[0], hydrogen_shells=rule[1], angular=rule[2], saturation_margin=2.2,
                            local_training_tile=256, becke_inner_bohr=10.0, becke_outer_bohr=6.0 / BOHR_ANG,
                            oxygen_inner_drop=oxygen_inner_drop, hydrogen_inner_drop=hydrogen_inner_drop)
    _, controller, functional, _ = recipe.build(record, ns)
    state = torch.load(checkpoint, map_location="cuda", weights_only=False)
    state = state.get("controller_state", state)
    own = controller.state_dict()
    controller.load_state_dict({k: v for k, v in state.items() if k in own and v.shape == own[k].shape}, strict=False)
    controller.eval()
    for q in controller.parameters():
        q.requires_grad_(False)
    return PeriodicTiledXC(functional, TiledPeriodicOptions(ao_threshold=ao_threshold, gemm_dtype=torch.float32,
                                                                becke_dtype=torch.float32),
                           integrand="pbeh40-semilocal")


class SemilocalFixedP(torch.autograd.Function):
    """E_sl(coordinates, weights, AO centres) at fixed P: FP32 feature pass forward, FP32 vjp_pass backward
    (AO values, gradients and Hessians in FP32, FP64 accumulation)."""

    @staticmethod
    def forward(ctx, coordinates, weights, extended, density, plan, functional, cache):
        from scripts.qm9_b97_tiled import b97_point_terms, features_pass
        rho, grad = features_pass(plan, density[None], coordinates.detach(), extended.detach(), gradient=True,
                                  dtype=torch.float32, cache=cache)
        w = weights.detach().double()
        e, a, b = b97_point_terms(functional, 0.0, rho[0], grad[0], w, derivatives=True)
        ctx.save_for_backward(coordinates, extended, density, e.double(), a.double(), b.double())
        ctx.plan = plan
        return (e.double() * w).sum()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, bar):
        from scripts.qm9_b97_tiled import vjp_pass
        coordinates, extended, density, e, a, b = ctx.saved_tensors
        _, c_bar, a_bar = vjp_pass(ctx.plan, density[None], coordinates.detach(), extended.detach(), a[None], b[None],
                                   want_density=False, want_geometry=True, dtype=torch.float32)
        bar = float(bar)
        return (bar * c_bar).to(coordinates.dtype), (bar * e).to(coordinates.dtype), (bar * a_bar).to(extended.dtype), \
            None, None, None, None


class _ContiguousLinear(torch.nn.Linear):
    """Frozen nn.Linear of the runtime controllers: plain F.linear (no Python autograd Function: the trunk's
    ChunkedDerivativeLinear only bounds training's higher-order workspaces) on a contiguous input.  torch.matmul
    expands the weight of a strided input of more than two dimensions into a batched GEMM (equiformer_v3
    SO2MLinear's [edges, 2, 768] narrow-reshape views: 9986 [2 x 768] x [768 x 768] products, 4.1 ms per call on the
    RTX 5090, 16 calls per trunk forward) instead of folding it into one GEMM (0.3 ms).  The same products, another
    FP32 summation order."""

    def forward(self, x):
        if x.dim() > 2 and not x.is_contiguous():
            x = x.contiguous()
        return torch.nn.functional.linear(x, self.weight, self.bias)


def runtime_controller(controller, *, tapes=True, linear=True):
    """First-derivative runtime settings of a frozen grid controller (in place, once): ``tapes``: its bounded
    Equiformer blocks (model/pbe_operator/bounded_equiformer.py, the trainer's reverse-over-reverse
    checkpoints) keep their tapes for the force backward instead of recomputing every block in it (memory for compute;
    the same forward and the same first derivatives); ``linear``: _ContiguousLinear for every frozen linear layer."""
    if controller is None or getattr(controller, "_m2_runtime", None) == (tapes, linear):
        return
    from model.pbe_operator.bounded_equiformer import _BoundedBlock
    from model.pbe_operator.chunked_linear import ChunkedDerivativeLinear
    for m in controller.modules():
        if isinstance(m, _BoundedBlock):
            m.mixed_checkpoint_enabled = not tapes
        if linear and type(m) in (torch.nn.Linear, ChunkedDerivativeLinear) and not m.weight.requires_grad:
            m.__class__ = _ContiguousLinear
    controller._m2_runtime = (tapes, linear)


class _GeometryState(dict):
    """prepare's per-geometry state.  "s_eigh" (the eigendecomposition (lambda, U) of S), "x" (S^-1/2) and "s_min" are
    formed on first use: the orthonormal basis serves the closed-shell SCFs, and ROKS S1 steps without an S0 SCF never
    read it (one FP64 eigh of S per step, 42 ms at W64 on the RTX 5090); the MD's S0 guess reads the same
    decomposition for S^1/2, S^-1/2 instead of a second eigh of S.  The same values as when prepare formed them."""

    def __init__(self, timer, **kw):
        super().__init__(**kw)
        self.timer = timer

    def __missing__(self, key):
        if key not in ("x", "s_min", "s_eigh"):
            raise KeyError(key)
        with self.timer("orthogonalizer"):
            if "s_eigh" not in self:
                self["s_eigh"] = torch.linalg.eigh(self["s"])
            lam, u = self["s_eigh"]
            if key != "s_eigh":
                self["x"] = (u / lam.sqrt()) @ u.mT
                self["s_min"] = float(lam.min())
        return self[key]


class _TrunkMemo:
    """Hub features of a trunk shared by the XC grid and the exchange chart, computed once per geometry: while
    ``active`` (the two controller forwards of ``prepare``), a call whose positions, atomic numbers and cell equal the
    previous call's returns its features (and their graph) instead of a second trunk pass."""

    def __init__(self, backbone):
        self.active, self.key, self.value = False, None, None
        for name in ("hub_features", "hub_features_batch"):
            if hasattr(backbone, name):
                setattr(backbone, name, self._memoized(getattr(backbone, name)))

    @staticmethod
    def _same(a, b):
        if torch.is_tensor(a) or torch.is_tensor(b):
            return torch.is_tensor(a) and torch.is_tensor(b) and a.shape == b.shape and torch.equal(a, b)
        return a == b

    def _memoized(self, inner):
        def call(positions, atomic_numbers, **kwargs):
            key = (inner, positions.detach(), atomic_numbers, kwargs.get("cell_bohr"))
            if self.active and self.key is not None and self.key[0] is inner and all(
                    self._same(x, y) for x, y in zip(key[1:], self.key[1:])):
                return self.value
            value = inner(positions, atomic_numbers, **kwargs)
            if self.active:
                self.key, self.value = key, value
            return value
        return call

    def clear(self):
        self.active, self.key, self.value = False, None, None


class _CompiledPoints:
    """A torch-formula point functional (scripts/w64_tiled_xc RevPBEPoints / PBEh40SemilocalPoints) with its
    point_terms through torch.compile (scripts.pbeh40_fast_roks.points_compile_enabled: the same FP64 operations)."""

    def __init__(self, inner):
        self.inner = inner
        self._fns = {}

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def point_terms(self, floor, rho, grad, weights, derivatives=True):
        key = bool(derivatives)
        if key not in self._fns:
            inner = self.inner
            self._fns[key] = torch.compile(lambda r, g, w: inner.point_terms(floor, r, g, w, key), dynamic=True)
        return self._fns[key](rho, grad, weights)


class FastPBEh40:
    def __init__(self, record, *, checkpoint, k0_tables, rvv10_kernel, mesh=161, width=0.25, pair_cutoff=8.0,
                 fit_cutoff=10.0, pseudo=Path("data/pseudopotentials/GTH_PBE0_UZH_H_O"),
                 architecture_config=Path("runs/w64_spherical_transport_pilot_20261006/parent/w64-qualify-o16-h8-a110.json"),
                 equiformer_root=Path("third_party/equiformer_v3"), work_dir=(Path(os.environ.get("TMPDIR", "/tmp")) / "fast_build"),
                 mesh_cache_gb="auto", xc_cache_gb=6.0, exchange_checkpoint=None, exchange_rule=(8, 4, 50),
                 exchange_drops=(2, 1), plus_threshold=1e-5, keep_grid_graph=True, vdw_mesh=None,
                 ao_thresholds=(1e-5, 1e-5, 1e-8), mesh_local_part2=True, core_backend="auto", screen_tables=True,
                 adjoint_threshold=1e-6, pair_block=1024, exchange_backend="ao", ao_exchange=None, reduce_cell=True,
                 share_trunk=True, rvv10_backend="fused", runtime_trunk=True, trunk_tapes=False,
                 operator_scatter="fused", mesh_force="fused", mesh_kernels="auto", mesh_dtype="fp32",
                 k0_planner="process", k0_retain_gb="auto", k0_kernel="fused"):
        """``share_trunk``: when the XC and exchange checkpoints carry the same trunk (scripts/train_w64_joint_grid.py),
        one trunk module serves both controllers, its features are computed once per geometry and the force pass runs
        one backward through it (otherwise, e.g. the historical separately trained chart, two trunks as before).
        ``ao_thresholds``: AO screening bounds (tile spheres) of the 161^3 mesh, the learned XC grid and the
        exchange chart (XC 1e-5 since 26 Oct 2026, with the AO-exchange tiles at 1e-4: W64 S1 / S0 gates identical to
        0.1 meV/A and 1 meV, MD drift unchanged, S1 / S0 step -6 / -8 % on the RTX 5090).  ``mesh_local_part2``: the GTH local part 2 on the mesh with part 1 (as CP2K / GPW), not by
        host PySCF integrals; W64 at 161^3: 0.07 mHa of -126.6 Ha, gradients 0.16 meV/A RMS (0.8 max) from the
        analytic part, and the host part-2 gradient (0.65 s on 8 Zen 5 threads, 2-5 s on cluster nodes) is gone.
        ``core_backend``: the remaining non-mesh h_core terms (kinetic, GTH nonlocal, overlap), their gradients and the
        Ewald ion term: "local" (scripts/periodic_one_electron.py: screened pairs on the GPU, linear in the cell; needs
        ``mesh_local_part2``), "gpu" (gpu4pyscf + host Ewald) or "cpu" (PySCF, a thread overlapping the GPU passes);
        "auto": local with the mesh part 2, else GPU if importable.
        ``screen_tables``: per-tile column screening of the localized point tables (Y+ at ``plus_threshold``, Y- at
        the reference threshold) and of the operator adjoint (columns of M Y+ above ``adjoint_threshold`` times its
        largest element), so the exchange's GEMMs grow with the cell instead of with its square. ``pair_block``:
        points per k-d block of the exchange sweep (block pairs within the pair cutoff are computed) (MO backend).
        ``exchange_backend``: "ao" (scripts/periodic_ao_exchange.py) or "mo" (the historical orbital form);
        ``ao_exchange``: AO-backend settings (tile_points, chunk_tiles, ao_threshold of its own tile screening,
        rho_precision / action_precision of the tile-pair GEMMs, launch) over AO_EXCHANGE_DEFAULTS.
        ``mesh`` / ``vdw_mesh``: points along each vector of the reduced lattice (an int: the same on every axis);
        ``reduce_cell``: the record's lattice is replaced by its reduced basis (default; the mesh always uses it), else
        every non-mesh component works in the record's basis (equivalent-basis validation).
        ``rvv10_backend``: "fused" (scripts/periodic_rvv10_fused.py, default) or "cupy" (the reference port).
        ``runtime_trunk``: first-derivative runtime settings of the grid controllers (runtime_controller: plain
        contiguous linears; applied at prepare, so to grids installed after construction as well); ``trunk_tapes``:
        also keep the trunk blocks' tapes instead of the trainer's block checkpoints (W64: force pass -40 ms per step
        for +7.7 GB peak, 12.4 -> 20.0 GB on the RTX 5090: off by default).  ``mesh_kernels``: "triton":
        the SCF's mesh density and operator passes by scripts/tiled_symmetric_triton.py (half the GEMM work by the
        symmetry of P and of the operator blocks: RTX 5090 W64 29.9 -> 19.2 and 22.5 -> 17.0 ms per pass), "torch":
        the cuBLAS passes; "auto" (default): "triton" on consumer GPUs, "torch" on data-centre GPUs (compute capability
        8.0 / 9.0 / 10.0: their FP32 FMA rate is lower and cuBLAS's tuned SGEMMs were not compared there yet).
        ``mesh_dtype``: "fp32" (default) or "fp64" (validation: the SCF's mesh density and operator contractions in
        FP64 on the FP32 AO values).  ``k0_planner``: "process" (default): the K0 contraction plan of
        each geometry is built by a helper process while the main thread sets up the grids and the mesh
        (scripts/periodic_k0_planner.py; the same plan), "inline": in the K0 forward.  ``k0_retain_gb``: memory for
        compute: the K0 forward's fit / metric tables and their graph are kept for the force when 6 x their size fits
        this budget (GB; "auto": 20 % of the card; 0: off), so the force pass evaluates neither the tables nor the
        Wigner matrices again (RTX 5090 W64: K0 force 253 -> 210 ms for +6.3 GB peak; the same force).
        ``k0_kernel``: "fused" (default): the K0 contraction and its adjoint by the pair-block Triton kernels of
        scripts/periodic_k0_fused.py (no per-centre metric, assembly or scatter; FP32 in another summation order) and
        the fit / metric tables with their pull-back by scripts/periodic_k0_tables.py (RTX 5090 W64: K0 forward +
        force 300 -> 67 ms); "batch": the per-centre batch contraction (batch metrics from the pair pool) on the
        eager tables."""
        from model.periodic.periodic_cell import build_periodic_cell
        from model.grids.ao import extract_basis
        from scripts.check_periodic_point_exchange import reference_factor
        from scripts.periodic_mesh_hartree import MeshHartree
        from scripts.periodic_pair_ri_k0 import PeriodicPairRIK0
        from scripts.periodic_point_exchange import LocalizedFactor, exchange_options
        from scripts.periodic_rvv10_cp2k import load_kernel
        from model.periodic.periodic_lattice import reduce_lattice
        import os
        # one compiled function per batch for all shell groups' AO values / gradients / Hessians
        # (scripts.qm9_b97_tiled._ao_fused; W64 mesh gradients 165 -> 81 ms per pass on the RTX 5090); the M1 / M3
        # runtimes keep the per-group kernels (code default 0).  MLES_AO_FUSED=0 in the environment keeps them here.
        os.environ.setdefault("MLES_AO_FUSED", "1")
        # the learned grids' Becke partition in three Triton kernels (scripts/becke_triton.py; W64 XC grid forward +
        # backward 160 -> ~9 ms on the RTX 5090); MLES_BECKE_TRITON=0 keeps the compiled torch kernels
        os.environ.setdefault("MLES_BECKE_TRITON", "1")
        # the tiled plans' kept-shell tables dense (3 gathers per batch and shell group) instead of CSR lists (~12
        # launches per batch and group; the identical plan, tests/test_tiled_plan_sparse.py) up to 2^25 tile-shell
        # entries (W64: mesh 14.5M, XC grid 10.5M, prepare 6.4k + 3.3k -> 1.5k + 1.4k launches, -55 ms on the RTX 5090;
        # W128's mesh, ~58M, and larger cells keep the CSR lists: the dense tables grow as tiles x shells)
        os.environ.setdefault("MLES_TILED_PLAN_SPARSE_ENTRIES", str(1 << 25))
        self.dev = torch.device("cuda")
        self.record = dict(record)
        self.pseudo_path = Path(pseudo)
        self.numbers = [int(z) for z in record["atomic_numbers"]]
        # the reduced basis of the lattice (reduced = transform @ input; identity on reduced bases, bit for bit)
        reduced, self.lattice_transform = reduce_lattice(np.asarray(record["cell_bohr"]))
        self.reduced_cell = bool(reduce_cell)
        if reduce_cell and not np.array_equal(self.lattice_transform, np.eye(3, dtype=np.int64)):
            self.record["cell_bohr"] = reduced
            self.record["cell_angstrom"] = self.lattice_transform @ np.asarray(record["cell_angstrom"], dtype=np.float64)
        self.lattice = torch.as_tensor(np.asarray(self.record["cell_bohr"]), dtype=torch.float64, device=self.dev)
        cell = build_periodic_cell(self.record, self.pseudo_path, precision=1e-10)
        self.nao = cell.nao_nr()
        self.nelectron = int(round(cell.nelectron))
        self.nocc = self.nelectron // 2
        if core_backend not in ("auto", "local", "gpu", "cpu"):
            raise ValueError(f"core_backend {core_backend!r}: 'auto', 'local', 'gpu' or 'cpu'")
        if core_backend == "local" and not mesh_local_part2:
            raise ValueError("core_backend='local' has no GTH local part 2: needs mesh_local_part2")
        self.one_e = None
        if core_backend == "local" or (core_backend == "auto" and mesh_local_part2):
            from scripts.periodic_one_electron import PeriodicOneElectron
            self.core_backend = "local"
            self.one_e = PeriodicOneElectron(cell, device=self.dev)
        else:
            # import gpu4pyscf now: the grid loader sets FOCK_INFERENCE_DISABLE_GPU4PYSCF, which blocks it afterwards
            from scripts.periodic_mesh_hartree import gpu_core_available
            available = core_backend != "cpu" and gpu_core_available()
            if core_backend == "gpu" and not available:
                raise RuntimeError("core_backend='gpu': gpu4pyscf.pbc is not importable")
            self.core_backend = "gpu" if available else "cpu"
        thr_mesh, thr_xc, thr_x = ao_thresholds
        self.tiled = load_learned_grid(self.record, checkpoint, architecture_config=architecture_config,
                                       pseudo=pseudo, equiformer_root=equiformer_root, work_dir=work_dir,
                                       ao_threshold=thr_xc)
        # point exchange on its own learned chart (scripts/train_w64_exchange_grid.py) or on the XC points.
        # exchange_drops (O, H innermost shells left out): (2, 1) since 21 Oct 2026. The chart was trained with
        # every shell, but its O shells at r = 0.01 / 0.09 bohr and H shell at 0.05 bohr carry nothing
        # (grid audit of 21 Oct 2026: 11 W64 frames, force 16.99 -> 17.26 meV/A, OV 0.0287 -> 0.0302 mHa,
        # 267 -> 200 points per atom). The chart fine-tuned with these drops (checkpoints.json m2_xchart_o8h4a50_d21)
        # gives 16.80 meV/A. (0, 0) with the unpruned chart reproduces the runs before that date.
        self.tiled_x = None if exchange_checkpoint is None else load_learned_grid(
            self.record, exchange_checkpoint, architecture_config=architecture_config, pseudo=pseudo,
            equiformer_root=equiformer_root, work_dir=Path(work_dir) / "exchange", rule=tuple(exchange_rule),
            oxygen_inner_drop=exchange_drops[0], hydrogen_inner_drop=exchange_drops[1], ao_threshold=thr_x)
        from scripts.pbeh40_fast_roks import points_compile_enabled
        from scripts.w64_tiled_xc import PBEh40SemilocalPoints, RevPBEPoints
        if points_compile_enabled(self.dev) and type(self.tiled.points) in (RevPBEPoints, PBEh40SemilocalPoints):
            self.tiled.points = _CompiledPoints(self.tiled.points)
        self.trunk_memo = None
        if share_trunk and self.tiled_x is not None:
            a_, b_ = self.tiled.functional.controller.backbone, self.tiled_x.functional.controller.backbone
            sa, sb = a_.state_dict(), b_.state_dict()
            if sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa):
                self.tiled_x.functional.controller.backbone = a_
                self.trunk_memo = _TrunkMemo(a_)
        self.mesh = MeshHartree(extract_basis(cell, device="cuda"), reduced, mesh,
                                ao_threshold=thr_mesh)
        pseudo = [cell._pseudo[cell.atom_pure_symbol(i)] for i in range(cell.natm)]
        self.mesh_local_part2 = bool(mesh_local_part2)
        self.mesh.set_pseudo([cell.atom_charge(i) for i in range(cell.natm)], [pp[1] for pp in pseudo],
                             [pp[3] for pp in pseudo] if self.mesh_local_part2 else None)
        # rVV10 needs a finer density than Hartree / GTH local (W64: 161^3 vs 135^3 for 1.4 / 0.2 / 0.9 meV/A): its
        # density is sampled on vdw_mesh (no AO cache; only at the lagged rVV10 evaluations), its potential is
        # Fourier-truncated onto the electrostatics mesh
        self.vdw_mesh = None if vdw_mesh in (None, mesh) else MeshHartree(
            extract_basis(cell, device="cuda"), reduced, vdw_mesh)
        # FP32 tables, rotations and GEMMs with large blocks: 3x faster than FP64 tables, OV 1.5e-5 mHa / 0.003 meV/A
        # batch_metric: each batch's metric straight from the pair pool (scripts/periodic_pair_ri_k0._FoldedEngine;
        # the same K): RTX 5090 W64 forward 0.168 -> 0.128 s, force 0.437 -> 0.253 s, peak 4.4 -> 2.5 GB
        if k0_retain_gb == "auto":
            k0_retain_gb = 0.2 * torch.cuda.get_device_properties(self.dev).total_memory / 2 ** 30
        if k0_kernel not in ("fused", "batch"):
            raise ValueError(f"k0_kernel {k0_kernel!r}: 'fused' or 'batch'")
        self.k0 = PeriodicPairRIK0(k0_tables, self.numbers, fit_cutoff=fit_cutoff, dtype=torch.float32,
                                   retain_gb=float(k0_retain_gb),
                                   gemm_dtype=torch.float32, block_atoms=64, block_aux=16000, batch_bytes=2 ** 30,
                                   pool_bytes=2 ** 30, chunk_pairs=2048,   # fewer launches: backward 0.59 -> 0.47 s
                                   batch_metric=True, **({"fused": True} if k0_kernel == "fused" else {}))
        if k0_planner not in ("process", "inline"):
            raise ValueError(f"k0_planner {k0_planner!r}: 'process' or 'inline'")
        if k0_planner == "process":
            self.k0.start_planner(k0_tables)
        self.rvv10_kernel = load_kernel(rvv10_kernel)
        if rvv10_backend not in ("fused", "cupy"):
            raise ValueError(f"rvv10_backend {rvv10_backend!r}: 'fused' or 'cupy'")
        self.rvv10_backend = rvv10_backend
        self.p0, self.l0 = reference_factor(self.record, self.pseudo_path, self.dev)
        self.options = exchange_options(width=width, pair_cutoff=pair_cutoff, reference_threshold=1e-5,
                                        tf32_action=True, plus_threshold=plus_threshold)
        self.screen_tables, self.adjoint_threshold = bool(screen_tables), float(adjoint_threshold)
        self.pair_block = int(pair_block)
        if exchange_backend not in ("ao", "mo"):
            raise ValueError(f"exchange_backend {exchange_backend!r}: 'ao' or 'mo'")
        self.exchange_backend = exchange_backend
        self.ao_exchange = dict(AO_EXCHANGE_DEFAULTS, **(ao_exchange or {}))
        if os.environ.get("MLES_AO_EXCHANGE_THRESHOLD"):   # the AO-exchange tile screening bound (default 1e-5)
            self.ao_exchange["ao_threshold"] = float(os.environ["MLES_AO_EXCHANGE_THRESHOLD"])
        self.localizer = LocalizedFactor()      # pivots kept across SCF cycles and MD steps (MO backend)
        # mesh_cache_gb "auto" (default): the whole mesh AO cache when it fits MESH_CACHE_AUTO_SHARE of the GPU memory,
        # otherwise 8 GB (which holds 100 / 93 / 46 / 23% of W64 / W128 / W256 / W512).  H200: W64-W256 fully cached
        # (W256: Fock build 1.86 -> 1.49 s, S1 evaluation 3.36 -> 1.63 s); W512's whole mesh (34 GB) ran out of the
        # 140 GB in the ROKS S1 solve, so it keeps 8 GB (peak 95 GB); RTX 5090: W64 fully cached
        self.mesh_cache_auto = mesh_cache_gb == "auto"
        self.mesh_cache_bytes = 8e9 if self.mesh_cache_auto else float(mesh_cache_gb) * 1e9
        self.xc_cache_bytes = xc_cache_gb * 1e9
        self.keep_grid_graph = keep_grid_graph       # False on large cells: rebuild the grid graph in the force pass
        self.fock_extra = None     # optional c_occ -> (AO operator, energy) added to the Fock (e.g. a periodic field)
        self.keep_operators = False  # validation: fock() stores its component operators in g["operators"]
        # MD: the first SCF cycle of a step reuses the previous step's final rVV10 potential (fixed mesh) instead of a
        # fresh evaluation at the predicted density; the final rVV10 stays exact (energy, force potential)
        self.rvv10_carry = False
        self._rvv10_last = None
        self.runtime_trunk, self.trunk_tapes = bool(runtime_trunk), bool(trunk_tapes)
        self.operator_scatter = operator_scatter
        if mesh_force not in ("fused", "reference"):
            raise ValueError(f"mesh_force {mesh_force!r}: 'fused' or 'reference'")
        self.mesh_force = mesh_force
        if mesh_kernels == "auto":
            from scripts.cuda_graph_replay import datacentre_gpu
            mesh_kernels = "torch" if datacentre_gpu() else "triton"
        if mesh_kernels not in ("triton", "torch"):
            raise ValueError(f"mesh_kernels {mesh_kernels!r}: 'triton', 'torch' or 'auto'")
        self.mesh_kernels = mesh_kernels
        if mesh_dtype not in ("fp32", "fp64"):
            raise ValueError(f"mesh_dtype {mesh_dtype!r}: 'fp32' or 'fp64'")
        self.mesh_dtype = torch.float64 if mesh_dtype == "fp64" else torch.float32
        self.timer = Timer()
        self.g = None

    # ------------------------------------------------------------------ per geometry
    def prepare(self, positions_bohr, early=None):
        """Per-geometry setup.  ``early``: a callable that receives the geometry state once S is formed (with the local
        core backend: before the grid / mesh / K0 / exchange setup, whose launch-bound passes leave the host's other
        cores idle; the MD driver starts its FP64 start-orbital linear algebra there on the CPU)."""
        return self._prepare(positions_bohr, early)

    def _prepare(self, positions_bohr, early):
        from model.periodic.periodic_cell import build_periodic_cell
        from scripts.periodic_mesh_hartree import core_matrices
        from scripts.periodic_point_exchange import build_pair_plan, point_tables
        from scripts.m2_tiled_plan import build_plan
        from scripts.qm9_b97_tiled import TiledAOCache
        from scripts.w64_tiled_xc import extend_table
        t = self.timer
        self.g = None
        if self.rvv10_backend == "cupy" or self.core_backend != "local":
            # CuPy work in the step (rVV10 port, GPU / CPU core terms) needs the memory PyTorch's cache holds; the
            # torch-only step keeps its cache across steps (re-mapping it every step cost ~40 ms at W64)
            torch.cuda.empty_cache()
        if self.runtime_trunk:
            for grid in (self.tiled, self.tiled_x):
                runtime_controller(getattr(getattr(grid, "functional", None), "controller", None),
                                   tapes=self.trunk_tapes)
        r = torch.as_tensor(positions_bohr, dtype=torch.float64, device=self.dev)
        if self.k0.planner is not None:
            # the K0 plan of this geometry is built by the helper process while the GPU setup below runs
            try:
                self.k0.prefetch(r, self.lattice)
            except Exception as exc:  # noqa: BLE001
                print(f"K0 planner disabled: {exc}", flush=True)
                self.k0.planner.close()
                self.k0.planner = None
        g = _GeometryState(t, r=r)
        rec = dict(self.record, positions_angstrom=r.cpu().numpy() * BOHR_ANG)

        def core_terms():
            cell = build_periodic_cell(rec, self.pseudo_path, precision=1e-10)
            if self.core_backend == "local":                # matrices and Ewald on the device after the GPU setup
                return cell, None, None, None
            if self.core_backend == "gpu":                  # matrices on the device after the host cell build
                return cell, None, None, float(cell.energy_nuc())
            s, h = core_matrices(cell, local_part2=not self.mesh_local_part2)
            return cell, s, h, float(cell.energy_nuc())

        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(max_workers=1)
        core_future = pool.submit(core_terms)       # host integrals overlap the GPU setup below
        T = lambda v: (v if torch.is_tensor(v) else torch.as_tensor(np.asarray(v))).to(self.dev, torch.float64)  # noqa: E731
        if self.core_backend == "local":
            with t("core_local"):
                self.one_e.set_geometry(r)
                s_loc, h_loc = self.one_e.core_matrices()
                g.update(s=T(s_loc), h=T(h_loc), e_nuc=self.one_e.ewald()[0])   # Ewald gradient kept for the force
            if early is not None:
                early(g)
        with t("grid"):
            # the grid graph (controller, Becke) is kept for the force pass: one controller forward per step
            g["r_grid"] = r.clone().requires_grad_(True)
            if self.trunk_memo is not None:
                self.trunk_memo.active = True     # the exchange chart's forward below reuses these trunk features
            with torch.set_grad_enabled(self.keep_grid_graph):
                live = self.tiled.grid(g["r_grid"], self.lattice, self.numbers)
            g["grid_live"] = live[:3] if self.keep_grid_graph else None
            coords, weights, extended, topology = (live[0].detach(), live[1].detach(), live[2].detach(), live[3])
            with torch.no_grad():
                plan = build_plan(coords, extended, extend_table(self.tiled.base_table, topology[1]))
                cache = TiledAOCache(plan, coords, extended, self.xc_cache_bytes, dtype=torch.float32, gradients=True,
                                     eval_dtype=torch.float32)
            g.update(coords=coords, weights=weights, extended=extended, topology=topology, plan=plan, cache=cache)
        with t("mesh_setup"):
            m = self.mesh
            m_ext = m.prepare(r)
            budget = self.mesh_cache_bytes
            if self.mesh_cache_auto:
                need = TiledAOCache.bytes_needed(m.plan, dtype=torch.float32, gradients=False)
                share = MESH_CACHE_AUTO_SHARE * torch.cuda.get_device_properties(self.dev).total_memory
                budget = need if need <= share else budget
            m_cache = TiledAOCache(m.plan, m.points, m_ext.detach(), budget, dtype=torch.float32,
                                   gradients=False, eval_dtype=torch.float32)
            v_loc1 = torch.fft.irfftn(m.local_pp_g(r), s=m.mesh).reshape(-1) / m.dv
            g.update(m_ext=m_ext.detach(), m_cache=m_cache, v_loc1=v_loc1)
            if self.vdw_mesh is not None:
                g["vdw_ext"] = self.vdw_mesh.prepare(r).detach()
        with t("k0"):
            # graph kept for the force: the pair-RI function stores only positions and the integer plan
            g["k0_x"] = r.clone().requires_grad_(True)
            g["k0_graph"] = self.k0.operator(g["k0_x"], self.lattice).double()
            g["k0"] = g["k0_graph"].detach()
        with t("exchange_setup"):
            if self.tiled_x is None:
                gx = dict(coords=coords, weights=weights, extended=extended, topology=topology, plan=plan, cache=cache)
            else:
                # shared trunk: one position leaf for both grids (their graphs meet in the trunk)
                g["r_xgrid"] = g["r_grid"] if self.trunk_memo is not None else r.clone().requires_grad_(True)
                with torch.set_grad_enabled(self.keep_grid_graph):
                    live_x = self.tiled_x.grid(g["r_xgrid"], self.lattice, self.numbers)
                if self.trunk_memo is not None:
                    self.trunk_memo.clear()
                g["xgrid_live"] = live_x[:3] if self.keep_grid_graph else None
                xc_, xw_, xe_, xt_ = live_x[0].detach(), live_x[1].detach(), live_x[2].detach(), live_x[3]
                with torch.no_grad():
                    xp_ = build_plan(xc_, xe_, extend_table(self.tiled_x.base_table, xt_[1]))
                    # AO backend: the chart's own tiled plan only serves open-orbital point tables (values)
                    gx = dict(coords=xc_, weights=xw_, extended=xe_, topology=xt_, plan=xp_,
                              cache=TiledAOCache(xp_, xc_, xe_, 3e9 if self.exchange_backend == "mo" else 1e9,
                                                 dtype=torch.float32, gradients=self.exchange_backend == "mo",
                                                 eval_dtype=torch.float32))
            if self.exchange_backend == "ao":
                from scripts.periodic_ao_exchange import build_ao_exchange_plan
                from scripts.qm9_b97_tiled import build_shell_table
                a = self.ao_exchange
                chart = self.tiled_x if self.tiled_x is not None else self.tiled
                if getattr(self, "_ao_x_table", None) is None:          # the chart's AO-exchange shell table (fixed)
                    self._ao_x_table = build_shell_table(chart.functional.template.basis, a["ao_threshold"], self.dev)
                table = extend_table(self._ao_x_table, gx["topology"][1])
                gx["ao_plan"] = build_ao_exchange_plan(gx["coords"], gx["weights"], gx["extended"], table,
                                                       self.lattice, self.options, tile_points=a["tile_points"],
                                                       chunk_tiles=a["chunk_tiles"])
            else:
                gx["pair"] = build_pair_plan(gx["coords"], self.lattice, block=self.pair_block,
                                             pair_cutoff=self.options["cutoff"])
                with torch.no_grad():
                    gx["y_minus"] = point_tables(gx["coords"], gx["extended"], gx["plan"], self.l0, cache=gx["cache"],
                                                 threshold=self._table_threshold("reference"))
            g["x_grid"] = gx
        with t("core_cpu_wait"):
            cell, s, h, e_nuc = core_future.result()
            pool.shutdown()
        if self.core_backend == "local":
            g["cell"] = cell                         # S, h, Ewald formed before the grid setup
        else:
            if s is None:
                with t("core_gpu"):
                    s, h = core_matrices(cell, local_part2=not self.mesh_local_part2, backend="gpu")
            g.update(cell=cell, s=T(s), h=T(h), e_nuc=e_nuc)
            if early is not None:
                early(g)
        self.g = g                      # g["x"], g["s_min"]: on first use (_GeometryState)
        return g

    def _table_threshold(self, which, localized=True):
        """Per-tile column screening threshold of a point table (0: dense): Y+ needs localized occupied columns."""
        if not self.screen_tables or not localized:
            return 0.0
        return self.options["plus_threshold" if which == "plus" else "reference_threshold"]

    def ao_options(self, **over):
        """Per-call options of the AO-basis exchange (scripts.periodic_ao_exchange) over the model's exchange options."""
        a = self.ao_exchange
        out = dict(rho_precision=a["rho_precision"], action_precision=a["action_precision"])
        for key in ("launch", "backward"):
            if key in a:
                out[key] = a[key]
        out.update(over)
        return out

    # ------------------------------------------------------------------ Fock build
    @torch.no_grad()
    def cold_orbitals(self):
        """Occupied orbitals of F(P0): the reference-atom superposition (point exchange vanishes at dP = 0)."""
        fock, _, _, _ = self.fock(None, density=self.p0)
        eps, v = torch.linalg.eigh(self.g["x"].mT @ fock @ self.g["x"])
        return (self.g["x"] @ v)[:, :self.nocc]

    @torch.no_grad()
    def rvv10_terms(self, density, rho):
        """rVV10 energy and potential on the electrostatics mesh for the density matrix ``density`` (``rho``: its
        density on that mesh, used when no separate vdW mesh is configured)."""
        if self.vdw_mesh is None:
            return self.rvv10(rho)
        from scripts.periodic_mesh_hartree import fourier_resample
        vm = self.vdw_mesh
        energy, v_fine = self.rvv10(vm.density(density, self.g["vdw_ext"]), vm.mesh)
        return energy, fourier_resample(v_fine, vm.mesh, self.mesh.mesh).to(v_fine.dtype)

    @torch.no_grad()
    def rvv10(self, rho, shape=None):
        """rVV10 energy and mesh potential of a mesh density (CP2K port, FP64 on the GPU): the fused Triton / torch
        evaluation (scripts/periodic_rvv10_fused.py, the same FP64 arithmetic: W64 energy to 4e-16 Ha, 0.14 -> 0.04 s)
        unless ``rvv10_backend`` is "cupy" (the line-by-line port, scripts/periodic_rvv10_cp2k.py)."""
        if self.rvv10_backend == "fused":
            from scripts.periodic_rvv10_fused import rvv10_energy_potential_fused
            energy, v = rvv10_energy_potential_fused(rho.reshape(shape or self.mesh.mesh), self.mesh.cell.cpu().numpy(),
                                                     self.rvv10_kernel)
            return float(energy), v.reshape(-1)
        import cupy as cp
        from scripts.periodic_rvv10_cp2k import rvv10_energy_potential
        torch.cuda.empty_cache()          # its FP64 CuPy work arrays need memory PyTorch may hold in its cache
        vdw = rvv10_energy_potential(cp.from_dlpack(rho.reshape(shape or self.mesh.mesh).contiguous()),
                                     self.mesh.cell.cpu().numpy(), self.rvv10_kernel, xp=cp)
        out = float(vdw.energy), torch.from_dlpack(vdw.potential).reshape(-1).clone()
        del vdw
        cp.get_default_memory_pool().free_all_blocks()      # its FP64 work arrays are GB-sized on large cells
        return out

    @torch.no_grad()
    def fock(self, c_occ, density=None, rvv10_fresh=True, semilocal=True):
        import cupy as cp
        from scripts.periodic_point_exchange import (cholesky_orbitals, point_exchange_action, point_table_adjoint,
                                                     point_tables)
        from scripts.qm9_b97_tiled import b97_pass, features_pass, vjp_pass
        g, t, m = self.g, self.timer, self.mesh
        p = 2.0 * c_occ @ c_occ.mT if density is None else density
        parts = {}
        v_sl = torch.zeros_like(p)
        parts["semilocal"] = 0.0
        if semilocal:                      # (ROKS evaluates its spin-resolved semilocal separately)
            with t("semilocal"):
                from scripts.qm9_b97_tiled import b97_operator_pass
                out = b97_operator_pass(g["plan"], p, g["coords"], g["weights"], g["extended"], self.tiled.points,
                                        0.0, dtype=torch.float32, cache=g["cache"], scatter=self.operator_scatter)
                v_sl = 0.5 * (out["operator"] + out["operator"].mT)
                parts["semilocal"] = float(out["energy"])
        with t("mesh"):
            with t("mesh_density"):
                rho, _ = features_pass(m.plan, p[None], m.points, g["m_ext"], gradient=False, dtype=self.mesh_dtype,
                                       cache=g["m_cache"], kernel=self.mesh_kernels)
                rho = rho[0]
            with t("mesh_poisson"):
                v_h = m.potential(rho)
            if rvv10_fresh or "rvv10" not in g:
                if self.rvv10_carry and self._rvv10_last is not None:
                    g["rvv10"], g["rvv10_rho"] = self._rvv10_last[:2], self._rvv10_last[2]
                else:
                    with t("mesh_rvv10"):
                        g["rvv10"] = self.rvv10_terms(p, rho)
                    g["rvv10_rho"] = rho.clone()
            e_vdw, v_vdw = g["rvv10"]
            # lagged potential: linearized energy, consistent with the Fock (exact rVV10 at convergence)
            e_vdw = e_vdw + m.dv * float(torch.dot(v_vdw.to(rho.dtype), rho - g["rvv10_rho"]))
            v_tot = v_h + g["v_loc1"] + v_vdw
            with t("mesh_operator"):
                p_bar, _, _ = vjp_pass(m.plan, p[None], m.points, g["m_ext"], (m.dv * v_tot)[None], want_density=True,
                                       want_geometry=False, dtype=self.mesh_dtype, cache=g["m_cache"],
                                       scatter=self.operator_scatter, operator=self.mesh_kernels)
            v_mesh = 0.5 * (p_bar[0] + p_bar[0].mT)
            parts["hartree"] = 0.5 * m.dv * float(torch.dot(rho, v_h))
            parts["local_pp1"] = m.dv * float(torch.dot(rho, g["v_loc1"]))
            parts["rvv10"] = e_vdw
            g["v_tot"], g["rho_mesh"], g["v_h"], g["p_mesh"] = v_tot, rho, v_h, p
        v_ace = torch.zeros_like(p)
        parts["exchange_points"] = 0.0
        with t("exchange"):
            if c_occ is not None and self.exchange_backend == "ao":
                from scripts.periodic_ao_exchange import ao_exchange
                e_pts, (v_pts,) = ao_exchange(g["x_grid"]["ao_plan"], [p - self.p0], self.ao_options())
                g["e_pts"] = float(e_pts[0])
                g["v_pts"] = v_pts
                parts["exchange_points"] = g["e_pts"]
                v_ace = v_pts                  # the full operator dE/dP (symmetric)
            elif c_occ is not None:        # dP = 0 (reference density): no point exchange
                gx = g["x_grid"]
                # localized occupied factor L (L L^T = C C^T, L = C U): the per-block column selection is exact to
                # the threshold and the operator action rotates back, (dE/dP) C = ((dE/dP) L) U^T
                lmo = self.localizer(c_occ) if self.options["plus_threshold"] > 0 else c_occ
                y_plus = point_tables(gx["coords"], gx["extended"], gx["plan"], math.sqrt(2.0) * lmo,
                                      cache=gx["cache"], threshold=self._table_threshold("plus", lmo is not c_occ))
                e_pts, act = point_exchange_action(gx["coords"], gx["weights"], y_plus, gx["y_minus"], gx["pair"],
                                                   self.options)
                athr = self.adjoint_threshold * float(act.abs().max()) if self.screen_tables else 0.0
                xi = -0.5 * ALPHA * point_table_adjoint(gx["plan"], act, gx["coords"], gx["extended"], self.nao,
                                                        cache=gx["cache"], threshold=athr) / math.sqrt(2.0)
                g["e_pts"] = float(e_pts)
                # ACE from the localized factor: L = C U with U orthogonal, so xi (L^T xi)^-1 xi^T with xi = K L is
                # the operator built from C; no rotation back to the canonical orbitals
                mmat = lmo.mT @ xi
                mmat = 0.5 * (mmat + mmat.mT)
                v_ace = xi @ torch.linalg.solve(mmat, xi.mT)
                parts["exchange_points"] = float(e_pts)
            v_k0 = -0.5 * ALPHA * g["k0"]
            parts["exchange_k0"] = -0.25 * ALPHA * float((g["k0"] * (2.0 * p - self.p0)).sum())
        parts["one_electron"] = float((p * g["h"]).sum())
        parts["nuclear"] = g["e_nuc"]
        g["fock_nonpoint"] = g["h"] + v_mesh + v_sl + v_k0      # without the point exchange (linear response)
        if self.keep_operators:
            g["operators"] = dict(core=g["h"], mesh=v_mesh, semilocal=v_sl, exchange_k0=v_k0,
                                  exchange_points=0.5 * (v_ace + v_ace.mT))
        fock = g["fock_nonpoint"] + 0.5 * (v_ace + v_ace.mT)
        if self.fock_extra is not None and c_occ is not None:
            v_extra, parts["extra"] = self.fock_extra(c_occ)
            fock = fock + v_extra
        return fock, p, sum(parts.values()), parts

    # ------------------------------------------------------------------ SCF
    def scf(self, c_occ, *, max_cycle=40, tol_grad=1e-5, tol_energy=1e-5, diis_space=8, verbose=False,
            lagged_rvv10=True, fp32_eigh=None, level_shift=0.0):
        """CDIIS SCF.  ``lagged_rvv10``: the rVV10 potential of the first cycle (ASPC-predicted density in MD) is kept
        for the following cycles; rVV10 is re-evaluated exactly at the converged density for energy and forces.
        ``fp32_eigh``: FP32 eigensolver inside the loop (the final diagonalization is FP64); None:
        MLES_SCF_FP32_EIGH, "auto" (default): FP64 on data-centre GPUs (compute capability 8.0 / 9.0 / 10.0, full-rate
        FP64: the converged S0 MD then takes the exact engine's 6 cycles instead of 6-8, one H200 cycle ~0.15 s), FP32
        elsewhere (RTX 5090: the FP64 eigh costs more than the cycle it saves, diis_diag 0.26 -> 0.48 s per step);
        "1" / "0" force FP32 / FP64.  ``level_shift`` (Ha):
        raises the virtual space of the extrapolated Fock (convergence and the final orbitals are unshifted)."""
        g, t = self.g, self.timer
        if fp32_eigh is None:
            value = (os.environ.get("MLES_SCF_FP32_EIGH", "auto") or "auto").strip().lower()
            if value == "auto":
                from scripts.cuda_graph_replay import datacentre_gpu
                fp32_eigh = not datacentre_gpu(self.dev)
            else:
                fp32_eigh = value != "0"
        x, s = g["x"], g["s"]
        fs, es = [], []
        energy_prev, history = None, []
        g.pop("rvv10", None)
        for cycle in range(max_cycle):
            fock, p, energy, parts = self.fock(c_occ, rvv10_fresh=not lagged_rvv10 or cycle == 0)
            with t("diis_diag"):
                # in the orthonormal basis (x = S^-1/2 symmetric): F_o = x F x, the occupied orbitals u = x S c
                # (c = x u) and the commutator x (F P S - S P F) x = 2 (F_o u u^T - u u^T F_o) for P = 2 c c^T, the
                # DIIS extrapolation on the F_o (linear: x (sum c_i F_i) x = sum c_i F_o,i) and only the occupied
                # columns of x v: the same FP64 quantities at ~17 instead of ~45 nao^3-equivalent GFLOP per cycle
                fo_new = x.mT @ fock @ x
                u = x.mT @ (s @ c_occ)
                a_ = fo_new @ u
                comm = 2.0 * (a_ @ u.mT - u @ a_.mT)
                err = float(comm.abs().max())
                fs.append(fo_new); es.append(comm)
                if len(fs) > diis_space:
                    fs.pop(0); es.pop(0)
                n = len(fs)
                b = torch.zeros(n + 1, n + 1, dtype=torch.float64, device=self.dev)
                for i in range(n):
                    for j in range(i + 1):
                        b[i, j] = b[j, i] = (es[i] * es[j]).sum()
                b[n, :n] = b[:n, n] = -1.0
                rhs = torch.zeros(n + 1, dtype=torch.float64, device=self.dev); rhs[n] = -1.0
                scale = b[:n, :n].diagonal().abs().max().clamp_min(1e-300)
                b[:n, :n] /= scale
                coef = torch.linalg.lstsq(b.cpu(), rhs.cpu()).solution[:n].to(self.dev)
                fo = sum(c * f for c, f in zip(coef, fs))
                if level_shift:
                    fo = fo + level_shift * (torch.eye(fo.shape[0], dtype=fo.dtype, device=fo.device) - u @ u.mT)
                if fp32_eigh:
                    eps, v = torch.linalg.eigh(fo.float())
                    v = v.double()
                else:
                    eps, v = torch.linalg.eigh(fo)
                c_new = x @ v[:, :self.nocc]
            history.append(dict(cycle=cycle, energy=energy, error=err))
            if verbose:
                print(json.dumps(dict(cycle=cycle, energy=energy, max_commutator=err)), flush=True)
            converged = err < tol_grad and energy_prev is not None and abs(energy - energy_prev) < tol_energy
            energy_prev = energy
            if converged:
                break
            c_occ = c_new[:, :self.nocc]
        if lagged_rvv10:            # exact rVV10 at the converged density (energy, potential for the force pass)
            with t("rvv10_final"):
                e_vdw, v_vdw = self.rvv10_terms(g["p_mesh"], g["rho_mesh"])
                self._rvv10_last = (e_vdw, v_vdw, g["rho_mesh"].clone())
                energy += e_vdw - parts["rvv10"]
                parts["rvv10"] = e_vdw
                g["v_tot"] = g["v_h"] + g["v_loc1"] + v_vdw
        # final orbitals / energies of the converged Fock (its x F x: the last cycle's F_o)
        eps, v = torch.linalg.eigh(fs[-1])
        c_all = x @ v
        return dict(energy=energy, parts=parts, converged=converged, cycles=cycle + 1, history=history,
                    c_occ=c_all[:, :self.nocc], mo_energy=eps, mo_coeff=c_all, density=p,
                    gap_ev=float(eps[self.nocc] - eps[self.nocc - 1]) * 27.211386)

    @torch.no_grad()
    def scf_direct(self, c_occ, *, max_iter=150, tol_grad=1e-5, memory=10, hessian_floor=0.05, max_step=0.3,
                   noise=2e-6, plateau=(8, 1e-5, 1e-3), verbose=False):
        """Closed-shell direct minimization (the analogue of CP2K's orbital transformation): L-BFGS on the Grassmann
        manifold of occupied subspaces u (c = X u, u^T u = I) with geodesic steps, the orbital-energy-difference
        preconditioner 4 max(e_a - e_i, ``hessian_floor``) and Armijo backtracking on the energy (lagged rVV10,
        linearized, so energy and gradient agree).  It never swaps orbitals across a closing HOMO-LUMO gap, so it
        converges where CDIIS with aufbau occupations runs away (hydrated-electron ESMD near the S1 / S0 gap minimum).
        Convergence: max |Q F u| (the commutator scale of ``scf``) below ``tol_grad``, or an energy plateau
        ``plateau`` = (iterations, spread in Ha, max gradient): where the point exchange is not negative definite on the
        occupied space the ACE inverse amplifies the FP32 noise of F u to ~1e-4 while the energy is converged to 1e-6.
        The returned virtual orbitals and energies (and ``gap_ev``) are those of the Fock without the point exchange
        (MO backend) or of the full Fock (AO backend)."""
        g, t = self.g, self.timer
        x, s = g["x"], g["s"]

        def orthonormal(u):
            lam, w = torch.linalg.eigh(u.mT @ u)
            return u @ (w / lam.sqrt()) @ w.mT

        def evaluate(u, fresh):
            fock, p, energy, parts = self.fock(x @ u, rvv10_fresh=fresh)
            ft = x.mT @ fock @ x
            fu = ft @ u
            return energy, parts, fock, p, ft, 4.0 * (fu - u @ (u.mT @ fu))

        def canonical(u, ft):
            """Occupied energies of the full Fock; virtual ones of the Fock without the point exchange (MO backend:
            ACE is exact only on the occupied space and can put spurious deep levels into the virtual space, which is
            what makes aufbau CDIIS run away, so it must not enter the preconditioner) or of the full Fock (AO
            backend: the operator is the full dE/dP)."""
            eps_o, w = torch.linalg.eigh(u.mT @ ft @ u)
            q = torch.eye(ft.shape[0], dtype=ft.dtype, device=ft.device) - u @ u.mT
            f_np = ft if self.exchange_backend == "ao" else x.mT @ g["fock_nonpoint"] @ x
            eps, v = torch.linalg.eigh((q @ f_np @ q + 1e3 * (u @ u.mT)).float())
            nv = ft.shape[0] - u.shape[1]
            return eps_o, w, eps[:nv].double(), v[:, :nv].double()

        def project(u, v):
            return v - u @ (u.mT @ v)

        u = orthonormal(x.mT @ s @ c_occ)
        g.pop("rvv10", None)
        energy, parts, fock, p, ft, grad = evaluate(u, True)
        pairs, history, converged, evaluations = [], [], False, 1
        for it in range(max_iter):
            err = 0.5 * float(grad.abs().max())
            history.append(dict(cycle=it, energy=energy, error=err, evaluations=evaluations))
            if verbose:
                print(json.dumps(dict(iteration=it, energy=energy, max_commutator=err, evaluations=evaluations)),
                      flush=True)
            if err < tol_grad:
                converged = True
                break
            span, spread, gmax = plateau
            if len(history) > span and err < gmax and \
                    max(h["energy"] for h in history[-span:]) - min(h["energy"] for h in history[-span:]) < spread:
                converged = "plateau"
                break
            with t("direct_step"):
                eps_o, w, eps_v, v = canonical(u, ft)
                denom = 4.0 * (eps_v[:, None] - eps_o[None]).clamp_min(hessian_floor)

                def precondition(r):
                    return v @ ((v.mT @ r @ w) / denom) @ w.mT

                q, coefs = grad.clone(), []
                for s_i, y_i in reversed(pairs):
                    rho = 1.0 / float((y_i * s_i).sum())
                    a_i = rho * float((s_i * q).sum())
                    coefs.append((a_i, rho, s_i, y_i))
                    q = q - a_i * y_i
                r = precondition(q)
                for a_i, rho, s_i, y_i in reversed(coefs):
                    r = r + s_i * (a_i - rho * float((y_i * r).sum()))
                d = -project(u, r)
                slope = float((d * grad).sum())
                if slope >= 0.0:                     # not a descent direction: drop the metric
                    pairs = []
                    d = -project(u, precondition(grad))
                    slope = float((d * grad).sum())
                left, sigma, right = torch.linalg.svd(d, full_matrices=False)
                step = min(1.0, max_step / max(float(sigma.max()), 1e-300))
            for _ in range(8):
                ts = step * sigma
                u_new = orthonormal(u @ right.mT @ (torch.cos(ts)[:, None] * right) + left @ (torch.sin(ts)[:, None] * right))
                e_new, parts_new, fock_new, p_new, ft_new, grad_new = evaluate(u_new, False)
                evaluations += 1
                if e_new <= energy + 1e-4 * step * slope + noise:
                    break
                step *= 0.5
            s_k = project(u_new, step * d)
            y_k = grad_new - project(u_new, grad)
            pairs = [(project(u_new, a), project(u_new, b)) for a, b in pairs]
            if float((s_k * y_k).sum()) > 1e-12:
                pairs = (pairs + [(s_k, y_k)])[-memory:]
            u, energy, parts, fock, p, ft, grad = u_new, e_new, parts_new, fock_new, p_new, ft_new, grad_new
        with t("rvv10_final"):                       # exact rVV10 at the converged density, as in ``scf``
            e_vdw, v_vdw = self.rvv10_terms(g["p_mesh"], g["rho_mesh"])
            self._rvv10_last = (e_vdw, v_vdw, g["rho_mesh"].clone())
            energy += e_vdw - parts["rvv10"]
            parts["rvv10"] = e_vdw
            g["v_tot"] = g["v_h"] + g["v_loc1"] + v_vdw
        eps_o, w, eps_v, v = canonical(u, ft)
        c_o = x @ (u @ w)
        return dict(energy=energy, parts=parts, converged=converged, cycles=evaluations, history=history,
                    c_occ=c_o, mo_energy=torch.cat([eps_o, eps_v]), mo_coeff=torch.cat([c_o, x @ v], 1), density=p,
                    gap_ev=float(eps_v[0] - eps_o[-1]) * 27.211386)

    # ------------------------------------------------------------------ forces
    def k0_force_begin(self, cotangent):
        """Record dE/dK0 = ``cotangent`` (-(alpha / 4)(2 P - P0)) for k0_force_end.  (A K0 helper process on the same
        GPU, overlapping the main thread's force passes, was slower without MPS: the two contexts are time-sliced, and
        every main-thread phase slowed down, RTX 5090 W64 S1 step 1.69 -> 2.36 s; 27 Oct.)"""
        self.g["k0_cot"] = cotangent

    def k0_force_end(self):
        """dE/dR [natm, 3] of the K0 term (FP64)."""
        g = self.g
        return torch.autograd.grad(g["k0_graph"], g["k0_x"], g.pop("k0_cot"))[0]

    def forces(self, c_occ, mo_energy_occ):
        from scripts.periodic_point_exchange import point_exchange_energy, point_tables
        from scripts.m2_tiled_plan import build_plan
        from scripts.qm9_b97_tiled import TiledB97Energy, vjp_pass
        from scripts.w64_tiled_xc import extend_table
        g, t, m = self.g, self.timer, self.mesh
        r0 = g["r"]
        p = 2.0 * c_occ @ c_occ.mT
        w = 2.0 * (c_occ * mo_energy_occ) @ c_occ.mT
        cell = g["cell"]
        out = {}
        self.k0_force_begin(-0.25 * ALPHA * (2.0 * p - self.p0))
        cpu_future, pool = self._core_forces(cell, p, w)
        with t("force_mesh"):
            if self.mesh_force == "fused":      # AO-centre force and the density at p in one mesh pass
                from scripts.pbeh40_fast_roks import mesh_force_pass
                a_bar, rho = mesh_force_pass(m.plan, p, m.dv * g["v_tot"], m.points, g["m_ext"], want_rho=True,
                                             cache=g["m_cache"])
            else:
                _, _, a_bar = vjp_pass(m.plan, p[None], m.points, g["m_ext"], (m.dv * g["v_tot"])[None],
                                       want_density=False, want_geometry=True, dtype=torch.float32)
                from scripts.qm9_b97_tiled import features_pass
                rho = features_pass(m.plan, p[None], m.points, g["m_ext"], gradient=False, dtype=torch.float32,
                                    cache=g["m_cache"])[0][0]
            grad_mesh = torch.zeros_like(r0).index_add_(0, m.parent, a_bar.double())
            out["mesh"] = grad_mesh + m.local_pp_structure_gradient(rho, r0)
        with t("force_grid"):
            if self.trunk_memo is not None and g["grid_live"] is not None:
                # shared trunk: both grids' cotangents in one backward (one pass through the trunk)
                outs, bars = self._grid_force(r0, p, c_occ, semilocal=True, exchange=False, backward=False)
                outs_x, bars_x = self._grid_force(r0, p, c_occ, semilocal=False, exchange=True, backward=False)
                with t("force_grid_backward"):
                    grid_grad = torch.autograd.grad(outs + outs_x, g["r_grid"], bars + bars_x)[0]
            else:
                grid_grad = self._grid_force(r0, p, c_occ, semilocal=True, exchange=self.tiled_x is None)
                if self.tiled_x is not None:
                    grid_grad = grid_grad + self._grid_force(r0, p, c_occ, semilocal=False, exchange=True)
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

    def _core_forces(self, cell, p, w):
        """(core, Pulay, Ewald) gradients of the non-mesh h_core at density p / energy-weighted w: on the GPU now
        (returns (result, None); "local": torch tensors at the prepared geometry), or a host thread overlapping the GPU
        passes (returns (future, pool))."""
        from scripts.periodic_mesh_hartree import core_force_terms
        if self.core_backend == "local":
            with self.timer("force_core_local"):
                return self.one_e.core_force_terms(p, w), None
        kw = dict(local_part2=not self.mesh_local_part2, backend=self.core_backend)
        if self.core_backend == "gpu":
            import cupy as cp
            with self.timer("force_core_gpu"):
                torch.cuda.empty_cache()  # its CuPy PP gradients need memory PyTorch may hold (6.7 GB blocks at W512)
                out = core_force_terms(cell, p, w, **kw)
                cp.get_default_memory_pool().free_all_blocks()
                return out, None
        from concurrent.futures import ThreadPoolExecutor
        pn, wn = p.detach().cpu().numpy(), w.detach().cpu().numpy()
        pool = ThreadPoolExecutor(max_workers=1)
        return pool.submit(core_force_terms, cell, pn, wn, **kw), pool


    def _grid_force(self, r0, p, c_occ, *, semilocal, exchange, backward=True):
        """dE/dR through one learned grid (points, weights, image AO centres) for its terms at fixed P: the semilocal
        functional on the XC grid and / or the point exchange on its grid.  ``backward=False``: the grid outputs and
        their cotangents instead (the shared-trunk force pass sums both grids in one backward)."""
        from scripts.periodic_point_exchange import cholesky_orbitals, point_exchange_energy, point_tables
        g, t = self.g, self.timer
        gset = g if semilocal else g["x_grid"]
        gx = g["x_grid"]
        r, live = (g["r_grid"], g["grid_live"]) if semilocal else (g["r_xgrid"], g["xgrid_live"])
        if live is None:                 # graph not kept (large cells): one more controller forward
            with t("force_grid_forward"), torch.enable_grad():
                live = (self.tiled if semilocal else self.tiled_x).grid(r, self.lattice, self.numbers,
                                                                         gset["topology"])[:3]
        coords, weights, extended = live
        plan = gset["plan"]
        leaves = [v.detach().requires_grad_() for v in (coords, weights, extended)]
        c, wt, ext = leaves
        bars = [torch.zeros_like(v) for v in leaves]
        if semilocal:
            with t("force_semilocal"):
                e_sl = SemilocalFixedP.apply(c, wt, ext, p, plan, self.tiled.points, g["cache"])
                for b, v in zip(bars, torch.autograd.grad(e_sl, leaves)):
                    b += v
        if exchange and self.exchange_backend == "ao":
            from scripts.periodic_ao_exchange import ao_exchange_energy
            with t("force_exchange_points"):
                e_pts = ao_exchange_energy(c, wt, ext, p - self.p0, gx["ao_plan"], self.ao_options(),
                                           value=g.get("e_pts"))
                for b, v in zip(bars, torch.autograd.grad(e_pts, leaves)):
                    b += v
        elif exchange:
            lmo = self.localizer(c_occ) if self.options["plus_threshold"] > 0 else c_occ
            thr_plus = self._table_threshold("plus", lmo is not c_occ)
            with t("force_exchange_points"):
                y_leaves = [point_tables(c, ext, plan, math.sqrt(2.0) * lmo, cache=gx["cache"],
                                         threshold=thr_plus).detach().requires_grad_(),
                            gx["y_minus"].detach().requires_grad_()]
                e_pts = point_exchange_energy(c, wt, *y_leaves, gx["pair"], self.options, value=g.get("e_pts"))
                bx = torch.autograd.grad(e_pts, leaves[:2] + y_leaves)
            with t("force_tables"):
                y_plus = point_tables(c, ext, plan, math.sqrt(2.0) * lmo, cache=gx["cache"], threshold=thr_plus)
                y_minus = point_tables(c, ext, plan, self.l0, cache=gx["cache"],
                                       threshold=self._table_threshold("reference"))
                by = torch.autograd.grad((y_plus, y_minus), (c, ext), bx[2:])
            bars[0] += bx[0] + by[0]
            bars[1] += bx[1]
            bars[2] += by[1]
        if not backward:
            return (coords, weights, extended), bars
        with t("force_grid_backward"):
            # a shared trunk's kept graph serves both grids: keep it for the other grid's backward
            keep = self.trunk_memo is not None and g["grid_live"] is not None
            return torch.autograd.grad((coords, weights, extended), r, bars, retain_graph=keep)[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("record", type=Path)
    p.add_argument("--checkpoint", type=Path, default=Path("runs/m2_joint/c2oo_s4000/best_xc.pt"))
    p.add_argument("--k0-tables", type=Path, default=Path("runs/pbeh40_k0/pair_ri_k0_gth_dzvp_b17.pt"))
    p.add_argument("--rvv10-kernel", type=Path, default=Path("runs/pbeh40_k0/rVV10_kernel_table.dat"))
    p.add_argument("--mesh", type=int, default=161)
    p.add_argument("--width", type=float, default=0.25)
    p.add_argument("--pair-cutoff", type=float, default=8.0)
    p.add_argument("--exchange-checkpoint", type=Path, default=None, help="trained exchange chart")
    p.add_argument("--exchange-rule", type=int, nargs=3, default=[8, 4, 50])
    p.add_argument("--plus-threshold", type=float, default=1e-5, help="0: canonical occupied orbitals, no selection")
    p.add_argument("--scf", action="store_true", help="converge the model SCF from the record orbitals")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--output", type=Path, default=None)
    a = p.parse_args()
    from scripts.w64_records import load_record
    rec = dict(load_record(str(a.record)))
    tick = time.perf_counter()
    model = FastPBEh40(rec, checkpoint=a.checkpoint, k0_tables=a.k0_tables, rvv10_kernel=a.rvv10_kernel, mesh=a.mesh,
                       width=a.width, pair_cutoff=a.pair_cutoff, exchange_checkpoint=a.exchange_checkpoint,
                       exchange_rule=a.exchange_rule, plus_threshold=a.plus_threshold)
    setup_s = time.perf_counter() - tick
    T = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float64, device="cuda")  # noqa: E731
    r = T(rec["positions_angstrom"]) / BOHR_ANG
    mo = T(rec["mo_coeff"])
    nocc = model.nocc
    model.prepare(r)          # warm-up (compilation, caches)
    model.timer.seconds.clear()
    tick = time.perf_counter()
    model.prepare(r)
    if a.scf:
        res = model.scf(mo[:, :nocc], verbose=a.verbose)
        c_occ, eps = res["c_occ"], res["mo_energy"][:nocc]
    else:
        fock, dm, energy, parts = model.fock(mo[:, :nocc])
        c_occ, eps = mo[:, :nocc], T(rec["mo_energy"])[:nocc]
        res = dict(energy=energy, parts=parts, converged=None, cycles=0)
        err = mo.mT @ (fock - T(rec["fock_matrix"])) @ mo * 1000
        res["fock_ov_rmse_mha"] = float(err[:nocc, nocc:].square().mean().sqrt())
        res["fock_oo_rmse_mha"] = float(err[:nocc, :nocc].square().mean().sqrt())
    force, pieces = model.forces(c_occ, eps)
    torch.cuda.synchronize()
    wall = time.perf_counter() - tick
    target = T(rec["forces_total_ha_per_bohr"])
    summary = dict(record=str(a.record), setup_s=round(setup_s, 1), wall_s=round(wall, 2), cycles=res["cycles"],
                   converged=res["converged"], energy_error_mha=1000 * (res["energy"] - float(np.asarray(rec["energy_total_ha"]))),
                   energy_error_mha_per_water=1000 * (res["energy"] - float(np.asarray(rec["energy_total_ha"]))) / (len(model.numbers) / 3),
                   force_rmse_mev_per_ang=float(((force - target) * MEV).square().mean().sqrt()),
                   force_max_mev_per_ang=float(((force - target) * MEV).abs().max()),
                   net_force_mev_per_ang=float((force.sum(0) * MEV).norm()),
                   seconds={k: round(v, 3) for k, v in model.timer.seconds.items()},
                   parts={k: round(v, 6) for k, v in res["parts"].items()})
    for key in ("fock_ov_rmse_mha", "fock_oo_rmse_mha", "gap_ev"):
        if key in res:
            summary[key] = res[key]
    record_parts = dict(one_electron="energy_one_electron_ha", hartree="energy_hartree_ha", semilocal="energy_semilocal_xc_ha",
                        rvv10="energy_rvv10_ha", nuclear="energy_nuclear_repulsion_ha")
    summary["record_parts"] = {k: float(np.asarray(rec[v])) for k, v in record_parts.items()}
    comp = dict(nuclear="force_nuclear_ha_per_bohr", pulay="force_pulay_ha_per_bohr")
    summary["component_force_rmse"] = {k: float(((pieces[k] - T(rec[v])) * MEV).square().mean().sqrt())
                                       for k, v in comp.items()}
    print(json.dumps(summary), flush=True)
    if a.output:
        with a.output.open("a") as f:
            f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
