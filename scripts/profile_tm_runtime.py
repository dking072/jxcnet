#!/usr/bin/env python3
"""Per-stage GPU memory and wall-time profile of the unified runtime on teacher records (TM or M1 checkpoints).

For each complex and mode, in one process (a warm-up complex first absorbs compilation and table mapping):
  force  context (keep_force_graph) -> SCF -> S0 force Lagrangian (the tm_eval_groundstate / MD path)
  tda    context (no force graph) -> SCF -> TDA singlets -> TDA triplets (the tm_eval_tda path)
Every stage records its wall time, peak and resident allocated GPU memory (torch.cuda.max_memory_allocated /
memory_allocated) and the probes of its sub-steps (wrapped runtime functions: time, calls, resident delta, transient
peak above the entry level).  ``--history`` also records the allocator trace (torch.cuda.memory._record_memory_history,
Python stacks; slower: use a separate run for timings) and attributes the live allocations at each stage's peak to their
allocation sites (innermost repository frame) and owners (runtime module).  Results (energies, forces, roots) are
written too, for comparisons between runs.

Usage: profile_tm_runtime.py <checkpoint> --teacher DIR [--teacher DIR] --codes A,B,C [--warmup CODE]
       [--modes force,tda] [--singlets 5] [--triplets 5] [--history] --output out.json
"""
from __future__ import annotations

import os

os.environ.setdefault("MLES_FUNCTIONAL", "b3lyp5")

import argparse  # noqa: E402
import functools  # noqa: E402
import gc  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

GIB = 2 ** 30
HA_EV = 27.211386245988
REPO = str(Path(__file__).resolve().parents[1])

OWNERS = (   # (path fragment, owner) in priority order for the innermost repository frame
    ("pair_ri_exchange", "pair-RI K0"),
    ("qm9_local_one_electron", "local one-electron"),
    ("qm9_tiled_mo_tda", "MO-point TDA tables"),
    ("qm9_k_thc_linear", "THC K"),
    ("qm9_gaussian_cell_j", "cell J"),
    ("qm9_tiled_fock", "tiled Fock / TDA kernel"),
    ("qm9_b97_tiled", "tiled B97 grid"),
    ("smooth_metric", "smooth metric"),
    ("qm9_cs_dense_scf", "dense SCF"),
    ("spectroscopy/tddft", "Davidson"),
    ("qm9_cs_tda", "TDA setup"),
    ("qm9_cs_excited_force", "force Lagrangian"),
    ("restricted_force_state", "Pulay weight"),
    ("equiformer", "trunk"),
    ("qm9_cs_boundary", "model boundary"),
    ("qm9_cs_runtime", "runtime context"),
)


class Probes:
    """Nested timing / memory frames.  torch keeps one global peak counter, so every frame folds the counter into
    the open frames before resetting it: frame.peak is the true peak inside the frame."""

    def __init__(self, torch):
        self.torch = torch
        self.stack = []
        self.stats = {}
        self.patched = []
        self.enabled = True

    def _fold(self):
        m = self.torch.cuda.max_memory_allocated()
        for f in self.stack:
            f["peak"] = max(f["peak"], m)
        return m

    def enter(self, label):
        torch = self.torch
        torch.cuda.synchronize()
        self._fold()
        torch.cuda.reset_peak_memory_stats()
        now = torch.cuda.memory_allocated()
        frame = dict(label=label, start=now, peak=now, tick=time.perf_counter())
        self.stack.append(frame)
        return frame

    def exit(self, frame):
        torch = self.torch
        torch.cuda.synchronize()
        self._fold()
        assert self.stack and self.stack[-1] is frame, "unbalanced probe frames"
        self.stack.pop()
        end = torch.cuda.memory_allocated()
        seconds = time.perf_counter() - frame["tick"]
        torch.cuda.reset_peak_memory_stats()
        for f in self.stack:          # the counter restarts at the current level; outer frames already hold the peak
            f["peak"] = max(f["peak"], frame["peak"])
        path = "/".join([f["label"] for f in self.stack] + [frame["label"]])
        s = self.stats.setdefault(path, dict(calls=0, seconds=0.0, resident_delta_gib=0.0, peak_above_entry_gib=0.0,
                                             peak_gib=0.0, end_gib=0.0))
        s["calls"] += 1
        s["seconds"] += seconds
        s["resident_delta_gib"] += (end - frame["start"]) / GIB
        s["peak_above_entry_gib"] = max(s["peak_above_entry_gib"], (frame["peak"] - frame["start"]) / GIB)
        s["peak_gib"] = max(s["peak_gib"], frame["peak"] / GIB)
        s["end_gib"] = end / GIB
        return dict(seconds=seconds, peak_gib=frame["peak"] / GIB, end_gib=end / GIB, start_gib=frame["start"] / GIB)

    def wrap(self, owner, name, label):
        import inspect
        original = inspect.getattr_static(owner, name) if isinstance(owner, type) else getattr(owner, name)
        static = isinstance(original, staticmethod)
        classmeth = isinstance(original, classmethod)
        func = original.__func__ if (static or classmeth) else original
        probes = self

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # no synchronizing probe inside a CUDA-graph capture (the data-centre SCF captures its Fock build and
            # the TC2 purifier: a synchronize there invalidates the capture and the replayed build is garbage)
            if not probes.enabled or not probes.stack or probes.torch.cuda.is_current_stream_capturing():
                return func(*args, **kwargs)
            frame = probes.enter(label)
            try:
                return func(*args, **kwargs)
            finally:
                probes.exit(frame)
        replacement = staticmethod(wrapper) if static else classmethod(wrapper) if classmeth else wrapper
        setattr(owner, name, replacement)
        self.patched.append((owner, name, original))

    def wrap_path(self, spec, label=None):
        """"module:Class.method" or "module:function"; missing targets are skipped (other code versions)."""
        module_name, attr = spec.split(":")
        try:
            owner = importlib.import_module(module_name)
            parts = attr.split(".")
            for part in parts[:-1]:
                owner = getattr(owner, part)
            if not hasattr(owner, parts[-1]):
                return False
        except (ImportError, AttributeError):
            return False
        self.wrap(owner, parts[-1], label or attr)
        return True


BACKWARD_PROBES = [
    # custom autograd backward nodes of the force Lagrangians (--backward-probes; the rest of a backward is
    # built-in autograd: trunk, point placement, checkpoint recomputation)
    ("scripts.qm9_k_thc_linear:_OverlapRHS", "bw THC overlap RHS"),
    ("scripts.qm9_k_thc_linear:_RichardsonDuals", "bw THC Richardson duals"),
    ("scripts.qm9_k_thc_linear:_THCStream", "bw THC stream"),
    ("scripts.qm9_k_thc_linear:_HalfTHCScalar", "bw THC scalar"),
    ("scripts.qm9_k_thc_linear:_HalfTHCOperator", "bw THC operator"),
    ("scripts.qm9_b97_tiled:TiledB97Energy", "bw B97 energy"),
    ("scripts.qm9_b97_tiled:TiledPointFeatures", "bw point features"),
    ("scripts.qm9_b97_tiled:_NeighbourBecke", "bw Becke"),
    ("scripts.qm9_b97_tiled:_NeighbourSaturation", "bw cell saturation"),
    ("scripts.qm9_local_one_electron:_LiveOverlapFn", "bw live overlap"),
    ("scripts.qm9_tiled_fock:TiledRows", "bw tiled rows"),
    ("scripts.qm9_tiled_fock:TiledOperator", "bw tiled operator"),
    ("scripts.qm9_tiled_fock:TiledRowsBatch", "bw tiled rows batch"),
    ("scripts.qm9_tiled_fock:TiledValueRowsBatch", "bw tiled value rows batch"),
    ("scripts.qm9_tiled_fock:TiledValueRows", "bw tiled value rows"),
    ("scripts.qm9_tiled_fock:TiledValueOperator", "bw tiled value operator"),
    ("scripts.qm9_tiled_fock:TiledDiagonalRows", "bw tiled diagonal rows"),
    ("scripts.qm9_tiled_fock:TiledDiagonalOperator", "bw tiled diagonal operator"),
    ("scripts.qm9_tiled_fock:TiledWeightedOverlap", "bw weighted overlap"),
    ("scripts.qm9_tiled_fock:TiledShiftedRows", "bw tiled shifted rows"),
    ("scripts.tm_bounded:_Recompute", "bw bounded recompute"),
    ("scripts.tm_bounded:_RecomputeVJP", "bw bounded recompute VJP"),
    ("model.hybrid.pair_ri_exchange:_PairRIFunction", "bw pair-RI"),
]


def install_probes(probes, model, backward=False):
    import torch
    if backward:
        for spec, label in BACKWARD_PROBES:
            probes.wrap_path(spec + ".backward", label)
    specs = [
        # context
        ("scripts.qm9_local_one_electron:free_atom_reference", "P0"),
        ("scripts.qm9_local_one_electron:LocalOneElectron.__init__", "local 1e init"),
        ("scripts.qm9_local_one_electron:LocalOneElectron.matrices", "local 1e matrices"),
        ("scripts.qm9_local_one_electron:LocalOverlap.dense_ip", "dense ip"),
        ("scripts.qm9_tiled_fock:TiledWeightedOverlap.apply", "S_grid"),
        ("scripts.qm9_b97_tiled:TiledB97Grid.enable_ao_cache", "tile AO cache"),
        ("scripts.qm9_b97_tiled:TiledCachedCellJ.__init__", "cell J cache"),
        ("scripts.qm9_tiled_fock:TiledFockEngine.__init__", "fused engine"),
        ("scripts.qm9_cs_runtime:References.__init__", "references"),
        ("scripts.qm9_cs_runtime:_pair_ri_reference", "pair-RI evaluator"),
        ("model.hybrid.pair_ri_exchange:PairRIExchangeReference.operator", "pair-RI K0 operator"),
        ("model.hybrid.pair_ri_exchange:PairRIExchangeReference.plan", "pair-RI plan"),
        ("model.hybrid.pair_ri_exchange:PairRIExchangeReference._forward", "pair-RI forward"),
        ("model.hybrid.pair_ri_exchange:PairRIExchangeReference._backward", "pair-RI backward"),
        # SCF
        ("scripts.qm9_cs_runtime:GeometryContext.fock", "fock"),
        ("scripts.qm9_k_thc_linear:_fused_energy_operator", "THC K energy+operator"),
        ("scripts.qm9_tiled_fock:TiledFockEngine.__call__", "tiled B97+J pass"),
        ("scripts.qm9_cs_runtime:GeometryContext.fock_precise", "fock precise"),
        ("scripts.qm9_cs_runtime:GeometryContext.enable_smooth_metric", "smooth metric"),
        ("scripts.qm9_cs_dense_scf:DenseRestrictedSCF.__init__", "SCF frame"),
        # TDA
        ("scripts.qm9_cs_tda:QM9TDA.__init__", "QM9TDA init"),
        ("scripts.qm9_cs_tda:restricted_virtuals", "restricted virtuals"),
        ("scripts.qm9_cs_tda:block_davidson", "davidson"),
        ("scripts.qm9_k_thc_linear:k_tda_action", "THC TDA action"),
        ("scripts.qm9_cs_runtime:k_context_range", "THC TDA range context"),
        ("scripts.qm9_tiled_fock:TiledTDAKernel.__init__", "tiled TDA kernel init"),
        ("scripts.qm9_tiled_fock:TiledTDAKernel.__call__", "tiled TDA kernel"),
        ("scripts.qm9_tiled_mo_tda:MOPointTDAKernel.__init__", "MO-point TDA init"),
        ("scripts.qm9_tiled_mo_tda:MOPointTDAKernel.__call__", "MO-point TDA kernel"),
        ("scripts.qm9_b97_tiled:TiledB97Grid.response", "B97 response"),
        # force
        ("scripts.qm9_cs_excited_force:LiveGeometry.__init__", "live geometry"),
        ("scripts.qm9_cs_excited_force:_point_lagrangian_forces", "point Lagrangian"),
        ("scripts.qm9_cs_excited_force:_assemble_forces", "assemble"),
        ("scripts.qm9_tiled_fock:TiledLiveDensityFunctional.__init__", "live density functional"),
        ("scripts.qm9_tiled_fock:TiledLiveDensityFunctional.point_features", "point features"),
        ("scripts.qm9_tiled_fock:TiledLiveDensityFunctional.point_energy", "point energy"),
        ("scripts.qm9_k_thc_linear:k_spin_operator", "THC K operator"),
        ("scripts.qm9_k_thc_linear:k_tda_quadratic", "THC TDA quadratic"),
        ("scripts.qm9_k_thc_linear:k_context_to", "THC K dtype copy"),
        ("model.hybrid.restricted_force_state:restricted_pulay_density", "ground Pulay W"),
        ("scripts.qm9_local_one_electron:LocalOneElectron.forces", "local 1e forces"),
        ("scripts.qm9_cs_runtime:References.k0_operator_force", "K0 force"),
        ("scripts.qm9_cs_runtime:References.k0_force", "K0 force (runtime)"),
        ("scripts.qm9_cs_runtime:energy_constant", "energy constant"),
    ]
    for spec, label in specs:
        probes.wrap_path(spec, label)
    for name, label in (("features", "trunk features"), ("b97_grid", "B97 live grid"), ("b97_tiled", "B97 tiled grid"),
                        ("k_context", "THC K context"), ("j_tiled", "J grid")):
        if hasattr(model, name):
            probes.wrap(model, name, label)
    # torch.autograd.grad: label by the calling runtime line (the Lagrangian's backward passes)
    original = torch.autograd.grad

    @functools.wraps(original)
    def grad(*args, **kwargs):
        if not probes.enabled or not probes.stack or torch.cuda.is_current_stream_capturing():
            return original(*args, **kwargs)
        caller = sys._getframe(1)
        label = f"autograd.grad@{Path(caller.f_code.co_filename).stem}:{caller.f_lineno}"
        frame = probes.enter(label)
        try:
            return original(*args, **kwargs)
        finally:
            probes.exit(frame)
    torch.autograd.grad = grad


# ---------------------------------------------------------------------------------------------- resident owners
def tensor_bytes(obj, seen, depth=0, max_depth=7):
    """Bytes of the CUDA tensor storages reachable from obj (attributes, containers), each storage counted once."""
    import torch
    if depth > max_depth or obj is None:
        return 0
    if isinstance(obj, (int, float, str, bytes, bool, np.ndarray, type)):
        return 0
    key = id(obj)
    if isinstance(obj, torch.Tensor):
        if not obj.is_cuda:
            return 0
        try:
            if obj.is_sparse:
                return (tensor_bytes(obj._indices(), seen, depth + 1) + tensor_bytes(obj._values(), seen, depth + 1))
            if obj.layout != torch.strided:
                total = 0
                for attr in ("crow_indices", "col_indices", "ccol_indices", "row_indices", "values"):
                    if hasattr(obj, attr):
                        try:
                            total += tensor_bytes(getattr(obj, attr)(), seen, depth + 1)
                        except RuntimeError:
                            pass
                return total
            storage = obj.untyped_storage()
            ptr = storage.data_ptr()
        except (RuntimeError, NotImplementedError):
            return 0
        if ptr in seen:
            return 0
        seen.add(ptr)
        return storage.nbytes()
    if key in seen:
        return 0
    seen.add(key)
    if isinstance(obj, dict):
        return sum(tensor_bytes(v, seen, depth + 1) for v in obj.values())
    if isinstance(obj, (list, tuple, set, frozenset)):
        return sum(tensor_bytes(v, seen, depth + 1) for v in obj)
    if isinstance(obj, torch.nn.Module):
        return 0                                        # model parameters: counted separately
    total = 0
    if hasattr(obj, "__dict__"):
        total += sum(tensor_bytes(v, seen, depth + 1) for v in vars(obj).values())
    for slot in getattr(type(obj), "__slots__", ()) or ():
        if hasattr(obj, slot):
            total += tensor_bytes(getattr(obj, slot), seen, depth + 1)
    return total


def resident_owners(ctx, extra=()):
    """GiB reachable from each top-level attribute of the context (and the process caches), first owner wins."""
    import torch
    seen = set()
    out = {}
    model = getattr(ctx, "model", None)
    if model is not None:
        params = sum(p.untyped_storage().nbytes() for p in _model_tensors(model) if p.is_cuda
                     and not seen.add(p.untyped_storage().data_ptr()))
        out["model parameters"] = params / GIB
        seen.add(id(model))
    for name, value in extra:
        out[name] = tensor_bytes(value, seen) / GIB
    for name, value in sorted(vars(ctx).items()):
        if name == "model":
            continue
        if name == "references" and value is not None:
            for sub, v in sorted(vars(value).items()):
                b = tensor_bytes(v, seen) / GIB
                if b > 1e-4:
                    out[f"references.{sub}"] = b
            continue
        if name == "tape" and value is not None:
            for sub, v in sorted(vars(value).items()):
                b = tensor_bytes(v, seen) / GIB
                if b > 1e-4:
                    out[f"tape.{sub}"] = b
            continue
        b = tensor_bytes(value, seen) / GIB
        if b > 1e-4:
            out[name] = b
    out["(reachable total)"] = sum(v for k, v in out.items())
    out["(allocated)"] = torch.cuda.memory_allocated() / GIB
    out["(unreachable: autograd graphs, caches)"] = out["(allocated)"] - out["(reachable total)"]
    return {k: round(v, 3) for k, v in out.items()}


def _model_tensors(model):
    import torch
    found = []
    modules = model.modules() if callable(getattr(model, "modules", None)) else {}
    values = modules.values() if isinstance(modules, dict) else modules
    for m in values:
        if isinstance(m, torch.nn.Module):
            found.extend(m.parameters())
            found.extend(m.buffers())
    return found


def process_caches():
    """Process-wide runtime caches (pair-RI evaluators and device tables, local one-electron element tables)."""
    from scripts import qm9_cs_runtime, qm9_local_one_electron
    pair = getattr(qm9_cs_runtime, "_PAIR_RI", {})
    evaluators = {k: v for k, v in pair.items() if k != "tables"}
    tables = pair.get("tables")
    runtime = getattr(tables, "__dict__", {}).get("_runtime_cache") if tables is not None else None
    return [("cache: pair-RI device tables", runtime), ("cache: pair-RI evaluators", evaluators),
            ("cache: local 1e element tables", getattr(qm9_local_one_electron, "_TABLES", None))]


# ---------------------------------------------------------------------------------------------- allocator history
class History:
    """Live allocations at each stage's peak from the allocator trace, grouped by allocation site and owner."""

    def __init__(self, torch, max_entries=4_000_000):
        self.torch, self.max_entries = torch, max_entries

    def start(self):
        mem = self.torch.cuda.memory
        mem._record_memory_history(None)
        options = dict(context="all", stacks="python", max_entries=self.max_entries)
        import inspect
        parameters = inspect.signature(mem._record_memory_history).parameters
        if "clear_history" in parameters:                 # the trace of this stage only
            options["clear_history"] = True
        if "skip_actions" in parameters:
            options["skip_actions"] = ["free_completed", "segment_alloc", "segment_free", "segment_map",
                                       "segment_unmap", "snapshot"]
        mem._record_memory_history("all", **options)
        snap = mem._snapshot()
        live = {}
        for seg in snap["segments"]:
            for block in seg["blocks"]:
                if block["state"] == "active_allocated":
                    live[block["address"]] = (block["size"], block.get("frames") or [])
        self.live0 = live

    @staticmethod
    def _site(frames):
        """(site, owner): the innermost repository frame and its owner module."""
        for f in frames:
            name = f.get("filename", "")
            if "profile_tm_runtime" in name:
                continue
            if REPO in name or "/scripts/" in name or "model" in name:
                rel = name.split(REPO + "/")[-1]
                owner = next((o for frag, o in OWNERS if frag in rel), rel)
                return f"{rel}:{f.get('line')} {f.get('name')}", owner
        if frames:
            f = frames[0]
            return f"{Path(f.get('filename', '?')).name}:{f.get('line')} {f.get('name')}", "other"
        return "(no stack: allocated before recording)", "(before recording)"

    def stop(self, top=25):
        mem = self.torch.cuda.memory
        snap = mem._snapshot()
        trace = snap["device_traces"][self.torch.cuda.current_device()]
        live = dict(self.live0)
        total = sum(s for s, _ in live.values())
        best, best_index = total, -1
        for index, event in enumerate(trace):
            action = event["action"]
            if action == "alloc":
                live[event["addr"]] = (event["size"], event.get("frames") or [])
                total += event["size"]
            elif action == "free_requested":
                item = live.pop(event["addr"], None)
                if item is not None:
                    total -= item[0]
            if total > best:
                best, best_index = total, index
        live = dict(self.live0)
        for event in trace[:best_index + 1]:
            if event["action"] == "alloc":
                live[event["addr"]] = (event["size"], event.get("frames") or [])
            elif event["action"] == "free_requested":
                live.pop(event["addr"], None)
        sites, owners = {}, {}
        for size, frames in live.values():
            site, owner = self._site(frames)
            sites[site] = sites.get(site, 0) + size
            owners[owner] = owners.get(owner, 0) + size
        mem._record_memory_history(None)
        return dict(peak_gib=round(best / GIB, 3), trace_events=len(trace), trace_full=len(trace) >= self.max_entries,
                    owners={k: round(v / GIB, 3) for k, v in sorted(owners.items(), key=lambda kv: -kv[1])},
                    sites={k: round(v / GIB, 3) for k, v in sorted(sites.items(), key=lambda kv: -kv[1])[:top]})


# ---------------------------------------------------------------------------------------------- driver
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--teacher", type=Path, action="append", required=True)
    p.add_argument("--codes", required=True)
    p.add_argument("--warmup", default="", help="complexes (comma-separated) run first in every mode (compilation, "
                   "table mapping), not reported")
    p.add_argument("--modes", default="force,tda")
    p.add_argument("--singlets", type=int, default=5)
    p.add_argument("--triplets", type=int, default=5)
    p.add_argument("--history", action="store_true", help="allocator trace attribution at each stage peak")
    p.add_argument("--no-probes", action="store_true")
    p.add_argument("--backward-probes", action="store_true",
                   help="also time the custom autograd backward nodes (synchronized frames inside the force backward)")
    p.add_argument("--scf-tolerance", type=float, default=1e-6)
    p.add_argument("--repeat", type=int, default=1, help="run each (complex, mode) this many times (timing spread)")
    p.add_argument("--md-steps", type=int, default=12, help="mode md: velocity-Verlet steps after the first point "
                   "(300 K Maxwell-Boltzmann start, warm-started SCF from the previous step's density, kept force "
                   "graph and S0 force Lagrangian each step: the scripts/check_lindep_dynamics MD step)")
    p.add_argument("--md-dt-fs", type=float, default=0.5)
    p.add_argument("--keep-caches", action="store_true", help="forces without release_caches (the SCF caches and TDA "
                   "kernels stay through the force; the default drops them after the z-vectors, as the MD drivers)")
    p.add_argument("--md-state", type=int, default=0, help="mode md: the propagated state (0 = S0, n = the n-th TDA "
                   "singlet: SCF, TDA of --md-roots roots, excited-state force Lagrangian of that root each step)")
    p.add_argument("--md-roots", type=int, default=10, help="TDA singlet roots per MD step (--md-state > 0)")
    p.add_argument("--md-warm-tda", choices=("none", "project", "subspace"), default="project",
                   help="Davidson start of each step after the first: the previous step's eigenvectors projected "
                        "onto the new orbitals (plus the solver's diagonal supplements; nonadiabatic_ktsh 'project'), "
                        "or its roots + 4 Ritz vectors of the final subspace, projected, no supplements ('subspace')")
    p.add_argument("--md-warm-z", action="store_true",
                   help="z-vector CG of each step after the first started from the previous step's z on the new orbitals")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--check-energy-constant", action="store_true",
                   help="energy_constant in its GPU local form and the dense CPU form (difference and time)")
    p.add_argument("--torch-profile", default="", help="comma-separated stages (context,scf,force,tda_singlets,...) "
                   "to run under torch.profiler: the top CUDA / CPU ops of the stage in the row")
    p.add_argument("--memory-cap-gib", type=float, default=0.0,
                   help="emulate a smaller GPU: allocator cap (set_per_process_memory_fraction) and mem_get_info "
                        "reporting at most this much (the runtime's free-memory budgets see the small card)")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    from scripts.runtime_model import prepare_runtime
    prepare_runtime(a.checkpoint, "learned")
    try:
        from gpu4pyscf import dft as _gpu  # noqa: F401  (before torch: shared cuSOLVER)
    except ImportError:
        pass
    import torch
    if a.memory_cap_gib:
        cap = a.memory_cap_gib * GIB
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total))
        physical = torch.cuda.mem_get_info

        def mem_get_info(device=None):
            free, _ = physical(device)
            return int(min(free, max(0.0, cap - torch.cuda.memory_reserved()))), int(cap)
        torch.cuda.mem_get_info = mem_get_info
    from scripts.runtime_model import load_runtime_model, release_compositions
    from scripts.qm9_cs_runtime import GeometryContext, lindep_telemetry
    from scripts.qm9_cs_tda import QM9TDA
    from scripts.qm9_cs_excited_force import ground_and_excited_forces
    model, settings, options = load_runtime_model(a.checkpoint, j_mode="learned")
    probes = Probes(torch)
    if not a.no_probes:
        install_probes(probes, model, backward=a.backward_probes)
    history = History(torch) if a.history else None
    records = {}
    for d in a.teacher:
        for path in d.glob("*.npz"):
            records.setdefault(path.stem, path)
    codes = [c for c in a.codes.split(",") if c]
    header = dict(checkpoint=str(a.checkpoint), step=settings.get("step"), family=settings["family"],
                  gpu=torch.cuda.get_device_name(), gpu_total_gib=round(torch.cuda.get_device_properties(0).total_memory
                                                                         / GIB, 2),
                  history=a.history, memory_cap_gib=a.memory_cap_gib,
                  environment={k: v for k, v in os.environ.items() if k.startswith("MLES_")},
                  git=os.popen(f"git -C {REPO} log --oneline -1").read().strip())
    rows = []

    profiled = {x for x in a.torch_profile.split(",") if x}

    def stage(name, row, fn):
        # the allocator's Python stack capture breaks autograd's backward (run_backward returned NULL without setting
        # an exception, torch 2.11): no trace for the force stage, whose sub-steps the probes attribute
        recording = history is not None and name != "force"
        if recording:
            history.start()
        prof = None
        if name in profiled:
            from torch.profiler import ProfilerActivity, profile
            prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False)
            prof.__enter__()
        frame = probes.enter(name)
        try:
            value = fn()
        finally:
            info = probes.exit(frame)
            if prof is not None:
                prof.__exit__(None, None, None)
                averages = prof.key_averages()
                row.setdefault("torch_profile", {})[name] = dict(
                    cuda=averages.table(sort_by="self_cuda_time_total", row_limit=40, max_name_column_width=70),
                    cpu=averages.table(sort_by="self_cpu_time_total", row_limit=25, max_name_column_width=70))
        row["stages"][name] = dict(seconds=round(info["seconds"], 2), peak_gib=round(info["peak_gib"], 3),
                                   end_gib=round(info["end_gib"], 3), start_gib=round(info["start_gib"], 3))
        if recording:
            row["stages"][name]["history"] = history.stop()
        return value

    def run(code, mode, report=True):
        t = np.load(records[code])
        meta = json.loads(str(t["meta"]))
        row = dict(code=code, mode=mode, natoms=int(meta["natoms"]), charge=int(meta["charge"]), stages={})
        probes.stats = {}
        gc.collect()
        torch.cuda.empty_cache()
        row["start_allocated_gib"] = round(torch.cuda.memory_allocated() / GIB, 3)
        tick = time.perf_counter()
        ctx = stage("context", row, lambda: GeometryContext(
            model, t["numbers"], np.asarray(t["positions_ang"]), charge=int(meta["charge"]),
            keep_force_graph=mode == "force", **dict(one_electron=options.get("one_electron", "local"),
                                                     k0_mode=options.get("k0_mode", "pair_ri"))))
        row["nao"] = int(ctx.mol.nao)
        if a.check_energy_constant:          # the GPU local form of energy_constant against the dense CPU integrals
            from scripts.qm9_cs_runtime import energy_constant
            previous = os.environ.get("MLES_ENERGY_CONSTANT_LOCAL")
            values = {}
            for flag in ("1", "0"):
                os.environ["MLES_ENERGY_CONSTANT_LOCAL"] = flag
                tock = time.perf_counter()
                values[flag] = (energy_constant(ctx), round(time.perf_counter() - tock, 3))
            if previous is None:
                os.environ.pop("MLES_ENERGY_CONSTANT_LOCAL", None)
            else:
                os.environ["MLES_ENERGY_CONSTANT_LOCAL"] = previous
            row["energy_constant"] = dict(local_ha=values["1"][0], dense_ha=values["0"][0],
                                          difference_ha=values["1"][0] - values["0"][0],
                                          local_s=values["1"][1], dense_s=values["0"][1])
        row["resident_after_context"] = resident_owners(ctx, process_caches())
        st = stage("scf", row, lambda: ctx.scf(tolerance=a.scf_tolerance, solver=options["solver"],
                                              lindep_threshold=options.get("lindep")))
        row.update(scf_builds=int(ctx.timings.get("fock_builds", 0)), lindep=lindep_telemetry(ctx),
                   scf_residual=float(st.steps[-1].residual_rms) if getattr(st, "steps", None) else None)
        nocc = ctx.mol.nelectron // 2
        eps = st.energies.double().cpu().numpy()
        row.update(homo_ev=float(eps[nocc - 1]) * HA_EV, lumo_ev=float(eps[nocc]) * HA_EV)
        row["resident_after_scf"] = resident_owners(ctx, process_caches())
        row["ctx_timings"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in ctx.timings.items()
                              if isinstance(v, (int, float, str))}
        local = getattr(ctx, "local", None)
        if local is not None:
            row["local_timings"] = {k: round(float(v), 2) for k, v in getattr(local, "timings", {}).items()}
        topology = getattr(getattr(ctx, "k", None), "topology", None)
        if topology is not None:
            row["k_topology"] = dict(natm=topology.natm, points=topology.points, nao=topology.nao, L=topology.L,
                                     L6=topology.L6, npairs=topology.npairs, support_pairs=topology.support_pairs,
                                     gram_iterations=int(getattr(model, "k_gram_iterations", 0)))
        tiled = getattr(ctx, "b97_tiled", None)
        if tiled is not None:
            row["b97_plan"] = dict(points=int(tiled.plan.points), batches=len(tiled.plan.batches),
                                   cached_batches=getattr(tiled.ao_cache, "cached_batches", None))
        jt = getattr(ctx, "j_tiled", None)
        if jt is not None:
            row["j_plan"] = dict(points=int(jt.plan.points), batches=len(jt.plan.batches),
                                 cached_batches=getattr(jt.ao_cache, "cached_batches", None))
        pair = getattr(getattr(ctx, "references", None), "_pair_ri", None)
        if pair is not None:
            row["pair_ri_plan"] = dict(getattr(pair, "last_plan_stats", {}))
        if mode == "force":
            def force():
                tda = QM9TDA(ctx, st)       # as tm_eval_groundstate / check_lindep_dynamics (no roots solved)
                out, timing = ground_and_excited_forces(ctx, st, tda, torch.zeros(0, 1, 1, device=ctx.device),
                                                        release_caches=not a.keep_caches)
                return out, timing
            out, timing = stage("force", row, force)
            row["energy_ha"] = float(out[0]["ground_energy_ha"])
            row["force_ha_bohr"] = np.asarray(out[0]["force"], dtype=np.float64).tolist()
            row["force_timing_ms"] = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in timing.items()}
        else:
            for key, n, triplet in (("singlets", a.singlets, False), ("triplets", a.triplets, True)):
                if not n:
                    continue

                def solve():
                    solver = QM9TDA(ctx, st, triplet=triplet)
                    sol = solver.solve(roots=n, tolerance=1e-5, maximum_subspace=max(200, 24 * n))
                    return [float(w) * HA_EV for w in sol.eigenvalues], getattr(solver, "lindep_threshold", None)
                roots, threshold = stage(f"tda_{key}", row, solve)
                row[f"{key}_ev"] = roots
                row["tda_lindep_threshold"] = threshold
            row["resident_after_tda"] = resident_owners(ctx, process_caches())
        row["seconds"] = round(time.perf_counter() - tick, 2)
        row["probes"] = {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                         for k, v in probes.stats.items()}
        del ctx, st
        gc.collect()
        release_compositions()
        torch.cuda.empty_cache()
        row["leftover_allocated_gib"] = round(torch.cuda.memory_allocated() / GIB, 3)
        gc.collect()
        torch.cuda.empty_cache()
        row["leftover_allocated_gib_second_gc"] = round(torch.cuda.memory_allocated() / GIB, 3)
        if report:
            rows.append(row)
            a.output.parent.mkdir(parents=True, exist_ok=True)
            a.output.write_text(json.dumps(dict(**header, rows=rows), indent=1))
            brief = {k: v for k, v in row.items() if k not in ("probes", "force_ha_bohr")}
            print(json.dumps(brief), flush=True)
        return row

    warm_modes = []
    for mode in a.modes.split(","):
        warm_modes += (["force", "tda"] if a.md_state > 0 else ["force"]) if mode == "md" else [mode]
    for code in [c for c in a.warmup.split(",") if c]:
        for mode in dict.fromkeys(warm_modes):
            try:
                run(code, mode, report=False)
            except torch.cuda.OutOfMemoryError as error:
                print(f"warm-up {code} {mode}: {error}", flush=True)
                probes.stack.clear()
                gc.collect()
                release_compositions()
                torch.cuda.empty_cache()
    def run_md(code, report=True):
        """The MD step of scripts/check_lindep_dynamics: one context (kept force graph), warm-started SCF and S0 force
        Lagrangian per velocity-Verlet step; one row per step."""
        from pyscf.data import elements
        bohr_ang, amu, fs = 0.529177210903, 1822.888486209, 41.341373335
        t = np.load(records[code])
        meta = json.loads(str(t["meta"]))
        numbers = [int(z) for z in t["numbers"]]
        charge = int(meta["charge"])
        x = np.asarray(t["positions_ang"], dtype=np.float64) / bohr_ang
        mass = np.array([elements.MASSES[z] for z in numbers]) * amu
        rng = np.random.default_rng(a.seed)
        v = rng.normal(size=x.shape) * np.sqrt((300.0 / 315775.02480407) / mass)[:, None]
        v -= (mass[:, None] * v).sum(0) / mass.sum()
        dt = a.md_dt_fs * fs
        density, force, v_half = None, None, None
        previous_tda, previous_z = [None], [None]

        def project(stored, occupied, virtual):
            """[k, nocc, nvir] amplitudes of the previous step's orbitals on these: C_o^T S C_o' X C_v'^T S C_v."""
            occ0, vir0, x0 = stored
            s_ao = ctx.overlap.to(occ0.dtype)
            po = occupied.to(occ0.dtype).mT @ s_ao @ occ0
            pv = virtual.to(vir0.dtype).mT @ s_ao @ vir0
            return torch.einsum("ij,kjb,ab->kia", po, x0, pv)
        context_options = dict(one_electron=options.get("one_electron", "local"), k0_mode=options.get("k0_mode", "pair_ri"))
        for step in range(a.md_steps + 1):
            if step:
                v_half = v + 0.5 * dt * force / mass[:, None]
                x = x + dt * v_half
            row = dict(code=code, mode="md", step=step, natoms=len(numbers), charge=charge, stages={})
            probes.stats = {}
            row["start_allocated_gib"] = round(torch.cuda.memory_allocated() / GIB, 3)
            tick = time.perf_counter()
            positions = x * bohr_ang
            ctx = stage("context", row, lambda: GeometryContext(model, numbers, positions, charge=charge,
                                                                keep_force_graph=True, **context_options))
            row["nao"] = int(ctx.mol.nao)
            guess = density
            st = stage("scf", row, lambda: ctx.scf(tolerance=5e-7, solver=options["solver"],
                                                  lindep_threshold=options.get("lindep"), guess=guess))
            row.update(scf_builds=int(ctx.timings.get("fock_builds", 0)), lindep=lindep_telemetry(ctx),
                       precise_builds=int(ctx.timings.get("precise_fock_builds", 0)))
            density = st.density.detach().double().clone()

            tda = QM9TDA(ctx, st)
            amplitudes = torch.zeros(0, 1, 1, device=ctx.device)
            if a.md_state > 0:
                def solve_tda():
                    guess = {}
                    if previous_tda[0] is not None and a.md_warm_tda != "none":
                        guess = dict(initial_vectors=project(previous_tda[0], tda.occupied, tda.virtual).to(
                            tda.gaps.dtype))
                        if a.md_warm_tda == "subspace":
                            guess["initial_dimension"] = int(guess["initial_vectors"].shape[0])
                    return tda.solve(roots=a.md_roots, tolerance=1e-5, maximum_subspace=max(200, 24 * a.md_roots),
                                     return_ritz_block=a.md_roots + 4 if a.md_warm_tda == "subspace" else 0, **guess)
                sol = stage("tda", row, solve_tda)
                vectors = (sol.diagnostics.get("ritz_block", sol.eigenvectors) if a.md_warm_tda == "subspace"
                           else sol.eigenvectors)
                previous_tda[0] = (tda.occupied.detach().double(), tda.virtual.detach().double(),
                                   vectors.detach().double())
                row.update(tda_iterations=int(sol.iterations),
                           tda_vectors=int(sum(sol.diagnostics.get("action_block_sizes", []))),
                           roots_ev=[float(w) * HA_EV for w in sol.eigenvalues])
                amplitudes = sol.eigenvectors[[a.md_state - 1]]

            z_guess = None
            if a.md_state > 0 and a.md_warm_z and previous_z[0] is not None:
                full = tda.full
                z_guess = [project(previous_z[0], full.occupied, full.virtual)[0]]

            def force_stage():
                return ground_and_excited_forces(ctx, st, tda, amplitudes, z_guess=z_guess,
                                                 release_caches=not a.keep_caches)
            out, timing = stage("force", row, force_stage)
            if a.md_state > 0 and "z_vector" in out[0]:
                full = tda.full
                previous_z[0] = (full.occupied.detach().double(), full.virtual.detach().double(),
                                 out[0]["z_vector"].detach().double()[None])
            new_force = np.asarray(out[0]["force"], dtype=np.float64)
            if step:
                v = v_half + 0.5 * dt * new_force / mass[:, None]
            force = new_force
            row["energy_ha"] = float(out[0]["energy_ha" if a.md_state > 0 else "ground_energy_ha"])
            row["ground_energy_ha"] = float(out[0]["ground_energy_ha"])
            if a.md_state > 0:
                row["z_iterations"] = int(out[0].get("z_iterations", 0))
                row["state_timing_ms"] = {k: round(float(v_), 1) for k, v_ in (out[0].get("timing_ms") or {}).items()}
            row["force_ha_bohr"] = new_force.tolist()
            row["force_timing_ms"] = {k: (round(v_, 1) if isinstance(v_, float) else v_) for k, v_ in timing.items()}
            row["seconds"] = round(time.perf_counter() - tick, 2)
            row["probes"] = {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v_.items()}
                             for k, v_ in probes.stats.items()}
            del ctx, st, out, tda, amplitudes
            torch.cuda.empty_cache()
            if report:
                rows.append(row)
                a.output.parent.mkdir(parents=True, exist_ok=True)
                a.output.write_text(json.dumps(dict(**header, rows=rows), indent=1))
                print(json.dumps({k: v_ for k, v_ in row.items() if k not in ("probes", "force_ha_bohr")}), flush=True)
        gc.collect()
        release_compositions()
        torch.cuda.empty_cache()

    for code in codes:
        for mode in a.modes.split(","):
            for _ in range(a.repeat):
                try:
                    if mode == "md":
                        run_md(code)
                        continue
                    run(code, mode)
                except torch.cuda.OutOfMemoryError as error:   # record and continue (the context is freed here)
                    probes.stack.clear()
                    gc.collect()
                    torch.cuda.empty_cache()
                    rows.append(dict(code=code, mode=mode, error=f"OOM: {str(error)[:300]}"))
                    a.output.write_text(json.dumps(dict(**header, rows=rows), indent=1))
                    print(json.dumps(rows[-1]), flush=True)
                    release_compositions()
                    gc.collect()
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
