#!/usr/bin/env python3
"""Per-stage wall time, GPU memory and launch profile of the M1 S1 frame on F4-format frames.

The frame is the F4 / kTSH model frame (scripts/organics_force_audit.py run --engines model: the ModelEngine of
scripts/nonadiabatic_ktsh.py, a cold SCF, the TDA roots and the analytic force of the state).  Per frame, in one
process and in the order of the frames file (as organics_force_audit):
  1. one untimed warm-up call per (roots, atoms) (compilation, composition tables);
  2. --repeat timed calls (synchronized): total, the engine's stage times (context / SCF / TDA / force), Fock builds,
     TDA vectors, peak allocated GPU memory, energies and force (for before / after comparisons);
  3. --probes: one call with the synchronizing probes of scripts/profile_tm_runtime (sub-step times and peaks);
  4. --torch-profile: one call under torch.profiler with record_function ranges on the stages and sub-steps (their
     CPU and GPU time without added synchronization), the top CUDA / CPU ops, kernel-launch, copy and synchronization
     counts and the GPU busy time against the wall time (latency- or GPU-bound).

Usage:
  profile_m1_frames.py run <checkpoint> frames.json --output out.json [--tags a,b] [--repeat 3] [--probes]
                       [--torch-profile] [--trace-dir DIR]
  profile_m1_frames.py compare ref.json test.json [more.json ...]     # forces, energies, roots, times per frame
  profile_m1_frames.py table out.json [...]                           # per-stage medians
"""
from __future__ import annotations

import argparse
import functools
import re
import gc
import json
import os
import sys
from pathlib import Path
import time

import numpy as np

HA_EV = 27.211386245988
MEV_ANG = 1000 * HA_EV / 0.529177210903          # Ha/bohr -> meV/A
GIB = 2 ** 30
REPO = str(Path(__file__).resolve().parents[1])

# record_function ranges of the torch.profiler call: stages and the sub-steps worth separating
RANGES = (
    ("scripts.qm9_cs_runtime:GeometryContext.__init__", "stage:context"),
    ("scripts.qm9_cs_runtime:GeometryContext.scf", "stage:scf"),
    ("scripts.qm9_cs_tda:QM9TDA.solve", "stage:tda_solve"),
    ("scripts.qm9_cs_excited_force:ground_and_excited_forces", "stage:force"),
    ("scripts.qm9_local_one_electron:free_atom_reference", "ctx:P0"),
    ("scripts.qm9_local_one_electron:LocalOneElectron.__init__", "ctx:local 1e init"),
    ("scripts.qm9_local_one_electron:LocalOneElectron.matrices", "ctx:local 1e matrices"),
    ("scripts.qm9_cs_runtime:References.__init__", "ctx:references"),
    ("scripts.qm9_b97_tiled:TiledB97Grid.enable_ao_cache", "ctx:tile AO cache"),
    ("scripts.qm9_tiled_fock:TiledFockEngine.__init__", "ctx:fused engine"),
    ("scripts.qm9_cs_runtime:GeometryContext.fock", "scf:fock"),
    ("scripts.qm9_k_thc_linear:_fused_energy_operator", "scf:THC K"),
    ("scripts.qm9_tiled_fock:TiledFockEngine.__call__", "scf:tiled B97+J"),
    ("scripts.qm9_cs_dense_scf:DenseRestrictedSCF.__init__", "scf:frame"),
    ("scripts.qm9_cs_tda:QM9TDA.__init__", "tda:init"),
    ("scripts.qm9_cs_tda:block_davidson", "tda:davidson"),
    ("scripts.qm9_k_thc_linear:k_tda_action", "tda:THC action"),
    ("scripts.qm9_tiled_mo_tda:MOPointTDAKernel.__init__", "tda:MO-point init"),
    ("scripts.qm9_tiled_mo_tda:MOPointTDAKernel.__call__", "tda:MO-point kernel"),
    ("scripts.qm9_cs_excited_force:_point_lagrangian_forces", "force:point Lagrangian"),
    ("scripts.qm9_cs_excited_force:_assemble_forces", "force:assemble"),
    ("model.hybrid.restricted_force_state:restricted_pulay_density", "force:Pulay W"),
    ("scripts.qm9_local_one_electron:LocalOneElectron.forces", "force:local 1e"),
    ("scripts.qm9_cs_runtime:References.k0_operator_force", "force:K0"),
    ("scripts.qm9_b97_tiled:TiledCachedCellJ.__init__", "ctx:cell J cache"),
    ("scripts.qm9_cs_runtime:spurious_low_virtuals", "scf:spurious virtuals"),
    ("scripts.qm9_cs_dense_scf:DenseRestrictedSCF.occupied", "scf:occupied"),
    ("scripts.qm9_cs_dense_scf:DenseRestrictedSCF._diis", "scf:DIIS"),
    ("scripts.qm9_cs_tda:QM9TDA._build_kernels", "tda:build kernels"),
    ("scripts.qm9_cs_tda:QM9TDA.preconditioner_diagonal", "tda:preconditioner"),
    ("scripts.qm9_cs_excited_force:LiveGeometry.__init__", "force:live geometry"),
    ("scripts.qm9_cs_force_terms:pcg", "force:z-vector"),
    ("scripts.qm9_tiled_fock:TiledLiveDensityFunctional.point_features", "force:point features"),
)


def _resolve(spec):
    import importlib
    module_name, attr = spec.split(":")
    try:
        owner = importlib.import_module(module_name)
        parts = attr.split(".")
        for part in parts[:-1]:
            owner = getattr(owner, part)
        if not hasattr(owner, parts[-1]):
            return None
    except (ImportError, AttributeError):
        return None
    return owner, parts[-1]


class Ranges:
    """record_function wrappers (no synchronization) on runtime functions; active only while ``on``."""

    def __init__(self, model=None):
        import inspect
        import torch
        self.on = False
        self.patched = []
        if model is not None:            # the model's context builders (instance attributes)
            for name, label in (("features", "ctx:trunk features"), ("b97_grid", "ctx:B97 live grid"),
                                ("b97_tiled", "ctx:B97 tiled grid"), ("k_context", "ctx:THC K context"),
                                ("j_tiled", "ctx:J grid")):
                if hasattr(model, name):
                    func = getattr(model, name)
                    ranges = self

                    def make_bound(func, label):
                        @functools.wraps(func)
                        def wrapper(*args, **kwargs):
                            if not ranges.on:
                                return func(*args, **kwargs)
                            with torch.profiler.record_function(label):
                                return func(*args, **kwargs)
                        return wrapper
                    setattr(model, name, make_bound(func, label))
        for spec, label in RANGES:
            found = _resolve(spec)
            if found is None:
                continue
            owner, name = found
            original = inspect.getattr_static(owner, name) if isinstance(owner, type) else getattr(owner, name)
            static = isinstance(original, staticmethod)
            func = original.__func__ if static else original
            ranges = self

            def make(func, label):
                @functools.wraps(func)
                def wrapper(*args, **kwargs):
                    if not ranges.on:
                        return func(*args, **kwargs)
                    with torch.profiler.record_function(label):
                        return func(*args, **kwargs)
                return wrapper
            wrapper = make(func, label)
            setattr(owner, name, staticmethod(wrapper) if static else wrapper)
            self.patched.append((owner, name, original))


LAUNCH_NAMES = ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernelEx",
                "cudaLaunchCooperativeKernel", "cudaGraphLaunch")
RANGE_PREFIXES = ("stage:", "ctx:", "scf:", "tda:", "force:")


def _timeline(prof, skip=()):
    """(merged device busy intervals [(start, end)], prefix sums, sorted launch times, sorted sync / copy times,
    range instances [(label, start, end)]) from the profiler events (one time base for CPU and device events)."""
    import torch
    spans, launches, syncs, copies, ranges = [], [], [], [], []
    for e in prof.events():
        start, end = e.time_range.start, e.time_range.end
        name = e.name
        if getattr(e, "device_type", None) == torch.autograd.DeviceType.CUDA:
            if not name.startswith(RANGE_PREFIXES + tuple(skip)):   # (kineto's GPU-side copies of the user ranges)
                spans.append((start, end))
            continue
        if name in LAUNCH_NAMES:
            launches.append(start)
        elif "Synchronize" in name:
            syncs.append(start)
        elif name.startswith(("cudaMemcpy", "cuMemcpy")):
            copies.append(start)
        elif name.startswith(RANGE_PREFIXES):
            ranges.append((name, start, end))
    spans.sort()
    merged = []
    for s, t in spans:
        if merged and s <= merged[-1][1]:
            if t > merged[-1][1]:
                merged[-1][1] = t
        else:
            merged.append([s, t])
    prefix = [0.0]
    for s, t in merged:
        prefix.append(prefix[-1] + t - s)
    return merged, prefix, sorted(launches), sorted(syncs), sorted(copies), ranges, len(spans)


def _busy(merged, prefix, start, end):
    """Device busy time inside [start, end]."""
    import bisect
    if not merged or end <= start:
        return 0.0
    starts = [m[0] for m in merged] if not hasattr(_busy, "_cache") or _busy._cache[0] is not merged else _busy._cache[1]
    _busy._cache = (merged, starts)
    i = bisect.bisect_right(starts, start) - 1
    j = bisect.bisect_left(starts, end)          # intervals with index < j start before end
    total = 0.0
    lo = max(i, 0)
    if j - lo <= 2:
        for s, t in merged[lo:j]:
            total += max(0.0, min(t, end) - max(s, start))
        return total
    total = prefix[j] - prefix[lo + 1]           # full intervals lo+1 .. j-1, then clip both ends
    s, t = merged[lo]
    total += max(0.0, min(t, end) - max(s, start))
    s, t = merged[j - 1]
    total -= (t - s)
    total += max(0.0, min(t, end) - max(s, start))
    return total


def _count(times, start, end):
    import bisect
    return bisect.bisect_left(times, end) - bisect.bisect_left(times, start)


def _summarize_profile(prof, wall_s, top=40):
    merged, prefix, launches, syncs, copies, instances, device_events = _timeline(prof)
    ranges = {}
    for name, start, end in instances:
        r = ranges.setdefault(name, dict(calls=0, wall_s=0.0, gpu_busy_s=0.0, launches=0, syncs=0, copies=0))
        r["calls"] += 1
        r["wall_s"] += (end - start) / 1e6
        r["gpu_busy_s"] += _busy(merged, prefix, start, end) / 1e6
        r["launches"] += _count(launches, start, end)
        r["syncs"] += _count(syncs, start, end)
        r["copies"] += _count(copies, start, end)
    for r in ranges.values():
        r["wall_s"], r["gpu_busy_s"] = round(r["wall_s"], 4), round(r["gpu_busy_s"], 4)
    gpu_us = prefix[-1]
    averages = prof.key_averages()
    return dict(wall_s=round(wall_s, 4), gpu_busy_s=round(gpu_us / 1e6, 4), device_events=device_events,
                gpu_busy_fraction=round(gpu_us / 1e6 / wall_s, 3), kernel_launches=len(launches),
                memcpy_calls=len(copies), synchronize_calls=len(syncs), ranges=ranges,
                cuda_table=averages.table(sort_by="self_cuda_time_total", row_limit=top, max_name_column_width=80),
                cpu_table=averages.table(sort_by="self_cpu_time_total", row_limit=25, max_name_column_width=80))


def _site(event):
    """Innermost repository Python frame above a profiler op ("path(line): function"; kineto records the Python
    frames as parent events with with_stack=True), or None."""
    parent = event.cpu_parent
    while parent is not None:
        name = parent.name
        name = name.replace(REPO + "/", "")
        if ".py(" in name and "profile_m1_frames" not in name:
            for root in ("scripts/", "model/", "model/", "third_party/"):
                at = name.find(root)          # (absolute paths of another checkout: cut at the repository root)
                if at == 0 or (at > 0 and name[at - 1] == "/" and "site-packages" not in name[:at]):
                    return name[at:]
        parent = parent.cpu_parent
    return None


def _stack_attribution(prof, wall_s, top=60):
    """Per innermost repository source line and per function: the aten ops issued there, their kernel launches and
    device time (kernels correlated to the op), CPU self time.  Built-in autograd backward ops carry no Python stack
    (the autograd thread): their rows are "<backward> <op>"."""
    import bisect
    import torch
    lines, functions, staged = {}, {}, {}
    samples = []
    events = prof.events()
    stages = sorted((e.time_range.start, e.time_range.end, e.name[6:]) for e in events
                    if e.name.startswith("stage:") and getattr(e, "device_type", None) != torch.autograd.DeviceType.CUDA)
    starts = [s for s, _, _ in stages]

    def stage_of(t):
        i = bisect.bisect_right(starts, t) - 1
        return stages[i][2] if i >= 0 and t <= stages[i][1] else "other"
    for e in events:
        if getattr(e, "device_type", None) == torch.autograd.DeviceType.CUDA:
            continue
        kernels = getattr(e, "kernels", None) or []
        device_us = sum(getattr(k, "duration", 0) for k in kernels)
        if not e.name.startswith(("aten::", "triton_")) and not kernels:
            continue
        if e.name.startswith(("cuda", "cu")) or (e.cpu_parent is not None
                                                 and e.cpu_parent.name.startswith(("aten::", "triton_"))):
            continue                       # count top-level ops only (their children's kernels roll up below)
        total_kernels, total_us = 0, 0.0
        stack = [e]
        while stack:
            x = stack.pop()
            ks = getattr(x, "kernels", None) or []
            total_kernels += len(ks)
            total_us += sum(getattr(k, "duration", 0) for k in ks)
            stack.extend(x.cpu_children)
        site = _site(e)
        if site is None and len(samples) < 5 and e.name == "aten::mul":
            chain, parent = [], e.cpu_parent
            while parent is not None and len(chain) < 12:
                chain.append(parent.name[:160])
                parent = parent.cpu_parent
            samples.append(chain)
        key = site if site is not None else f"<no repo frame> {e.name}"
        function = re.sub(r"\(\d+\)", "", key)
        for table, k in ((lines, key), (functions, function),
                         (staged.setdefault(stage_of(e.time_range.start), {}), function)):
            r = table.setdefault(k, [0, 0, 0.0, 0.0])
            r[0] += 1
            r[1] += total_kernels
            r[2] += total_us
            r[3] += e.cpu_time_total
    def fmt(table, n=top):
        rows = sorted(table.items(), key=lambda kv: -kv[1][2])[:n]
        by_launch = sorted(table.items(), key=lambda kv: -kv[1][1])[:n]
        out = lambda rr: [dict(site=k, ops=v[0], kernels=v[1], device_s=round(v[2] / 1e6, 4),
                               cpu_s=round(v[3] / 1e6, 4)) for k, v in rr]
        return dict(by_device=out(rows), by_kernels=out(by_launch))
    stage_tables = {name: dict(fmt(table, 30), ops=sum(v[0] for v in table.values()),
                               kernels=sum(v[1] for v in table.values()),
                               device_s=round(sum(v[2] for v in table.values()) / 1e6, 4))
                    for name, table in staged.items()}
    return dict(wall_s=round(wall_s, 4), lines=fmt(lines), functions=fmt(functions), stages=stage_tables,
                unattributed_samples=samples)


CENSUS_PREFIXES = ("scripts.", "model.", "model.")
CENSUS_SKIP = ("scripts.profile_m1_frames", "scripts.profile_tm_runtime", "scripts.runtime_model")


class Census:
    """--census: every function and method of the repository modules loaded in the process wrapped in a
    record_function range "fn:<module>.<qualname>" (active only while ``on``; skipped while dynamo traces), so that
    one torch.profiler call attributes kernel launches, device time and host time to the innermost repository
    function without Python stacks.  Kernels of built-in backward nodes
    are attributed through the autograd sequence number to the range of the forward op that created the node
    ("bwd <label>").  Installed before the warm-up so compiled code traces through the (inactive) wrappers."""

    def __init__(self):
        self.on = False
        self.originals = {}          # id(original) -> (original, wrapper)
        self.modules = set()

    def _wrap(self, func, label):
        import torch
        census, record = self, torch.profiler.record_function
        compiling = torch.compiler.is_compiling

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if compiling() or not census.on:
                return func(*args, **kwargs)
            with record(label):
                return func(*args, **kwargs)
        self.originals[id(func)] = (func, wrapper)
        return wrapper

    def install(self):
        import inspect
        modules = [(name, m) for name, m in list(sys.modules.items())
                   if m is not None and name.startswith(CENSUS_PREFIXES) and not name.startswith(CENSUS_SKIP)
                   and str(getattr(m, "__file__", "") or "").startswith(REPO)]
        wrapped = 0
        for name, module in modules:
            if name in self.modules:
                continue
            self.modules.add(name)
            short = name.split(".", 1)[-1]
            for attr, value in list(vars(module).items()):
                if inspect.isfunction(value) and value.__module__ == name and id(value) not in self.originals:
                    if inspect.isgeneratorfunction(inspect.unwrap(value)):
                        continue
                    setattr(module, attr, self._wrap(value, f"fn:{short}.{value.__qualname__}"))
                    wrapped += 1
                elif inspect.isclass(value) and value.__module__ == name:
                    for member_name, member in list(vars(value).items()):
                        if member_name.startswith("__") and member_name not in ("__init__", "__call__"):
                            continue
                        kind = (staticmethod if isinstance(member, staticmethod) else
                                classmethod if isinstance(member, classmethod) else None)
                        func = member.__func__ if kind is not None else member
                        if not inspect.isfunction(func) or id(func) in self.originals:
                            continue
                        if inspect.isgeneratorfunction(inspect.unwrap(func)):
                            continue
                        w = self._wrap(func, f"fn:{short}.{func.__qualname__}")
                        setattr(value, member_name, kind(w) if kind is not None else w)
                        wrapped += 1
        # from-imports: module globals that alias a wrapped function
        for name, module in list(sys.modules.items()):
            if module is None or not name.startswith(CENSUS_PREFIXES):
                continue
            for attr, value in list(vars(module).items()):
                if inspect.isfunction(value) and id(value) in self.originals:
                    original, wrapper = self.originals[id(value)]
                    if value is original:
                        setattr(module, attr, wrapper)
        return wrapped


def _census_summary(prof, wall_s, top=80):
    """Launches, device time and exclusive host time per innermost "fn:" range (see Census)."""
    import torch
    events = prof.events()
    cuda = torch.autograd.DeviceType.CUDA
    cpu_events = [e for e in events if getattr(e, "device_type", None) != cuda]
    forward = {}
    for e in cpu_events:
        if e.sequence_nr >= 0 and not e.name.startswith("autograd::engine::evaluate_function") \
                and (e.thread, e.sequence_nr) not in forward:
            forward[(e.thread, e.sequence_nr)] = e
    memo = {}
    prefix = "autograd::engine::evaluate_function: "

    def label_of(e, depth=0):
        key = id(e)
        if key in memo:
            return memo[key]
        p, out = e, "<none>"
        while p is not None:
            n = p.name
            if n.startswith("fn:"):
                out = n[3:]
                break
            if n.startswith(prefix):
                f = forward.get((p.fwd_thread, p.sequence_nr))
                base = label_of(f, depth + 1) if (f is not None and depth < 8) else "?"
                out = "bwd " + base
                break
            if n.startswith(RANGE_PREFIXES):
                out = n
                break
            p = p.cpu_parent
        memo[key] = out
        return out

    def stage_of(e):
        p = e
        while p is not None:
            if p.name.startswith("stage:"):
                return p.name[6:]
            p = p.cpu_parent
        return "other"
    table = {}

    def row(label):
        return table.setdefault(label, dict(launches=0, kernels=0, device_s=0.0, host_s=0.0, calls=0, copies=0,
                                            copy_s=0.0, syncs=0, sync_s=0.0))
    launch_events = [e for e in cpu_events if e.name in LAUNCH_NAMES]
    with_kernels = sum(1 for e in launch_events if getattr(e, "kernels", None))
    stages = {}
    for e in launch_events:
        label = label_of(e)
        r = row(label)
        r["launches"] += 1
        st = stages.setdefault(stage_of(e), dict(launches=0, device_s=0.0))
        st["launches"] += 1
        if with_kernels:
            ks = getattr(e, "kernels", None) or []
            r["kernels"] += len(ks)
            dur = sum(getattr(k, "duration", 0) for k in ks) / 1e6
            r["device_s"] += dur
            st["device_s"] += dur
    for e in cpu_events:          # host-side copies (D2H waits, small H2D tables) and synchronizations
        name = e.name
        kind = ("copies" if name.startswith(("cudaMemcpy", "cuMemcpy")) else
                "syncs" if "Synchronize" in name else None)
        if kind is None:
            continue
        r = row(label_of(e))
        r[kind] += 1
        seconds = (e.time_range.end - e.time_range.start) / 1e6
        r["copy_s" if kind == "copies" else "sync_s"] += seconds
        # the torch op that issued it (the nearest non-runtime ancestor), per function
        op = e.cpu_parent
        while op is not None and op.name.startswith(("cuda", "cu")):
            op = op.cpu_parent
        ops = r.setdefault(kind[:-1] + "_ops", {})
        key = op.name if op is not None else "<none>"
        count, total = ops.get(key, (0, 0.0))
        ops[key] = (count + 1, round(total + seconds, 6))
    if not with_kernels:          # kernels attached to the ops: leaf events with kernels
        for e in cpu_events:
            ks = getattr(e, "kernels", None) or []
            if not ks or e.name in LAUNCH_NAMES:
                continue
            if any(getattr(c, "kernels", None) for c in e.cpu_children):
                continue
            r = row(label_of(e))
            r["kernels"] += len(ks)
            dur = sum(getattr(k, "duration", 0) for k in ks) / 1e6
            r["device_s"] += dur
            stages.setdefault(stage_of(e), dict(launches=0, device_s=0.0))["device_s"] += dur

    def nearest_ranges(e):
        out, stack = [], list(e.cpu_children)
        while stack:
            c = stack.pop()
            if c.name.startswith("fn:") or c.name.startswith(prefix):
                out.append(c)
            else:
                stack.extend(c.cpu_children)
        return out
    callers = {}
    for e in cpu_events:
        if e.name.startswith("fn:") or e.name.startswith(prefix):
            label = e.name[3:] if e.name.startswith("fn:") else label_of(e)
            duration = (e.time_range.end - e.time_range.start) / 1e6
            inner = sum((c.time_range.end - c.time_range.start) / 1e6 for c in nearest_ranges(e))
            r = row(label)
            r["host_s"] += max(0.0, duration - inner)
            if e.name.startswith("fn:"):
                r["calls"] += 1
                parent = label_of(e.cpu_parent) if e.cpu_parent is not None else "<none>"
                key = f"{label} <- {parent}"
                callers[key] = callers.get(key, 0) + 1
    merged, pre, *_ = _timeline(prof, skip=("fn:",))
    rows = [dict(label=k, **{kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in v.items()})
            for k, v in table.items()]
    by = lambda key: sorted(rows, key=lambda r: -r[key])[:top]
    return dict(wall_s=round(wall_s, 4), gpu_busy_s=round(pre[-1] / 1e6, 4), launches=len(launch_events),
                launch_events_with_kernels=with_kernels,
                stages={k: dict(launches=v["launches"], device_s=round(v["device_s"], 4)) for k, v in stages.items()},
                by_launches=by("launches"), by_device=by("device_s"), by_host=by("host_s"),
                by_copies=by("copies"), by_sync=by("sync_s"),
                idle=_idle_attribution(cpu_events, merged, label_of, top=top),
                runtime_api=_runtime_api_table(cpu_events, label_of),
                callers=dict(sorted(callers.items(), key=lambda kv: -kv[1])[:400]))


def _runtime_api_table(cpu_events, label_of, top=40):
    """CUDA runtime / driver API calls other than kernel launches (allocations, frees, mappings, synchronizations,
    graph instantiation, copies): count, total and maximum host seconds, and the functions that issued the slowest."""
    table = {}
    for e in cpu_events:
        name = e.name
        if not name.startswith(("cuda", "cu")) or name in LAUNCH_NAMES or name.startswith("cuda::"):
            continue
        seconds = (e.time_range.end - e.time_range.start) / 1e6
        r = table.setdefault(name, dict(count=0, total_s=0.0, max_s=0.0, by=dict()))
        r["count"] += 1
        r["total_s"] += seconds
        r["max_s"] = max(r["max_s"], seconds)
        if seconds > 2e-4:
            label = label_of(e)
            count, total = r["by"].get(label, (0, 0.0))
            r["by"][label] = (count + 1, round(total + seconds, 6))
    rows = sorted(table.items(), key=lambda kv: -kv[1]["total_s"])[:top]
    return [dict(name=k, count=v["count"], total_s=round(v["total_s"], 5), max_s=round(v["max_s"], 5),
                 slow_by=dict(sorted(v["by"].items(), key=lambda kv: -kv[1][1])[:8])) for k, v in rows]


def _idle_attribution(cpu_events, merged, label_of, *, top=80, bin_us=2.0):
    """Device idle time attributed to what the host was doing meanwhile: the frame is painted on bin_us bins; per bin,
    the innermost "fn:" range (or backward node, "bwd <label>") active on an autograd worker thread, else on the main
    thread (the one that runs the stages); idle bins (no kernel / copy on the device) summed per label and per stage.
    The device waits for the host exactly where these labels run without queued work ahead of them: the ranking of
    the host work that costs wall time."""
    import numpy as np
    prefix = "autograd::engine::evaluate_function: "
    stage_events = [e for e in cpu_events if e.name.startswith("stage:")]
    if not stage_events or not merged:
        return {}
    main = stage_events[0].thread
    t0 = min(e.time_range.start for e in stage_events)
    t1 = max(e.time_range.end for e in stage_events)
    n = int((t1 - t0) / bin_us) + 1
    busy = np.zeros(n, dtype=bool)
    for s, t in merged:
        a, b = int((s - t0) / bin_us), int((t - t0) / bin_us) + 1
        if b > 0 and a < n:
            busy[max(a, 0):min(b, n)] = True
    labels, ids = [], {}

    def ident(label):
        if label not in ids:
            ids[label] = len(labels) + 1
            labels.append(label)
        return ids[label]

    def paint(events, label):
        out = np.zeros(n, dtype=np.int32)
        for e in sorted(events, key=lambda e: -(e.time_range.end - e.time_range.start)):   # outer first
            a, b = int((e.time_range.start - t0) / bin_us), int((e.time_range.end - t0) / bin_us) + 1
            if b > 0 and a < n:
                out[max(a, 0):min(b, n)] = ident(label(e))
        return out
    ranged = [e for e in cpu_events if e.name.startswith("fn:") or e.name.startswith(prefix)]
    main_paint = paint([e for e in ranged if e.thread == main], label_of)
    worker = np.zeros(n, dtype=np.int32)
    for thread in {e.thread for e in ranged if e.thread != main}:
        mine = paint([e for e in ranged if e.thread == thread], label_of)
        worker = np.where(worker == 0, mine, worker)
    who = np.where(worker != 0, worker, main_paint)
    stage = paint(stage_events, lambda e: e.name)
    idle = ~busy
    by_label = np.bincount(who[idle], minlength=len(labels) + 1) * bin_us / 1e6
    by_stage_idle = np.bincount(stage[idle], minlength=len(labels) + 1) * bin_us / 1e6
    by_stage_all = np.bincount(stage, minlength=len(labels) + 1) * bin_us / 1e6
    name = lambda i: "<none>" if i == 0 else labels[i - 1]
    order = np.argsort(-by_label)[:top]
    width = len(labels) + 1
    pairs = np.bincount(stage[idle].astype(np.int64) * width + who[idle], minlength=width * width) * bin_us / 1e6
    per_stage = {}
    for s_id in np.unique(stage):
        row = pairs[s_id * width:(s_id + 1) * width]
        keep = np.argsort(-row)[:25]
        per_stage[name(s_id)] = [dict(label=name(i), idle_s=round(float(row[i]), 5)) for i in keep if row[i] > 0]
    return dict(window_s=round(n * bin_us / 1e6, 4), idle_s=round(float(idle.sum()) * bin_us / 1e6, 4),
                by_stage_label=per_stage,
                by_label=[dict(label=name(i), idle_s=round(float(by_label[i]), 5)) for i in order if by_label[i] > 0],
                by_stage={name(i): dict(wall_s=round(float(by_stage_all[i]), 4),
                                        idle_s=round(float(by_stage_idle[i]), 4))
                          for i in range(len(labels) + 1) if by_stage_all[i] > 0})


def run_cmd(a):
    try:
        from gpu4pyscf import dft as _gpu  # noqa: F401  (before torch: shared cuSOLVER)
    except ImportError:          # (some environments: the import succeeds once torch has loaded its CUDA libraries)
        import torch  # noqa: F401
        try:
            from gpu4pyscf import dft as _gpu  # noqa: F401
        except ImportError:
            pass
    import torch
    from scripts.nonadiabatic_ktsh import ModelEngine
    frames = json.loads(a.frames.read_text())
    if a.tags:
        wanted = [t for t in a.tags.split(",") if t]
        frames = [f for f in frames if any(w == f["tag"] or w in f["tag"] for w in wanted)]
    engines = {}
    header = dict(checkpoint=str(a.checkpoint), frames=str(a.frames), gpu=torch.cuda.get_device_name(0),
                  gpu_total_gib=round(torch.cuda.get_device_properties(0).total_memory / GIB, 2),
                  environment={k: v for k, v in os.environ.items() if k.startswith(("MLES_", "NAO_", "PYTORCH_"))},
                  git=os.popen(f"git -C {REPO} log --oneline -1").read().strip(), repeat=a.repeat, rows=[])
    probes = ranges = None

    def save():
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(header, indent=1))
    warmed = set()
    # --ab "name:VAR=v,VAR2=w;other:VAR=u": the timed calls cycle through these environment configurations
    configs = [("", {})]
    if a.ab:
        configs = []
        for part in a.ab.split(";"):
            label, _, assignments = part.partition(":")
            env = dict(item.split("=", 1) for item in assignments.split(",") if item)
            configs.append((label.strip(), env))
    header["ab"] = [dict(label=l, env=e) for l, e in configs]

    census = Census() if a.census else None

    def engine_of(fr):
        roots = int(fr.get("roots", a.roots))
        if roots not in engines:
            engines[roots] = ModelEngine(a.checkpoint, roots, tda_tolerance=a.tda_tolerance)
            if census is not None:          # before the warm-up: compiled code traces the inactive wrappers
                header["census_wrapped"] = census.install()
        return roots, engines[roots]
    # 1. timed calls of every frame (no instrumentation in the process yet: a torch.profiler session or the probe
    # wrappers slow later eager launches)
    rows = []
    for fr in frames:
        roots, engine = engine_of(fr)
        numbers, x, state = fr["numbers"], np.asarray(fr["positions_ang"]), int(fr["state"])
        row = dict(tag=fr["tag"], atoms=len(numbers), state=state, roots=roots, calls=[])
        if (roots, len(numbers)) not in warmed:
            torch.cuda.synchronize(); tick = time.perf_counter()
            engine(numbers, x, state)
            torch.cuda.synchronize()
            row["warmup_s"] = round(time.perf_counter() - tick, 3)
            warmed.add((roots, len(numbers)))
            if census is not None:          # modules imported by the warm-up
                header["census_wrapped"] = header.get("census_wrapped", 0) + census.install()
        gc.collect()
        torch.cuda.empty_cache()
        for _ in range(a.repeat):
            for label, env in configs:       # interleaved A/B: the configurations alternate call by call
                saved = {k: os.environ.get(k) for k in env}
                os.environ.update(env)
                try:
                    if label and (label, roots, len(numbers)) not in warmed:
                        engine(numbers, x, state)          # this configuration's compilation / captures, untimed
                        warmed.add((label, roots, len(numbers)))
                    torch.cuda.reset_peak_memory_stats()
                    print(f"[profile_m1_frames] timed call {row['tag']} {label}", file=sys.stderr, flush=True)
                    torch.cuda.synchronize(); tick = time.perf_counter()
                    e, f, _ = engine(numbers, x, state)
                    torch.cuda.synchronize(); seconds = time.perf_counter() - tick
                except Exception as error:          # noqa: BLE001  (a failed configuration is a result)
                    if not a.ab:
                        raise
                    row.setdefault("errors", []).append(dict(config=label, error=f"{type(error).__name__}: "
                                                                                 f"{str(error)[:300]}"))
                    print(json.dumps(dict(tag=row["tag"], config=label, error=str(error)[:200])), flush=True)
                    continue
                finally:
                    for k, v in saved.items():
                        if v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = v
                row["calls"].append(dict(seconds=round(seconds, 4), timing=engine.last_timing, config=label,
                                         peak_gib=round(torch.cuda.max_memory_allocated() / GIB, 3),
                                         energies_ha=np.asarray(e).tolist(),
                                         force_ha_per_bohr=np.asarray(f).tolist()))
        secs = [c["seconds"] for c in row["calls"]] or [float("nan")]
        row["seconds_min"], row["seconds_median"] = min(secs), float(np.median(secs))
        if a.ab:
            row["by_config"] = {}
            for l, _ in configs:
                mine = [c for c in row["calls"] if c["config"] == l]
                if not mine:
                    continue
                row["by_config"][l] = dict(
                    min=min(c["seconds"] for c in mine), median=float(np.median([c["seconds"] for c in mine])),
                    stages={k: float(np.median([c["timing"][k] for c in mine]))
                            for k in ("context_s", "scf_s", "tda_s", "force_s")})
        header["rows"].append(row)
        rows.append((fr, row))
        save()
        if not row["calls"]:
            continue
        t = row["calls"][int(np.argmin(secs))]["timing"]
        print(json.dumps(dict(tag=row["tag"], atoms=row["atoms"], seconds=secs,
                              stages={k: round(t[k], 3) for k in ("context_s", "scf_s", "tda_s", "force_s")},
                              builds=t["fock_builds"], tda_vectors=t["tda_vectors"],
                              peak_gib=max(c["peak_gib"] for c in row["calls"]),
                              by_config={l: (round(v["min"], 3), {k: round(x, 3) for k, x in v["stages"].items()})
                                         for l, v in row.get("by_config", {}).items()})), flush=True)
    # 2. instrumented calls (probes, torch.profiler) per frame
    for fr, row in rows:
        if not (a.probes or a.torch_profile or a.stack_profile or a.census):
            break
        roots, engine = engine_of(fr)
        numbers, x, state = fr["numbers"], np.asarray(fr["positions_ang"]), int(fr["state"])
        if a.probes:
            if probes is None:
                os.environ.setdefault("MLES_FUNCTIONAL", "wb97xd")
                from scripts.profile_tm_runtime import Probes, install_probes
                probes = Probes(torch)
                install_probes(probes, engine.model, backward=a.backward_probes)
            probes.stats = {}
            frame = probes.enter("frame")
            engine(numbers, x, state)
            info = probes.exit(frame)
            row["probes_s"] = round(info["seconds"], 3)
            row["probes"] = {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                             for k, v in probes.stats.items()}
        if a.torch_profile:
            from torch.profiler import ProfilerActivity, profile
            if ranges is None:
                ranges = Ranges(engine.model)
            ranges.on = True
            if probes is not None:
                probes.enabled = False
            try:
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    torch.cuda.synchronize(); tick = time.perf_counter()
                    engine(numbers, x, state)
                    torch.cuda.synchronize(); wall = time.perf_counter() - tick
            finally:
                ranges.on = False
                if probes is not None:
                    probes.enabled = True
            row["torch_profile"] = _summarize_profile(prof, wall)
            if a.trace_dir:
                a.trace_dir.mkdir(parents=True, exist_ok=True)
                prof.export_chrome_trace(str(a.trace_dir / (fr["tag"].replace(":", "_") + ".json")))
            del prof
        if a.census:
            from torch.profiler import ProfilerActivity, profile
            if ranges is None:
                ranges = Ranges(engine.model)
            ranges.on = census.on = True
            if probes is not None:
                probes.enabled = False
            try:
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    torch.cuda.synchronize(); tick = time.perf_counter()
                    engine(numbers, x, state)
                    torch.cuda.synchronize(); wall = time.perf_counter() - tick
            finally:
                ranges.on = census.on = False
                if probes is not None:
                    probes.enabled = True
            row["census"] = _census_summary(prof, wall)
            del prof
        if a.stack_profile:
            from torch.profiler import ProfilerActivity, profile
            if ranges is None:
                ranges = Ranges(engine.model)
            ranges.on = True
            if probes is not None:
                probes.enabled = False
            try:
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=True) as prof:
                    torch.cuda.synchronize(); tick = time.perf_counter()
                    engine(numbers, x, state)
                    torch.cuda.synchronize(); wall = time.perf_counter() - tick
            finally:
                ranges.on = False
                if probes is not None:
                    probes.enabled = True
            row["stack_profile"] = _stack_attribution(prof, wall)
            del prof
        save()
        tp = row.get("torch_profile") or {}
        print(json.dumps(dict(tag=row["tag"], probes_s=row.get("probes_s"), busy=tp.get("gpu_busy_fraction"),
                              launches=tp.get("kernel_launches"))), flush=True)
    save()


def _load(path):
    data = json.loads(Path(path).read_text())
    return data, {r["tag"]: r for r in data["rows"]}


def compare_cmd(a):
    ref, rows0 = _load(a.files[0])
    print(f"reference {a.files[0]}  [{ref.get('gpu')}] {ref.get('git')}")
    for path in a.files[1:]:
        test, rows1 = _load(path)
        print(f"== {path}  [{test.get('gpu')}] {test.get('git')}")
        for tag, r0 in rows0.items():
            r1 = rows1.get(tag)
            if r1 is None:
                continue
            for i, c1 in enumerate(r1["calls"]):
                c0 = r0["calls"][0]
                f0, f1 = np.asarray(c0["force_ha_per_bohr"]), np.asarray(c1["force_ha_per_bohr"])
                e0, e1 = np.asarray(c0["energies_ha"]), np.asarray(c1["energies_ha"])
                droot = 1000 * HA_EV * np.abs((e1[1:] - e1[0]) - (e0[1:] - e0[0])).max() if len(e0) > 1 else 0.0
                print(f"  {tag:28s} {r1['atoms']:4d} call {i}  dF {np.sqrt(np.mean((f1 - f0) ** 2)) * MEV_ANG:7.3f} "
                      f"meV/A (max {np.abs(f1 - f0).max() * MEV_ANG:6.2f})  dE0 {1e6 * (e1[0] - e0[0]):+8.2f} uHa  "
                      f"droot {droot:6.3f} meV  t {c0['seconds']:6.3f} -> {c1['seconds']:6.3f} s")


def table_cmd(a):
    for path in a.files:
        data, rows = _load(path)
        print(f"{path}  [{data.get('gpu')}] {data.get('git')}")
        for tag, r in rows.items():
            calls = r["calls"]
            med = {k: float(np.median([c["timing"][k] for c in calls])) for k in
                   ("context_s", "scf_s", "tda_s", "force_s")}
            tp = r.get("torch_profile") or {}
            print(f"  {tag:28s} {r['atoms']:4d}  min {r['seconds_min']:6.3f}  med {r['seconds_median']:6.3f} s | "
                  + "  ".join(f"{k[:-2]} {v:5.3f}" for k, v in med.items())
                  + f" | builds {calls[0]['timing']['fock_builds']:2d} vec {calls[0]['timing']['tda_vectors']:3d}"
                  f" z {calls[0]['timing']['z_iterations']:2d} | peak {max(c['peak_gib'] for c in calls):5.1f} GiB"
                  + (f" | busy {tp['gpu_busy_fraction']:.2f} launches {tp['kernel_launches']}"
                     f" syncs {tp['synchronize_calls']} copies {tp['memcpy_calls']}" if tp else ""))
            for label, v in (r.get("by_config") or {}).items():
                print(f"      [{label:12s}] min {v['min']:6.3f}  med {v['median']:6.3f} s | "
                      + "  ".join(f"{k[:-2]} {x:5.3f}" for k, x in v["stages"].items()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("run")
    q.add_argument("checkpoint")
    q.add_argument("frames", type=Path)
    q.add_argument("--output", type=Path, required=True)
    q.add_argument("--tags", default="", help="comma-separated tags (or substrings) of the frames to run")
    q.add_argument("--roots", type=int, default=3)
    q.add_argument("--repeat", type=int, default=3)
    q.add_argument("--tda-tolerance", type=float, default=1e-5)
    q.add_argument("--probes", action="store_true")
    q.add_argument("--backward-probes", action="store_true")
    q.add_argument("--torch-profile", action="store_true")
    q.add_argument("--trace-dir", type=Path, default=None)
    q.add_argument("--ab", default="", help="interleaved A/B of environment configurations, "
                   "'name:VAR=v,VAR2=w;other:VAR=u' (variables read at call time)")
    q.add_argument("--census", action="store_true", help="one more call under torch.profiler with every repository "
                   "function wrapped in a range: launches, device and host time per innermost function (no Python "
                   "stacks needed; built-in backward nodes attributed to their forward op's function)")
    q.add_argument("--stack-profile", action="store_true", help="one more call under torch.profiler with Python "
                   "stacks: ops, kernels and device time per innermost repository line / function")
    q = sub.add_parser("compare")
    q.add_argument("files", nargs="+")
    q = sub.add_parser("table")
    q.add_argument("files", nargs="+")
    a = p.parse_args()
    {"run": run_cmd, "compare": compare_cmd, "table": table_cmd}[a.cmd](a)


if __name__ == "__main__":
    main()
