"""Per-shape CUDA-graph replay of a repeated, pure tensor function within one geometry (launch-bound kernels).

A function applied many times to inputs of the same shape inside one frame (the CPHF orbital-Hessian action of the
z-vector CG, the Davidson TDA kernel) re-launches the same hundreds of kernels each time.  ReplayCache runs it eagerly
on the first call of a shape, captures it on the second and replays the graph from then on: the replay is one launch,
the result the same kernels on the copied inputs (atomics may order differently, as between eager calls).  The
function must not synchronize with the host or depend on host-side state that changes between calls; a capture that
fails disables the cache (eager calls from then on).  All graphs of one cache share a memory pool (they never run
concurrently; outputs are cloned after every replay).

MLES_GRAPH_REPLAY: 0 (default, eager calls) / 1 / auto (data-centre GPUs); see replay_enabled.
"""
from __future__ import annotations

import os

import torch


def datacentre_gpu(device=None):
    """Compute capability 8.0 / 9.0 / 10.0 (A100, H100 / H200, B200): full-rate FP64, server host CPUs."""
    if not torch.cuda.is_available():
        return False
    device = torch.device("cuda" if device is None else device)
    return device.type == "cuda" and torch.cuda.get_device_capability(device) in ((8, 0), (9, 0), (10, 0))


def launch_bound_default(variable, device=None):
    """An "auto" (default) switch of a launch-overhead optimization: on data-centre GPUs, whose frames are host-bound
    (H200: GPU busy 16-60% of an M1 S1 frame at 10-49 atoms; a server core launches ~1.5x slower than a desktop one),
    off elsewhere (the RTX 5090 frames are GPU-bound from ~28 atoms on, where a graph's per-node cost shows: SCF +3-5%
    with the Fock-build graph).  "1" / "0" force it."""
    mode = os.environ.get(variable, "auto")
    if mode == "auto":
        return datacentre_gpu(device)
    return mode == "1"


def graph_capture(graph, pool=None, stream=None):
    """``with graph_capture(g): ...``: torch.cuda.graph without its cache flush.  torch.cuda.graph's __enter__ calls
    torch.cuda.empty_cache() and empties the pinned host cache before every capture (to leave memory to the graph's
    private pool): with expandable segments that unmaps every cached page, and the next phase maps them again (308
    cuMemUnmap / cuMemRelease / cuMemCreate / cuMemMap calls, 20 ms of host time per M1 S1 frame on a workstation for the two
    SCF captures, and the device idles meanwhile).  The capture itself is the same (side stream, global error mode,
    the device synchronized first).  MLES_GRAPH_EMPTY_CACHE=1 restores torch.cuda.graph (the flush)."""
    if os.environ.get("MLES_GRAPH_EMPTY_CACHE", "0") == "1":
        return torch.cuda.graph(graph, pool=pool, stream=stream)
    return _KeepCacheGraph(graph, pool=pool, stream=stream)


class _KeepCacheGraph(torch.cuda.graph):
    def __enter__(self):
        if getattr(self, "_enable_annotations", False):        # (torch 2.12 graph annotations: the stock path)
            return super().__enter__()
        torch.cuda.synchronize()
        self.stream_ctx.__enter__()
        self.cuda_graph.capture_begin(*self.pool, capture_error_mode=self.capture_error_mode)


def timing_sync():
    """The runtime's sub-stage timing synchronizations (context parts, Fock builds, TDA preparation, force phases):
    MLES_TIMING_SYNC=1 (default) synchronizes the device so that those sub-timings are device times; 0 skips them, so
    that the host queues the next phase's launches while the device still runs the previous one (the reported
    sub-timings are then host times; stage boundaries and the frame total keep their synchronizations).  The M1 family
    default is 0 (scripts/runtime_model.py)."""
    if os.environ.get("MLES_TIMING_SYNC", "1") != "0" and torch.cuda.is_available():
        torch.cuda.synchronize()


def replay_enabled(device=None):
    """MLES_GRAPH_REPLAY (default 0: off).  On the H200 the replayed Davidson kernel and CPHF action were no faster
    (TDA 0.046 -> 0.054 s at pyrazine, GPU-bound from ~20 atoms) and a failed capture leaves the lazily built tables
    of the captured region uninitialized (the kernels of an invalidated capture never run): opt-in, and only for
    kernels declared capture-safe."""
    mode = os.environ.get("MLES_GRAPH_REPLAY", "0")
    if mode == "auto":
        return datacentre_gpu(device)
    return mode == "1"


def cphf_replay_enabled(device=None):
    """MLES_CPHF_GRAPH_REPLAY: CUDA-graph replay of the z-vector's orbital-Hessian action alone (one shape for every PCG
    iteration, unlike the Davidson blocks): "1" / "0" / "auto" (data-centre GPUs); unset = MLES_GRAPH_REPLAY."""
    mode = os.environ.get("MLES_CPHF_GRAPH_REPLAY")
    if mode is None:
        return replay_enabled(device)
    if mode == "auto":
        return datacentre_gpu(device)
    return mode == "1"


class ReplayCache:
    def __init__(self, fn, name="", maximum_graphs=8, safe=True, enabled=None):
        """``safe``: the caller's declaration that ``fn`` neither synchronizes with the host nor builds lazily
        cached tables on its calls after the first (False: eager calls only).  ``enabled``: overrides replay_enabled()."""
        self.fn, self.name, self.maximum = fn, name, int(maximum_graphs)
        self.entries, self.seen = {}, {}
        self.disabled = not ((replay_enabled() if enabled is None else bool(enabled)) and safe)
        self.pool = None
        self.replays = 0
        self.error = None

    def __call__(self, *args):
        with torch.no_grad():
            return self._call(args)

    def _call(self, args):
        if self.disabled or not all(isinstance(a, torch.Tensor) and a.is_cuda for a in args):
            return self.fn(*args)
        key = tuple((tuple(a.shape), a.dtype) for a in args)
        entry = self.entries.get(key)
        if entry is None:
            self.seen[key] = self.seen.get(key, 0) + 1
            if self.seen[key] < 2 or len(self.entries) >= self.maximum:
                return self.fn(*args)
            try:
                entry = self._capture(args)
            except Exception as error:      # noqa: BLE001  (not capturable: eager from now on)
                self.disabled, self.error = True, f"{type(error).__name__}: {str(error)[:200]}"
                torch.cuda.synchronize()
                return self.fn(*args)
            self.entries[key] = entry
        static, graph, out = entry
        for s, a in zip(static, args):
            s.copy_(a)
        graph.replay()
        self.replays += 1
        return tuple(o.clone() for o in out) if isinstance(out, tuple) else out.clone()

    def _capture(self, args):
        static = [a.detach().clone() for a in args]
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with graph_capture(graph, pool=self.pool):          # (no allocator flush; MLES_GRAPH_EMPTY_CACHE=1: as before)
            out = self.fn(*static)
        return static, graph, out

    def release(self):
        self.entries.clear()
        self.pool = None
