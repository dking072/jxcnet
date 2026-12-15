#!/usr/bin/env python3
"""Pair-RI K0 contraction plans in a helper process (scripts/periodic_pair_ri_k0.PeriodicPairRIK0, ``planner``).

The plan of one geometry (neighbour lists, NO-centre blocks, super-blocks, batches, the batch-metric placements) is
integer bookkeeping on the host: ~70 ms of single-threaded NumPy / torch-CPU work per W64 geometry that otherwise
runs on the main thread between the GPU setup passes (whose own launches are host-bound too).  Here the main
process sends the extended (image) positions at the start of ``prepare`` and a persistent helper process plans on
the CPU while the main thread sets up the grids and the mesh; the K0 forward then receives the plan: one integer
buffer (one host-to-device copy) and the plan's structure, whose tensors become views of that buffer.

The helper runs the same planner code (_FoldedEngine.plan) on the same extended positions, so the plan is the one
the main process would build, up to the CPU / GPU rounding of the neighbour-pair distance test (a pair within an
ulp of the 10 bohr fit cutoff: its tapered fit is zero there either way).  Usage of the helper is opt-in
(FastPBEh40 ``k0_planner="process"``, the M2 default); any failure falls back to planning in the main process.

  python -m scripts.periodic_k0_planner <socket fd>      (the helper; started by PlanWorker)
"""
from __future__ import annotations

import os
import pickle
import socket
import subprocess
import sys


def allowed_cpus():
    """The CPUs of this process's cgroup (cpuset.cpus.effective of the nearest cgroup that has one), else every CPU:
    not the calling thread's affinity, which an OpenMP binding of the parent (OMP_PROC_BIND / OMP_PLACES) narrows to
    one core and children inherit."""
    try:
        path = open("/proc/self/cgroup").read().strip().split("::", 1)[1]
        while True:
            name = f"/sys/fs/cgroup{path}/cpuset.cpus.effective"
            if os.path.exists(name):
                out = set()
                for part in open(name).read().strip().split(","):
                    lo, _, hi = part.partition("-")
                    out.update(range(int(lo), int(hi or lo) + 1))
                if out:
                    return out
            if path in ("", "/"):
                break
            path = path.rsplit("/", 1)[0]
    except (OSError, IndexError, ValueError):
        pass
    return set(range(os.cpu_count() or 1))


if __name__ == "__main__":
    # the helper: one CPU of its own, chosen before NumPy / torch load OpenMP.  The runtime environment binds OpenMP
    # threads (OMP_PROC_BIND=close, OMP_PLACES=cores): the main thread sits on the lowest core of the cgroup and its
    # OpenMP threads on the next ones, and an inherited binding put the helper on the main thread's core (its SMT
    # sibling), whose host-bound setup then lost ~15 ms per geometry.  MLES_K0_PLANNER_CPUS: a comma-separated CPU
    # list or "none" (no pinning); default the highest CPU of the cgroup
    _cpus = os.environ.get("MLES_K0_PLANNER_CPUS", "")
    if _cpus.lower() != "none":
        os.sched_setaffinity(0, {int(c) for c in _cpus.split(",")} if _cpus else {max(allowed_cpus())})

import numpy as np  # noqa: E402
import torch  # noqa: E402


class _Slice:
    """Placeholder of one plan tensor: [start, stop) of the packed int64 buffer and its shape."""
    __slots__ = ("start", "stop", "shape")

    def __init__(self, start, stop, shape):
        self.start, self.stop, self.shape = start, stop, shape


_SCALARS = (int, float, str, bool, type(None), np.integer, np.floating)


def _walk(x, leaf):
    """Copy of x with every tensor replaced by leaf(tensor); dataclass plan objects (and their extra attributes) in
    place."""
    t = type(x)
    if t is _Slice or t is torch.Tensor:
        return leaf(x)
    if t is list:
        return [v if type(v) in _SCALARS else _walk(v, leaf) for v in x]
    if t is tuple:
        return tuple(v if type(v) in _SCALARS else _walk(v, leaf) for v in x)
    if t is dict:
        return {k: v if type(v) in _SCALARS else _walk(v, leaf) for k, v in x.items()}
    if t in _SCALARS:
        return x
    if hasattr(t, "__dataclass_fields__"):
        d = vars(x)
        for name, value in list(d.items()):
            if type(value) not in _SCALARS:
                d[name] = _walk(value, leaf)
    return x


def pack(plan):
    """(structure, int64 buffer) of a CPU plan: every index tensor moved into one buffer."""
    parts, size = [], 0

    def leaf(t):
        nonlocal size
        if t.dtype != torch.int64 or t.device.type != "cpu":
            raise TypeError(f"plan tensor {t.dtype} on {t.device}")
        a = t.reshape(-1).numpy()
        parts.append(a)
        size += a.size
        return _Slice(size - a.size, size, tuple(t.shape))
    structure = _walk(plan, leaf)
    buffer = np.concatenate(parts) if parts else np.zeros(0, np.int64)
    return structure, buffer


def unpack(structure, buffer):
    """The plan with device tensors: views of ``buffer`` (one tensor on the device)."""
    return _walk(structure, lambda s: buffer[s.start:s.stop].view(s.shape))


class PlanWorker:
    """Main-process side: one helper process; request(extended, ...) at the start of the geometry setup, result()
    when the K0 forward needs the plan."""

    def __init__(self, tables_path, engine_kwargs):
        parent, child = socket.socketpair()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", OMP_PROC_BIND="false")
        env.pop("OMP_PLACES", None)
        self.proc = subprocess.Popen([sys.executable, "-m", "scripts.periodic_k0_planner", str(child.fileno())],
                                     pass_fds=[child.fileno()], env=env, cwd=os.getcwd())
        child.close()
        from multiprocessing.connection import Connection
        self.conn = Connection(parent.detach())
        from scripts.qm9_b97_tiled import small_system
        self.conn.send(("init", str(tables_path), dict(engine_kwargs), bool(small_system())))
        self.pending = None
        import atexit
        atexit.register(self.close)

    def request(self, key, symbols, n_centres, fold, n_fold, extended):
        """Plan the extended positions [M, 3] (FP64, host) of one geometry (``key``: what result() must match)."""
        if self.pending is not None:                  # an unclaimed plan: drop it
            self._receive()
        self.conn.send(("plan", list(symbols), int(n_centres), np.asarray(fold), int(n_fold),
                        np.asarray(extended, dtype=np.float64)))
        self.pending = key

    def _receive(self):
        self.pending = None
        msg = self.conn.recv()
        if msg[0] != "ok":
            raise RuntimeError(f"K0 planner: {msg[1]}")
        _, structure, stats = msg
        buffer = np.frombuffer(self.conn.recv_bytes(), dtype=np.int64)
        return structure, buffer, stats

    def result(self, key, device):
        """(plan on ``device``, stats) of the pending request if it was made for ``key``, else None."""
        if self.pending is None or self.pending != key:
            if self.pending is not None:
                self._receive()
            return None
        structure, buffer, stats = self._receive()
        dev = torch.from_numpy(buffer.copy()).to(device)
        out = unpack(pickle.loads(structure), dev)
        return out, stats

    def close(self):
        try:
            self.conn.send(("stop",))
        except Exception:  # noqa: BLE001
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            self.proc.kill()


def _serve(fd):
    from multiprocessing.connection import Connection
    conn = Connection(fd)
    tables = engine_kwargs = None
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg[0] == "stop":
            return
        if msg[0] == "init":
            from scripts.periodic_pair_ri_k0 import load_tables
            tables, engine_kwargs, small = load_tables(msg[1]), msg[2], msg[3]
            import scripts.qm9_b97_tiled as qt
            qt.small_system = lambda: small               # the main process's data-centre small-system rule
            continue
        try:
            from scripts.periodic_pair_ri_k0 import _FoldedEngine
            _, symbols, n_centres, fold, n_fold, extended = msg
            engine = _FoldedEngine(tables, symbols, n_centres, fold, n_fold, device="cpu", **engine_kwargs)
            with torch.no_grad():
                plan = engine.plan(torch.as_tensor(extended), n_channels=1)
            import scripts.periodic_k0_planner as module      # (this file runs as __main__: pickle the module's
            structure, buffer = module.pack(plan)              # _Slice class, which the main process can import)
            conn.send(("ok", pickle.dumps(structure, protocol=pickle.HIGHEST_PROTOCOL), engine.last_plan_stats))
            conn.send_bytes(buffer.tobytes())
        except Exception as exc:  # noqa: BLE001
            conn.send(("error", f"{type(exc).__name__}: {exc}"))


if __name__ == "__main__":
    torch.set_num_threads(1)
    _serve(int(sys.argv[1]))
