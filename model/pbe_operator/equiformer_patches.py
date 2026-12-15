"""Runtime patches of the official EquiformerV3 source (third_party/equiformer_v3, not part of this repository).

``install(module)`` is called on the imported ``experimental.models.equiformer_v3.equiformer_v3`` module.  Each patch
is read per call behind its own switch and reproduces the patched function's numbers exactly.

Block tapes (NAO_EQUIFORMER_CHECKPOINT_MIN_NODES, set from MLES_TRUNK_TAPE_ATOMS by scripts/runtime_model.py):
``EquiformerV3_OC._forward_blocks`` runs every block without its gradient checkpoint (the block's tape is kept, no
recomputation of its forward in the backward) for graphs below that many nodes.  Newer copies of the official source
read the variable themselves; older ones (the cluster checkouts) checkpoint every block whenever
NAO_EQUIFORMER_CHECKPOINT_BLOCKS=1, so the wrapper clears the checkpoint plan for the call instead.  The same
function either way (checkpointing only changes when the forward is evaluated).  MLES_TRUNK_TAPE_PATCH=0 leaves the
official _forward_blocks alone.

MLES_TRUNK_CHUNK_ONE_SYNC (code default 0; the M1 runtime family sets 1, scripts/runtime_model.py): ``_target_chunked_block`` (one transformer block checkpointed per target-node
chunk, NAO_EQUIFORMER_TARGET_CHUNK_NODES) found each chunk's edges with ``nonzero()`` inside the block: one host
synchronization per chunk and block, in the forward and again in the checkpoint recomputation of the backward (8 per
M1 force frame below 64 atoms, each draining the device queue mid-trunk).  The patched block takes the same edge
lists (ascending edge indices per chunk) from a stable sort of the edges by chunk, read back once per block; a single
chunk is every edge, with no read-back.  Off (0, the default outside the M1 runtime: training and TM) keeps
the original function.

MLES_TRUNK_TARGET_CHUNK_PATCH (code default 0; the M1 runtime family sets 1): official copies without
``_target_chunked_block`` (other checkouts: their ``_forward_blocks`` checkpoints whole blocks and ignores
NAO_EQUIFORMER_TARGET_CHUNK_NODES) get the newer ``_forward_blocks``: a checkpointed block of a graph with at least
NAO_EQUIFORMER_CHECKPOINT_MIN_NODES nodes runs per target-node chunk (_target_chunked_block_one_sync), so its
activations and their recomputation in the backward hold one chunk's edges instead of every edge (the 1536-atom water
S1 force ran out of memory in a whole-block recomputation on an H200: a 15.7 GiB to_grid of all edges).  The
same block function; copies that have the chunked block are left alone.
"""
from __future__ import annotations

import os

import torch

_ORIGINAL = {}


def _tape_min_nodes():
    return int(os.environ.get("NAO_EQUIFORMER_CHECKPOINT_MIN_NODES", "0") or 0)


def _install_tapes(module):
    cls = getattr(module, "EquiformerV3_OC", None)
    original = getattr(cls, "_forward_blocks", None)
    if original is None or getattr(original, "_mles_patch", False):
        return
    _ORIGINAL["forward_blocks"] = original

    def _forward_blocks(self, x, *args, **kwargs):
        plan = getattr(self, "gradient_checkpointing_block_list", None)
        limit = _tape_min_nodes()
        if (os.environ.get("MLES_TRUNK_TAPE_PATCH", "1") == "0" or not limit or plan is None
                or x.shape[0] >= limit or not any(v == 1 for v in plan)):
            return original(self, x, *args, **kwargs)
        self.gradient_checkpointing_block_list = [0] * len(plan)
        try:
            return original(self, x, *args, **kwargs)
        finally:
            self.gradient_checkpointing_block_list = plan
    _forward_blocks._mles_patch = True
    _forward_blocks.__doc__ = original.__doc__
    cls._forward_blocks = _forward_blocks


def _install_target_chunks(module):
    """Older official copies (no _target_chunked_block): the newer _forward_blocks behind MLES_TRUNK_TARGET_CHUNK_PATCH
    (read per call; off: the previous, tape-wrapped function)."""
    cls = getattr(module, "EquiformerV3_OC", None)
    previous = getattr(cls, "_forward_blocks", None)
    if (previous is None or hasattr(module, "_target_chunked_block")
            or getattr(previous, "_mles_target_chunks", False)):
        return
    _ORIGINAL["forward_blocks_chunks"] = previous

    def _forward_blocks(self, x, source_atomic_numbers, target_atomic_numbers, edge_distance, edge_index,
                        edge_envelope_weight, batch):
        chunk_nodes = int(os.environ.get("NAO_EQUIFORMER_TARGET_CHUNK_NODES", "0") or 0)
        if os.environ.get("MLES_TRUNK_TARGET_CHUNK_PATCH", "0") != "1" or chunk_nodes <= 0:
            return previous(self, x, source_atomic_numbers, target_atomic_numbers, edge_distance, edge_index,
                            edge_envelope_weight, batch)
        # the newer official _forward_blocks (selective autocast, per-node-count checkpointing, chunked blocks)
        selective_autocast = {int(value) for value in os.environ.get("NAO_EQUIFORMER_AUTOCAST_BLOCKS", "").split(",")
                              if value.strip()}
        dtype_name = os.environ.get("NAO_EQUIFORMER_AUTOCAST_BLOCK_DTYPE", "fp16").lower()
        selective_dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float16
        for i in range(self.num_layers):
            use_selective_autocast = i in selective_autocast and x.is_cuda
            with torch.autocast(device_type="cuda", dtype=selective_dtype, enabled=use_selective_autocast):
                checkpoint_this = (self.gradient_checkpointing_block_list[i] == 1
                                   and x.shape[0] >= _tape_min_nodes())
                if not checkpoint_this:
                    x = self.blocks[i](x, source_atomic_numbers, target_atomic_numbers, edge_distance, edge_index,
                                       edge_envelope_weight, batch)
                else:
                    x = _target_chunked_block_one_sync(self.blocks[i], self.so3_rotation, x, source_atomic_numbers,
                                                       target_atomic_numbers, edge_distance, edge_index,
                                                       edge_envelope_weight, chunk_nodes)
            if use_selective_autocast:
                x = x.float()
        x = self.norm(x)
        x_scalar = x.narrow(1, 0, 1)
        x_scalar = x_scalar.view(x_scalar.shape[0], self.num_channels)
        return x_scalar, x
    _forward_blocks._mles_patch = True
    _forward_blocks._mles_target_chunks = True
    _forward_blocks.__doc__ = previous.__doc__
    cls._forward_blocks = _forward_blocks


def _install_drop_path(module):
    """MLES_TRUNK_DROP_PATH_IDENTITY (default 1): an inactive GraphDropPath (eval mode or a zero drop
    rate) returns its input.  The official forward reads the graph count back from the device (``int(batch.max().item())
    + 1``: one host synchronization per call, 8 per trunk forward of the M1 model, each draining the device queue
    mid-trunk) and multiplies by ones; the output is the same tensor values (x * 1 = x) and the same gradient."""
    name = module.__name__.rsplit(".", 1)[0] + ".drop"
    try:
        import importlib
        drop = importlib.import_module(name)
    except ImportError:
        return
    cls = getattr(drop, "GraphDropPath", None)
    original = getattr(cls, "forward", None)
    if original is None or getattr(original, "_mles_patch", False):
        return
    _ORIGINAL["graph_drop_path"] = original

    def forward(self, x, batch):
        if (os.environ.get("MLES_TRUNK_DROP_PATH_IDENTITY", "1") != "0"
                and (not self.training or not self.drop_prob)):
            return x
        return original(self, x, batch)
    forward._mles_patch = True
    forward.__doc__ = original.__doc__
    cls.forward = forward


def _compile_parts():
    """MLES_TRUNK_COMPILE (code default "0"): the trunk pieces run through torch.compile ("edge":
    the edge geometry (rotation frames, Wigner matrices, radial basis) and the embedding; "blocks": the transformer
    blocks run without their target-chunked checkpoint; "all" / "1": both).  The same operations (FP32 rounding
    order of fused kernels), fewer launches in the forward and the force backward."""
    value = (os.environ.get("MLES_TRUNK_COMPILE", "0") or "0").strip().lower()
    if value in ("0", "off", "none"):
        return ()
    if value in ("1", "all"):
        return ("edge", "blocks")
    return tuple(p for p in value.replace("+", ",").split(",") if p)


_WIGNER_WARM = set()


def _warm_wigner_constants(module_name, device):
    """Fill the official wigner.py's per-(l, device, dtype) constant cache for every l, FP32 and FP64, before the
    compiled edge geometry first runs (MLES_TRUNK_WIGNER_WARM, default 1).  wigner_D inserts into that module-level
    dict inside the compiled region, so dynamo guards on its length: an entry added after the warm-up call (here at
    the first timed call) recompiled the edge geometry once per (l, length), +1.4 s at the next call of a process
    (H200 c96 / W64 learned geometry 0.9 -> 2.3 s, 2.1 -> 3.4 s).  The values are the same tensors wigner_D makes."""
    if os.environ.get("MLES_TRUNK_WIGNER_WARM", "1") == "0":
        return
    key = (module_name, str(device))
    if key in _WIGNER_WARM:
        return
    import sys
    wigner = sys.modules.get(module_name.rsplit(".", 1)[0] + ".wigner")
    if wigner is None or not hasattr(wigner, "_Jd_device_cache"):
        return
    device = torch.device(device)
    for l in range(len(wigner._Jd)):
        for dtype in (torch.float32, torch.float64):
            cache_key = (l, device.type, device.index, dtype)
            if cache_key not in wigner._Jd_device_cache:
                wigner._Jd_device_cache[cache_key] = wigner._Jd[l].to(dtype=dtype, device=device)
    _WIGNER_WARM.add(key)


def _first_device(args, kwargs):
    for value in list(args) + list(kwargs.values()):
        if isinstance(value, torch.Tensor):
            return value.device
        device = getattr(value, "device", None)
        if isinstance(device, torch.device):
            return device
    return None


def _compiled_method(original, part, name, module_name):
    def method(self, *args, **kwargs):
        if part not in _compile_parts():
            return original(self, *args, **kwargs)
        if part == "edge":
            device = _first_device(args, kwargs)
            if device is None:
                device = next((p.device for p in self.parameters()), None) if hasattr(self, "parameters") else None
            if device is not None:
                _warm_wigner_constants(module_name, device)
        cache = self.__dict__.setdefault("_mles_compiled", {})
        fn = cache.get(name)
        if fn is None:
            from scripts.qm9_b97_tiled import _raise_recompile_limit, _with_recompile_limit
            _raise_recompile_limit()
            compiled = torch.compile(original.__get__(self), dynamic=True)
            fn = cache[name] = _with_recompile_limit(lambda *a, **k: compiled(*a, **k))
        return fn(*args, **kwargs)
    method._mles_patch = True
    method.__doc__ = original.__doc__
    return method


def _install_compile(module):
    cls = getattr(module, "EquiformerV3_OC", None)
    for name in ("_forward_edge", "_forward_embedding"):
        original = getattr(cls, name, None)
        if original is not None and not getattr(original, "_mles_patch", False):
            _ORIGINAL[name] = original
            setattr(cls, name, _compiled_method(original, "edge", name, module.__name__))
    block = getattr(module, "TransBlockV3", None)
    original = getattr(block, "forward", None)
    if original is not None and not getattr(original, "_mles_patch", False):
        _ORIGINAL["block_forward"] = original
        block.forward = _compiled_method(original, "blocks", "forward", module.__name__)


def install(module):
    """Install the patches on the official equiformer_v3 module (idempotent)."""
    _install_tapes(module)
    _install_target_chunks(module)
    _install_drop_path(module)
    _install_compile(module)
    original = getattr(module, "_target_chunked_block", None)
    if original is None or getattr(original, "_mles_patch", False):
        return
    _ORIGINAL["target_chunked_block"] = original

    def _target_chunked_block(block, rotation, x, source_atomic_numbers, target_atomic_numbers,
                              edge_distance, edge_index, edge_envelope_weight, chunk_nodes):
        if os.environ.get("MLES_TRUNK_CHUNK_ONE_SYNC", "0") != "1":
            return original(block, rotation, x, source_atomic_numbers, target_atomic_numbers,
                            edge_distance, edge_index, edge_envelope_weight, chunk_nodes)
        return _target_chunked_block_one_sync(block, rotation, x, source_atomic_numbers, target_atomic_numbers,
                                              edge_distance, edge_index, edge_envelope_weight, chunk_nodes)
    _target_chunked_block._mles_patch = True
    _target_chunked_block.__doc__ = original.__doc__
    module._target_chunked_block = _target_chunked_block


def chunk_edges(target, count, chunk_nodes):
    """Per target-node chunk [start, start + chunk_nodes), the ascending indices of the edges whose target lies in it
    (= ((target >= start) & (target < stop)).nonzero().squeeze(1) for every chunk), with at most one read-back."""
    chunks = (count + chunk_nodes - 1) // chunk_nodes
    if chunks <= 1:
        return [torch.arange(target.shape[0], device=target.device)]
    chunk = torch.div(target, chunk_nodes, rounding_mode="floor")
    order = torch.argsort(chunk, stable=True)
    sizes = torch.bincount(chunk, minlength=chunks).tolist()
    return list(torch.split(order, sizes))


def _target_chunked_block_one_sync(block, rotation, x, source_atomic_numbers, target_atomic_numbers,
                                   edge_distance, edge_index, edge_envelope_weight, chunk_nodes):
    """The official _target_chunked_block (third_party/equiformer_v3/experimental/models/equiformer_v3/
    equiformer_v3.py) with the chunk edge lists from chunk_edges; otherwise the same statements."""
    def _active(module):
        if module is None or not module.training:
            return False
        rate = getattr(module, "drop_prob", getattr(module, "p", getattr(module, "drop_rate", None)))
        return rate is None or float(rate) > 0.0
    if _active(block.drop_path) or _active(block.proj_drop):
        raise RuntimeError("target-chunked blocks require inactive drop path / projection dropout")
    from torch.utils.checkpoint import checkpoint
    count = x.shape[0]
    normed = block.norm_1(x)
    wigner, wigner_inv = rotation.wigner, rotation.wigner_inv
    target = edge_index[1]
    alpha = block.ga.alpha_act
    external_hooks = list(alpha._forward_hooks.values())
    outputs, edge_lists, captures = [], [], []
    partition = chunk_edges(target, count, chunk_nodes)
    for number, start in enumerate(range(0, count, chunk_nodes)):
        stop = min(start + chunk_nodes, count)
        edges = partition[number]
        edge_lists.append(edges)

        def run(normed_, x_chunk, distance_, envelope_, wigner_, wigner_inv_,
                edges=edges, start=start, stop=stop):
            saved = rotation.wigner, rotation.wigner_inv
            rotation.wigner, rotation.wigner_inv = wigner_[edges], wigner_inv_[edges]
            grabbed = []
            suspended = dict(alpha._forward_hooks)
            alpha._forward_hooks.clear()
            handle = (alpha.register_forward_hook(lambda _m, _i, out: grabbed.append(out))
                      if external_hooks else None)
            try:
                attention = block.ga(normed_, source_atomic_numbers[edges], target_atomic_numbers[edges],
                                     distance_[edges], edge_index[:, edges],
                                     None if envelope_ is None else envelope_[edges])
            finally:
                rotation.wigner, rotation.wigner_inv = saved
                if handle is not None:
                    handle.remove()
                alpha._forward_hooks.update(suspended)
            out = attention[start:stop] + x_chunk
            residual = out if block.ffn_shortcut is None else block.ffn_shortcut(out)
            out = block.ffn(block.norm_2(out)) + residual
            return (out, grabbed[-1]) if external_hooks else out

        result = checkpoint(run, normed, x[start:stop], edge_distance, edge_envelope_weight, wigner,
                            wigner_inv, use_reentrant=False, determinism_check="none")
        if external_hooks:
            outputs.append(result[0])
            captures.append(result[1])
        else:
            outputs.append(result)
    if external_hooks:
        order = torch.argsort(torch.cat(edge_lists))
        full = torch.cat(captures, dim=0)[order]
        for hook in external_hooks:
            hook(alpha, None, full)
    return torch.cat(outputs, dim=0)
