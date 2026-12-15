"""triton.jit for the M2 runtime's kernels whose integer sizes and index-table views change with the geometry.

Triton compiles one binary per specialization key of a launch: besides the constexprs, every int argument is keyed on
== 1 and on divisibility by 16, and every pointer on 16-byte alignment.  In MD the per-chunk counts (pairs of a chunk,
rows of the last chunk, entries of a group) and the offsets of index lists that are slices of one buffer change from
step to step, so a step can meet a key no earlier step had and compile it on the spot: W64 RTX 5090 with a cold cache
~1-5 s at steps 5, 6, 10 (K0 programs, AO-exchange pair lists, one-electron chunks), H200 3-15 s (W128 up to ~40 s).
``jit(sizes=..., tables=...)`` leaves those arguments unspecialized: ``sizes`` (int arguments used in masks / offsets)
and ``tables`` (index lists read element by element, whose alignment buys nothing).  Data blocks read as vectors keep
their specialization (their allocations are aligned and their strides constant within a run).  The generated code is
the same arithmetic; only the compiler's divisibility assumptions for those arguments are dropped.
"""
from __future__ import annotations

import inspect

import triton

_PARAMS = inspect.signature(triton.jit).parameters
ALIGNMENT = "do_not_specialize_on_alignment" in _PARAMS      # Triton >= 3.3


def jit(*, sizes=(), tables=()):
    """Decorator: triton.jit with the kernel's parameters named in ``sizes`` (ints) not specialized on value and those
    named in ``tables`` (pointers) not specialized on alignment (where this Triton supports it); names the kernel does
    not have are ignored."""
    def decorate(fn):
        names = set(inspect.signature(fn).parameters)
        kw = {}
        s = [n for n in sizes if n in names]
        t = [n for n in tables if n in names]
        if s:
            kw["do_not_specialize"] = s
        if t and ALIGNMENT:
            kw["do_not_specialize_on_alignment"] = t
        return triton.jit(fn, **kw)
    return decorate
