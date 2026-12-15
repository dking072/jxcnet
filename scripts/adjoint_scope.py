"""Backward scope of the runtime's custom autograd functions (tiled grid passes, linear THC exchange).

Their non-differentiable backward forms the geometry cotangents (point coordinates, AO centres, THC chart and
coupling inputs) whenever those inputs carry a graph, because ``ctx.needs_input_grad`` cannot tell which inputs an
``autograd.grad`` call actually requested.  An orbital-only derivative such as the excited-state right-hand side
d omega / dC then pays for geometry passes it discards.  Inside ``density_adjoints_only()`` those functions return
None for the geometry inputs; only use it around ``autograd.grad`` calls whose ``inputs`` are density / orbital
leaves (a geometry gradient requested inside would silently be zero).
"""
from __future__ import annotations

import contextlib

_STATE = {"geometry": True}


def geometry_adjoints() -> bool:
    """False inside density_adjoints_only()."""
    return _STATE["geometry"]


@contextlib.contextmanager
def density_adjoints_only():
    previous = _STATE["geometry"]
    _STATE["geometry"] = False
    try:
        yield
    finally:
        _STATE["geometry"] = previous
