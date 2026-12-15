"""Pair kernel pieces of the THC exchange chart shared by the M1 / M3 boundary (scripts/qm9_cs_boundary.py), the
linear THC context (scripts/qm9_k_thc_linear.py) and the bounded TM trainer (scripts/tm_bounded.py).
"""
from __future__ import annotations

import torch

from model.hybrid.analytic_grid_exchange import finite_cell_coulomb


def _analytic_blocks(
    coordinates: torch.Tensor,
    atomic_weights: torch.Tensor,
    pairs: torch.Tensor,
    width_scale: float,
    width_multipliers: torch.Tensor | None = None,
) -> torch.Tensor:
    """Range-separated finite-cell Coulomb blocks of the atom pairs (the functional's K kernel weights)."""
    left = pairs[0]
    right = pairs[1]
    width = atomic_weights.abs().clamp_min(1.0e-18).pow(1.0 / 3.0) * float(width_scale)
    if width_multipliers is not None:
        if width_multipliers.shape != width.shape:
            raise ValueError("cell-width multipliers must match atom-local grid weights")
        width = width * width_multipliers.to(width)
    displacement = coordinates.index_select(0, left)[:, :, None, :] - coordinates.index_select(
        0, right
    )[:, None, :, :]
    left_width = width.index_select(0, left)
    right_width = width.index_select(0, right)
    from model.functional_spec import current
    spec = current()        # wB97X-D: 0.222036 K_full + 0.777964 K_erf(0.2); B3LYP5: 0.2 K_full
    full = finite_cell_coulomb(displacement, left_width, right_width)
    if not spec.exchange_long_range:
        return spec.exchange_full * full
    long_range = finite_cell_coulomb(
        displacement, left_width, right_width, omega_bohr_inverse=spec.omega
    )
    return spec.exchange_full * full + spec.exchange_long_range * long_range


def _c2_cutoff(
    distance: torch.Tensor, cutoff: float, onset_fraction: float
) -> torch.Tensor:
    """C2 quintic cutoff equal to one below onset and zero at cutoff."""

    onset = float(onset_fraction) * float(cutoff)
    reduced = ((distance - onset) / (float(cutoff) - onset)).clamp(0.0, 1.0)
    smoothstep = reduced**3 * (10.0 + reduced * (-15.0 + 6.0 * reduced))
    return torch.where(distance < float(cutoff), 1.0 - smoothstep, 0.0).clamp(0.0, 1.0)
