"""Version-stable access to e3nn's private ``_spherical_harmonics(lmax, x, y, z)``.

e3nn >= 0.5 returns component-normalized harmonics from the private function (|Y_l| = sqrt(2l+1) on the unit
sphere); e3nn 0.4, which MACE pins, returns norm-normalized ones (|Y_l| = 1).  The learned grids and charts were
trained with the former, so under 0.4 the values are rescaled here; under >= 0.5 ``_spherical_harmonics`` is e3nn's
own function object (bitwise identical, no extra work in compiled or graph-captured code)."""
from __future__ import annotations

import torch
from e3nn.o3._spherical_harmonics import _spherical_harmonics as _e3nn_spherical_harmonics


def _component_normalized() -> bool:
    one = torch.ones(1, dtype=torch.float64)
    probe = _e3nn_spherical_harmonics(1, 0.0 * one, 0.0 * one, one)[0, 1:4]
    return abs(float(probe.norm()) - 3.0**0.5) < 1.0e-6


COMPONENT_NORMALIZED = _component_normalized()

if COMPONENT_NORMALIZED:
    _spherical_harmonics = _e3nn_spherical_harmonics
else:

    def _spherical_harmonics(lmax: int, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        values = _e3nn_spherical_harmonics(lmax, x, y, z)
        scale = torch.cat(
            [torch.full((2 * l + 1,), (2 * l + 1) ** 0.5, dtype=values.dtype, device=values.device)
             for l in range(lmax + 1)]
        )
        return values * scale
