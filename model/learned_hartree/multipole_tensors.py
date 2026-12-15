"""Deterministic maps between real spherical moments and Cartesian STFs."""

from __future__ import annotations

from functools import lru_cache
import itertools
import math

import torch
from e3nn import o3

__all__ = ["spherical_to_cartesian_stf"]


@lru_cache(maxsize=None)
def _cpu_spherical_to_cartesian_stf(degree: int) -> torch.Tensor:
    """Return the dual STF basis for e3nn ``normalization='norm'``.

    If ``d_m = int rho r^l Y_lm`` then ``d @ map`` is the Cartesian
    symmetric-traceless moment whose contraction with any STF test tensor is
    identical to the raw Cartesian moment.  Constructing the map from the
    declared e3nn solid harmonics avoids hand-maintained phase conventions at
    l=3 and l=4.
    """

    degree = int(degree)
    if not 0 <= degree <= 8:
        raise ValueError("STF conversion supports 0 <= l <= 8")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(0x51F + degree)
    sample_count = max(96, 8 * math.comb(degree + 2, 2))
    points = torch.randn(
        sample_count,
        3,
        generator=generator,
        dtype=torch.float64,
    )
    powers = tuple(
        (lx, ly, degree - lx - ly)
        for lx in range(degree, -1, -1)
        for ly in range(degree - lx, -1, -1)
    )
    monomials = torch.stack(
        [
            points[:, 0].pow(lx)
            * points[:, 1].pow(ly)
            * points[:, 2].pow(lz)
            for lx, ly, lz in powers
        ],
        dim=-1,
    )
    harmonic = o3.spherical_harmonics(
        degree,
        points,
        normalize=False,
        normalization="norm",
    )
    polynomial = torch.linalg.lstsq(monomials, harmonic).solution
    if not torch.allclose(
        monomials @ polynomial,
        harmonic,
        atol=2.0e-11,
        rtol=2.0e-11,
    ):
        raise RuntimeError("failed to resolve the e3nn solid-harmonic polynomial")

    coefficient = torch.zeros(
        (2 * degree + 1,) + (3,) * degree,
        dtype=torch.float64,
    )
    for row, (lx, ly, lz) in enumerate(powers):
        multiplicity = math.factorial(degree) / (
            math.factorial(lx) * math.factorial(ly) * math.factorial(lz)
        )
        for indices in itertools.product(range(3), repeat=degree):
            if (
                indices.count(0),
                indices.count(1),
                indices.count(2),
            ) == (lx, ly, lz):
                coefficient[(slice(None),) + indices] = (
                    polynomial[row] / multiplicity
                )
    flat = coefficient.reshape(2 * degree + 1, -1)
    gram = flat @ flat.mT
    dual = torch.linalg.solve(gram, flat)
    return dual.contiguous()


def spherical_to_cartesian_stf(
    degree: int,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Return ``[2l+1, 3**l]`` spherical-to-STF coefficients."""

    return _cpu_spherical_to_cartesian_stf(int(degree)).to(
        dtype=dtype,
        device=device,
    )
