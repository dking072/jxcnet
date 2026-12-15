"""Uniform-radius quintic Hermite radial tables."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class QuinticRadialTable:
    """Polynomial coefficients shaped ``[interval, contraction, 6]``."""

    coefficients: torch.Tensor
    spacing: float
    maximum_radius: float


def quintic_coefficients(
    value0: torch.Tensor,
    derivative0: torch.Tensor,
    second0: torch.Tensor,
    value1: torch.Tensor,
    derivative1: torch.Tensor,
    second1: torch.Tensor,
    spacing: float,
) -> torch.Tensor:
    """Return coefficients in the normalized interval coordinate ``t``."""

    h = float(spacing)
    a0 = value0
    a1 = h * derivative0
    a2 = 0.5 * h * h * second0
    b0 = value1 - a0 - a1 - a2
    b1 = h * derivative1 - a1 - 2.0 * a2
    b2 = h * h * second1 - 2.0 * a2
    # Solve the constant endpoint system analytically.
    a3 = 10.0 * b0 - 4.0 * b1 + 0.5 * b2
    a4 = -15.0 * b0 + 7.0 * b1 - b2
    a5 = 6.0 * b0 - 3.0 * b1 + 0.5 * b2
    return torch.stack((a0, a1, a2, a3, a4, a5), dim=-1)


def evaluate_quintic(
    coefficients: torch.Tensor,
    coordinate: torch.Tensor,
    spacing: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate value and first two radius derivatives.

    ``coefficients`` may have arbitrary leading dimensions followed by six;
    ``coordinate`` must broadcast over those leading dimensions.
    """

    t = coordinate
    a0, a1, a2, a3, a4, a5 = coefficients.unbind(-1)
    value = a0 + t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))))
    first_t = a1 + t * (
        2.0 * a2 + t * (3.0 * a3 + t * (4.0 * a4 + t * 5.0 * a5))
    )
    second_t = 2.0 * a2 + t * (
        6.0 * a3 + t * (12.0 * a4 + t * 20.0 * a5)
    )
    inverse = 1.0 / float(spacing)
    return value, first_t * inverse, second_t * inverse * inverse
