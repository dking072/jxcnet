"""Opt-in C2/C3/C4 joins of an inverse rational-quadratic radial CDF.

Only small intervals around interior cumulative-mass knots are changed.
Weights must use the returned inverse derivative, not the old RQS value.
The interval width is a smooth function of both adjacent bin heights.
This changes the scalar quadrature and requires model-level qualification.
"""
from __future__ import annotations

import math
import torch


def inverse_bin_jet(quantile, left_mass, height, dl, dr, index, bins, *, order=2):
    """Inverse value and up to four quantile derivatives in a known bin.

    The optional higher jets are analytic derivatives of the same rational
    quadratic, not finite differences or additional autograd traversals.
    """
    if order not in (2, 3, 4):
        raise ValueError('inverse jet order must be 2, 3 or 4')
    slope = height * bins
    y = quantile - left_mass
    curvature = dl + dr - 2 * slope
    a = y * curvature + height * (slope - dl)
    b = height * dl - y * curvature
    c = -slope * y
    t = 2 * c / (-b - (b.square() - 4 * a * c).clamp_min(0).sqrt())
    common = t * (1 - t)
    denominator = slope + curvature * common
    numerator = dr * t.square() + 2 * slope * common + dl * (1 - t).square()
    first = slope.square() * numerator / denominator.square()
    numerator_prime = 2 * (dr * t + slope * (1 - 2 * t) - dl * (1 - t))
    denominator_prime = curvature * (1 - 2 * t)
    second = bins * slope.square() * (
        numerator_prime * denominator - 2 * numerator * denominator_prime
    ) / denominator.pow(3)
    result = ((index.to(t) + t) / bins, first.reciprocal(), -second / first.pow(3))
    if order == 2:
        return result
    numerator_second = 2 * curvature
    denominator_second = -2 * curvature
    third = bins**2 * slope.square() * (
        numerator_second / denominator.square()
        - 4 * numerator_prime * denominator_prime / denominator.pow(3)
        - 2 * numerator * denominator_second / denominator.pow(3)
        + 6 * numerator * denominator_prime.square() / denominator.pow(4)
    )
    result += (3 * second.square() / first.pow(5) - third / first.pow(4),)
    if order == 3:
        return result
    fourth = bins**3 * slope.square() * (
        - 6 * numerator_second * denominator_prime / denominator.pow(3)
        - 6 * numerator_prime * denominator_second / denominator.pow(3)
        + 18 * numerator_prime * denominator_prime.square() / denominator.pow(4)
        + 18 * numerator * denominator_prime * denominator_second / denominator.pow(4)
        - 24 * numerator * denominator_prime.pow(3) / denominator.pow(5)
    )
    return result + (
        -15 * second.pow(3) / first.pow(7)
        + 10 * second * third / first.pow(6) - fourth / first.pow(5),
    )


def hermite_derivative_bernstein(span, left, right):
    """Derivative coefficients of the degree-(2m+1) endpoint interpolant.

    A positive coefficient inventory certifies a positive derivative over
    the whole join. It is exposed for audits, not clipped at runtime.
    """
    order = len(left) - 1
    if order not in (2, 3, 4) or len(right) != len(left):
        raise ValueError('matching jets through order 2, 3 or 4 required')
    degree = 2 * order
    def boundary(jet, sign):
        differences = [jet[k + 1] * (sign * span)**k
            * math.factorial(degree - k) / math.factorial(degree)
            for k in range(order)]
        return [sum(math.comb(j, k) * differences[k] for k in range(j+1))
            for j in range(order)]
    head, tail = boundary(left, 1), boundary(right, -1)[::-1]
    middle = (degree + 1) * (right[0] - left[0]) / span - sum(head) - sum(tail)
    return tuple(head + [middle] + tail)


def smooth_hermite_jet(t, span, left, right):
    """Stable Bernstein/de Casteljau evaluation of higher-order joins."""
    derivative_coefficients = hermite_derivative_bernstein(span, left, right)
    value_coefficients = [left[0]]
    for coefficient in derivative_coefficients:
        value_coefficients.append(value_coefficients[-1]
            + span * coefficient / len(derivative_coefficients))
    def evaluate(coefficients):
        row = tuple(coefficients)
        while len(row) > 1:
            row = tuple((1-t)*a + t*b for a, b in zip(row[:-1], row[1:]))
        return row[0]
    return evaluate(value_coefficients), evaluate(derivative_coefficients)


def quintic_hermite_jet(t, span, left, right):
    """Value and derivative with respect to the unscaled quantile."""
    q0, d0, dd0 = left
    q1, d1, dd1 = right
    a0, a1, a2 = q0, span * d0, .5 * span.square() * dd0
    value_residual = q1 - a0 - a1 - a2
    slope_residual = span * d1 - a1 - 2 * a2
    curvature_residual = span.square() * dd1 - 2 * a2
    a3 = 10 * value_residual - 4 * slope_residual + .5 * curvature_residual
    a4 = -15 * value_residual + 7 * slope_residual - curvature_residual
    a5 = 6 * value_residual - 3 * slope_residual + .5 * curvature_residual
    value = a0 + t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))))
    derivative = (a1 + t * (2 * a2 + t * (3 * a3 + t * (4 * a4 + 5 * t * a5)))) / span
    return value, derivative


def inverse_join_half_width(hl, hr, dl, dk, dr, bins, fraction):
    """Smoothly restrict the interval if either inverse has sharp curvature.

    The dimensionless relative-slope change at the central knot is bounded
    by 1/8. This avoids broad Hermite overshoots for extreme bounded logits;
    actual positive Jacobians are still monitored by the audit executor.
    """
    nominal = fraction * hl * hr / (hl + hr)
    sl, sr = hl * bins, hr * bins
    fpp_left = 2 * bins * ((dk - sl) + dk * (dl + dk - 2 * sl) / sl)
    fpp_right = 2 * bins * ((sr - dk) - dk * (dk + dr - 2 * sr) / sr)
    relative_curvature2 = (fpp_left.square() + fpp_right.square()) / dk.pow(4)
    return nominal / (1 + 64 * nominal.square() * relative_curvature2).sqrt()


def join_inverse_cdf(quantile, index, heights, derivatives, base_value,
                     base_forward_derivative, fraction, *, order=2):
    """Flat [row,sample] inverse values with smooth, nonoverlapping joins.

    fraction=0 is exactly the legacy map. Positive fraction must be <=0.25.
    Positivity of the interpolant derivative is checked in the qualification
    audit; it is not imposed by clipping (which would introduce a new kink).
    """
    if not math.isfinite(fraction) or not 0 <= fraction <= .25:
        raise ValueError('inverse-CDF join fraction must be in [0,0.25]')
    if order not in (2, 3, 4):
        raise ValueError('inverse join order must be 2, 3 or 4')
    if fraction == 0:
        return base_value, base_forward_derivative
    bins = heights.shape[-1]
    cumulative = torch.cat((heights.new_zeros(heights.shape[0], 1),
                            heights.cumsum(-1)), dim=-1)
    left = cumulative.gather(1, index)
    right = cumulative.gather(1, index + 1)
    knot_index = index + (quantile - left > right - quantile).long()
    interior = (knot_index > 0) & (knot_index < bins)
    k = knot_index.clamp(1, bins - 1)
    center = cumulative.gather(1, k)
    hl, hr = heights.gather(1, k - 1), heights.gather(1, k)
    dl, dk, dr = (derivatives.gather(1, j) for j in (k - 1, k, k + 1))
    half_width = inverse_join_half_width(hl, hr, dl, dk, dr, bins, fraction)
    span = 2 * half_width
    lo, hi = center - half_width, center + half_width
    lj = inverse_bin_jet(lo, center - hl, hl, dl, dk, k - 1, bins, order=order)
    rj = inverse_bin_jet(hi, center, hr, dk, dr, k, bins, order=order)
    # Clamp only unused extrapolation. Joins match through the selected order
    # at these boundaries, so this does not change the active interior jet.
    t = ((quantile - lo) / span).clamp(0, 1)
    interpolation = quintic_hermite_jet if order == 2 else smooth_hermite_jet
    value, inverse_derivative = interpolation(t, span, lj, rj)
    active = interior & (quantile > lo) & (quantile < hi)
    return (torch.where(active, value, base_value),
            torch.where(active, inverse_derivative.reciprocal(), base_forward_derivative))
