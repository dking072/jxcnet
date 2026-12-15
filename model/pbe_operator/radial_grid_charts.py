r"""Monotone radial charts for fixed-direction atom-centred quadrature.

This module contains two deliberately backend-independent radial maps.  They
operate on the structured ``[batch, atom, direction, shell]`` representation
provided by :class:`ConsistentLebedevGridTemplate` and return native atomic
weights in the same representation.

``StickBreakingRadialChart`` is an exact change of coordinates for the
positive triangular transport.  It separates the first radius, total
remaining extent, and normalized internal gap fractions while retaining the
parent pushforward measure exactly.

``RadialImportanceQuantileChart`` constructs a native radial quadrature.  A
monotone rational-quadratic CDF redistributes fixed Chebyshev quantiles before
an M4 tail map is applied.  Its weights use the analytic inverse-CDF
derivative and never reconstruct a parent transport Jacobian.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

__all__ = [
    "MonotoneRQSCDF",
    "RationalQuadraticSplineResult",
    "RadialImportanceQuantileChart",
    "RadialImportanceQuantileHead",
    "StickBreakingRadialChart",
    "StickBreakingRadialHead",
    "StickBreakingTargets",
    "m4_shape",
    "m4_shape_derivative",
]


def m4_shape(value: torch.Tensor) -> torch.Tensor:
    """Return the element-independent Treutler--Ahlrichs M4 shape."""

    return -(2.0 * value).pow(0.6) * torch.log1p(-value)


def m4_shape_derivative(value: torch.Tensor) -> torch.Tensor:
    """Return the analytic derivative of :func:`m4_shape`."""

    return (2.0**0.6) * (
        -0.6 * value.pow(-0.4) * torch.log1p(-value)
        + value.pow(0.6) / (1.0 - value)
    )


# Radial maps g(u), u in (0, 1), under the learned quantile CDF (r = scale * g(F^-1(q))).  The production chart uses
# Treutler-Ahlrichs M4; the others exist for the base-map ablation (MLES_RADIAL_MAP, read when a chart is built):
# linear, log (Treutler-Ahlrichs M1 / Ahlrichs), Becke (u / (1 - u)), Mura-Knowles (-ln(1 - u^3)) and a Delley-type
# map (-ln(1 - u^2)).  A non-M4 map is rescaled per element so that its outermost cold node sits at M4's radius.
RADIAL_MAPS = {
    "m4": (lambda u: m4_shape(u), lambda u: m4_shape_derivative(u)),
    "linear": (lambda u: u, lambda u: torch.ones_like(u)),
    "log": (lambda u: -torch.log1p(-u), lambda u: 1.0 / (1.0 - u)),
    "becke": (lambda u: u / (1.0 - u), lambda u: 1.0 / (1.0 - u).square()),
    "mura_knowles": (lambda u: -torch.log1p(-u.pow(3)), lambda u: 3.0 * u.square() / (1.0 - u.pow(3))),
    "delley": (lambda u: -torch.log1p(-u.square()), lambda u: 2.0 * u / (1.0 - u.square())),
}


@dataclass(frozen=True)
class StickBreakingTargets:
    """Exact stick coordinates corresponding to a triangular radial rule."""

    first_log_residual: torch.Tensor
    extent_log_residual: torch.Tensor
    fraction_logits: torch.Tensor
    first_radius: torch.Tensor
    total_extent: torch.Tensor
    gap_fractions: torch.Tensor


class StickBreakingRadialChart(nn.Module):
    r"""Exact stick-breaking reparameterization of positive radial gaps.

    The chart accepts one first-radius residual, one total-extent residual,
    and ``K - 1`` residual fraction logits per spoke.  Invalid padded shells
    are kept at zero and never enter a normalization.
    """

    def __init__(
        self,
        template: Any,
        *,
        first_log_scale: float = 1.0,
        extent_log_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if first_log_scale <= 0.0 or extent_log_scale <= 0.0:
            raise ValueError("stick log scales must be positive")
        self.first_log_scale = float(first_log_scale)
        self.extent_log_scale = float(extent_log_scale)

        atom_element = template.atom_element_indices
        parent_radii = template.parent_radii[atom_element][
            :, None, :
        ].expand(
            len(atom_element),
            template.maximum_directions,
            template.maximum_shells,
        ).clone()
        valid = template.structured_valid_mask.detach().clone()
        parent_radii = parent_radii * valid.to(parent_radii.dtype)
        reference_increment = parent_radii.clone()
        reference_increment[..., 1:] = (
            parent_radii[..., 1:] - parent_radii[..., :-1]
        )
        gap_valid = valid[..., 1:] & valid[..., :-1]
        direction_valid = valid[..., 0]
        reference_first = parent_radii[..., 0]
        shell_counts = valid.sum(dim=-1)
        last = (shell_counts - 1).clamp_min(0)[..., None]
        reference_last = parent_radii.gather(-1, last).squeeze(-1)
        reference_extent = reference_last - reference_first
        if bool((reference_first[direction_valid] <= 0.0).any()):
            raise ValueError("parent first radii must be positive")
        if bool((reference_extent[direction_valid] <= 0.0).any()):
            raise ValueError("parent radial extents must be positive")
        reference_fraction = torch.zeros_like(reference_increment[..., 1:])
        reference_fraction[gap_valid] = (
            reference_increment[..., 1:][gap_valid]
            / reference_extent[..., None].expand_as(reference_fraction)[gap_valid]
        )
        fraction_sum = reference_fraction.sum(dim=-1)
        if not torch.allclose(
            fraction_sum[direction_valid],
            torch.ones_like(fraction_sum[direction_valid]),
            rtol=2.0e-13,
            atol=2.0e-13,
        ):
            raise ValueError("parent radial gaps do not form a partition")

        self.register_buffer("valid_mask", valid, persistent=False)
        self.register_buffer("gap_valid_mask", gap_valid, persistent=False)
        self.register_buffer(
            "direction_valid_mask", direction_valid, persistent=False
        )
        self.register_buffer(
            "reference_radii", parent_radii, persistent=False
        )
        self.register_buffer(
            "reference_increments", reference_increment, persistent=False
        )
        self.register_buffer(
            "reference_first_radius", reference_first, persistent=False
        )
        self.register_buffer(
            "reference_total_extent", reference_extent, persistent=False
        )
        self.register_buffer(
            "reference_gap_fractions", reference_fraction, persistent=False
        )
        self.register_buffer(
            "reference_atomic_weights",
            template.structured_parent_weights.detach().clone(),
            persistent=False,
        )

    @property
    def atoms(self) -> int:
        return self.valid_mask.shape[0]

    @property
    def directions(self) -> int:
        return self.valid_mask.shape[1]

    @property
    def shells(self) -> int:
        return self.valid_mask.shape[2]

    def _validate_inputs(
        self,
        first_log_residual: torch.Tensor,
        extent_log_residual: torch.Tensor,
        fraction_logits: torch.Tensor,
    ) -> None:
        expected_spoke = (self.atoms, self.directions)
        if first_log_residual.ndim != 3:
            raise ValueError(
                "stick first-radius residual must have shape "
                "[batch,atom,direction]"
            )
        if first_log_residual.shape[1:] != expected_spoke:
            raise ValueError("stick first-radius residual has the wrong topology")
        if extent_log_residual.shape != first_log_residual.shape:
            raise ValueError("stick total-extent residual has the wrong shape")
        expected_fraction = (
            first_log_residual.shape[0],
            self.atoms,
            self.directions,
            self.shells - 1,
        )
        if fraction_logits.shape != expected_fraction:
            raise ValueError(
                f"stick fraction logits have shape {tuple(fraction_logits.shape)}, "
                f"expected {expected_fraction}"
            )

    def _fractions(self, fraction_logits: torch.Tensor) -> torch.Tensor:
        gap_valid = self.gap_valid_mask[None]
        count = gap_valid.sum(dim=-1, keepdim=True).clamp_min(1)
        centered = fraction_logits - (
            (fraction_logits * gap_valid.to(fraction_logits.dtype)).sum(
                dim=-1, keepdim=True
            )
            / count
        )
        log_parent = torch.where(
            gap_valid,
            torch.log(
                self.reference_gap_fractions[None].to(fraction_logits).clamp_min(
                    torch.finfo(fraction_logits.dtype).tiny
                )
            ),
            torch.full_like(fraction_logits, -torch.inf),
        )
        log_fraction = log_parent + centered
        fraction = torch.softmax(log_fraction, dim=-1)
        return torch.where(gap_valid, fraction, torch.zeros_like(fraction))

    def forward(
        self,
        first_log_residual: torch.Tensor,
        extent_log_residual: torch.Tensor,
        fraction_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        self._validate_inputs(
            first_log_residual,
            extent_log_residual,
            fraction_logits,
        )
        batch = first_log_residual.shape[0]
        direction_valid = self.direction_valid_mask[None]
        first = self.reference_first_radius[None].to(first_log_residual) * torch.exp(
            self.first_log_scale * first_log_residual
        )
        extent = self.reference_total_extent[None].to(
            extent_log_residual
        ) * torch.exp(self.extent_log_scale * extent_log_residual)
        first = torch.where(direction_valid, first, torch.zeros_like(first))
        extent = torch.where(direction_valid, extent, torch.zeros_like(extent))
        fraction = self._fractions(fraction_logits)
        increments = torch.cat((first[..., None], extent[..., None] * fraction), dim=-1)
        radii = torch.cumsum(increments, dim=-1)
        valid = self.valid_mask[None].expand(batch, -1, -1, -1)
        radii = torch.where(valid, radii, torch.zeros_like(radii))
        increments = torch.where(valid, increments, torch.zeros_like(increments))

        reference_radii = self.reference_radii[None].to(radii)
        reference_increments = self.reference_increments[None].to(radii)
        radial_jacobian = torch.zeros_like(radii)
        active_jacobian = (
            (radii[valid] / reference_radii.expand_as(radii)[valid]).square()
            * increments[valid]
            / reference_increments.expand_as(increments)[valid]
        )
        radial_jacobian[valid] = active_jacobian
        atomic_weight = (
            self.reference_atomic_weights[None].to(radii) * radial_jacobian
        )
        active_fraction = self.gap_valid_mask[None].expand_as(fraction)
        entropy_terms = torch.where(
            active_fraction,
            -fraction * torch.log(fraction.clamp_min(torch.finfo(radii.dtype).tiny)),
            torch.zeros_like(fraction),
        )
        parent_fraction = self.reference_gap_fractions[None].to(fraction)
        kl_terms = torch.where(
            active_fraction,
            fraction
            * (
                torch.log(fraction.clamp_min(torch.finfo(radii.dtype).tiny))
                - torch.log(
                    parent_fraction.clamp_min(torch.finfo(radii.dtype).tiny)
                )
            ),
            torch.zeros_like(fraction),
        )
        diagnostics = {
            "stick_first_radius": first,
            "stick_total_extent": extent,
            "stick_gap_fractions": fraction,
            "stick_centered_fraction_logits": fraction_logits
            - (
                (
                    fraction_logits
                    * self.gap_valid_mask[None].to(fraction_logits.dtype)
                ).sum(dim=-1, keepdim=True)
                / self.gap_valid_mask[None]
                .sum(dim=-1, keepdim=True)
                .clamp_min(1)
            ),
            "stick_fraction_entropy": entropy_terms.sum(dim=-1),
            "stick_fraction_kl_from_parent": kl_terms.sum(dim=-1),
            "stick_interval_stretch": increments
            / reference_increments.to(increments).clamp_min(1.0e-30),
            "radial_jacobian": radial_jacobian,
            "native_atomic_weights": atomic_weight,
            "native_radii": radii,
        }
        return radii, atomic_weight, diagnostics

    def targets_from_triangle(
        self,
        triangle_radii: torch.Tensor,
    ) -> StickBreakingTargets:
        """Convert any ordered triangular grid to exact stick coordinates."""

        if triangle_radii.ndim != 4 or triangle_radii.shape[1:] != tuple(
            self.valid_mask.shape
        ):
            raise ValueError(
                "triangle radii must have shape [batch,atom,direction,shell]"
            )
        batch = triangle_radii.shape[0]
        valid = self.valid_mask[None].expand(batch, -1, -1, -1)
        increments = triangle_radii.clone()
        increments[..., 1:] = (
            triangle_radii[..., 1:] - triangle_radii[..., :-1]
        )
        if not bool(torch.isfinite(triangle_radii[valid]).all()):
            raise ValueError("triangle radii must be finite")
        if bool((increments[valid] <= 0.0).any()):
            raise ValueError("triangle radii must be strictly ordered")
        first = triangle_radii[..., 0]
        shell_counts = self.valid_mask.sum(dim=-1)
        gather_index = (shell_counts - 1)[None, ..., None].expand(
            batch, -1, -1, -1
        )
        last = triangle_radii.gather(-1, gather_index).squeeze(-1)
        extent = last - first
        direction_valid = self.direction_valid_mask[None]
        if bool((extent[direction_valid.expand_as(extent)] <= 0.0).any()):
            raise ValueError("triangle total extents must be positive")
        fraction = torch.zeros_like(increments[..., 1:])
        gap_valid = self.gap_valid_mask[None].expand_as(fraction)
        fraction[gap_valid] = (
            increments[..., 1:][gap_valid]
            / extent[..., None].expand_as(fraction)[gap_valid]
        )
        first_residual = torch.zeros_like(first)
        extent_residual = torch.zeros_like(extent)
        first_residual[direction_valid.expand_as(first)] = (
            torch.log(
                first[direction_valid.expand_as(first)]
                / self.reference_first_radius[None]
                .to(first)
                .expand_as(first)[direction_valid.expand_as(first)]
            )
            / self.first_log_scale
        )
        extent_residual[direction_valid.expand_as(extent)] = (
            torch.log(
                extent[direction_valid.expand_as(extent)]
                / self.reference_total_extent[None]
                .to(extent)
                .expand_as(extent)[direction_valid.expand_as(extent)]
            )
            / self.extent_log_scale
        )
        logits = torch.zeros_like(fraction)
        parent = self.reference_gap_fractions[None].to(fraction).expand_as(fraction)
        logits[gap_valid] = torch.log(fraction[gap_valid] / parent[gap_valid])
        count = gap_valid.sum(dim=-1, keepdim=True).clamp_min(1)
        logits = logits - (
            (logits * gap_valid.to(logits.dtype)).sum(dim=-1, keepdim=True)
            / count
        )
        logits = torch.where(gap_valid, logits, torch.zeros_like(logits))
        return StickBreakingTargets(
            first_log_residual=first_residual,
            extent_log_residual=extent_residual,
            fraction_logits=logits,
            first_radius=first,
            total_extent=extent,
            gap_fractions=fraction,
        )


class StickBreakingRadialHead(nn.Module):
    """Zero-initialized spoke-token readout for a stick-breaking chart."""

    def __init__(self, chart: StickBreakingRadialChart, hidden_channels: int) -> None:
        super().__init__()
        if hidden_channels < 1:
            raise ValueError("stick head width must be positive")
        self.chart = chart
        self.readout = nn.Linear(hidden_channels, chart.shells + 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(
        self, spoke_tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if spoke_tokens.ndim != 4:
            raise ValueError("spoke tokens must have shape [batch,atom,direction,channel]")
        output = self.readout(spoke_tokens) / math.sqrt(
            float(spoke_tokens.shape[-1])
        )
        output = output.to(self.chart.reference_radii)
        return self.chart(output[..., 0], output[..., 1], output[..., 2:])


@dataclass(frozen=True)
class RationalQuadraticSplineResult:
    """Value and local derivative of a monotone rational-quadratic map."""

    value: torch.Tensor
    derivative: torch.Tensor
    bin_index: torch.Tensor
    bin_heights: torch.Tensor
    knot_derivatives: torch.Tensor


class MonotoneRQSCDF(nn.Module):
    """Monotone rational-quadratic CDF with fixed uniform input bins."""

    def __init__(
        self,
        bins: int,
        *,
        minimum_bin_height: float = 1.0e-4,
        minimum_derivative: float = 1.0e-4,
        height_logit_bound: float | None = None,
        derivative_log_bound: float | None = None,
    ) -> None:
        super().__init__()
        if bins < 2:
            raise ValueError("an RQS CDF requires at least two bins")
        if not 0.0 < minimum_bin_height < 1.0 / bins:
            raise ValueError("minimum RQS bin height is out of range")
        if not 0.0 < minimum_derivative < 1.0:
            raise ValueError("minimum RQS derivative is out of range")
        self.bins = int(bins)
        self.minimum_bin_height = float(minimum_bin_height)
        self.minimum_derivative = float(minimum_derivative)
        # Explicit candidate-only setting; no checkpoint/default change.
        self.inverse_join_fraction = 0.0
        self.inverse_join_order = 2
        if height_logit_bound is not None and height_logit_bound <= 0.0:
            raise ValueError("the RQS height-logit bound must be positive")
        if derivative_log_bound is not None and derivative_log_bound <= 0.0:
            raise ValueError("the RQS derivative-log bound must be positive")
        self.height_logit_bound = (
            None if height_logit_bound is None else float(height_logit_bound)
        )
        self.derivative_log_bound = (
            None
            if derivative_log_bound is None
            else float(derivative_log_bound)
        )
        identity_raw_derivative = math.log(
            math.expm1(1.0 - self.minimum_derivative)
        )
        self.register_buffer(
            "identity_raw_derivative",
            torch.as_tensor(identity_raw_derivative, dtype=torch.float64),
            persistent=False,
        )

    def parameters(
        self,
        height_logits: torch.Tensor,
        derivative_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if height_logits.shape[-1] != self.bins:
            raise ValueError("RQS height logits do not match the bin count")
        if derivative_logits.shape != (
            *height_logits.shape[:-1],
            self.bins + 1,
        ):
            raise ValueError("RQS derivative logits have the wrong shape")
        if self.height_logit_bound is not None:
            height_logits = self.height_logit_bound * torch.tanh(height_logits)
        centered = height_logits - height_logits.mean(dim=-1, keepdim=True)
        probability = torch.softmax(centered, dim=-1)
        free_mass = 1.0 - self.bins * self.minimum_bin_height
        heights = self.minimum_bin_height + free_mass * probability
        if self.derivative_log_bound is None:
            derivatives = self.minimum_derivative + F.softplus(
                self.identity_raw_derivative.to(derivative_logits)
                + derivative_logits
            )
        else:
            derivatives = torch.exp(
                self.derivative_log_bound * torch.tanh(derivative_logits)
            )
        return heights, derivatives

    @staticmethod
    def _flatten_values(
        values: torch.Tensor,
        parameter_prefix: torch.Size,
    ) -> tuple[torch.Tensor, torch.Size]:
        if values.shape[: len(parameter_prefix)] != parameter_prefix:
            raise ValueError("RQS values do not share the parameter batch prefix")
        sample_shape = values.shape[len(parameter_prefix) :]
        rows = math.prod(parameter_prefix) if parameter_prefix else 1
        return values.reshape(rows, -1), sample_shape

    @staticmethod
    def _gather(parameter: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        return parameter.gather(1, index)

    def _evaluate_bins(
        self,
        fraction: torch.Tensor,
        height: torch.Tensor,
        left_derivative: torch.Tensor,
        right_derivative: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        width = 1.0 / self.bins
        slope = height / width
        complement = 1.0 - fraction
        common = fraction * complement
        denominator = slope + (
            right_derivative + left_derivative - 2.0 * slope
        ) * common
        numerator = height * (
            slope * fraction.square()
            + left_derivative * fraction * complement
        )
        derivative_numerator = slope.square() * (
            right_derivative * fraction.square()
            + 2.0 * slope * common
            + left_derivative * complement.square()
        )
        derivative = derivative_numerator / denominator.square()
        return numerator / denominator, derivative

    def forward(
        self,
        value: torch.Tensor,
        height_logits: torch.Tensor,
        derivative_logits: torch.Tensor,
    ) -> RationalQuadraticSplineResult:
        """Evaluate ``F(value)`` and ``F'(value)``."""

        heights, derivatives = self.parameters(
            height_logits, derivative_logits
        )
        prefix = height_logits.shape[:-1]
        flat_value, sample_shape = self._flatten_values(value, prefix)
        rows = flat_value.shape[0]
        flat_heights = heights.reshape(rows, self.bins)
        flat_derivatives = derivatives.reshape(rows, self.bins + 1)
        clamped = flat_value.clamp(0.0, 1.0)
        index = torch.floor(clamped * self.bins).long().clamp(0, self.bins - 1)
        left_x = index.to(clamped.dtype) / self.bins
        fraction = (clamped - left_x) * self.bins
        height = self._gather(flat_heights, index)
        left_derivative = self._gather(flat_derivatives, index)
        right_derivative = self._gather(flat_derivatives, index + 1)
        cumulative = torch.cat(
            (
                flat_heights.new_zeros(rows, 1),
                torch.cumsum(flat_heights, dim=-1)[:, :-1],
            ),
            dim=-1,
        )
        left_y = self._gather(cumulative, index)
        local_value, local_derivative = self._evaluate_bins(
            fraction,
            height,
            left_derivative,
            right_derivative,
        )
        output = left_y + local_value
        output = torch.where(clamped == 0.0, torch.zeros_like(output), output)
        output = torch.where(clamped == 1.0, torch.ones_like(output), output)
        target_shape = (*prefix, *sample_shape)
        return RationalQuadraticSplineResult(
            value=output.reshape(target_shape),
            derivative=local_derivative.reshape(target_shape),
            bin_index=index.reshape(target_shape),
            bin_heights=heights,
            knot_derivatives=derivatives,
        )

    def inverse(
        self,
        quantile: torch.Tensor,
        height_logits: torch.Tensor,
        derivative_logits: torch.Tensor,
    ) -> RationalQuadraticSplineResult:
        """Evaluate the analytic inverse ``F^{-1}(quantile)``.

        The returned derivative is ``F'(F^{-1}(quantile))`` rather than the
        reciprocal.  This is the quantity needed by native radial weights.
        """

        heights, derivatives = self.parameters(
            height_logits, derivative_logits
        )
        prefix = height_logits.shape[:-1]
        flat_quantile, sample_shape = self._flatten_values(quantile, prefix)
        rows = flat_quantile.shape[0]
        flat_heights = heights.reshape(rows, self.bins)
        flat_derivatives = derivatives.reshape(rows, self.bins + 1)
        cumulative = torch.cat(
            (
                flat_heights.new_zeros(rows, 1),
                torch.cumsum(flat_heights, dim=-1)[:, :-1],
                flat_heights.new_ones(rows, 1),
            ),
            dim=-1,
        )
        clamped = flat_quantile.clamp(0.0, 1.0)
        index = torch.searchsorted(
            cumulative[:, 1:-1].contiguous(),
            clamped.contiguous(),
            right=True,
        ).clamp(0, self.bins - 1)
        left_y = self._gather(cumulative[:, :-1], index)
        height = self._gather(flat_heights, index)
        left_derivative = self._gather(flat_derivatives, index)
        right_derivative = self._gather(flat_derivatives, index + 1)
        width = 1.0 / self.bins
        slope = height / width
        local_y = clamped - left_y
        curvature = left_derivative + right_derivative - 2.0 * slope
        coefficient_a = local_y * curvature + height * (
            slope - left_derivative
        )
        coefficient_b = height * left_derivative - local_y * curvature
        coefficient_c = -slope * local_y
        discriminant = (
            coefficient_b.square()
            - 4.0 * coefficient_a * coefficient_c
        ).clamp_min(0.0)
        denominator = -coefficient_b - torch.sqrt(discriminant)
        fraction = 2.0 * coefficient_c / denominator
        fraction = fraction.clamp(0.0, 1.0)
        local_value, local_derivative = self._evaluate_bins(
            fraction,
            height,
            left_derivative,
            right_derivative,
        )
        # ``local_value`` is intentionally evaluated as a consistency path:
        # it retains a differentiable dependence on all selected parameters
        # and catches formula drift in tests.  The inverse coordinate itself
        # is the analytic root above.
        del local_value
        output = (index.to(fraction.dtype) + fraction) / self.bins
        if self.inverse_join_fraction:
            from .smooth_inverse_cdf import join_inverse_cdf
            output, local_derivative = join_inverse_cdf(
                clamped, index, flat_heights, flat_derivatives, output,
                local_derivative, self.inverse_join_fraction,
                order=self.inverse_join_order,
            )
        output = torch.where(clamped == 0.0, torch.zeros_like(output), output)
        output = torch.where(clamped == 1.0, torch.ones_like(output), output)
        target_shape = (*prefix, *sample_shape)
        return RationalQuadraticSplineResult(
            value=output.reshape(target_shape),
            derivative=local_derivative.reshape(target_shape),
            bin_index=index.reshape(target_shape),
            bin_heights=heights,
            knot_derivatives=derivatives,
        )


class RadialImportanceQuantileChart(nn.Module):
    """Native M4 quadrature evaluated at learned inverse-CDF quantiles."""

    def __init__(
        self,
        template: Any,
        *,
        bins: int,
        minimum_bin_height: float = 1.0e-4,
        minimum_derivative: float = 1.0e-4,
        height_logit_bound: float | None = None,
        derivative_log_bound: float | None = None,
    ) -> None:
        super().__init__()
        self.bins = int(bins)
        self.cdf = MonotoneRQSCDF(
            bins,
            minimum_bin_height=minimum_bin_height,
            minimum_derivative=minimum_derivative,
            height_logit_bound=height_logit_bound,
            derivative_log_bound=derivative_log_bound,
        )
        dtype = template.offsets.dtype
        device = template.offsets.device
        elements = len(template.elements)
        shells = template.maximum_shells
        quantiles = torch.full(
            (elements, shells), 0.5, dtype=dtype, device=device
        )
        canonical_weights = torch.zeros_like(quantiles)
        from pyscf.dft.radi import _treutler_ahlrichs_xi

        element_scale = torch.as_tensor(
            [
                _treutler_ahlrichs_xi[int(atomic_number)] / math.log(2.0)
                for atomic_number in template.elements
            ],
            dtype=dtype,
            device=device,
        )
        drops = getattr(template, "inner_shell_drop_by_number", {}) or {}
        for element, count_tensor in enumerate(template.element_shell_counts):
            count = int(count_tensor)
            # inner-shell drop (CanonicalGridRule.inner_shell_drop_counts): the outer ``count`` nodes of a
            # (count + drop)-node rule, so kept shells keep their quantiles
            drop = int(drops.get(int(template.elements[element]), 0))
            full = count + drop
            theta = (
                torch.arange(
                    full, 0, -1, dtype=dtype, device=device
                )
                * math.pi
                / (full + 1)
            )[drop:]
            quantiles[element, :count] = 0.5 * (1.0 + torch.cos(theta))
            canonical_weights[element, :count] = (
                0.5 * math.pi / (full + 1) * torch.sin(theta)
            )
        import os
        self.radial_map = os.environ.get("MLES_RADIAL_MAP", "m4").strip().lower()
        if self.radial_map not in RADIAL_MAPS:
            raise ValueError(f"MLES_RADIAL_MAP must be one of {sorted(RADIAL_MAPS)}")
        self._map, self._map_derivative = RADIAL_MAPS[self.radial_map]
        if self.radial_map != "m4":
            # same outermost cold node as M4 for every element (the map's shape is compared, not its reach)
            for element, count_tensor in enumerate(template.element_shell_counts):
                if int(count_tensor) > 0:
                    u_max = quantiles[element, int(count_tensor) - 1]
                    element_scale[element] = element_scale[element] * m4_shape(u_max) / self._map(u_max)
        self.register_buffer("element_scale", element_scale)
        self.register_buffer("quantiles", quantiles, persistent=False)
        self.register_buffer(
            "canonical_quantile_weights", canonical_weights, persistent=False
        )
        self.register_buffer(
            "atom_element_indices",
            template.atom_element_indices.detach().clone(),
            persistent=False,
        )
        self.register_buffer(
            "valid_mask",
            template.structured_valid_mask.detach().clone(),
            persistent=False,
        )
        self.register_buffer(
            "valid_indices",
            torch.nonzero(
                template.structured_valid_mask.detach().reshape(-1),
                as_tuple=False,
            ).flatten(),
            persistent=False,
        )
        self.register_buffer(
            "lebedev_weights",
            template.lebedev_weights[
                template.atom_element_indices
            ].detach().clone(),
            persistent=False,
        )
        self.register_buffer(
            "reference_atomic_weights",
            template.structured_parent_weights.detach().clone(),
            persistent=False,
        )

    @property
    def atoms(self) -> int:
        return self.valid_mask.shape[0]

    @property
    def directions(self) -> int:
        return self.valid_mask.shape[1]

    @property
    def shells(self) -> int:
        return self.valid_mask.shape[2]

    def _validate_inputs(
        self,
        log_scale_residual: torch.Tensor,
        height_logits: torch.Tensor,
        derivative_logits: torch.Tensor,
    ) -> None:
        expected = (self.atoms, self.directions)
        if log_scale_residual.ndim != 3 or log_scale_residual.shape[1:] != expected:
            raise ValueError(
                "quantile scale residual must have shape [batch,atom,direction]"
            )
        if height_logits.shape != (
            log_scale_residual.shape[0],
            *expected,
            self.bins,
        ):
            raise ValueError("quantile height logits have the wrong shape")
        if derivative_logits.shape != (
            log_scale_residual.shape[0],
            *expected,
            self.bins + 1,
        ):
            raise ValueError("quantile derivative logits have the wrong shape")

    def evaluate_quantiles(
        self,
        log_scale_residual: torch.Tensor,
        height_logits: torch.Tensor,
        derivative_logits: torch.Tensor,
        quantiles: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, RationalQuadraticSplineResult]:
        """Return physical radii and ``dr/du`` at arbitrary quantiles."""

        inverse = self.cdf.inverse(
            quantiles, height_logits, derivative_logits
        )
        scale = (
            self.element_scale[self.atom_element_indices][None, :, None]
            .to(log_scale_residual)
            * torch.exp(log_scale_residual)
        )
        radii = scale[..., None] * self._map(inverse.value)
        dr_du = (
            scale[..., None]
            * self._map_derivative(inverse.value)
            / inverse.derivative
        )
        return radii, dr_du, inverse

    def forward(
        self,
        log_scale_residual: torch.Tensor,
        height_logits: torch.Tensor,
        derivative_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        self._validate_inputs(
            log_scale_residual, height_logits, derivative_logits
        )
        batch = log_scale_residual.shape[0]
        quantiles = self.quantiles[self.atom_element_indices][
            None, :, None, :
        ].to(log_scale_residual).expand(
            batch, self.atoms, self.directions, self.shells
        )
        radii, dr_du, inverse = self.evaluate_quantiles(
            log_scale_residual,
            height_logits,
            derivative_logits,
            quantiles,
        )
        canonical_weight = self.canonical_quantile_weights[
            self.atom_element_indices
        ][None, :, None, :].to(radii)
        radial_weight = canonical_weight * dr_du
        atomic_weight = (
            4.0
            * math.pi
            * self.lebedev_weights[None, :, :, None].to(radii)
            * radii.square()
            * radial_weight
        )
        valid = self.valid_mask[None].expand(batch, -1, -1, -1)
        radii = torch.where(valid, radii, torch.zeros_like(radii))
        dr_du = torch.where(valid, dr_du, torch.zeros_like(dr_du))
        atomic_weight = torch.where(
            valid, atomic_weight, torch.zeros_like(atomic_weight)
        )
        radial_jacobian = torch.where(
            valid,
            atomic_weight
            / self.reference_atomic_weights[None]
            .to(atomic_weight)
            .expand_as(atomic_weight)
            .clamp_min(torch.finfo(atomic_weight.dtype).tiny),
            torch.zeros_like(atomic_weight),
        )
        active_derivative = inverse.derivative.reshape(batch, -1).index_select(
            -1, self.valid_indices
        ).reshape(-1)
        active_atomic_weight = atomic_weight.reshape(batch, -1).index_select(
            -1, self.valid_indices
        ).reshape(-1)
        heights = inverse.bin_heights
        density_entropy = -(
            heights * torch.log(heights.clamp_min(torch.finfo(heights.dtype).tiny))
        ).sum(dim=-1)
        diagnostics = {
            "quantile_normalized_radii": inverse.value,
            "quantile_bin_indices": inverse.bin_index,
            "quantile_cdf_derivative": inverse.derivative,
            "quantile_dr_du": dr_du,
            "quantile_bin_heights": heights,
            "quantile_knot_derivatives": inverse.knot_derivatives,
            "quantile_cdf_knot_curvature": (
                inverse.knot_derivatives[..., 1:]
                - inverse.knot_derivatives[..., :-1]
            ),
            "quantile_density_entropy": density_entropy,
            "quantile_cdf_derivative_minimum": active_derivative.min(),
            "quantile_inverse_derivative_maximum": (
                1.0 / active_derivative
            ).max(),
            "native_atomic_weight_minimum": active_atomic_weight.min(),
            "native_atomic_weight_maximum": active_atomic_weight.max(),
            "radial_jacobian": radial_jacobian,
            "native_atomic_weights": atomic_weight,
            "native_radii": radii,
        }
        return radii, atomic_weight, diagnostics


class RadialImportanceQuantileHead(nn.Module):
    """Zero-initialized spoke-token readout for an importance chart."""

    def __init__(
        self,
        chart: RadialImportanceQuantileChart,
        hidden_channels: int,
    ) -> None:
        super().__init__()
        if hidden_channels < 1:
            raise ValueError("quantile head width must be positive")
        self.chart = chart
        outputs = 1 + chart.bins + chart.bins + 1
        self.readout = nn.Linear(hidden_channels, outputs)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(
        self, spoke_tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if spoke_tokens.ndim != 4:
            raise ValueError("spoke tokens must have shape [batch,atom,direction,channel]")
        output = self.readout(spoke_tokens) / math.sqrt(
            float(spoke_tokens.shape[-1])
        )
        output = output.to(self.chart.element_scale)
        height_end = 1 + self.chart.bins
        return self.chart(
            output[..., 0],
            output[..., 1:height_end],
            output[..., height_end:],
        )
