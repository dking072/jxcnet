"""Direct-radius radial-spoke attention quadrature.

This module implements a coordinate-only grid controller.
The neural path predicts signed target radii on fixed
Lebedev directions.  Radial ordering is enforced by a smooth retraction and
all atomic quadrature weights are reconstructed from the resulting radial
transport; there is no learned quadrature-weight head.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Protocol, runtime_checkable

import torch
from e3nn import o3
from torch import nn
from torch.nn import functional as F

from model.pbe_operator.adaptive_quadrature_v3 import (
    ClassicalGridTemplate,
)
from model.pbe_operator.electronic_precision import (
    module_floating_dtype,
)
from model.pbe_operator.hub_spoke_grid import (
    NequIPXLHubAdapter,
    _softplus_inverse,
)

__all__ = [
    "AllLayerFeatureBackbone",
    "AllLayerNequIPFeatureAdapter",
    "BondProbePointEncoder",
    "ConsistentLebedevGridTemplate",
    "DirectRadiusHead",
    "LearnedBaselineRadialRule",
    "LocalAngularPointCommunication",
    "GridPooledResidualEnergy",
    "RadialAttentionGridConfig",
    "RadialAttentionGridController",
    "RadialSpokeAttention",
    "ResidualXCMeasureHead",
    "SmoothMonotoneSpokeRetraction",
    "TransportedSpokeWeightBuilder",
    "monotone_node_derivatives",
]


def _element_indices(
    atomic_numbers: torch.Tensor,
    elements: tuple[int, ...],
) -> torch.Tensor:
    supported = torch.as_tensor(
        elements,
        dtype=atomic_numbers.dtype,
        device=atomic_numbers.device,
    )
    matches = atomic_numbers[:, None] == supported[None]
    if not bool(matches.any(dim=-1).all()):
        missing = sorted(
            set(atomic_numbers.detach().cpu().tolist()) - set(elements)
        )
        raise ValueError(
            f"unsupported radial-attention grid elements: {missing}"
        )
    return matches.to(torch.long).argmax(dim=-1)


def monotone_node_derivatives(
    source: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Positive monotone-Hermite node derivatives for ordered sequences.

    ``source`` and ``target`` have the same ``[..., K]`` shape.  Every
    interval must be strictly positive.  The returned derivatives use the
    weighted harmonic-mean rule in the direct-radius grid specification.
    """

    if source.shape != target.shape or source.ndim < 1:
        raise ValueError("source and target radial sequences must match")
    points = source.shape[-1]
    if points < 2:
        return torch.ones_like(source)
    source_gap = source[..., 1:] - source[..., :-1]
    target_gap = target[..., 1:] - target[..., :-1]
    if bool((source_gap.detach() <= 0).any()):
        raise ValueError("source radial sequence is not strictly ordered")
    if bool((target_gap.detach() <= 0).any()):
        raise ValueError("target radial sequence is not strictly ordered")
    stretch = target_gap / source_gap
    if points == 2:
        return torch.stack((stretch[..., 0], stretch[..., 0]), dim=-1)
    previous_h = source_gap[..., :-1]
    next_h = source_gap[..., 1:]
    weight_one = 2.0 * next_h + previous_h
    weight_two = next_h + 2.0 * previous_h
    interior = (weight_one + weight_two) / (
        weight_one / stretch[..., :-1]
        + weight_two / stretch[..., 1:]
    )
    return torch.cat(
        (
            stretch[..., :1],
            interior,
            stretch[..., -1:],
        ),
        dim=-1,
    )


class ConsistentLebedevGridTemplate(ClassicalGridTemplate):
    """Classical atom grid with one fixed direction set on every shell.

    The inherited flat tensors retain the exact parent ordering used by
    the XC functional.  Additional padded ``[element, shell]`` and
    ``[atom, direction, shell]`` tensors expose the unambiguous radial-spoke
    topology without duplicating any physical point.
    """

    def __init__(
        self,
        molecule: Any,
        rule: Any,
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str = "cpu",
        tolerance: float = 1.0e-11,
    ) -> None:
        super().__init__(
            molecule,
            rule,
            dtype=dtype,
            device=device,
        )
        atoms = len(self.atomic_numbers)
        elements = tuple(
            sorted(
                int(value)
                for value in torch.unique(self.atomic_numbers).detach().cpu()
            )
        )
        atom_element = _element_indices(self.atomic_numbers, elements)

        shell_counts: list[int] = []
        direction_counts: list[int] = []
        atom_shell_points: list[list[torch.Tensor]] = []
        atom_shell_radii: list[list[torch.Tensor]] = []
        for atom in range(atoms):
            blocks = torch.nonzero(
                self.block_atoms == atom,
                as_tuple=False,
            ).flatten()
            order = torch.argsort(self.block_shells[blocks])
            blocks = blocks[order]
            local_points = [
                torch.nonzero(
                    self.point_blocks == block,
                    as_tuple=False,
                ).flatten()
                for block in blocks
            ]
            counts = [len(points) for points in local_points]
            if len(set(counts)) != 1:
                raise ValueError(
                    "consistent-Lebedev template requires one angular "
                    "rule on every shell of an atom"
                )
            shell_counts.append(len(blocks))
            direction_counts.append(counts[0])
            atom_shell_points.append(local_points)
            atom_shell_radii.append(
                [
                    torch.linalg.vector_norm(
                        self.offsets[points],
                        dim=-1,
                    ).mean()
                    for points in local_points
                ]
            )

        for element_index, atomic_number in enumerate(elements):
            selected = torch.nonzero(
                atom_element == element_index,
                as_tuple=False,
            ).flatten()
            local_shells = {shell_counts[int(atom)] for atom in selected}
            local_directions = {
                direction_counts[int(atom)] for atom in selected
            }
            if len(local_shells) != 1 or len(local_directions) != 1:
                raise ValueError(
                    f"same-element atoms Z={atomic_number} have "
                    "inconsistent radial-spoke topology"
                )
        maximum_shells = max(shell_counts)
        maximum_directions = max(direction_counts)
        element_count = len(elements)
        parent_radii = self.offsets.new_zeros(
            element_count,
            maximum_shells,
        )
        parent_radial_weights = self.raw_weights.new_zeros(
            element_count,
            maximum_shells,
        )
        lebedev_directions = self.offsets.new_zeros(
            element_count,
            maximum_directions,
            3,
        )
        lebedev_weights = self.raw_weights.new_zeros(
            element_count,
            maximum_directions,
        )
        shell_mask = torch.zeros(
            element_count,
            maximum_shells,
            dtype=torch.bool,
            device=self.offsets.device,
        )
        direction_mask = torch.zeros(
            element_count,
            maximum_directions,
            dtype=torch.bool,
            device=self.offsets.device,
        )
        element_shell_counts = torch.zeros(
            element_count,
            dtype=torch.long,
            device=self.offsets.device,
        )
        element_direction_counts = torch.zeros_like(element_shell_counts)

        for element_index in range(element_count):
            atom = int(
                torch.nonzero(
                    atom_element == element_index,
                    as_tuple=False,
                )[0]
            )
            shells = shell_counts[atom]
            directions = direction_counts[atom]
            element_shell_counts[element_index] = shells
            element_direction_counts[element_index] = directions
            shell_mask[element_index, :shells] = True
            direction_mask[element_index, :directions] = True
            for shell, points in enumerate(atom_shell_points[atom]):
                radius = atom_shell_radii[atom][shell]
                local_directions = self.offsets[points] / radius
                if shell == 0:
                    lebedev_directions[
                        element_index,
                        :directions,
                    ] = local_directions
                    local_weights = self.raw_weights[points]
                    lebedev_weights[
                        element_index,
                        :directions,
                    ] = local_weights / local_weights.sum()
                else:
                    error = (
                        local_directions
                        - lebedev_directions[element_index, :directions]
                    ).abs().max()
                    if float(error.detach().cpu()) > tolerance:
                        raise ValueError(
                            "Lebedev direction ordering changes between "
                            f"shells for Z={elements[element_index]}"
                        )
                    normalized = (
                        self.raw_weights[points]
                        / self.raw_weights[points].sum()
                    )
                    weight_error = (
                        normalized
                        - lebedev_weights[element_index, :directions]
                    ).abs().max()
                    if float(weight_error.detach().cpu()) > tolerance:
                        raise ValueError(
                            "Lebedev angular weights change between shells"
                        )
                parent_radii[element_index, shell] = radius
                parent_radial_weights[element_index, shell] = (
                    self.raw_weights[points].sum()
                )

        point_index = torch.full(
            (atoms, maximum_directions, maximum_shells),
            -1,
            dtype=torch.long,
            device=self.offsets.device,
        )
        for atom in range(atoms):
            for shell, points in enumerate(atom_shell_points[atom]):
                point_index[atom, : len(points), shell] = points
        structured_valid = point_index >= 0
        physical_indices = point_index[structured_valid]
        if len(physical_indices) != self.points or not torch.equal(
            physical_indices.sort().values,
            torch.arange(
                self.points,
                dtype=torch.long,
                device=self.offsets.device,
            ),
        ):
            raise RuntimeError(
                "consistent radial-spoke layout does not map each physical "
                "point exactly once"
            )
        structured_parent_weights = self.raw_weights.new_zeros(
            point_index.shape
        )
        structured_parent_weights[structured_valid] = self.raw_weights[
            physical_indices
        ]
        point_shells = torch.empty(
            self.points,
            dtype=torch.long,
            device=self.offsets.device,
        )
        for atom in range(atoms):
            for shell, points in enumerate(atom_shell_points[atom]):
                point_shells[points] = shell

        self.elements = elements
        self.maximum_shells = int(maximum_shells)
        self.maximum_directions = int(maximum_directions)
        self.register_buffer("atom_element_indices", atom_element)
        self.register_buffer(
            "element_atomic_numbers",
            torch.as_tensor(
                elements,
                dtype=torch.long,
                device=self.offsets.device,
            ),
        )
        self.register_buffer("parent_radii", parent_radii)
        self.register_buffer(
            "parent_radial_weights",
            parent_radial_weights,
        )
        self.register_buffer(
            "lebedev_directions",
            lebedev_directions,
        )
        self.register_buffer("lebedev_weights", lebedev_weights)
        self.register_buffer("shell_mask", shell_mask)
        self.register_buffer("direction_mask", direction_mask)
        self.register_buffer(
            "element_shell_counts",
            element_shell_counts,
        )
        self.register_buffer(
            "element_direction_counts",
            element_direction_counts,
        )
        self.register_buffer("point_index", point_index)
        self.register_buffer("structured_valid_mask", structured_valid)
        self.register_buffer(
            "structured_valid_indices",
            torch.nonzero(structured_valid.reshape(-1), as_tuple=False).flatten(),
        )
        self.register_buffer(
            "structured_physical_indices",
            physical_indices,
        )
        self.register_buffer(
            "structured_parent_weights",
            structured_parent_weights,
        )
        self.register_buffer("point_shells", point_shells)
        point_radius = torch.linalg.vector_norm(self.offsets, dim=-1)
        self.register_buffer(
            "point_directions",
            self.offsets / point_radius[:, None].clamp_min(1.0e-30),
        )

    def pack_structured(self, values: torch.Tensor) -> torch.Tensor:
        """Map ``[..., atom, direction, shell]`` values to parent ordering."""

        if values.shape[-3:] != self.point_index.shape:
            raise ValueError(
                "structured grid values have the wrong atom/spoke shape"
            )
        prefix = values.shape[:-3]
        flattened = values.reshape(*prefix, -1).index_select(
            -1, self.structured_valid_indices
        )
        output = values.new_zeros(*prefix, self.points)
        index = self.structured_physical_indices
        if prefix:
            index = index.reshape(
                *((1,) * len(prefix)),
                -1,
            ).expand(*prefix, -1)
        return output.scatter(-1, index, flattened)

    def unpack_physical(self, values: torch.Tensor) -> torch.Tensor:
        """Map parent-ordered ``[..., point]`` values to padded spokes."""

        if values.shape[-1] != self.points:
            raise ValueError("physical grid values have the wrong point count")
        prefix = values.shape[:-1]
        output = values.new_zeros(*prefix, *self.point_index.shape)
        selected = values[..., self.structured_physical_indices]
        flat = output.reshape(*prefix, -1)
        index = self.structured_valid_indices
        if prefix:
            index = index.reshape(*((1,) * len(prefix)), -1).expand(
                *prefix, -1
            )
        return flat.scatter(-1, index, selected).reshape_as(output)


class LearnedBaselineRadialRule(nn.Module):
    """Geometry-independent ordered element radial rules."""

    def __init__(
        self,
        template: ConsistentLebedevGridTemplate,
        *,
        minimum_increment: float = 1.0e-12,
    ) -> None:
        super().__init__()
        self.minimum_increment = float(minimum_increment)
        increments = template.parent_radii.clone()
        increments[:, 1:] = (
            template.parent_radii[:, 1:]
            - template.parent_radii[:, :-1]
        )
        valid_value = (
            increments - self.minimum_increment
        ).clamp_min(1.0e-15)
        initial = _softplus_inverse(valid_value)
        initial = torch.where(
            template.shell_mask,
            initial,
            torch.zeros_like(initial),
        )
        self.base_preincrement = nn.Parameter(initial)
        self.register_buffer(
            "parent_radii",
            template.parent_radii.detach().clone(),
        )
        self.register_buffer(
            "shell_mask",
            template.shell_mask.detach().clone(),
        )
        self.register_buffer(
            "element_shell_counts",
            template.element_shell_counts.detach().clone(),
        )

    def radii(self) -> torch.Tensor:
        increments = torch.where(
            self.shell_mask,
            self.minimum_increment + F.softplus(
                self.base_preincrement
            ),
            torch.zeros_like(self.base_preincrement),
        )
        return torch.cumsum(increments, dim=-1)

    def node_derivatives(self) -> torch.Tensor:
        baseline = self.radii()
        result = torch.zeros_like(baseline)
        for element, count in enumerate(
            self.element_shell_counts.detach().cpu().tolist()
        ):
            result[element, :count] = monotone_node_derivatives(
                self.parent_radii[element, :count],
                baseline[element, :count],
            )
        return result

    def radial_jacobian(self) -> torch.Tensor:
        baseline = self.radii()
        derivative = self.node_derivatives()
        return (
            baseline
            / self.parent_radii.clamp_min(1.0e-30)
        ).square() * derivative


class SmoothMonotoneSpokeRetraction(nn.Module):
    """Smoothly retract direct radius proposals to ordered positive spokes."""

    def __init__(
        self,
        *,
        gap_epsilon: float = 1.0e-10,
        temperature: float = 1.0e-8,
        minimum_interval_stretch: float | None = None,
        maximum_interval_stretch: float | None = None,
    ) -> None:
        super().__init__()
        if gap_epsilon <= 0.0 or temperature <= 0.0:
            raise ValueError("retraction scales must be positive")
        if (minimum_interval_stretch is None) != (
            maximum_interval_stretch is None
        ):
            raise ValueError(
                "minimum and maximum interval stretch must be set together"
            )
        if minimum_interval_stretch is not None and not (
            0.0
            < minimum_interval_stretch
            < float(maximum_interval_stretch)
        ):
            raise ValueError("invalid interval-stretch bounds")
        self.gap_epsilon = float(gap_epsilon)
        self.temperature = float(temperature)
        self.minimum_interval_stretch = (
            None
            if minimum_interval_stretch is None
            else float(minimum_interval_stretch)
        )
        self.maximum_interval_stretch = (
            None
            if maximum_interval_stretch is None
            else float(maximum_interval_stretch)
        )

    def _positive(self, value: torch.Tensor) -> torch.Tensor:
        return self.gap_epsilon + self.temperature * F.softplus(
            (value - self.gap_epsilon) / self.temperature
        )

    def _bounded_gap(
        self,
        value: torch.Tensor,
        baseline_gap: torch.Tensor,
    ) -> torch.Tensor:
        """Smoothly clip gaps to strict baseline-relative stretch bounds."""

        if self.minimum_interval_stretch is None:
            return self._positive(value)
        lower = (
            self.minimum_interval_stretch
            * baseline_gap.to(dtype=value.dtype, device=value.device)
        )
        upper = (
            self.maximum_interval_stretch
            * baseline_gap.to(dtype=value.dtype, device=value.device)
        )
        temperature = min(
            self.temperature,
            0.01 * float((upper - lower).detach().min()),
        )
        return (
            lower
            + temperature
            * F.softplus((value - lower) / temperature)
            - temperature
            * F.softplus((value - upper) / temperature)
        )

    def forward(
        self,
        proposals: torch.Tensor,
        *,
        translation_weights: torch.Tensor | None = None,
        baseline_radii: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.minimum_interval_stretch is not None:
            if baseline_radii is None:
                raise ValueError(
                    "bounded retraction requires baseline radii"
                )
            if baseline_radii.shape[-1] != proposals.shape[-1]:
                raise ValueError(
                    "baseline radii and proposals must have equal length"
                )
        if proposals.shape[-1] < 2:
            final = (
                self._positive(proposals)
                if baseline_radii is None
                else self._bounded_gap(proposals, baseline_radii)
            )
            correction = final - proposals
            return final, {
                "proposal_minimum_gap": proposals.new_tensor(float("inf")),
                "final_minimum_gap": proposals.new_tensor(float("inf")),
                "retraction_rms": correction.square().mean().sqrt(),
                "retraction_maximum": correction.abs().max(),
                "retraction_active_fraction": (
                    correction.abs().amax(dim=-1) > 1.0e-10
                ).to(proposals.dtype).mean(),
            }
        proposed_gap = proposals[..., 1:] - proposals[..., :-1]
        if baseline_radii is None:
            final_gap = self._positive(proposed_gap)
        else:
            final_gap = self._bounded_gap(
                proposed_gap,
                baseline_radii[..., 1:] - baseline_radii[..., :-1],
            )
        origin = torch.cat(
            (
                torch.zeros_like(final_gap[..., :1]),
                torch.cumsum(final_gap, dim=-1),
            ),
            dim=-1,
        )
        if translation_weights is None:
            translation = (proposals - origin).mean(
                dim=-1,
                keepdim=True,
            )
        else:
            weights = translation_weights.to(proposals)
            while weights.ndim < proposals.ndim:
                weights = weights.unsqueeze(0)
            translation = (
                (weights * (proposals - origin)).sum(
                    dim=-1,
                    keepdim=True,
                )
                / weights.sum(dim=-1, keepdim=True).clamp_min(1.0e-30)
            )
        translation = (
            self._positive(translation)
            if baseline_radii is None
            else self._bounded_gap(
                translation,
                baseline_radii[..., :1],
            )
        )
        final = origin + translation
        correction = final - proposals
        return final, {
            "proposal_minimum_gap": proposed_gap.min(),
            "final_minimum_gap": final_gap.min(),
            "retraction_rms": correction.square().mean().sqrt(),
            "retraction_maximum": correction.abs().max(),
            "retraction_active_fraction": (
                correction.abs().amax(dim=-1) > 1.0e-10
            ).to(proposals.dtype).mean(),
        }


class TransportedSpokeWeightBuilder(nn.Module):
    """Reconstruct all point weights from baseline and final radii."""

    def __init__(
        self,
        template: ConsistentLebedevGridTemplate,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "parent_radii",
            template.parent_radii.detach().clone(),
        )
        self.register_buffer(
            "atom_element_indices",
            template.atom_element_indices.detach().clone(),
        )
        self.register_buffer(
            "element_shell_counts",
            template.element_shell_counts.detach().clone(),
        )
        self.register_buffer(
            "structured_parent_weights",
            template.structured_parent_weights.detach().clone(),
        )
        self.register_buffer(
            "structured_valid_mask",
            template.structured_valid_mask.detach().clone(),
        )

    def forward(
        self,
        baseline_radii: torch.Tensor,
        baseline_derivative: torch.Tensor,
        final_radii: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if final_radii.ndim != 4:
            raise ValueError(
                "final radii must have shape [batch,atom,direction,shell]"
            )
        total_jacobian = torch.zeros_like(final_radii)
        geometry_jacobian = torch.zeros_like(final_radii)
        stretch_values = []
        composed_errors = []
        for element, count in enumerate(
            self.element_shell_counts.detach().cpu().tolist()
        ):
            atoms = torch.nonzero(
                self.atom_element_indices == element,
                as_tuple=False,
            ).flatten()
            if not len(atoms):
                continue
            parent = self.parent_radii[element, :count]
            baseline = baseline_radii[element, :count]
            final = final_radii[:, atoms, :, :count]
            derivative = monotone_node_derivatives(
                baseline.expand_as(final),
                final,
            )
            interval_stretch = torch.cat(
                (
                    final[..., :1] / baseline[:1],
                    (
                        final[..., 1:] - final[..., :-1]
                    )
                    / (
                        baseline[1:] - baseline[:-1]
                    ),
                ),
                dim=-1,
            )
            geometry = (
                final / baseline
            ).square() * derivative
            baseline_jacobian = (
                baseline / parent
            ).square() * baseline_derivative[element, :count]
            total = geometry * baseline_jacobian
            direct = (
                final / parent
            ).square() * (
                derivative * baseline_derivative[element, :count]
            )
            geometry_jacobian[:, atoms, :, :count] = geometry
            total_jacobian[:, atoms, :, :count] = total
            stretch_values.append(interval_stretch.reshape(-1))
            composed_errors.append((direct - total).abs().reshape(-1))
        valid = self.structured_valid_mask.unsqueeze(0).expand(
            final_radii.shape[0],
            -1,
            -1,
            -1,
        )
        parent_weight = self.structured_parent_weights.unsqueeze(0)
        atomic_weights = parent_weight * total_jacobian
        stretches = torch.cat(stretch_values)
        errors = torch.cat(composed_errors)
        active_jacobian = geometry_jacobian[valid]
        active_weight = atomic_weights[valid]
        per_frame_weight = atomic_weights.reshape(
            final_radii.shape[0],
            -1,
        )[:, self.structured_valid_mask.reshape(-1)]
        effective_count = (
            per_frame_weight.sum(dim=-1).square()
            / per_frame_weight.square().sum(dim=-1).clamp_min(1.0e-30)
        )
        stretch_percentiles = torch.quantile(
            stretches,
            stretches.new_tensor((0.01, 0.05, 0.5, 0.95, 0.99)),
        )
        jacobian_percentiles = torch.quantile(
            active_jacobian,
            active_jacobian.new_tensor(
                (0.01, 0.05, 0.5, 0.95, 0.99)
            ),
        )
        return atomic_weights, total_jacobian, {
            "minimum_interval_stretch": stretches.min(),
            "maximum_interval_stretch": stretches.max(),
            "p01_interval_stretch": stretch_percentiles[0],
            "p05_interval_stretch": stretch_percentiles[1],
            "p50_interval_stretch": stretch_percentiles[2],
            "p95_interval_stretch": stretch_percentiles[3],
            "p99_interval_stretch": stretch_percentiles[4],
            "minimum_geometry_jacobian": active_jacobian.min(),
            "maximum_geometry_jacobian": active_jacobian.max(),
            "p01_geometry_jacobian": jacobian_percentiles[0],
            "p05_geometry_jacobian": jacobian_percentiles[1],
            "p50_geometry_jacobian": jacobian_percentiles[2],
            "p95_geometry_jacobian": jacobian_percentiles[3],
            "p99_geometry_jacobian": jacobian_percentiles[4],
            "rms_log_geometry_jacobian": torch.log(
                active_jacobian.clamp_min(1.0e-30)
            ).square().mean().sqrt(),
            "minimum_atomic_weight": active_weight.min(),
            "maximum_atomic_weight": active_weight.max(),
            "effective_point_count": effective_count,
            "maximum_composed_transport_error": errors.max(),
        }


@runtime_checkable
class AllLayerFeatureBackbone(Protocol):
    """All-interaction-layer equivariant atom feature contract."""

    feature_widths: tuple[int, ...]
    l_max: int
    layer_count: int

    def all_layer_features_batch(
        self,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> list[list[torch.Tensor]]:
        """Return ``[layer][degree]`` tensors shaped ``[B,A,C,2l+1]``."""


class AllLayerNequIPFeatureAdapter(nn.Module):
    """Expose every complete equivariant interaction layer of NequIP-XL."""

    def __init__(
        self,
        *,
        cutoff_angstrom: float = 5.0,
        average_neighbors: float = 8.0,
        seed: int = 20260724,
        elements: tuple[int, ...] = (1, 6, 8),
    ) -> None:
        super().__init__()
        self.backbone = NequIPXLHubAdapter(
            cutoff_angstrom=cutoff_angstrom,
            average_neighbors=average_neighbors,
            seed=seed,
            elements=elements,
        )
        self.feature_widths = self.backbone.feature_widths
        self.l_max = self.backbone.l_max
        # The sixth XL interaction is the scalar task projection.  Capture
        # the five complete equivariant interaction outputs before it.
        self.layer_names = tuple(
            f"layer{index}_convnet"
            for index in range(self.backbone.interaction_layers - 1)
        )
        self.layer_count = len(self.layer_names)

    def _split(
        self,
        flat: torch.Tensor,
        *,
        batch: int,
        atoms: int,
    ) -> list[torch.Tensor]:
        flat = flat.reshape(batch, atoms, -1)
        result = []
        for degree, (width, irrep), feature_slice in zip(
            range(self.l_max + 1),
            self.backbone.feature_irreps,
            self.backbone.feature_irreps.slices(),
            strict=True,
        ):
            if irrep.l != degree:
                raise RuntimeError("unexpected NequIP irrep ordering")
            result.append(
                flat[..., feature_slice].reshape(
                    batch,
                    atoms,
                    width,
                    2 * degree + 1,
                )
            )
        return result

    def all_layer_features_batch(
        self,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> list[list[torch.Tensor]]:
        from nequip.data import AtomicDataDict

        if positions_bohr.ndim != 3:
            raise ValueError("all-layer NequIP input must be batched")
        captured: dict[str, torch.Tensor] = {}
        handles = []
        sequential = self.backbone._sequential_model()
        modules = dict(sequential.named_children())
        for name in self.layer_names:
            if name not in modules:
                raise RuntimeError(f"NequIP interaction {name!r} is missing")

            def capture(
                _module,
                _inputs,
                output,
                *,
                layer_name=name,
            ):
                captured[layer_name] = output[
                    AtomicDataDict.NODE_FEATURES_KEY
                ]

            handles.append(modules[name].register_forward_hook(capture))
        try:
            self.backbone._flat_features_batch(
                positions_bohr,
                atomic_numbers,
            )
        finally:
            for handle in handles:
                handle.remove()
        missing = set(self.layer_names) - set(captured)
        if missing:
            raise RuntimeError(
                f"failed to capture NequIP interactions: {sorted(missing)}"
            )
        batch, atoms = positions_bohr.shape[:2]
        return [
            self._split(captured[name], batch=batch, atoms=atoms)
            for name in self.layer_names
        ]

    def all_layer_features(
        self,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> list[list[torch.Tensor]]:
        return [
            [value.squeeze(0) for value in layer]
            for layer in self.all_layer_features_batch(
                positions_bohr.unsqueeze(0),
                atomic_numbers,
            )
        ]


class _GaussianRBF(nn.Module):
    def __init__(
        self,
        minimum: float,
        maximum: float,
        channels: int,
    ) -> None:
        super().__init__()
        if channels < 2 or maximum <= minimum:
            raise ValueError("invalid Gaussian RBF range")
        centers = torch.linspace(
            minimum,
            maximum,
            channels,
            dtype=torch.float32,
        )
        spacing = float(centers[1] - centers[0])
        self.register_buffer("centers", centers)
        self.inverse_width = 1.0 / max(spacing, 1.0e-6)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        difference = (
            values.to(self.centers)[..., None] - self.centers
        ) * self.inverse_width
        return torch.exp(-difference.square())


def _legendre_values(cosine: torch.Tensor, degree: int) -> torch.Tensor:
    values = [torch.ones_like(cosine)]
    if degree:
        values.append(cosine)
    for order in range(2, degree + 1):
        values.append(
            (
                (2 * order - 1) * cosine * values[-1]
                - (order - 1) * values[-2]
            )
            / order
        )
    return torch.stack(values, dim=-1)


@dataclass(frozen=True)
class RadialAttentionGridConfig:
    """Configuration of the direct-radius radial-attention controller."""

    feature_widths: tuple[int, ...] = (320, 96, 64, 32, 32)
    nequip_layers: int = 5
    scalar_compression: int = 24
    norm_compression: int = 8
    projection_compression: int = 8
    radial_rbf_channels: int = 16
    bond_rbf_channels: int = 6
    bond_legendre_degree: int = 4
    bond_channels: int = 32
    hidden_channels: int = 192
    attention_layers: int = 2
    attention_heads: int = 4
    attention_expansion: int = 3
    relative_rbf_channels: int = 12
    angular_neighbors: int = 0
    angular_heads: int = 4
    angular_rbf_channels: int = 12
    xc_reweight_mode: str = "none"
    minimum_xc_reweight: float = 0.5
    maximum_xc_reweight: float = 2.0
    residual_energy_mode: str = "none"
    residual_radial_channels: int = 8
    residual_point_channels: int = 16
    residual_l_max: int = 3
    residual_message_layers: int = 1
    residual_hidden_channels: int = 128
    residual_energy_scale_ha: float = 0.01
    cutoff_angstrom: float = 5.0
    average_neighbors: float = 8.0
    seed: int = 20260729
    radius_scale: float = 1.0
    gap_epsilon: float = 1.0e-10
    retraction_temperature: float = 1.0e-8
    density_derivative_floor: float = 1.0e-18
    point_feature_mode: str = "geometry"
    point_feature_channels: int = 24
    minimum_interval_stretch: float | None = None
    maximum_interval_stretch: float | None = None
    elements: tuple[int, ...] = (1, 6, 8)

    def __post_init__(self) -> None:
        if len(self.feature_widths) < 1 or min(self.feature_widths) < 1:
            raise ValueError("feature widths must be positive")
        if self.nequip_layers < 1:
            raise ValueError("at least one NequIP layer is required")
        if min(
            self.scalar_compression,
            self.norm_compression,
            self.projection_compression,
            self.radial_rbf_channels,
            self.bond_rbf_channels,
            self.bond_channels,
            self.hidden_channels,
            self.attention_heads,
            self.attention_expansion,
            self.relative_rbf_channels,
            self.angular_heads,
            self.angular_rbf_channels,
            self.point_feature_channels,
            self.residual_radial_channels,
            self.residual_point_channels,
            self.residual_hidden_channels,
        ) < 1:
            raise ValueError("radial-attention channel counts must be positive")
        if self.attention_layers < 0:
            raise ValueError("attention layer count cannot be negative")
        if self.angular_neighbors < 0:
            raise ValueError("angular neighbor count cannot be negative")
        if self.xc_reweight_mode not in {
            "none",
            "bounded",
            "unbounded",
        }:
            raise ValueError("unknown XC reweight mode")
        if self.residual_energy_mode not in {"none", "grid_pooled"}:
            raise ValueError("unknown geometry residual-energy mode")
        if self.residual_l_max < 0 or self.residual_l_max > 4:
            raise ValueError("residual TP-up degree must lie in [0,4]")
        if self.residual_message_layers < 0:
            raise ValueError(
                "residual atom-message layer count cannot be negative"
            )
        if self.residual_energy_scale_ha <= 0.0:
            raise ValueError("residual energy scale must be positive")
        if self.xc_reweight_mode == "bounded" and not (
            0.0
            < self.minimum_xc_reweight
            < 1.0
            < self.maximum_xc_reweight
        ):
            raise ValueError(
                "bounded XC reweights must strictly contain one"
            )
        if self.hidden_channels % self.attention_heads:
            raise ValueError(
                "hidden width must be divisible by attention heads"
            )
        if self.hidden_channels % self.angular_heads:
            raise ValueError(
                "hidden width must be divisible by angular heads"
            )
        if self.cutoff_angstrom <= 0.0 or self.radius_scale <= 0.0:
            raise ValueError("cutoff and radius scale must be positive")
        if self.gap_epsilon <= 0.0 or self.retraction_temperature <= 0:
            raise ValueError("retraction scales must be positive")
        if self.density_derivative_floor <= 0.0:
            raise ValueError("density derivative floor must be positive")
        if self.point_feature_mode not in {
            "geometry",
            "promolecular",
            "teacher",
        }:
            raise ValueError("unknown point-feature mode")
        if (self.minimum_interval_stretch is None) != (
            self.maximum_interval_stretch is None
        ):
            raise ValueError(
                "minimum and maximum interval stretch must be set together"
            )
        if self.minimum_interval_stretch is not None and not (
            0.0
            < self.minimum_interval_stretch
            < float(self.maximum_interval_stretch)
        ):
            raise ValueError("invalid interval-stretch bounds")


class BondProbePointEncoder(nn.Module):
    """All-layer atom, directional, radial, and bond/probe point encoder."""

    bohr_to_angstrom = 0.529177210903

    def __init__(
        self,
        template: ConsistentLebedevGridTemplate,
        config: RadialAttentionGridConfig,
        *,
        layer_count: int,
        feature_widths: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_count = int(layer_count)
        self.feature_widths = tuple(feature_widths)
        self.l_max = len(feature_widths) - 1
        if self.layer_count != config.nequip_layers:
            raise ValueError(
                "configured and backbone all-layer counts do not match"
            )
        self.scalar_compressors = nn.ModuleList(
            [
                nn.Linear(
                    feature_widths[0],
                    config.scalar_compression,
                )
                for _ in range(layer_count)
            ]
        ).float()
        self.norm_compressors = nn.ModuleList(
            [
                nn.Linear(
                    feature_widths[degree],
                    config.norm_compression,
                )
                for _layer in range(layer_count)
                for degree in range(self.l_max + 1)
            ]
        ).float()
        self.projection_compressors = nn.ModuleList(
            [
                nn.Linear(
                    feature_widths[degree],
                    config.projection_compression,
                )
                for _layer in range(layer_count)
                for degree in range(1, self.l_max + 1)
            ]
        ).float()
        parent = template.parent_radii[template.shell_mask]
        log_parent = torch.log(parent)
        self.radial_rbf = _GaussianRBF(
            float(log_parent.min()),
            float(log_parent.max()),
            config.radial_rbf_channels,
        )
        cutoff_bohr = config.cutoff_angstrom / self.bohr_to_angstrom
        self.bond_rbf = _GaussianRBF(
            0.0,
            cutoff_bohr,
            config.bond_rbf_channels,
        )
        maximum_probe = cutoff_bohr + float(parent.max())
        self.probe_rbf = _GaussianRBF(
            0.0,
            maximum_probe,
            config.bond_rbf_channels,
        )
        bond_input = (
            2 * config.bond_rbf_channels
            + config.bond_legendre_degree
            + 1
        )
        self.bond_encoder = nn.Sequential(
            nn.Linear(bond_input, config.bond_channels),
            nn.SiLU(),
            nn.Linear(config.bond_channels, config.bond_channels),
        ).float()
        self.point_feature_encoder = (
            nn.Sequential(
                nn.Linear(6, config.point_feature_channels),
                nn.SiLU(),
                nn.Linear(
                    config.point_feature_channels,
                    config.point_feature_channels,
                ),
            ).float()
            if config.point_feature_mode != "geometry"
            else None
        )
        invariant_width = layer_count * (
            config.scalar_compression
            + (self.l_max + 1) * config.norm_compression
        )
        directional_width = (
            layer_count
            * self.l_max
            * config.projection_compression
        )
        point_input = (
            invariant_width
            + directional_width
            + config.radial_rbf_channels
            + 1
            + config.bond_channels
            + (
                config.point_feature_channels
                if config.point_feature_mode != "geometry"
                else 0
            )
        )
        self.point_mlp = nn.Sequential(
            nn.Linear(point_input, config.hidden_channels),
            nn.SiLU(),
            nn.Linear(config.hidden_channels, config.hidden_channels),
        ).float()
        self.register_buffer(
            "atom_element_indices",
            template.atom_element_indices.detach().clone(),
        )
        self.register_buffer(
            "directions",
            template.lebedev_directions[
                template.atom_element_indices
            ].detach().clone(),
        )
        self.register_buffer(
            "valid_mask",
            template.structured_valid_mask.detach().clone(),
        )
        self.register_buffer(
            "atomic_numbers",
            template.atomic_numbers.detach().clone(),
            persistent=False,
        )

    def _atom_and_direction_features(
        self,
        layers: list[list[torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        invariant = []
        directional = []
        directions = self.directions.to(
            dtype=layers[0][0].dtype,
            device=layers[0][0].device,
        )
        harmonics = [
            o3.spherical_harmonics(
                degree,
                directions,
                normalize=True,
                normalization="component",
            )
            for degree in range(1, self.l_max + 1)
        ]
        for layer_index, features in enumerate(layers):
            features = [
                feature.to(dtype=module_floating_dtype(self))
                for feature in features
            ]
            scalar = features[0].squeeze(-1)
            invariant.append(
                self.scalar_compressors[layer_index](scalar)
            )
            for degree, feature in enumerate(features):
                norm = torch.log(
                    feature.square()
                    .sum(dim=-1)
                    .add(1.0e-12)
                    .sqrt()
                )
                compressor = self.norm_compressors[
                    layer_index * (self.l_max + 1) + degree
                ]
                invariant.append(compressor(norm))
                if degree:
                    projection = torch.einsum(
                        "bacm,apm->bapc",
                        feature,
                        harmonics[degree - 1].to(feature),
                    ) / math.sqrt(float(2 * degree + 1))
                    projection_compressor = (
                        self.projection_compressors[
                            layer_index * self.l_max + degree - 1
                        ]
                    )
                    directional.append(
                        projection_compressor(projection)
                    )
        return torch.cat(invariant, dim=-1), torch.cat(
            directional,
            dim=-1,
        )

    def _bond_features(
        self,
        positions: torch.Tensor,
        radii: torch.Tensor,
    ) -> torch.Tensor:
        neural_dtype = module_floating_dtype(self)
        positions = positions.to(dtype=neural_dtype)
        radii = radii.to(dtype=neural_dtype)
        directions = self.directions.to(positions)
        # center -> neighbor vector
        bond = positions[:, None, :, :] - positions[:, :, None, :]
        bond_distance = torch.linalg.vector_norm(bond, dim=-1)
        atom_count = positions.shape[1]
        nonself = ~torch.eye(
            atom_count,
            dtype=torch.bool,
            device=positions.device,
        )
        cutoff_bohr = self.config.cutoff_angstrom / self.bohr_to_angstrom
        neighbor_mask = (
            nonself[None]
            & (bond_distance < cutoff_bohr)
            & (bond_distance > 1.0e-10)
        )
        bond_direction = bond / bond_distance[..., None].clamp_min(
            1.0e-10
        )
        cosine = torch.einsum(
            "apx,banx->bapn",
            directions,
            bond_direction,
        ).clamp(-1.0, 1.0)
        point_vector = (
            radii[:, None, :, None]
            * directions[:, :, None, :]
        )
        probe_distance = torch.linalg.vector_norm(
            point_vector[None, :, :, :, None, :]
            - bond[:, :, None, None, :, :],
            dim=-1,
        )
        batch, atoms, directions_count, shells, neighbors = (
            probe_distance.shape
        )
        bond_rbf = self.bond_rbf(bond_distance)[
            :,
            :,
            None,
            None,
            :,
            :,
        ].expand(
            batch,
            atoms,
            directions_count,
            shells,
            neighbors,
            -1,
        )
        probe_rbf = self.probe_rbf(probe_distance)
        legendre = _legendre_values(
            cosine,
            self.config.bond_legendre_degree,
        )[:, :, :, None, :, :].expand(
            batch,
            atoms,
            directions_count,
            shells,
            neighbors,
            -1,
        )
        encoded = self.bond_encoder(
            torch.cat((bond_rbf, probe_rbf, legendre), dim=-1)
        )
        encoded = encoded * neighbor_mask[
            :,
            :,
            None,
            None,
            :,
            None,
        ].to(encoded.dtype)
        return encoded.sum(dim=-2)

    def _promolecular_features(
        self,
        positions: torch.Tensor,
        radii: torch.Tensor,
    ) -> torch.Tensor:
        """Return smooth geometry-only density and partition probes."""

        dtype = module_floating_dtype(self)
        positions = positions.to(dtype=dtype)
        radii = radii.to(dtype=dtype)
        directions = self.directions.to(positions)
        point = (
            positions[:, :, None, None, :]
            + radii[None, :, None, :, None]
            * directions[None, :, :, None, :]
        )
        displacement = (
            point[..., None, :]
            - positions[:, None, None, None, :, :]
        )
        distance_square = displacement.square().sum(dim=-1)
        nuclear_charge = self.atomic_numbers.to(
            dtype=dtype,
            device=positions.device,
        )
        exponent = 0.8 * nuclear_charge.pow(1.0 / 3.0)
        normalization = nuclear_charge * (
            exponent / math.pi
        ).pow(1.5)
        contribution = (
            normalization[None, None, None, None, :]
            * torch.exp(
                -exponent[None, None, None, None, :]
                * distance_square
            )
        )
        rho = contribution.sum(dim=-1)
        gradient = (
            -2.0
            * exponent[None, None, None, None, :, None]
            * displacement
            * contribution[..., None]
        ).sum(dim=-2)
        gradient_norm = torch.linalg.vector_norm(gradient, dim=-1)
        laplacian = (
            (
                4.0
                * exponent[None, None, None, None, :].square()
                * distance_square
                - 6.0
                * exponent[None, None, None, None, :]
            )
            * contribution
        ).sum(dim=-1)
        soft_potential = -(
            nuclear_charge[None, None, None, None, :]
            / (distance_square + 0.25).sqrt()
        ).sum(dim=-1)

        ownership_score = (
            -exponent[None, None, None, None, :]
            * distance_square
        )
        ownership = torch.softmax(ownership_score, dim=-1)
        parent_index = torch.arange(
            positions.shape[1],
            device=positions.device,
        )[None, :, None, None, None].expand(
            positions.shape[0],
            -1,
            directions.shape[1],
            radii.shape[1],
            1,
        )
        parent_ownership = ownership.gather(
            dim=-1,
            index=parent_index,
        ).squeeze(-1)
        score_gradient = (
            -2.0
            * exponent[None, None, None, None, :, None]
            * displacement
        )
        mean_score_gradient = (
            ownership[..., None] * score_gradient
        ).sum(dim=-2)
        parent_score_gradient = score_gradient.gather(
            dim=-2,
            index=parent_index[..., None].expand(
                -1,
                -1,
                -1,
                -1,
                1,
                3,
            ),
        ).squeeze(-2)
        ownership_gradient_norm = torch.linalg.vector_norm(
            parent_ownership[..., None]
            * (parent_score_gradient - mean_score_gradient),
            dim=-1,
        )
        floor = 1.0e-12
        probability_floor = 1.0e-6
        return torch.stack(
            (
                torch.log(rho.clamp_min(floor)),
                torch.log(gradient_norm.clamp_min(floor)),
                torch.asinh(laplacian),
                torch.asinh(soft_potential),
                torch.logit(
                    parent_ownership.clamp(
                        probability_floor,
                        1.0 - probability_floor,
                    )
                ),
                torch.log(ownership_gradient_norm.clamp_min(floor)),
            ),
            dim=-1,
        )

    def forward(
        self,
        layers: list[list[torch.Tensor]],
        positions: torch.Tensor,
        baseline_radii_by_atom: torch.Tensor,
        baseline_atomic_weights: torch.Tensor,
        *,
        teacher_point_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if len(layers) != self.layer_count:
            raise ValueError("all-layer feature count changed")
        invariant, directional = self._atom_and_direction_features(
            layers
        )
        neural_dtype = module_floating_dtype(self)
        radii = baseline_radii_by_atom.to(dtype=neural_dtype)
        radial = self.radial_rbf(
            torch.log(radii.clamp_min(1.0e-30))
        )
        log_weight = torch.log(
            baseline_atomic_weights.to(dtype=neural_dtype).clamp_min(
                1.0e-30
            )
        )[..., None]
        bond = self._bond_features(positions, radii)
        extra = None
        if self.config.point_feature_mode == "promolecular":
            extra = self._promolecular_features(positions, radii)
        elif self.config.point_feature_mode == "teacher":
            if teacher_point_features is None:
                raise RuntimeError(
                    "teacher point-feature mode requires frozen electronic "
                    "features"
                )
            expected = (
                positions.shape[0],
                *self.valid_mask.shape,
                6,
            )
            if teacher_point_features.shape != expected:
                raise ValueError(
                    "teacher point features have shape "
                    f"{tuple(teacher_point_features.shape)}, expected "
                    f"{expected}"
                )
            extra = teacher_point_features.to(dtype=neural_dtype)
        elif teacher_point_features is not None:
            raise ValueError(
                "teacher point features supplied to geometry-only encoder"
            )
        batch = positions.shape[0]
        atoms, directions_count, shells = self.valid_mask.shape
        invariant = invariant[:, :, None, None, :].expand(
            batch,
            atoms,
            directions_count,
            shells,
            -1,
        )
        directional = directional[:, :, :, None, :].expand(
            batch,
            atoms,
            directions_count,
            shells,
            -1,
        )
        radial = radial[:, None, :, :].expand(
            atoms,
            directions_count,
            shells,
            -1,
        )[None].expand(batch, -1, -1, -1, -1)
        log_weight = log_weight.expand(batch, -1, -1, -1, -1)
        encoded_extra = (
            None
            if extra is None
            else self.point_feature_encoder(extra)
        )
        tokens = self.point_mlp(
            torch.cat(
                tuple(
                    value
                    for value in (
                        radial,
                        log_weight,
                        invariant,
                        directional,
                        bond,
                        encoded_extra,
                    )
                    if value is not None
                ),
                dim=-1,
            )
        )
        return tokens * self.valid_mask[
            None,
            :,
            :,
            :,
            None,
        ].to(tokens.dtype)


class _AngularMessageLayer(nn.Module):
    """Local multi-head attention on a fixed spherical neighbor graph."""

    def __init__(
        self,
        hidden_channels: int,
        heads: int,
        relative_rbf_channels: int,
    ) -> None:
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.heads = int(heads)
        self.head_width = hidden_channels // heads
        self.norm = nn.LayerNorm(hidden_channels).float()
        self.qkv = nn.Linear(
            hidden_channels,
            3 * hidden_channels,
        ).float()
        self.output = nn.Linear(
            hidden_channels,
            hidden_channels,
        ).float()
        self.relative_rbf = _GaussianRBF(
            -1.0,
            1.0,
            relative_rbf_channels,
        )
        self.relative_bias = nn.Sequential(
            nn.Linear(relative_rbf_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, heads),
        ).float()
        # This makes an A0 -> A1 lift exactly function preserving.  The first
        # update releases the angular residual through this row; subsequent
        # updates then train its q/k/v and relative-bias paths.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(
        self,
        tokens: torch.Tensor,
        valid: torch.Tensor,
        neighbor_indices: torch.Tensor,
        neighbor_valid: torch.Tensor,
        neighbor_cosines: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if tokens.ndim != 5:
            raise ValueError(
                "angular tokens must have shape "
                "[batch,atom,direction,shell,channel]"
            )
        tokens = tokens.to(dtype=module_floating_dtype(self))
        batch, atoms, directions, shells, _channels = tokens.shape
        neighbors = neighbor_indices.shape[-1]
        if valid.shape != (atoms, directions, shells):
            raise ValueError("angular validity mask has the wrong shape")
        expected_graph = (atoms, directions, neighbors)
        if (
            neighbor_indices.shape != expected_graph
            or neighbor_valid.shape != expected_graph
            or neighbor_cosines.shape != expected_graph
        ):
            raise ValueError("angular neighbor graph has the wrong shape")

        qkv = self.qkv(self.norm(tokens)).reshape(
            batch,
            atoms,
            directions,
            shells,
            3,
            self.heads,
            self.head_width,
        )
        query, key, value = qkv.unbind(dim=4)
        global_neighbor = (
            neighbor_indices
            + directions
            * torch.arange(
                atoms,
                dtype=neighbor_indices.dtype,
                device=neighbor_indices.device,
            )[:, None, None]
        )
        flat_neighbor = global_neighbor.reshape(-1)
        neighbor_key = key.reshape(
            batch,
            atoms * directions,
            shells,
            self.heads,
            self.head_width,
        )[:, flat_neighbor].reshape(
            batch,
            atoms,
            directions,
            neighbors,
            shells,
            self.heads,
            self.head_width,
        )
        neighbor_value = value.reshape(
            batch,
            atoms * directions,
            shells,
            self.heads,
            self.head_width,
        )[:, flat_neighbor].reshape(
            batch,
            atoms,
            directions,
            neighbors,
            shells,
            self.heads,
            self.head_width,
        )
        logits = torch.einsum(
            "bapkhd,bapnkhd->bapkhn",
            query,
            neighbor_key,
        ) / math.sqrt(float(self.head_width))
        bias = self.relative_bias(
            self.relative_rbf(neighbor_cosines)
        ).permute(0, 1, 3, 2)
        logits = logits + bias[None, :, :, None, :, :]

        flat_valid = valid.reshape(atoms * directions, shells)
        key_valid = flat_valid[flat_neighbor].reshape(
            atoms,
            directions,
            neighbors,
            shells,
        ).permute(0, 1, 3, 2)
        query_valid = valid[..., None]
        graph_valid = neighbor_valid[:, :, None, :]
        attention_valid = query_valid & key_valid & graph_valid
        logits = logits.masked_fill(
            ~attention_valid[None, :, :, :, None, :],
            torch.finfo(logits.dtype).min,
        )
        attention = torch.softmax(logits, dim=-1)
        attention = attention * query_valid[
            None,
            :,
            :,
            :,
            None,
            :,
        ].to(attention.dtype)
        attended = torch.einsum(
            "bapkhn,bapnkhd->bapkhd",
            attention,
            neighbor_value,
        ).reshape(
            batch,
            atoms,
            directions,
            shells,
            self.hidden_channels,
        )
        tokens = tokens + self.output(attended)
        tokens = tokens * valid[None, ..., None].to(tokens.dtype)

        with torch.no_grad():
            query_count = batch * valid.sum().clamp_min(1)
            entropy = -(
                attention.clamp_min(1.0e-30).log() * attention
            ).sum(dim=-1)
            entropy = (
                entropy
                * valid[None, :, :, :, None].to(entropy.dtype)
            ).sum(dim=(0, 1, 2, 3)) / query_count
            angular_distance = torch.acos(
                neighbor_cosines.clamp(-1.0, 1.0)
            )
            mean_distance = (
                attention
                * angular_distance[None, :, :, None, None, :]
            ).sum(dim=-1)
            mean_distance = (
                mean_distance
                * valid[None, :, :, :, None].to(mean_distance.dtype)
            ).sum(dim=(0, 1, 2, 3)) / query_count
        return tokens, {
            "entropy": entropy,
            "mean_distance": mean_distance,
        }


class LocalAngularPointCommunication(nn.Module):
    """Factorized shell-local communication on fixed Lebedev directions."""

    def __init__(
        self,
        template: ConsistentLebedevGridTemplate,
        config: RadialAttentionGridConfig,
    ) -> None:
        super().__init__()
        self.heads = int(config.angular_heads)
        self.neighbors = int(config.angular_neighbors)
        atoms = len(template.atomic_numbers)
        directions = template.maximum_directions
        neighbor_indices = torch.zeros(
            atoms,
            directions,
            self.neighbors,
            dtype=torch.long,
            device=template.offsets.device,
        )
        neighbor_valid = torch.zeros_like(
            neighbor_indices,
            dtype=torch.bool,
        )
        neighbor_cosines = template.offsets.new_zeros(
            atoms,
            directions,
            self.neighbors,
        )
        atom_element = template.atom_element_indices
        for atom in range(atoms):
            element = int(atom_element[atom])
            count = int(template.element_direction_counts[element])
            if not self.neighbors or count < 2:
                continue
            selected = min(self.neighbors, count - 1)
            vectors = template.lebedev_directions[element, :count]
            cosine = vectors @ vectors.mT
            cosine.fill_diagonal_(
                torch.finfo(cosine.dtype).min
            )
            values, indices = torch.topk(
                cosine,
                k=selected,
                dim=-1,
                largest=True,
                sorted=True,
            )
            neighbor_indices[atom, :count, :selected] = indices
            neighbor_valid[atom, :count, :selected] = True
            neighbor_cosines[atom, :count, :selected] = values
        # The graph is a deterministic function of the parent rule and should
        # not make otherwise identical A0 checkpoints incompatible.
        self.register_buffer(
            "neighbor_indices",
            neighbor_indices,
            persistent=False,
        )
        self.register_buffer(
            "neighbor_valid",
            neighbor_valid,
            persistent=False,
        )
        self.register_buffer(
            "neighbor_cosines",
            neighbor_cosines,
            persistent=False,
        )
        self.layers = nn.ModuleList(
            [
                _AngularMessageLayer(
                    config.hidden_channels,
                    config.angular_heads,
                    config.angular_rbf_channels,
                )
                for _ in range(
                    config.attention_layers
                    if config.angular_neighbors
                    else 0
                )
            ]
        )

    def forward_layer(
        self,
        layer: int,
        tokens: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self.layers[layer](
            tokens,
            valid,
            self.neighbor_indices,
            self.neighbor_valid,
            self.neighbor_cosines,
        )

    def empty_diagnostics(
        self,
        tokens: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        empty = tokens.new_zeros((0, self.heads))
        return {
            "entropy": empty,
            "mean_distance": empty,
        }


class _RadialAttentionLayer(nn.Module):
    def __init__(
        self,
        hidden_channels: int,
        heads: int,
        expansion: int,
        relative_rbf_channels: int,
        maximum_radius: float,
    ) -> None:
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.heads = int(heads)
        self.head_width = hidden_channels // heads
        self.norm_attention = nn.LayerNorm(hidden_channels).float()
        self.qkv = nn.Linear(
            hidden_channels,
            3 * hidden_channels,
        ).float()
        self.output = nn.Linear(
            hidden_channels,
            hidden_channels,
        ).float()
        self.norm_mlp = nn.LayerNorm(hidden_channels).float()
        self.mlp = nn.Sequential(
            nn.Linear(
                hidden_channels,
                expansion * hidden_channels,
            ),
            nn.SiLU(),
            nn.Linear(
                expansion * hidden_channels,
                hidden_channels,
            ),
        ).float()
        self.signed_rbf = _GaussianRBF(
            -maximum_radius,
            maximum_radius,
            relative_rbf_channels,
        )
        self.absolute_rbf = _GaussianRBF(
            0.0,
            maximum_radius,
            relative_rbf_channels,
        )
        self.relative_bias = nn.Sequential(
            nn.Linear(
                2 * relative_rbf_channels,
                hidden_channels,
            ),
            nn.SiLU(),
            nn.Linear(hidden_channels, heads),
        ).float()

    def forward(
        self,
        tokens: torch.Tensor,
        radii: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        tokens = tokens.to(dtype=module_floating_dtype(self))
        radii = radii.to(dtype=tokens.dtype)
        spokes, shells, _ = tokens.shape
        normalized = self.norm_attention(tokens)
        qkv = self.qkv(normalized).reshape(
            spokes,
            shells,
            3,
            self.heads,
            self.head_width,
        )
        query, key, value = qkv.unbind(dim=2)
        logits = torch.einsum(
            "skhd,sjhd->shkj",
            query,
            key,
        ) / math.sqrt(float(self.head_width))
        difference = radii[:, :, None] - radii[:, None, :]
        relative = torch.cat(
            (
                self.signed_rbf(difference),
                self.absolute_rbf(difference.abs()),
            ),
            dim=-1,
        )
        bias = self.relative_bias(relative).permute(0, 3, 1, 2)
        logits = logits + bias
        logits = logits.masked_fill(
            ~valid[:, None, None, :],
            torch.finfo(logits.dtype).min,
        )
        attention = torch.softmax(logits, dim=-1)
        attention = attention * valid[
            :,
            None,
            :,
            None,
        ].to(attention.dtype)
        attended = torch.einsum(
            "shkj,sjhd->skhd",
            attention,
            value,
        ).reshape(spokes, shells, self.hidden_channels)
        tokens = tokens + self.output(attended)
        tokens = tokens + self.mlp(self.norm_mlp(tokens))
        tokens = tokens * valid[..., None].to(tokens.dtype)

        with torch.no_grad():
            query_count = valid.sum().clamp_min(1)
            entropy = -(
                attention.clamp_min(1.0e-30).log() * attention
            ).sum(dim=-1)
            entropy = (
                entropy * valid[:, None, :].to(entropy.dtype)
            ).sum(dim=(0, 2)) / query_count
            distance = difference.abs()[:, None]
            mean_distance = (
                attention * distance
            ).sum(dim=-1)
            mean_distance = (
                mean_distance
                * valid[:, None, :].to(mean_distance.dtype)
            ).sum(dim=(0, 2)) / query_count
            inward = (
                attention
                * (difference[:, None] > 0).to(attention.dtype)
            ).sum(dim=-1)
            outward = (
                attention
                * (difference[:, None] < 0).to(attention.dtype)
            ).sum(dim=-1)
            index = torch.arange(shells, device=tokens.device)
            adjacent_mask = (
                (index[:, None] - index[None]).abs() <= 1
            )
            adjacent = (
                attention
                * adjacent_mask[None, None].to(attention.dtype)
            ).sum(dim=-1)
            normalizer = valid[:, None, :].to(attention.dtype)
            inward = (inward * normalizer).sum(dim=(0, 2)) / query_count
            outward = (
                outward * normalizer
            ).sum(dim=(0, 2)) / query_count
            adjacent = (
                adjacent * normalizer
            ).sum(dim=(0, 2)) / query_count
        return tokens, {
            "entropy": entropy,
            "mean_distance": mean_distance,
            "inward_mass": inward,
            "outward_mass": outward,
            "adjacent_mass": adjacent,
        }


class RadialSpokeAttention(nn.Module):
    """Shared bidirectional self-attention along complete radial spokes."""

    def __init__(
        self,
        config: RadialAttentionGridConfig,
        *,
        maximum_radius: float,
    ) -> None:
        super().__init__()
        self.heads = int(config.attention_heads)
        self.layers = nn.ModuleList(
            [
                _RadialAttentionLayer(
                    config.hidden_channels,
                    config.attention_heads,
                    config.attention_expansion,
                    config.relative_rbf_channels,
                    maximum_radius,
                )
                for _ in range(config.attention_layers)
            ]
        )

    def forward(
        self,
        tokens: torch.Tensor,
        radii: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if not self.layers:
            empty = tokens.new_zeros((0, self.heads))
            return tokens, {
                "entropy": empty,
                "mean_distance": empty,
                "inward_mass": empty,
                "outward_mass": empty,
                "adjacent_mass": empty,
            }
        rows = []
        for layer in self.layers:
            tokens, diagnostics = layer(tokens, radii, valid)
            rows.append(diagnostics)
        return tokens, {
            name: torch.stack([row[name] for row in rows])
            for name in rows[0]
        }


class DirectRadiusHead(nn.Module):
    """Zero-initialized signed direct target-radius readout."""

    def __init__(self, hidden_channels: int) -> None:
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.linear = nn.Linear(hidden_channels, 1).float()
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # Adam's first update from an all-zero row is sign-normalized rather
        # than fan-in normalized.  Retain the standard 1/sqrt(D) readout
        # scale explicitly so a matched output learning rate does not make
        # an O(D) coherent direct-radius jump on the first update.
        return (
            self.linear(tokens).squeeze(-1)
            / math.sqrt(float(self.hidden_channels))
        )


class ResidualXCMeasureHead(nn.Module):
    """Zero-initialized positive residual XC integration ratio."""

    def __init__(
        self,
        hidden_channels: int,
        *,
        mode: str,
        minimum: float,
        maximum: float,
    ) -> None:
        super().__init__()
        if mode not in {"bounded", "unbounded"}:
            raise ValueError("residual XC measure head requires a weight mode")
        self.hidden_channels = int(hidden_channels)
        self.mode = str(mode)
        self.minimum = float(minimum)
        self.maximum = float(maximum)
        self.linear = nn.Linear(hidden_channels, 1).float()
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        if self.mode == "bounded":
            probability = (1.0 - self.minimum) / (
                self.maximum - self.minimum
            )
            self.identity_logit_shift = math.log(
                probability / (1.0 - probability)
            )
        else:
            self.identity_logit_shift = 0.0

    def forward(
        self,
        tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = tokens.to(dtype=module_floating_dtype(self))
        logits = (
            self.linear(tokens).squeeze(-1)
            / math.sqrt(float(self.hidden_channels))
        )
        if self.mode == "unbounded":
            ratio = torch.exp(logits)
        else:
            ratio = self.minimum + (
                self.maximum - self.minimum
            ) * torch.sigmoid(logits + self.identity_logit_shift)
        return ratio, logits


class GridPooledResidualEnergy(nn.Module):
    """Geometry-only TP-up residual energy on the learned grid point cloud.

    Point states are compressed, pooled into atom-centred spherical moments
    with the normalized transported single-centre measure, and reduced to
    rotation-invariant atom states. A small distance-conditioned atom message
    network then produces a scalar residual energy. The final readout is zero
    initialized, so enabling this branch is an exact function-preserving lift.
    """

    bohr_to_angstrom = 0.529177210903

    def __init__(
        self,
        template: ConsistentLebedevGridTemplate,
        config: RadialAttentionGridConfig,
    ) -> None:
        super().__init__()
        self.config = config
        self.l_max = int(config.residual_l_max)
        self.energy_scale_ha = float(config.residual_energy_scale_ha)
        point_channels = int(config.residual_point_channels)
        radial_channels = int(config.residual_radial_channels)
        hidden_channels = int(config.residual_hidden_channels)
        self.point_projection = nn.Sequential(
            nn.Linear(config.hidden_channels, point_channels),
            nn.SiLU(),
            nn.Linear(point_channels, point_channels),
        ).float()
        maximum_radius = 1.25 * float(
            template.parent_radii[template.shell_mask].max()
        )
        self.radial_rbf = _GaussianRBF(
            0.0,
            maximum_radius,
            radial_channels,
        )
        directions = template.lebedev_directions[
            template.atom_element_indices
        ].detach()
        self.register_buffer(
            "directions",
            directions,
            persistent=False,
        )
        self._harmonic_names: list[str] = []
        for degree in range(self.l_max + 1):
            name = f"_harmonics_l{degree}"
            self.register_buffer(
                name,
                o3.spherical_harmonics(
                    degree,
                    directions,
                    normalize=True,
                    normalization="component",
                ).float(),
                persistent=False,
            )
            self._harmonic_names.append(name)
        invariant_channels = (
            (self.l_max + 1) * radial_channels * point_channels
        )
        self.atom_projection = nn.Sequential(
            nn.Linear(invariant_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
        ).float()
        cutoff_bohr = config.cutoff_angstrom / self.bohr_to_angstrom
        self.cutoff_bohr = float(cutoff_bohr)
        self.distance_rbf = _GaussianRBF(
            0.0,
            cutoff_bohr,
            config.bond_rbf_channels,
        )
        self.message_layers = nn.ModuleList()
        for _ in range(config.residual_message_layers):
            self.message_layers.append(
                nn.ModuleDict(
                    {
                        "message": nn.Sequential(
                            nn.Linear(
                                hidden_channels
                                + config.bond_rbf_channels,
                                hidden_channels,
                            ),
                            nn.SiLU(),
                            nn.Linear(hidden_channels, hidden_channels),
                        ).float(),
                        "update_block": nn.Sequential(
                            nn.LayerNorm(hidden_channels),
                            nn.Linear(hidden_channels, hidden_channels),
                            nn.SiLU(),
                            nn.Linear(hidden_channels, hidden_channels),
                        ).float(),
                    }
                )
            )
        self.energy_head = nn.Linear(hidden_channels, 1).float()
        nn.init.zeros_(self.energy_head.weight)
        nn.init.zeros_(self.energy_head.bias)

    def forward(
        self,
        point_states: torch.Tensor,
        radii: torch.Tensor,
        transported_atomic_weights: torch.Tensor,
        positions: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if (
            point_states.ndim != 5
            or radii.shape != point_states.shape[:-1]
            or transported_atomic_weights.shape != radii.shape
        ):
            raise ValueError(
                "grid residual expects [batch,atom,direction,shell] state"
            )
        point_states = point_states.to(dtype=module_floating_dtype(self))
        valid = valid_mask[None].to(
            dtype=point_states.dtype,
            device=point_states.device,
        )
        weight = transported_atomic_weights.to(point_states) * valid
        normalized_weight = weight / weight.sum(
            dim=(2, 3),
            keepdim=True,
        ).clamp_min(1.0e-30)
        point = self.point_projection(point_states) * valid[..., None]
        radial = self.radial_rbf(radii).to(point)
        weighted_point = point * normalized_weight[..., None]
        invariant_rows = []
        moment_rows = []
        for degree, name in enumerate(self._harmonic_names):
            harmonic = getattr(self, name)
            moment = torch.einsum(
                "bapkc,bapkn,apm->bancm",
                weighted_point,
                radial,
                harmonic.to(point),
            )
            moment_rows.append(moment.square().mean().sqrt())
            if degree == 0:
                invariant = moment.squeeze(-1)
            else:
                invariant = moment.square().sum(dim=-1).add(
                    1.0e-16
                ).sqrt()
            invariant_rows.append(invariant.flatten(start_dim=2))
        state = self.atom_projection(torch.cat(invariant_rows, dim=-1))

        displacement = positions[:, :, None] - positions[:, None, :]
        distance = torch.linalg.vector_norm(displacement, dim=-1)
        atoms = distance.shape[-1]
        edge_mask = (
            distance < self.cutoff_bohr
        ) & ~torch.eye(
            atoms,
            dtype=torch.bool,
            device=distance.device,
        )[None]
        distance_features = self.distance_rbf(distance).to(state)
        normalizer = edge_mask.sum(dim=-1, keepdim=True).clamp_min(1)
        for layer in self.message_layers:
            neighbor = state[:, None].expand(-1, atoms, -1, -1)
            message = layer["message"](
                torch.cat(
                    (
                        neighbor,
                        distance_features,
                    ),
                    dim=-1,
                )
            )
            message = (
                message
                * edge_mask[..., None].to(message.dtype)
            ).sum(dim=2) / normalizer
            state = state + layer["update_block"](state + message)
        atomic_energy = (
            self.energy_scale_ha
            * self.energy_head(state).squeeze(-1)
        )
        energy = atomic_energy.sum(dim=-1)
        return energy, {
            "geometry_residual_atomic_energy": atomic_energy,
            "geometry_residual_moment_rms_by_l": torch.stack(
                moment_rows
            ),
            "geometry_residual_state_rms": state.square().mean().sqrt(),
        }


class RadialAttentionGridController(nn.Module):
    """Coordinate-only direct-radius radial-spoke attention controller."""

    def __init__(
        self,
        template: ConsistentLebedevGridTemplate,
        config: RadialAttentionGridConfig | None = None,
        *,
        backbone: AllLayerFeatureBackbone | nn.Module | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(template, ConsistentLebedevGridTemplate):
            raise TypeError(
                "radial-attention controller requires a "
                "ConsistentLebedevGridTemplate"
            )
        self.config = config or RadialAttentionGridConfig()
        if backbone is None:
            backbone = AllLayerNequIPFeatureAdapter(
                cutoff_angstrom=self.config.cutoff_angstrom,
                average_neighbors=self.config.average_neighbors,
                seed=self.config.seed,
                elements=self.config.elements,
            )
        if not all(
            hasattr(backbone, name)
            for name in (
                "feature_widths",
                "l_max",
                "layer_count",
                "all_layer_features_batch",
            )
        ):
            raise TypeError(
                "radial-attention backbone lacks all-layer feature contract"
            )
        if tuple(backbone.feature_widths) != self.config.feature_widths:
            raise ValueError(
                "backbone feature widths do not match radial-attention config"
            )
        if int(backbone.layer_count) != self.config.nequip_layers:
            raise ValueError(
                "backbone layer count does not match radial-attention config"
            )
        self.backbone = backbone
        self.baseline = LearnedBaselineRadialRule(template)
        self.point_encoder = BondProbePointEncoder(
            template,
            self.config,
            layer_count=backbone.layer_count,
            feature_widths=backbone.feature_widths,
        )
        maximum_radius = float(
            template.parent_radii[template.shell_mask].max()
        )
        self.radial_attention = RadialSpokeAttention(
            self.config,
            maximum_radius=maximum_radius,
        )
        self.angular_communication = LocalAngularPointCommunication(
            template,
            self.config,
        )
        self.radius_head = DirectRadiusHead(
            self.config.hidden_channels
        )
        self.measure_head = (
            ResidualXCMeasureHead(
                self.config.hidden_channels,
                mode=self.config.xc_reweight_mode,
                minimum=self.config.minimum_xc_reweight,
                maximum=self.config.maximum_xc_reweight,
            )
            if self.config.xc_reweight_mode != "none"
            else None
        )
        self.residual_energy_head = (
            GridPooledResidualEnergy(template, self.config)
            if self.config.residual_energy_mode == "grid_pooled"
            else None
        )
        self.retraction = SmoothMonotoneSpokeRetraction(
            gap_epsilon=self.config.gap_epsilon,
            temperature=self.config.retraction_temperature,
            minimum_interval_stretch=(
                self.config.minimum_interval_stretch
            ),
            maximum_interval_stretch=(
                self.config.maximum_interval_stretch
            ),
        )
        self.weight_builder = TransportedSpokeWeightBuilder(template)
        self.register_buffer(
            "atom_element_indices",
            template.atom_element_indices.detach().clone(),
        )
        self.register_buffer(
            "element_shell_counts",
            template.element_shell_counts.detach().clone(),
        )
        self.register_buffer(
            "valid_mask",
            template.structured_valid_mask.detach().clone(),
        )
        self.register_buffer(
            "parent_radii",
            template.parent_radii.detach().clone(),
        )
        self.register_buffer(
            "structured_parent_weights",
            template.structured_parent_weights.detach().clone(),
        )
        self._teacher_p_alpha: torch.Tensor | None = None
        self._teacher_p_beta: torch.Tensor | None = None

    def set_teacher_density_context(
        self,
        p_alpha: torch.Tensor,
        p_beta: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Install frozen density matrices used only by teacher point probes."""

        if p_alpha.shape != p_beta.shape or p_alpha.ndim not in {2, 3}:
            raise ValueError("teacher density matrices must have equal shape")
        previous = (self._teacher_p_alpha, self._teacher_p_beta)
        self._teacher_p_alpha = p_alpha.detach()
        self._teacher_p_beta = p_beta.detach()
        return previous

    def restore_teacher_density_context(
        self,
        previous: tuple[torch.Tensor | None, torch.Tensor | None],
    ) -> None:
        self._teacher_p_alpha, self._teacher_p_beta = previous

    def _teacher_point_features(
        self,
        positions: torch.Tensor,
        baseline_by_atom: torch.Tensor,
        template: ConsistentLebedevGridTemplate,
    ) -> torch.Tensor | None:
        if self.config.point_feature_mode != "teacher":
            return None
        if self._teacher_p_alpha is None or self._teacher_p_beta is None:
            raise RuntimeError(
                "teacher point-feature mode requires a density context"
            )
        p_alpha = self._teacher_p_alpha.to(positions)
        p_beta = self._teacher_p_beta.to(positions)
        if positions.ndim != 3:
            raise ValueError("teacher point features require batched positions")
        if p_alpha.ndim == 2:
            p_alpha = p_alpha.unsqueeze(0)
            p_beta = p_beta.unsqueeze(0)
        if p_alpha.shape[0] != positions.shape[0]:
            raise ValueError(
                "teacher density batch does not match geometry batch"
            )
        batch = positions.shape[0]
        structured_radius = baseline_by_atom[
            None, :, None, :
        ].expand(
            batch,
            -1,
            self.valid_mask.shape[1],
            -1,
        )
        radius = template.pack_structured(structured_radius)
        coordinates = (
            positions[:, template.parent_atoms]
            + radius[..., None] * template.point_directions[None]
        )
        from model.grids.ao import eval_ao_and_grad_batch

        ao, ao_gradient = eval_ao_and_grad_batch(
            template.basis,
            positions,
            coordinates,
        )
        from model.pbe_operator.adaptive_quadrature_v3 import (
            _neural_spin_density_features,
        )

        density, gradient, kinetic = _neural_spin_density_features(
            p_alpha,
            p_beta,
            ao,
            ao_gradient,
            neural_dtype=module_floating_dtype(self.point_encoder),
        )
        total_density = density.sum(dim=1).clamp_min(
            self.config.density_derivative_floor
        )
        total_gradient = gradient.sum(dim=1)
        gradient_norm = torch.linalg.vector_norm(
            total_gradient,
            dim=1,
        )
        total_kinetic = kinetic.sum(dim=1).clamp_min(
            self.config.density_derivative_floor
        )
        polarization = (
            (density[:, 0] - density[:, 1])
            / total_density
        ).clamp(-1.0, 1.0)
        reduced_gradient = gradient_norm / total_density.pow(
            4.0 / 3.0
        ).clamp_min(1.0e-18)
        kinetic_indicator = total_kinetic / total_density.pow(
            5.0 / 3.0
        ).clamp_min(1.0e-18)
        flat = torch.stack(
            (
                torch.log(total_density),
                torch.log(gradient_norm.clamp_min(1.0e-18)),
                torch.log(total_kinetic),
                polarization,
                torch.log1p(reduced_gradient),
                torch.log1p(kinetic_indicator),
            ),
            dim=-1,
        )
        structured = template.unpack_physical(
            flat.movedim(-1, -2)
        ).permute(0, 2, 3, 4, 1)
        return structured * self.valid_mask[
            None, :, :, :, None
        ].to(structured.dtype)

    @staticmethod
    def _local_radius_scale(radii: torch.Tensor) -> torch.Tensor:
        gap = radii[:, 1:] - radii[:, :-1]
        if radii.shape[-1] == 2:
            return torch.stack((gap[:, 0], gap[:, 0]), dim=-1)
        return torch.cat(
            (
                gap[:, :1],
                0.5 * (gap[:, :-1] + gap[:, 1:]),
                gap[:, -1:],
            ),
            dim=-1,
        )

    def _forward_batch(
        self,
        positions: torch.Tensor,
        template: ConsistentLebedevGridTemplate,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if positions.ndim != 3 or positions.shape[-2:] != (
            len(template.atomic_numbers),
            3,
        ):
            raise ValueError(
                "radial-attention positions must have shape [batch,atoms,3]"
            )
        batch = positions.shape[0]
        baseline = self.baseline.radii()
        baseline_derivative = self.baseline.node_derivatives()
        baseline_jacobian = self.baseline.radial_jacobian()
        baseline_by_atom = baseline[self.atom_element_indices]
        baseline_jacobian_by_atom = baseline_jacobian[
            self.atom_element_indices
        ]
        baseline_atomic_weights = (
            self.structured_parent_weights
            * baseline_jacobian_by_atom[:, None, :]
        )
        layers = self.backbone.all_layer_features_batch(
            positions,
            template.atomic_numbers,
        )
        teacher_point_features = self._teacher_point_features(
            positions,
            baseline_by_atom,
            template,
        )
        tokens = self.point_encoder(
            layers,
            positions,
            baseline_by_atom,
            baseline_atomic_weights[None].expand(batch, -1, -1, -1),
            teacher_point_features=teacher_point_features,
        )
        atoms, directions, shells = self.valid_mask.shape
        attention_radii = baseline_by_atom[
            :,
            None,
            :,
        ].expand(
            atoms,
            directions,
            shells,
        )[None].expand(batch, -1, -1, -1).reshape(
            batch * atoms * directions,
            shells,
        )
        attention_valid = self.valid_mask[None].expand(
            batch,
            -1,
            -1,
            -1,
        ).reshape(batch * atoms * directions, shells)
        if self.angular_communication.layers:
            radial_rows = []
            angular_rows = []
            for layer in range(len(self.radial_attention.layers)):
                tokens, angular_diagnostics = (
                    self.angular_communication.forward_layer(
                        layer,
                        tokens,
                        self.valid_mask,
                    )
                )
                sequences = tokens.reshape(
                    batch * atoms * directions,
                    shells,
                    self.config.hidden_channels,
                )
                sequences, radial_diagnostics = (
                    self.radial_attention.layers[layer](
                        sequences,
                        attention_radii.to(sequences),
                        attention_valid,
                    )
                )
                tokens = sequences.reshape(
                    batch,
                    atoms,
                    directions,
                    shells,
                    self.config.hidden_channels,
                )
                radial_rows.append(radial_diagnostics)
                angular_rows.append(angular_diagnostics)
            attention_diagnostics = {
                name: torch.stack([row[name] for row in radial_rows])
                for name in radial_rows[0]
            }
            angular_attention_diagnostics = {
                name: torch.stack([row[name] for row in angular_rows])
                for name in angular_rows[0]
            }
        else:
            sequences = tokens.reshape(
                batch * atoms * directions,
                shells,
                self.config.hidden_channels,
            )
            sequences, attention_diagnostics = self.radial_attention(
                sequences,
                attention_radii.to(sequences),
                attention_valid,
            )
            tokens = sequences.reshape(
                batch,
                atoms,
                directions,
                shells,
                self.config.hidden_channels,
            )
            angular_attention_diagnostics = (
                self.angular_communication.empty_diagnostics(tokens)
            )
        with torch.no_grad():
            point_state = tokens.detach()
            valid = self.valid_mask
            angular_count = valid.sum(dim=1).clamp_min(1)
            angular_mean = (
                point_state
                * valid[None, ..., None].to(point_state.dtype)
            ).sum(dim=2) / angular_count[
                None,
                :,
                :,
                None,
            ]
            angular_variance = (
                (
                    point_state - angular_mean[:, :, None]
                ).square()
                * valid[None, ..., None].to(point_state.dtype)
            ).sum(dim=2) / angular_count[
                None,
                :,
                :,
                None,
            ]
            active_shell = valid.any(dim=1)
            point_state_angular_variance = angular_variance[
                active_shell[None].expand(batch, -1, -1)
            ].mean()

            radial_count = valid.sum(dim=-1).clamp_min(1)
            radial_mean = (
                point_state
                * valid[None, ..., None].to(point_state.dtype)
            ).sum(dim=3) / radial_count[
                None,
                :,
                :,
                None,
            ]
            radial_variance = (
                (
                    point_state - radial_mean[:, :, :, None]
                ).square()
                * valid[None, ..., None].to(point_state.dtype)
            ).sum(dim=3) / radial_count[
                None,
                :,
                :,
                None,
            ]
            active_spoke = valid.any(dim=-1)
            point_state_radial_variance = radial_variance[
                active_spoke[None].expand(batch, -1, -1)
            ].mean()
        sequences = tokens.reshape(
            batch * atoms * directions,
            shells,
            self.config.hidden_channels,
        )
        direct_output = self.radius_head(sequences).reshape(
            batch,
            atoms,
            directions,
            shells,
        )
        if self.measure_head is None:
            raw_measure_multiplier = torch.ones(
                batch,
                atoms,
                directions,
                shells,
                dtype=sequences.dtype,
                device=sequences.device,
            )
            measure_logits = torch.zeros_like(raw_measure_multiplier)
        else:
            raw_measure_multiplier, measure_logits = self.measure_head(
                sequences
            )
            raw_measure_multiplier = raw_measure_multiplier.reshape(
                batch,
                atoms,
                directions,
                shells,
            )
            measure_logits = measure_logits.reshape(
                batch,
                atoms,
                directions,
                shells,
            )
            raw_measure_multiplier = torch.where(
                self.valid_mask[None],
                raw_measure_multiplier,
                torch.ones_like(raw_measure_multiplier),
            )
            measure_logits = torch.where(
                self.valid_mask[None],
                measure_logits,
                torch.zeros_like(measure_logits),
            )
        scale = torch.zeros_like(baseline)
        for element, count in enumerate(
            self.element_shell_counts.detach().cpu().tolist()
        ):
            scale[element, :count] = self._local_radius_scale(
                baseline[element : element + 1, :count]
            )[0]
        proposal = baseline_by_atom[
            None,
            :,
            None,
            :,
        ] + (
            self.config.radius_scale
            * scale[self.atom_element_indices][None, :, None, :]
            * direct_output.to(baseline)
        )
        final = torch.zeros_like(proposal)
        retraction_rows = []
        for element, count in enumerate(
            self.element_shell_counts.detach().cpu().tolist()
        ):
            selected_atoms = torch.nonzero(
                self.atom_element_indices == element,
                as_tuple=False,
            ).flatten()
            selected = proposal[
                :,
                selected_atoms,
                :,
                :count,
            ]
            retracted, diagnostics = self.retraction(
                selected,
                baseline_radii=baseline[element, :count],
            )
            final[:, selected_atoms, :, :count] = retracted
            retraction_rows.append(diagnostics)

        structured_weights, structured_jacobian, transport = (
            self.weight_builder(
                baseline,
                baseline_derivative,
                final,
            )
        )
        residual_diagnostics: dict[str, torch.Tensor] = {}
        if self.residual_energy_head is not None:
            residual_energy, residual_diagnostics = (
                self.residual_energy_head(
                    tokens,
                    final,
                    structured_weights,
                    positions,
                    self.valid_mask,
                )
            )
            residual_diagnostics = residual_diagnostics | {
                "geometry_residual_energy": residual_energy,
            }
        radius = template.pack_structured(final)
        radial_jacobian = template.pack_structured(
            structured_jacobian
        )
        atomic_weights = template.pack_structured(
            structured_weights
        )
        flat_raw_measure_multiplier = template.pack_structured(
            raw_measure_multiplier
        )
        flat_measure_logits = template.pack_structured(measure_logits)
        coordinates = (
            positions[:, template.parent_atoms]
            + radius[..., None]
            * template.point_directions[None]
        )
        parent_radius = torch.linalg.vector_norm(
            template.offsets,
            dim=-1,
        )
        active_delta = (
            final
            - baseline_by_atom[None, :, None, :]
        )[
            self.valid_mask[None].expand(batch, -1, -1, -1)
        ]
        proposal_gap_minimum = torch.stack(
            [row["proposal_minimum_gap"] for row in retraction_rows]
        ).min()
        final_gap_minimum = torch.stack(
            [row["final_minimum_gap"] for row in retraction_rows]
        ).min()
        retraction_rms = torch.stack(
            [row["retraction_rms"] for row in retraction_rows]
        ).square().mean().sqrt()
        retraction_maximum = torch.stack(
            [row["retraction_maximum"] for row in retraction_rows]
        ).max()
        retraction_active = torch.stack(
            [
                row["retraction_active_fraction"]
                for row in retraction_rows
            ]
        ).mean()
        diagnostics = {
            "radial_jacobian": radial_jacobian,
            "angular_jacobian": torch.ones_like(radial_jacobian),
            "atomic_measure_multiplier": torch.ones_like(
                radial_jacobian
            ),
            "maximum_rotation": positions.new_zeros(batch),
            "minimum_frame_confidence": positions.new_ones(batch),
            "radius_ratio": radius / parent_radius[None],
            "direct_radius_displacement": active_delta,
            "direct_radius_displacement_rms": active_delta.square()
            .mean()
            .sqrt(),
            "direct_radius_displacement_maximum": active_delta.abs().max(),
            "proposal_minimum_gap": proposal_gap_minimum,
            "final_minimum_gap": final_gap_minimum,
            "retraction_rms": retraction_rms,
            "retraction_maximum": retraction_maximum,
            "retraction_active_fraction": retraction_active,
            "attention_entropy": attention_diagnostics["entropy"],
            "attention_mean_distance": attention_diagnostics[
                "mean_distance"
            ],
            "attention_inward_mass": attention_diagnostics[
                "inward_mass"
            ],
            "attention_outward_mass": attention_diagnostics[
                "outward_mass"
            ],
            "attention_adjacent_mass": attention_diagnostics[
                "adjacent_mass"
            ],
            "angular_attention_entropy": (
                angular_attention_diagnostics["entropy"]
            ),
            "angular_attention_mean_distance": (
                angular_attention_diagnostics["mean_distance"]
            ),
            "point_state_angular_variance": (
                point_state_angular_variance
            ),
            "point_state_radial_variance": point_state_radial_variance,
        } | transport | residual_diagnostics
        if self.measure_head is not None:
            diagnostics = diagnostics | {
                "raw_atomic_measure_multiplier": (
                    flat_raw_measure_multiplier
                ),
                "atomic_measure_logits": flat_measure_logits,
            }
        return coordinates, atomic_weights, diagnostics

    def forward(
        self,
        positions: torch.Tensor,
        template: ConsistentLebedevGridTemplate,
        *,
        parent_offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if parent_offsets is not None and not torch.equal(
            parent_offsets,
            template.offsets,
        ):
            raise ValueError(
                "direct-radius controller does not accept alternate parent "
                "offsets"
            )
        single = positions.ndim == 2
        if single:
            positions = positions.unsqueeze(0)
        coordinates, weights, diagnostics = self._forward_batch(
            positions,
            template,
        )
        if not single:
            return coordinates, weights, diagnostics
        return (
            coordinates.squeeze(0),
            weights.squeeze(0),
            {
                name: (
                    value.squeeze(0)
                    if torch.is_tensor(value)
                    and value.ndim
                    and value.shape[0] == 1
                    else value
                )
                for name, value in diagnostics.items()
            },
        )

    def checkpoint(self) -> dict[str, Any]:
        return {
            "architecture": "direct-radius-radial-attention-grid",
            "config": asdict(self.config),
            "state_dict": self.state_dict(),
        }
