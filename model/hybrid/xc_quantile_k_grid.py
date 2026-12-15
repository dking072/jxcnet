"""ML-XC's native per-spoke CDF controller, sampled at the K resolution.

This is not a new radial parameterization: both the decoder and quadrature
Jacobian are the existing HubSpoke/ResolutionPortableQuantileController code.
K owns a copy of the CDF head and consumes the shared, live geometry features.
Its angular-frame head initially equals the frozen B97 head. No second GNN is
registered or evaluated. Increasing quadrature rank does not resize the head.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import itertools
import math

import torch
from torch import nn

from model.pbe_operator.hub_spoke_grid import (
    ResolutionPortableQuantileController,
)


class _ExternalFeaturesOnly(nn.Module):
    def hub_features_batch(self, *args, **kwargs):
        raise RuntimeError("K CDF requires live precomputed ML-XC geometry features")

    hub_features = hub_features_batch


@dataclass
class XCQuantileKGridEvaluation:
    coordinates: torch.Tensor
    raw_weights: torch.Tensor
    point_owners: torch.Tensor
    # Per-spoke, not spherical-shell radii. Native nodes are inner-to-outer.
    radii: torch.Tensor
    diagnostics: dict[str, torch.Tensor]


@dataclass(frozen=True)
class NestedQuantileSubsetPlan:
    """Element-wise dense nodes which contain an exact coarse CDF rule."""

    quantiles: torch.Tensor
    selected_shells: tuple[torch.Tensor, ...]
    selected_weight_scales: tuple[torch.Tensor, ...]


def _chebyshev_quantile_rule(
    count: int, *, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    theta = (
        torch.arange(count, 0, -1, dtype=dtype, device=device)
        * math.pi
        / (count + 1)
    )
    return (
        0.5 * (1.0 + torch.cos(theta)),
        0.5 * math.pi / (count + 1) * torch.sin(theta),
    )


def install_nested_quantile_subset(
    source_controller,
    source_template,
    *,
    radial_shells: int,
) -> NestedQuantileSubsetPlan:
    """Make the native XC rule contain the exact lower-rank CDF nodes.

    The dense XC rule retains its native canonical weights.  K rescales its
    selected rows back to the exact coarse canonical rule, making its nodes
    and measure identical to a standalone resolution-portable controller.
    """

    chart = source_controller.radial_map.chart
    counts = source_template.element_shell_counts.detach().cpu()
    if radial_shells < 1 or radial_shells > int(counts.min()):
        raise ValueError("nested K rank is incompatible with the XC radial rule")
    quantiles = chart.quantiles.detach().clone()
    selected: list[torch.Tensor] = []
    scales: list[torch.Tensor] = []
    coarse_q, coarse_w = _chebyshev_quantile_rule(
        radial_shells, dtype=quantiles.dtype, device=quantiles.device
    )
    for element, count_value in enumerate(counts.tolist()):
        count = int(count_value)
        native_q, native_w = _chebyshev_quantile_rule(
            count, dtype=quantiles.dtype, device=quantiles.device
        )
        candidates = min(
            itertools.combinations(range(count), radial_shells),
            key=lambda indices: float(
                (native_q[list(indices)] - coarse_q).square().sum()
            ),
        )
        indices = torch.as_tensor(
            candidates, dtype=torch.long, device=quantiles.device
        )
        nested = native_q.clone()
        nested.index_copy_(0, indices, coarse_q)
        if not bool((nested[1:] > nested[:-1]).all()):
            raise RuntimeError("nested quantile replacement is not ordered")
        quantiles[element, :count] = nested
        selected.append(indices.cpu())
        scales.append((coarse_w / native_w.index_select(0, indices)).cpu())
    with torch.no_grad():
        chart.quantiles.copy_(quantiles)
    return NestedQuantileSubsetPlan(
        quantiles=quantiles.detach().cpu(),
        selected_shells=tuple(selected),
        selected_weight_scales=tuple(scales),
    )


class XCQuantileKGridController(nn.Module):
    def __init__(self, source_controller, source_template, target_template):
        super().__init__()
        if not source_controller.config.quantile_direct_parameters:
            raise ValueError("K CDF migration requires the native direct-CDF head")
        counts = target_template.element_shell_counts
        if not bool((counts == counts[0]).all()):
            raise ValueError("the packed K executor currently requires uniform radial rank")
        directions = target_template.element_direction_counts
        if not bool((directions == directions[0]).all()):
            raise ValueError("K CDF requires one complete angular rule for every element")
        # Historically always 50; any uniform complete Lebedev rule is accepted.
        self.angular_points = int(directions[0])
        # Copy only the grid/controller. Reusing precomputed features preserves
        # coordinate derivatives without duplicating the large GNN in memory.
        controller = copy.deepcopy(source_controller, {
            id(source_controller.backbone): _ExternalFeaturesOnly(),
        })
        self.portable = ResolutionPortableQuantileController(
            controller, source_template, target_template,
        )
        # Target rank is configuration, not trained state. Keep its buffers
        # movable with .to(), but never overwrite a new rank on checkpoint load.
        self.target_template = copy.deepcopy(target_template)
        for module in self.target_template.modules():
            module._non_persistent_buffers_set.update(module._buffers)
        self.radial_shells = int(counts[0])
        self.feature_widths = tuple(source_controller.config.feature_widths)
        self.register_buffer("angular_weights",
                             target_template.lebedev_weights[0, :self.angular_points],
                             persistent=False)
        self.set_radial_trainable(True)

    def set_radial_trainable(self, enabled: bool):
        self.requires_grad_(False)
        self.portable.source_controller.direct_quantile_head.requires_grad_(enabled)
        return self

    def forward(self, positions, atomic_numbers, geometry_features,
                baseline_radii=None, baseline_weights=None, *, angular_frames=None):
        # Baseline shell weights/frames are a legacy call-site compatibility
        # boundary only. Native CDF quadrature supplies its own measure/frames.
        if not torch.equal(atomic_numbers, self.target_template.atomic_numbers):
            raise ValueError("K CDF template and molecule have different atom identities")
        coordinates, weights, diagnostics = self.portable.forward_batch(
            positions[None], self.target_template,
            precomputed_features=[value[None] for value in geometry_features],
        )
        return XCQuantileKGridEvaluation(
            coordinates[0].to(positions), weights[0].to(positions),
            self.target_template.parent_atoms,
            diagnostics["native_radii"][0].to(positions), diagnostics,
        )


class XCGridSubsetKGridController(nn.Module):
    """Fixed radial subset of the *realized* native XC grid.

    This is deliberately not another CDF head.  B97 prepares its ordinary
    12-heavy/5-H grid once, including AO values and derivatives, and K gathers
    a fixed number of radial nodes from every angular spoke.  The omitted
    radial weights are assigned to their nearest retained node so the K
    baseline measure covers the complete spoke before the four live
    product-Gram actions refine it.

    Fixed indices make the topology smooth and rotation-covariant.  The
    source controller remains the only owner of grid parameters; this module
    contains geometry-independent gather/scatter metadata only.
    """

    def __init__(
        self,
        source_template,
        *,
        radial_shells: int,
        nested_plan: NestedQuantileSubsetPlan | None = None,
        alternating_heavy_full_short: bool = False,
    ):
        super().__init__()
        radial_shells = int(radial_shells)
        counts = source_template.element_shell_counts.detach().cpu()
        if radial_shells < 1 or (
            radial_shells > int(counts.min()) and not alternating_heavy_full_short
        ):
            raise ValueError(
                "K subset rank must be positive and no larger than every "
                "source element's radial rank"
            )
        if not bool((source_template.element_direction_counts == 50).all()):
            raise ValueError("K subset currently requires the complete 50-direction rule")

        point_index = source_template.point_index.detach().cpu()
        atom_elements = source_template.atom_element_indices.detach().cpu()
        selected_source: list[int] = []
        selected_owner: list[int] = []
        selected_weight_scale: list[float] = []
        selected_valid: list[bool] = []
        source_to_selected = torch.full(
            (int(source_template.points),), -1, dtype=torch.long
        )
        shell_indices_by_element: list[torch.Tensor] = []
        if alternating_heavy_full_short:
            if nested_plan is not None:
                raise ValueError("alternating subset cannot also use a nested CDF plan")
            for count_value in counts.tolist():
                count = int(count_value)
                if count >= radial_shells:
                    # The production proposal is deliberately literal: for
                    # the 12-shell heavy-atom rule use 0,2,4,6,8,10.  More
                    # generally retain the first ``radial_shells`` alternating
                    # rows.  Short elements retain every physical row and are
                    # padded only at the uniform K executor boundary.
                    indices = torch.arange(0, 2 * radial_shells, 2, dtype=torch.long)
                    if int(indices[-1]) >= count:
                        indices = torch.linspace(0, count - 1, radial_shells).round().long()
                else:
                    indices = torch.arange(count, dtype=torch.long)
                shell_indices_by_element.append(indices)
        elif nested_plan is None:
            for count in counts.tolist():
                # Include both radial extremes and distribute all intervening
                # samples deterministically.  This is an index choice, not a
                # geometry-dependent selection or learned top-k operation.
                shell_indices_by_element.append(
                    torch.linspace(0, int(count) - 1, radial_shells)
                    .round()
                    .to(torch.long)
                    .unique(sorted=True)
                )
        else:
            if len(nested_plan.selected_shells) != len(counts):
                raise ValueError("nested quantile plan has the wrong element count")
            shell_indices_by_element.extend(
                value.detach().cpu().long()
                for value in nested_plan.selected_shells
            )
        if any(
            len(value) != radial_shells
            for value in shell_indices_by_element
            if not alternating_heavy_full_short
        ):
            raise RuntimeError("radial subset construction produced duplicate indices")

        for atom in range(point_index.shape[0]):
            element = int(atom_elements[atom])
            count = int(counts[element])
            retained = shell_indices_by_element[element]
            # Map every omitted source shell to the nearest retained radial
            # index.  The resulting scatter-add supplies a conservative coarse
            # quadrature weight at each retained location.
            nearest = (torch.arange(count)[:, None] - retained[None, :]).abs().argmin(-1)
            for direction in range(50):
                local_outputs: list[int] = []
                for retained_index, shell in enumerate(retained.tolist()):
                    source = int(point_index[atom, direction, shell])
                    if source < 0:
                        raise RuntimeError("selected XC grid point is not physical")
                    local_outputs.append(len(selected_source))
                    selected_source.append(source)
                    selected_owner.append(atom)
                    selected_valid.append(True)
                    selected_weight_scale.append(
                        1.0
                        if nested_plan is None
                        else float(
                            nested_plan.selected_weight_scales[element][
                                retained_index
                            ]
                        )
                    )
                # The learned THC executor uses a uniform number of rows per
                # atom.  Hydrogen's five real B97 rows are therefore followed
                # by one algebraically inactive row in the proposed K6/5
                # scheme.  It has zero AO values, derivatives and measure.
                while len(local_outputs) < radial_shells:
                    source = int(point_index[atom, direction, int(retained[-1])])
                    local_outputs.append(len(selected_source))
                    selected_source.append(source)
                    selected_owner.append(atom)
                    selected_valid.append(False)
                    selected_weight_scale.append(0.0)
                for shell in range(count):
                    source = int(point_index[atom, direction, shell])
                    source_to_selected[source] = local_outputs[int(nearest[shell])]

        if bool((source_to_selected < 0).any()):
            raise RuntimeError("not every XC grid point was assigned to a K subset point")
        self.radial_shells = radial_shells
        self.points_per_atom = radial_shells * 50
        self.nested_quantile_subset = nested_plan is not None
        self.alternating_heavy_full_short = bool(alternating_heavy_full_short)
        self.register_buffer(
            "selected_source_indices", torch.as_tensor(selected_source, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "source_to_selected", source_to_selected, persistent=True,
        )
        self.register_buffer(
            "point_owners", torch.as_tensor(selected_owner, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "selected_weight_scale",
            torch.as_tensor(selected_weight_scale, dtype=torch.float64),
            persistent=True,
        )
        self.register_buffer(
            "selected_valid",
            torch.as_tensor(selected_valid, dtype=torch.bool),
            persistent=True,
        )
        self.register_buffer(
            "angular_weights", source_template.lebedev_weights[0, :50].detach().clone(),
            persistent=False,
        )

    def from_prepared(self, prepared, positions):
        """Gather the shared B97 rows and construct K's coarse measure."""

        if prepared.coordinates.shape[0] != 1:
            raise ValueError("the K subset training/runtime boundary expects batch one")
        source_points = self.source_to_selected.numel()
        for name, value in (
            ("coordinates", prepared.coordinates),
            ("atomic weights", prepared.atomic_grid_weights),
            ("AO values", prepared.ao),
        ):
            if value.shape[1] != source_points:
                raise ValueError(f"prepared B97 {name} does not match the subset source topology")
        indices = self.selected_source_indices
        coordinates = prepared.coordinates[0].index_select(0, indices)
        if self.nested_quantile_subset:
            raw_weights = prepared.atomic_grid_weights[0].index_select(0, indices)
            raw_weights = raw_weights * self.selected_weight_scale.to(raw_weights)
        else:
            raw_weights = prepared.atomic_grid_weights.new_zeros(indices.numel())
            raw_weights.index_add_(
                0, self.source_to_selected, prepared.atomic_grid_weights[0]
            )
        owners = self.point_owners
        radii = torch.linalg.vector_norm(
            coordinates - positions.index_select(0, owners), dim=-1
        )
        evaluation = XCQuantileKGridEvaluation(
            coordinates=coordinates,
            raw_weights=raw_weights,
            point_owners=owners,
            radii=radii,
            diagnostics={
                "subset_source_points": torch.as_tensor(
                    source_points, device=coordinates.device
                ),
                "subset_retained_points": torch.as_tensor(
                    indices.numel(), device=coordinates.device
                ),
            },
        )
        ao = prepared.ao[0].index_select(0, indices)
        # PreparedGridBatch stores AO gradients as [batch, xyz, point, AO],
        # matching the XC contractions.  Point gathering must therefore use
        # dimension one after selecting the molecular batch.
        if (
            prepared.ao_gradient.ndim != 4
            or prepared.ao_gradient.shape[1] != 3
            or prepared.ao_gradient.shape[2] != source_points
        ):
            raise ValueError("prepared B97 AO gradients have an incompatible topology")
        ao_gradient = prepared.ao_gradient[0].index_select(1, indices)
        if not bool(self.selected_valid.all()):
            valid = self.selected_valid.to(device=ao.device)
            ao = ao * valid[:, None].to(ao)
            ao_gradient = ao_gradient * valid[None, :, None].to(ao_gradient)
            raw_weights = raw_weights * valid.to(raw_weights)
        return evaluation, ao, ao_gradient
