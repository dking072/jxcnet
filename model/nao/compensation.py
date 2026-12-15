"""Continuous Gaussian compensation model shared by global backends."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from types import SimpleNamespace

import torch

from model.nao.solid_harmonics import (
    _spherical_polynomial,
    real_spherical_harmonics,
    real_spherical_harmonics_with_gradient,
)
from model.nao.multipole_auxiliary import (
    CompactMultipoleBasis,
    MultipoleExecutionPlan,
    _cubic_hermite,
    _group_auxiliary_indices,
    _group_geometry,
    _interpolate,
    compile_compact_multipole_shell,
)


@dataclass(frozen=True)
class GaussianCompensationChannel:
    angular: int
    spacing: float
    cutoff: float
    potential_coefficients: torch.Tensor
    density_coefficients: torch.Tensor
    self_metric: torch.Tensor


@dataclass(frozen=True)
class GaussianCompensationModel:
    sigma: float
    channels: tuple[GaussianCompensationChannel, ...]
    family: str

    def channel(self, angular: int) -> GaussianCompensationChannel:
        return self.channels[int(angular)]

    def fourier_form_factor(self, k2: torch.Tensor) -> torch.Tensor:
        return torch.exp(-0.5 * self.sigma**2 * k2)

    def self_diagonal(self, angular: torch.Tensor) -> torch.Tensor:
        values = torch.stack([channel.self_metric for channel in self.channels]).to(
            device=angular.device
        )
        return values[angular]


@dataclass(frozen=True)
class GaussianCorrectionGroup:
    angular: int
    atoms: torch.Tensor
    auxiliary_starts: torch.Tensor
    radial_channels: int
    angular_channels: int
    spacing: float
    cutoff: float
    coefficients: torch.Tensor


@dataclass(frozen=True)
class ComponentLocalQBlocks:
    """Exact block-diagonal compact correction for disconnected components."""

    point_indices: tuple[torch.Tensor, ...]
    auxiliary_indices: tuple[torch.Tensor, ...]
    fields: tuple[torch.Tensor, ...]
    point_count: int
    auxiliary_count: int

    def apply(self, coefficients: torch.Tensor) -> torch.Tensor:
        result = coefficients.new_zeros(self.point_count)
        for points, auxiliary, field in zip(
            self.point_indices,
            self.auxiliary_indices,
            self.fields,
            strict=True,
        ):
            result.index_copy_(
                0,
                points,
                (field @ coefficients[auxiliary].to(field.dtype)).to(
                    coefficients.dtype
                ),
            )
        return result

    def apply_transpose(self, weighted: torch.Tensor) -> torch.Tensor:
        result = weighted.new_zeros(self.auxiliary_count)
        for points, auxiliary, field in zip(
            self.point_indices,
            self.auxiliary_indices,
            self.fields,
            strict=True,
        ):
            result.index_copy_(
                0,
                auxiliary,
                (field.mT @ weighted[points].to(field.dtype)).to(
                    weighted.dtype
                ),
            )
        return result


@dataclass(frozen=True)
class ComponentLocalQGroup:
    angular: int
    atoms: torch.Tensor
    auxiliary_starts: torch.Tensor
    radial_channels: int
    angular_channels: int
    spacing: float
    cutoff: float
    coefficients: torch.Tensor


@dataclass(frozen=True)
class ComponentLocalQPlan:
    """Small immutable descriptors for procedural component-local Q/QT."""

    point_indices: tuple[torch.Tensor, ...]
    auxiliary_indices: tuple[torch.Tensor, ...]
    groups: tuple[tuple[ComponentLocalQGroup, ...], ...]
    point_count: int
    auxiliary_count: int


@dataclass(frozen=True)
class GaussianLocalCorrection:
    groups: tuple[GaussianCorrectionGroup, ...]
    naux: int
    compensation_family: str
    discretization_id: str | None = None
    _sparse_plan_cache: dict = field(
        default_factory=dict, compare=False, repr=False
    )
    _component_block_cache: dict = field(
        default_factory=dict, compare=False, repr=False
    )
    _component_plan_cache: dict = field(
        default_factory=dict, compare=False, repr=False
    )

    @staticmethod
    def _geometry_key(points: torch.Tensor, centers: torch.Tensor) -> tuple:
        return (
            points.data_ptr(),
            centers.data_ptr(),
            points._version,
            centers._version,
            tuple(points.shape),
            tuple(centers.shape),
        )

    def prepare_component_blocks(
        self,
        points: torch.Tensor,
        centers: torch.Tensor,
        point_atoms: torch.Tensor,
        atom_components: tuple[tuple[int, ...], ...],
    ) -> ComponentLocalQBlocks:
        """Materialize only disconnected local-correction Q blocks.

        The compact-minus-compensation correction is strictly finite range.
        A CPU spatial query first certifies that no admitted point/source pair
        crosses the proposed component partition.  Therefore the block form is
        exactly the same operator, not a distance approximation.  Failure of
        that certificate is explicit; callers may then use the general sparse
        path or choose a finer component graph.
        """

        key = self._geometry_key(points, centers)
        cached = self._component_block_cache.get(key)
        if cached is not None:
            return cached
        # These fields are immutable SCF execution data.  Retaining their
        # construction graph would keep every per-shell point/atom tensor live
        # and defeat the block-memory reduction by an order of magnitude.
        points = points.detach()
        centers = centers.detach()
        point_atoms = point_atoms.detach()
        if point_atoms.shape != (len(points),):
            raise ValueError("point ownership must have shape [point]")

        atom_to_component = torch.full(
            (len(centers),), -1, dtype=torch.long, device=centers.device
        )
        for component_index, atoms in enumerate(atom_components):
            atom_to_component[
                torch.as_tensor(atoms, dtype=torch.long, device=centers.device)
            ] = component_index
        if bool(torch.any(atom_to_component < 0)):
            raise ValueError("atom components must partition all centers")

        # Certify strict block locality with one spatial query.  Repeating a
        # point x atom distance matrix for every shell group was both the setup
        # bottleneck and a multi-GiB cache in the previous sparse path.
        from scipy.spatial import cKDTree

        point_cpu = points.detach().cpu().numpy()
        center_cpu = centers.detach().cpu().numpy()
        atom_cutoff = torch.zeros(
            len(centers), dtype=centers.dtype, device=centers.device
        )
        for group in self.groups:
            atom_cutoff[group.atoms] = torch.maximum(
                atom_cutoff[group.atoms],
                atom_cutoff.new_full((len(group.atoms),), float(group.cutoff)),
            )
        maximum_cutoff = float(atom_cutoff.max())
        admitted = cKDTree(point_cpu).sparse_distance_matrix(
            cKDTree(center_cpu), maximum_cutoff, output_type="coo_matrix"
        )
        if admitted.nnz:
            pair_point = torch.as_tensor(
                admitted.row, dtype=torch.long, device=centers.device
            )
            pair_atom = torch.as_tensor(
                admitted.col, dtype=torch.long, device=centers.device
            )
            pair_distance = torch.as_tensor(
                admitted.data, dtype=centers.dtype, device=centers.device
            )
            active = pair_distance < atom_cutoff[pair_atom]
            cross = active & (
                atom_to_component[point_atoms[pair_point]]
                != atom_to_component[pair_atom]
            )
            if bool(torch.any(cross)):
                raise RuntimeError(
                    "local Q component partition omits "
                    f"{int(cross.sum())} admitted cross-component pairs"
                )

        point_rows = []
        auxiliary_rows = []
        field_rows = []
        storage_dtype = (
            torch.float32
            if os.environ.get("NAO_FP32_COMPONENT_LOCAL_Q") == "1"
            else points.dtype
        )
        for component_index, atom_values in enumerate(atom_components):
            atoms = torch.as_tensor(
                atom_values, dtype=torch.long, device=centers.device
            )
            point_selection = torch.nonzero(
                atom_to_component[point_atoms] == component_index
            ).flatten()
            auxiliary_parts = []
            group_rows = []
            for group in self.groups:
                selected_atoms = torch.isin(group.atoms, atoms)
                if not bool(torch.any(selected_atoms)):
                    continue
                group_rows.append((group, selected_atoms))
                auxiliary_parts.append(
                    _correction_indices(group)[selected_atoms].reshape(-1)
                )
            auxiliary_selection = torch.unique(
                torch.cat(auxiliary_parts), sorted=True
            )
            auxiliary_lookup = torch.full(
                (self.naux,), -1, dtype=torch.long, device=centers.device
            )
            auxiliary_lookup[auxiliary_selection] = torch.arange(
                len(auxiliary_selection), device=centers.device
            )
            component_points = points[point_selection]
            component_fields = points.new_zeros(
                len(point_selection), len(auxiliary_selection)
            )
            for group, selected_atoms in group_rows:
                subset = SimpleNamespace(
                    atoms=group.atoms[selected_atoms],
                    angular=group.angular,
                )
                radius, harmonics = _group_geometry(
                    subset, component_points, centers
                )
                local = radius < group.cutoff
                radial = _interpolate(
                    group.coefficients, radius, group.spacing
                ) * local[..., None]
                values = torch.einsum(
                    "gka,gkm->gkam", radial, harmonics
                ).reshape(len(component_points), -1)
                global_auxiliary = _correction_indices(group)[
                    selected_atoms
                ].reshape(-1)
                component_fields[:, auxiliary_lookup[global_auxiliary]] = values
            point_rows.append(point_selection)
            auxiliary_rows.append(auxiliary_selection)
            field_rows.append(component_fields.to(storage_dtype))

        blocks = ComponentLocalQBlocks(
            point_indices=tuple(point_rows),
            auxiliary_indices=tuple(auxiliary_rows),
            fields=tuple(field_rows),
            point_count=len(points),
            auxiliary_count=self.naux,
        )
        self._component_block_cache.clear()
        self._component_block_cache[key] = blocks
        # The block representation supersedes the much larger per-shell COO
        # cache at this geometry.
        self._sparse_plan_cache.clear()
        return blocks

    def clear_geometry_caches(self) -> None:
        """Release workspaces tied to one set of point/center allocations.

        The correction tables and shell descriptors are topology-static and
        intentionally live for the lifetime of the backend.  Component plans,
        materialized component blocks, and sparse point/source lists instead
        own geometry-sized tensors.  Keeping one of those plans alive through
        a cached correction object makes successive MD frames overlap in GPU
        memory even after their SCF and force graphs have been released.

        Callers invoke this only after all Q/QT and force contractions for the
        geometry have completed.  Rebuilding the bounded descriptors for the
        next geometry does not alter the numerical operator.
        """

        self._component_block_cache.clear()
        self._component_plan_cache.clear()
        self._sparse_plan_cache.clear()

    def prepare_component_plan(
        self,
        points: torch.Tensor,
        centers: torch.Tensor,
        point_atoms: torch.Tensor,
        atom_components: tuple[tuple[int, ...], ...],
    ) -> ComponentLocalQPlan:
        """Compile exact procedural local-Q descriptors by component.

        Unlike :meth:`prepare_component_blocks`, this stores no point-by-AO
        values.  The compact radial tables and harmonics are consumed directly
        by the CUDA contraction.  Memory is therefore proportional to the
        descriptor size, while work is one fixed molecular component at a
        time.
        """

        key = self._geometry_key(points, centers)
        cached = self._component_plan_cache.get(key)
        if cached is not None:
            return cached
        points = points.detach()
        centers = centers.detach()
        point_atoms = point_atoms.detach()
        if point_atoms.shape != (len(points),):
            raise ValueError("point ownership must have shape [point]")

        atom_to_component = torch.full(
            (len(centers),), -1, dtype=torch.long, device=centers.device
        )
        for component_index, atom_values in enumerate(atom_components):
            atoms = torch.as_tensor(
                atom_values, dtype=torch.long, device=centers.device
            )
            atom_to_component[atoms] = component_index
        if bool(torch.any(atom_to_component < 0)):
            raise ValueError("atom components must partition all centers")

        # Build source-domain point halos from the actual finite support.
        # A tail point may be owned by another atom component while remaining
        # inside this source component's screened correction.  Including it
        # in both relevant source domains is exact; requiring point ownership
        # to match the source domain silently omitted such pairs.
        from scipy.spatial import cKDTree

        atom_cutoff = torch.zeros(
            len(centers), dtype=centers.dtype, device=centers.device
        )
        for group in self.groups:
            atom_cutoff[group.atoms] = torch.maximum(
                atom_cutoff[group.atoms],
                atom_cutoff.new_full((len(group.atoms),), float(group.cutoff)),
            )
        admitted = cKDTree(points.cpu().numpy()).sparse_distance_matrix(
            cKDTree(centers.cpu().numpy()),
            float(atom_cutoff.max()),
            output_type="coo_matrix",
        )
        active_pair_point = torch.empty(
            0, dtype=torch.long, device=centers.device
        )
        active_pair_atom = torch.empty(
            0, dtype=torch.long, device=centers.device
        )
        if admitted.nnz:
            pair_point = torch.as_tensor(
                admitted.row, dtype=torch.long, device=centers.device
            )
            pair_atom = torch.as_tensor(
                admitted.col, dtype=torch.long, device=centers.device
            )
            pair_distance = torch.as_tensor(
                admitted.data, dtype=centers.dtype, device=centers.device
            )
            active = pair_distance < atom_cutoff[pair_atom]
            active_pair_point = pair_point[active]
            active_pair_atom = pair_atom[active]

        point_rows = []
        auxiliary_rows = []
        component_groups = []
        for component_index, atom_values in enumerate(atom_components):
            atoms = torch.as_tensor(
                atom_values, dtype=torch.long, device=centers.device
            )
            point_rows.append(
                torch.unique(
                    active_pair_point[
                        atom_to_component[active_pair_atom]
                        == component_index
                    ],
                    sorted=True,
                )
            )
            selected_groups = []
            auxiliary_parts = []
            raw_groups = []
            for group in self.groups:
                selected_atoms = torch.isin(group.atoms, atoms)
                if not bool(torch.any(selected_atoms)):
                    continue
                global_auxiliary = _correction_indices(group)[
                    selected_atoms
                ]
                auxiliary_parts.append(global_auxiliary.reshape(-1))
                raw_groups.append((group, selected_atoms, global_auxiliary))
            auxiliary = torch.unique(torch.cat(auxiliary_parts), sorted=True)
            auxiliary_rows.append(auxiliary)
            auxiliary_lookup = torch.full(
                (self.naux,), -1, dtype=torch.long, device=centers.device
            )
            auxiliary_lookup[auxiliary] = torch.arange(
                len(auxiliary), device=centers.device
            )
            for group, selected_atoms, global_auxiliary in raw_groups:
                local_auxiliary = auxiliary_lookup[global_auxiliary]
                selected_groups.append(
                    ComponentLocalQGroup(
                        angular=group.angular,
                        atoms=group.atoms[selected_atoms],
                        auxiliary_starts=local_auxiliary[:, 0],
                        radial_channels=group.radial_channels,
                        angular_channels=group.angular_channels,
                        spacing=group.spacing,
                        cutoff=group.cutoff,
                        coefficients=group.coefficients,
                    )
                )
            component_groups.append(tuple(selected_groups))

        plan = ComponentLocalQPlan(
            point_indices=tuple(point_rows),
            auxiliary_indices=tuple(auxiliary_rows),
            groups=tuple(component_groups),
            point_count=len(points),
            auxiliary_count=self.naux,
        )
        self._component_plan_cache.clear()
        self._component_plan_cache[key] = plan
        return plan

    def apply_component_cuda(
        self, coefficients: torch.Tensor, points: torch.Tensor,
        centers: torch.Tensor,
    ) -> torch.Tensor:
        plan = self._component_plan_cache.get(
            self._geometry_key(points, centers)
        )
        if plan is None:
            raise RuntimeError("component-local Q plan has not been prepared")
        from model.nao.eval_cuda import (
            auxiliary_component_local_apply_cuda,
        )

        return auxiliary_component_local_apply_cuda(
            plan, coefficients, points, centers
        )

    def apply_component_transpose_cuda(
        self, weighted: torch.Tensor, points: torch.Tensor,
        centers: torch.Tensor,
    ) -> torch.Tensor:
        plan = self._component_plan_cache.get(
            self._geometry_key(points, centers)
        )
        if plan is None:
            raise RuntimeError("component-local Q plan has not been prepared")
        from model.nao.eval_cuda import (
            auxiliary_component_local_apply_transpose_cuda,
        )

        return auxiliary_component_local_apply_transpose_cuda(
            plan, weighted, points, centers
        )

    def contracted_component_force_cuda(
        self,
        coefficients: torch.Tensor,
        weighted_points: torch.Tensor,
        points: torch.Tensor,
        centers: torch.Tensor,
        point_atoms: torch.Tensor,
    ) -> torch.Tensor:
        """Exact finite-range correction force, executed by component."""

        plan = self._component_plan_cache.get(self._geometry_key(points, centers))
        # The stationary-force endpoint may re-evaluate the undeformed moving
        # grid, producing an equal tensor with a new allocation.  There is one
        # immutable component plan per bound correction object; its point
        # ownership remains valid for that equal-topology endpoint.
        if plan is None and len(self._component_plan_cache) == 1:
            candidate = next(iter(self._component_plan_cache.values()))
            if (
                candidate.point_count == len(points)
                and candidate.auxiliary_count == self.naux
            ):
                plan = candidate
        if plan is None:
            raise RuntimeError("component-local Q plan has not been prepared")
        from model.nao.eval_cuda import (
            auxiliary_local_force_groups_cuda,
        )

        force = centers.new_zeros(centers.shape)
        for point_rows, auxiliary_rows, groups in zip(
            plan.point_indices,
            plan.auxiliary_indices,
            plan.groups,
            strict=True,
        ):
            force.add_(
                auxiliary_local_force_groups_cuda(
                    groups,
                    coefficients[auxiliary_rows],
                    weighted_points[point_rows],
                    points[point_rows],
                    centers,
                    point_atoms[point_rows],
                )
            )
        return force

    def _sparse_group_plan(self, group, points, centers):
        """Cache compact point--center pairs for repeated SCF applications.

        The former implementation evaluated angular functions for every
        point/atom combination and masked them afterwards.  An SCF geometry
        is immutable across all Q/QT applications, so retain only pairs inside
        the correction support and their geometry-dependent basis values.
        """

        cache_key = (
            id(group),
            points.data_ptr(),
            centers.data_ptr(),
            points._version,
            centers._version,
            tuple(points.shape),
            tuple(centers.shape),
        )
        cached = self._sparse_plan_cache.get(cache_key)
        if cached is not None:
            return cached

        displacement = points[:, None] - centers[group.atoms][None]
        radius = torch.linalg.vector_norm(displacement, dim=-1)
        point_index, atom_local = torch.nonzero(
            radius < group.cutoff, as_tuple=True
        )
        pair_displacement = displacement[point_index, atom_local]
        pair_radius = radius[point_index, atom_local]
        harmonics = real_spherical_harmonics(
            group.angular, pair_displacement
        )
        radial = _interpolate(
            group.coefficients, pair_radius, group.spacing
        )
        cached = (point_index, atom_local, radial, harmonics)
        # A correction object is bound to one active geometry in production.
        # Bound memory if an authority caller nevertheless reuses it across
        # displaced tensor objects.
        if len(self._sparse_plan_cache) >= 2 * len(self.groups):
            self._sparse_plan_cache.clear()
        self._sparse_plan_cache[cache_key] = cached
        return cached

    def apply(
        self,
        coefficients: torch.Tensor,
        points: torch.Tensor,
        centers: torch.Tensor,
    ) -> torch.Tensor:
        blocks = self._component_block_cache.get(
            self._geometry_key(points, centers)
        )
        if blocks is not None:
            return blocks.apply(coefficients)
        potential = points.new_zeros(points.shape[0])
        for group in self.groups:
            if (
                not (points.requires_grad or centers.requires_grad)
                and os.environ.get("NAO_DISABLE_SPARSE_LOCAL_Q") != "1"
            ):
                point_index, atom_local, radial, harmonics = (
                    self._sparse_group_plan(group, points, centers)
                )
                shell_coefficients = coefficients[
                    _correction_indices(group)
                ].reshape(
                    len(group.atoms),
                    group.radial_channels,
                    group.angular_channels,
                )
                pair_value = torch.einsum(
                    "pa,pm,pam->p",
                    radial,
                    harmonics,
                    shell_coefficients[atom_local],
                )
                potential.index_add_(0, point_index, pair_value)
                continue
            radius, harmonics = _correction_geometry(group, points, centers)
            local = radius < group.cutoff
            radial = _interpolate(group.coefficients, radius, group.spacing) * local[..., None]
            shell_coefficients = coefficients[_correction_indices(group)].reshape(
                len(group.atoms),
                group.radial_channels,
                group.angular_channels,
            )
            potential += torch.einsum(
                "gka,gkm,kam->g",
                radial,
                harmonics,
                shell_coefficients,
            )
        return potential

    def apply_transpose(
        self,
        weighted_points: torch.Tensor,
        points: torch.Tensor,
        centers: torch.Tensor,
    ) -> torch.Tensor:
        blocks = self._component_block_cache.get(
            self._geometry_key(points, centers)
        )
        if blocks is not None:
            return blocks.apply_transpose(weighted_points)
        result = weighted_points.new_zeros(self.naux)
        for group in self.groups:
            if (
                not (points.requires_grad or centers.requires_grad)
                and os.environ.get("NAO_DISABLE_SPARSE_LOCAL_Q") != "1"
            ):
                point_index, atom_local, radial, harmonics = (
                    self._sparse_group_plan(group, points, centers)
                )
                if point_index.numel() == 0:
                    continue
                pair_values = (
                    weighted_points[point_index, None, None]
                    * radial[:, :, None]
                    * harmonics[:, None, :]
                ).reshape(point_index.numel(), -1)
                grouped = weighted_points.new_zeros(
                    len(group.atoms),
                    group.radial_channels * group.angular_channels,
                )
                grouped.index_add_(0, atom_local, pair_values)
                result[_correction_indices(group)] = grouped.reshape(
                    len(group.atoms), -1
                )
                continue
            radius, harmonics = _correction_geometry(group, points, centers)
            local = radius < group.cutoff
            radial = _interpolate(group.coefficients, radius, group.spacing) * local[..., None]
            values = torch.einsum(
                "g,gka,gkm->kam",
                weighted_points,
                radial,
                harmonics,
            )
            result[_correction_indices(group)] = values.reshape(len(group.atoms), -1)
        return result

    def dense_fields(
        self, points: torch.Tensor, centers: torch.Tensor
    ) -> torch.Tensor:
        """Materialize point-major local potentials for small systems."""

        fields = points.new_zeros(points.shape[0], self.naux)
        for group in self.groups:
            radius, harmonics = _correction_geometry(group, points, centers)
            local = radius < group.cutoff
            radial = (
                _interpolate(group.coefficients, radius, group.spacing)
                * local[..., None]
            )
            values = torch.einsum(
                "gka,gkm->gkam", radial, harmonics
            ).reshape(points.shape[0], -1)
            fields[:, _correction_indices(group).reshape(-1)] = values
        return fields

    def dense_fields_and_gradients(self, points, centers):
        fields = points.new_zeros(points.shape[0], self.naux)
        gradients = points.new_zeros(points.shape[0], 3, self.naux)
        for group in self.groups:
            displacement = points[:, None] - centers[group.atoms][None]
            radius = torch.linalg.vector_norm(displacement, dim=-1)
            harmonics, harmonic_gradient = real_spherical_harmonics_with_gradient(
                group.angular, displacement
            )
            local = radius < group.cutoff
            radial, radial_derivative = _interpolate_with_derivative(
                group.coefficients, radius, group.spacing
            )
            radial = radial * local[..., None]
            radial_derivative = radial_derivative * local[..., None]
            unit = displacement / radius.clamp_min(1.0e-30)[..., None]
            values = torch.einsum("gka,gkm->gkam", radial, harmonics)
            spatial = (
                radial_derivative[..., :, None, None]
                * harmonics[..., None, :, None]
                * unit[..., None, None, :]
                + radial[..., :, None, None]
                * harmonic_gradient[..., None, :, :]
            )
            indices = _correction_indices(group).reshape(-1)
            fields[:, indices] = values.reshape(points.shape[0], -1)
            gradients[:, :, indices] = spatial.reshape(
                points.shape[0], -1, 3
            ).transpose(1, 2)
        return fields, gradients

    def contracted_force(
        self, coefficients, weighted_points, points, centers, point_atoms
    ):
        """Contract local derivatives without materializing field gradients."""

        force = centers.new_zeros(centers.shape)
        for group in self.groups:
            displacement = points[:, None] - centers[group.atoms][None]
            radius = torch.linalg.vector_norm(displacement, dim=-1)
            harmonics, harmonic_gradient = real_spherical_harmonics_with_gradient(
                group.angular, displacement
            )
            local = radius < group.cutoff
            radial, radial_derivative = _interpolate_with_derivative(
                group.coefficients, radius, group.spacing
            )
            radial = radial * local[..., None]
            radial_derivative = radial_derivative * local[..., None]
            unit = displacement / radius.clamp_min(1.0e-30)[..., None]
            shell_coefficients = coefficients[_correction_indices(group)].reshape(
                len(group.atoms), group.radial_channels, group.angular_channels
            )
            potential_gradient = (
                torch.einsum(
                    "gka,gkm,kam,gkx->gkx",
                    radial_derivative,
                    harmonics,
                    shell_coefficients,
                    unit,
                )
                + torch.einsum(
                    "gka,gkmx,kam->gkx",
                    radial,
                    harmonic_gradient,
                    shell_coefficients,
                )
            )
            source = torch.einsum(
                "g,gkx->kx", weighted_points, potential_gradient
            )
            force.index_add_(0, group.atoms, source)
            force.index_add_(
                0,
                point_atoms,
                -weighted_points[:, None] * potential_gradient.sum(dim=1),
            )
        return force

    def contracted_force_cuda(
        self, coefficients, weighted_points, points, centers, point_atoms
    ):
        from model.nao.eval_cuda import auxiliary_local_force_groups_cuda

        return auxiliary_local_force_groups_cuda(
            self.groups, coefficients, weighted_points, points, centers,
            point_atoms,
        )

    def contracted_source_point_cuda(
        self, coefficients, weighted_points, points, centers
    ):
        """Return source force and per-point force for a learned grid VJP."""

        from model.nao.eval_cuda import auxiliary_local_force_groups_cuda

        dummy = torch.zeros(
            len(points), dtype=torch.long, device=points.device
        )
        return auxiliary_local_force_groups_cuda(
            self.groups,
            coefficients,
            weighted_points,
            points,
            centers,
            dummy,
            return_point_force=True,
        )


@dataclass(frozen=True)
class GaussianComponentExpansionPlan:
    """Fixed-topology local expansions for disconnected components.

    Same-component Gaussian compensation is retained exactly.  Potentials
    from every other component are harmonic throughout the target component,
    so they are represented in a regular-solid-harmonic basis.  The sampling
    map and its transpose define one explicit approximate linear operator;
    increasing ``order`` converges to the direct Gaussian authority.
    """

    order: int
    directions: torch.Tensor
    sample_inverse: torch.Tensor
    point_indices: tuple[torch.Tensor, ...]
    atom_indices: tuple[torch.Tensor, ...]
    far_indices: tuple[torch.Tensor, ...]
    origins: tuple[torch.Tensor, ...]
    radii: tuple[torch.Tensor, ...]
    point_basis: tuple[torch.Tensor, ...]
    point_count: int


def _regular_solid_basis(
    normalized_displacement: torch.Tensor, order: int
) -> torch.Tensor:
    # The component expansion only requires one complete, consistently
    # ordered basis for the regular harmonic polynomials through ``order``;
    # its sampling inverse is formed from this same function.  e3nn's fused
    # recurrence spans exactly that space and is substantially cheaper than
    # materializing every Cartesian monomial separately (about 15x at l=8 on
    # the release GPU).  Keep the project-local polynomial implementation as
    # a dependency-light fallback for environments that do not install e3nn.
    try:
        from e3nn import o3

        return o3.spherical_harmonics(
            list(range(order + 1)),
            normalized_displacement,
            normalize=False,
            normalization="component",
        )
    except ImportError:
        return torch.cat(
            [
                _spherical_polynomial(angular, normalized_displacement)
                for angular in range(order + 1)
            ],
            dim=-1,
        )


def _fibonacci_sphere(
    count: int, *, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    row = torch.arange(count, dtype=dtype, device=device)
    z = 1.0 - 2.0 * (row + 0.5) / count
    radius = (1.0 - z.square()).clamp_min(0.0).sqrt()
    angle = row * (math.pi * (3.0 - math.sqrt(5.0)))
    return torch.stack(
        (radius * torch.cos(angle), radius * torch.sin(angle), z), dim=-1
    )


def _select_far_layout(layout, selection: torch.Tensor):
    return type(layout)(
        atom=layout.atom[selection],
        angular=layout.angular[selection],
        component=layout.component[selection],
        regularization_radius=layout.regularization_radius[selection],
    )


class GaussianDirectMultipoleBackend:
    """Direct continuous Gaussian-compensation reference backend."""

    name = "direct-gaussian-compensation"

    def __init__(self, model: GaussianCompensationModel):
        self.model = model
        self.compensation_family = model.family
        self.component_expansion_plan: GaussianComponentExpansionPlan | None = None

    def prepare_component_expansion(
        self,
        layout,
        centers: torch.Tensor,
        points: torch.Tensor,
        point_atoms: torch.Tensor,
        atom_components,
        *,
        order: int,
        oversampling: int = 2,
    ) -> GaussianComponentExpansionPlan:
        """Compile a bounded-rank cross-component Gaussian field operator."""

        if order < 1:
            raise ValueError("component expansion order must be positive")
        if oversampling < 1:
            raise ValueError("component expansion oversampling must be positive")
        rank = (order + 1) ** 2
        directions = _fibonacci_sphere(
            oversampling * rank, dtype=points.dtype, device=points.device
        )
        sample_basis = _regular_solid_basis(directions, order)
        sample_inverse = torch.linalg.pinv(sample_basis).detach()
        atom_component = torch.full(
            (len(centers),), -1, dtype=torch.long, device=centers.device
        )
        normalized_components = []
        for component_index, atom_values in enumerate(atom_components):
            atoms = torch.as_tensor(
                atom_values, dtype=torch.long, device=centers.device
            )
            atom_component[atoms] = component_index
            normalized_components.append(atoms)
        if bool(torch.any(atom_component < 0)):
            raise ValueError("atom components must partition all centers")

        point_indices = []
        far_indices = []
        origins = []
        radii = []
        point_basis = []
        for component_index, atoms in enumerate(normalized_components):
            rows = torch.nonzero(
                atom_component[point_atoms] == component_index,
                as_tuple=False,
            ).flatten()
            if rows.numel() == 0:
                raise ValueError("component expansion has no owned points")
            origin = centers.index_select(0, atoms).mean(0)
            displacement = points.index_select(0, rows) - origin
            radius = torch.linalg.vector_norm(displacement, dim=-1).max()
            radius = (1.001 * radius).clamp_min(1.0)
            point_indices.append(rows.detach())
            far_indices.append(
                torch.nonzero(
                    torch.isin(layout.atom, atoms), as_tuple=False
                ).flatten().detach()
            )
            origins.append(origin.detach())
            radii.append(radius.detach())
            point_basis.append(
                _regular_solid_basis(displacement / radius, order).detach()
            )
        plan = GaussianComponentExpansionPlan(
            order=order,
            directions=directions.detach(),
            sample_inverse=sample_inverse,
            point_indices=tuple(point_indices),
            atom_indices=tuple(normalized_components),
            far_indices=tuple(far_indices),
            origins=tuple(origins),
            radii=tuple(radii),
            point_basis=tuple(point_basis),
            point_count=len(points),
        )
        self.component_expansion_plan = plan
        return plan

    def _apply_cuda_direct(self, multipoles, layout, centers, points):
        from model.nao.eval_cuda import gaussian_multipole_apply_cuda

        return gaussian_multipole_apply_cuda(
            self, multipoles, layout, centers, points
        )

    def _apply_transpose_cuda_direct(
        self, weighted_points, layout, centers, points
    ):
        from model.nao.eval_cuda import (
            gaussian_multipole_apply_transpose_cuda,
        )

        return gaussian_multipole_apply_transpose_cuda(
            self, weighted_points, layout, centers, points
        )

    def _component_apply_cuda(self, multipoles, layout, centers, points):
        plan = self.component_expansion_plan
        if (
            plan is None
            or plan.point_count != len(points)
            or len(plan.point_indices) == 1
        ):
            return self._apply_cuda_direct(multipoles, layout, centers, points)
        result = points.new_zeros(len(points))
        for rows, atoms, far, origin, radius, basis in zip(
            plan.point_indices,
            plan.atom_indices,
            plan.far_indices,
            plan.origins,
            plan.radii,
            plan.point_basis,
            strict=True,
        ):
            sub_layout = _select_far_layout(layout, far)
            local_points = points.index_select(0, rows)
            same = self._apply_cuda_direct(
                multipoles.index_select(0, far),
                sub_layout,
                centers,
                local_points,
            )
            samples = origin + radius * plan.directions
            remote_samples = self._apply_cuda_direct(
                multipoles, layout, centers, samples
            ) - self._apply_cuda_direct(
                multipoles.index_select(0, far),
                sub_layout,
                centers,
                samples,
            )
            coefficients = plan.sample_inverse @ remote_samples
            result.index_copy_(0, rows, same + basis @ coefficients)
        return result

    def _component_apply_transpose_cuda(
        self, weighted_points, layout, centers, points
    ):
        plan = self.component_expansion_plan
        if (
            plan is None
            or plan.point_count != len(points)
            or len(plan.point_indices) == 1
        ):
            return self._apply_transpose_cuda_direct(
                weighted_points, layout, centers, points
            )
        result = weighted_points.new_zeros(layout.rank)
        for rows, atoms, far, origin, radius, basis in zip(
            plan.point_indices,
            plan.atom_indices,
            plan.far_indices,
            plan.origins,
            plan.radii,
            plan.point_basis,
            strict=True,
        ):
            del atoms
            local_weight = weighted_points.index_select(0, rows)
            local_points = points.index_select(0, rows)
            sub_layout = _select_far_layout(layout, far)
            result.index_add_(
                0,
                far,
                self._apply_transpose_cuda_direct(
                    local_weight, sub_layout, centers, local_points
                ),
            )
            sample_weight = plan.sample_inverse.T @ (basis.T @ local_weight)
            samples = origin + radius * plan.directions
            result.add_(
                self._apply_transpose_cuda_direct(
                    sample_weight, layout, centers, samples
                )
            )
            result.index_add_(
                0,
                far,
                -self._apply_transpose_cuda_direct(
                    sample_weight, sub_layout, centers, samples
                ),
            )
        return result

    @staticmethod
    def _block_sizes(point_count: int, atom_count: int) -> tuple[int, int]:
        """Bound direct-field temporaries without changing the operator.

        A full ``points x atoms x (2l+1)`` harmonic tensor becomes the first
        superlinear live range for replicated molecular systems.  Blocking
        both axes changes only summation order and keeps the direct Gaussian
        compensation authority exact.
        """

        point_block = int(
            os.environ.get("NAO_DIRECT_GAUSSIAN_POINT_BLOCK", "2048")
        )
        atom_block = int(
            os.environ.get("NAO_DIRECT_GAUSSIAN_ATOM_BLOCK", "16")
        )
        if point_block <= 0 or atom_block <= 0:
            raise ValueError("direct Gaussian block sizes must be positive")
        return min(point_count, point_block), min(atom_count, atom_block)

    def apply(self, multipoles, layout, centers, points, boundary):
        del boundary
        angular_potentials = []
        for angular in range(len(self.model.channels)):
            selection = torch.nonzero(layout.angular == angular).flatten()
            if not selection.numel():
                continue
            atoms = torch.unique(layout.atom[selection], sorted=True)
            atom_lookup = torch.full(
                (len(centers),),
                -1,
                dtype=torch.long,
                device=centers.device,
            )
            atom_lookup[atoms] = torch.arange(len(atoms), device=centers.device)
            channels = multipoles.new_zeros(len(atoms), 2 * angular + 1)
            channels[
                atom_lookup[layout.atom[selection]],
                layout.component[selection],
            ] = multipoles[selection]
            point_block, atom_block = self._block_sizes(
                len(points), len(atoms)
            )
            point_values = []
            for point_start in range(0, len(points), point_block):
                point_stop = min(len(points), point_start + point_block)
                block_value = points.new_zeros(point_stop - point_start)
                for atom_start in range(0, len(atoms), atom_block):
                    atom_stop = min(len(atoms), atom_start + atom_block)
                    displacement = (
                        points[point_start:point_stop, None]
                        - centers[atoms[atom_start:atom_stop]][None]
                    )
                    radius = torch.linalg.vector_norm(displacement, dim=-1)
                    harmonics = real_spherical_harmonics(
                        angular, displacement
                    )
                    radial = _evaluate_channel(
                        self.model.channel(angular), radius
                    )
                    block_value = block_value + torch.einsum(
                        "ga,gam,am->g",
                        radial,
                        harmonics,
                        channels[atom_start:atom_stop],
                    )
                point_values.append(block_value)
            angular_potentials.append(torch.cat(point_values))
        if not angular_potentials:
            return points.new_zeros(len(points))
        return torch.stack(angular_potentials).sum(dim=0)

    def apply_cuda(self, multipoles, layout, centers, points, boundary):
        """Compiled application in the compressed atom/(l,m) basis."""

        del boundary
        if self.component_expansion_plan is not None:
            return self._component_apply_cuda(
                multipoles, layout, centers, points
            )
        return self._apply_cuda_direct(multipoles, layout, centers, points)

    def apply_transpose(self, weighted_points, layout, centers, points, boundary):
        del boundary
        result = weighted_points.new_zeros(layout.rank)
        for angular in range(len(self.model.channels)):
            selection = torch.nonzero(layout.angular == angular).flatten()
            if not selection.numel():
                continue
            atoms = torch.unique(layout.atom[selection], sorted=True)
            atom_lookup = torch.full(
                (len(centers),),
                -1,
                dtype=torch.long,
                device=centers.device,
            )
            atom_lookup[atoms] = torch.arange(len(atoms), device=centers.device)
            point_block, atom_block = self._block_sizes(
                len(points), len(atoms)
            )
            atom_values = []
            for atom_start in range(0, len(atoms), atom_block):
                atom_stop = min(len(atoms), atom_start + atom_block)
                point_contributions = []
                for point_start in range(0, len(points), point_block):
                    point_stop = min(len(points), point_start + point_block)
                    displacement = (
                        points[point_start:point_stop, None]
                        - centers[atoms[atom_start:atom_stop]][None]
                    )
                    radius = torch.linalg.vector_norm(displacement, dim=-1)
                    harmonics = real_spherical_harmonics(
                        angular, displacement
                    )
                    point_contributions.append(
                        torch.einsum(
                            "g,ga,gam->am",
                            weighted_points[point_start:point_stop],
                            _evaluate_channel(
                                self.model.channel(angular), radius
                            ),
                            harmonics,
                        )
                    )
                atom_values.append(torch.stack(point_contributions).sum(0))
            values = torch.cat(atom_values, dim=0)
            result[selection] = values[
                atom_lookup[layout.atom[selection]],
                layout.component[selection],
            ]
        return result

    def apply_transpose_cuda(
        self, weighted_points, layout, centers, points, boundary
    ):
        """Compiled transpose in the compressed atom/(l,m) basis."""

        del boundary
        if self.component_expansion_plan is not None:
            return self._component_apply_transpose_cuda(
                weighted_points, layout, centers, points
            )
        return self._apply_transpose_cuda_direct(
            weighted_points, layout, centers, points
        )

    def apply_metric(self, multipoles, layout, centers, boundary):
        del multipoles, layout, centers, boundary
        raise NotImplementedError(
            "source-center derivative extraction for the Gaussian "
            "multipole metric is not yet implemented"
        )

    def dense_fields(self, layout, centers, points, boundary):
        """Materialize one point field per compressed multipole channel."""

        del boundary
        fields = points.new_zeros(points.shape[0], layout.rank)
        for angular in range(len(self.model.channels)):
            selection = torch.nonzero(layout.angular == angular).flatten()
            if not selection.numel():
                continue
            atoms = torch.unique(layout.atom[selection], sorted=True)
            displacement = points[:, None] - centers[atoms][None, :, :]
            radius = torch.linalg.vector_norm(displacement, dim=-1)
            harmonics = real_spherical_harmonics(angular, displacement)
            radial = _evaluate_channel(self.model.channel(angular), radius)
            atom_lookup = torch.full(
                (len(centers),), -1, dtype=torch.long, device=centers.device
            )
            atom_lookup[atoms] = torch.arange(len(atoms), device=centers.device)
            fields[:, selection] = (
                radial[..., None] * harmonics
            )[:, atom_lookup[layout.atom[selection]], layout.component[selection]]
        return fields

    def dense_fields_and_gradients(self, layout, centers, points, boundary):
        del boundary
        fields = points.new_zeros(points.shape[0], layout.rank)
        gradients = points.new_zeros(points.shape[0], 3, layout.rank)
        for angular in range(len(self.model.channels)):
            selection = torch.nonzero(layout.angular == angular).flatten()
            if not selection.numel():
                continue
            atoms = torch.unique(layout.atom[selection], sorted=True)
            displacement = points[:, None] - centers[atoms][None]
            radius = torch.linalg.vector_norm(displacement, dim=-1)
            harmonics, harmonic_gradient = real_spherical_harmonics_with_gradient(
                angular, displacement
            )
            radial, radial_derivative = _evaluate_channel_with_derivative(
                self.model.channel(angular), radius
            )
            unit = displacement / radius.clamp_min(1.0e-30)[..., None]
            spatial = (
                radial_derivative[..., None, None]
                * harmonics[..., :, None]
                * unit[..., None, :]
                + radial[..., None, None] * harmonic_gradient
            )
            atom_lookup = torch.full(
                (len(centers),), -1, dtype=torch.long, device=centers.device
            )
            atom_lookup[atoms] = torch.arange(len(atoms), device=centers.device)
            local_atom = atom_lookup[layout.atom[selection]]
            component = layout.component[selection]
            fields[:, selection] = (radial[..., None] * harmonics)[
                :, local_atom, component
            ]
            gradients[:, :, selection] = spatial[
                :, local_atom, component, :
            ].transpose(1, 2)
        return fields, gradients

    def contracted_force(
        self,
        multipoles,
        weighted_points,
        layout,
        centers,
        points,
        point_atoms,
        boundary,
    ):
        del boundary
        force = centers.new_zeros(centers.shape)
        point_gradient = points.new_zeros(len(points), 3)
        for angular in range(len(self.model.channels)):
            selection = torch.nonzero(layout.angular == angular).flatten()
            if not selection.numel():
                continue
            atoms = torch.unique(layout.atom[selection], sorted=True)
            displacement = points[:, None] - centers[atoms][None]
            radius = torch.linalg.vector_norm(displacement, dim=-1)
            harmonics, harmonic_gradient = real_spherical_harmonics_with_gradient(
                angular, displacement
            )
            radial, radial_derivative = _evaluate_channel_with_derivative(
                self.model.channel(angular), radius
            )
            unit = displacement / radius.clamp_min(1.0e-30)[..., None]
            atom_lookup = torch.full(
                (len(centers),), -1, dtype=torch.long, device=centers.device
            )
            atom_lookup[atoms] = torch.arange(len(atoms), device=centers.device)
            channels = multipoles.new_zeros(len(atoms), 2 * angular + 1)
            channels[
                atom_lookup[layout.atom[selection]], layout.component[selection]
            ] = multipoles[selection]
            potential_gradient = (
                radial_derivative[..., None]
                * torch.einsum("gam,am->ga", harmonics, channels)[..., None]
                * unit
                + radial[..., None]
                * torch.einsum("gamx,am->gax", harmonic_gradient, channels)
            )
            source = torch.einsum(
                "g,gax->ax", weighted_points, potential_gradient
            )
            force.index_add_(0, atoms, source)
            force.index_add_(
                0,
                point_atoms,
                -weighted_points[:, None] * potential_gradient.sum(dim=1),
            )
        return force

    def _contracted_force_cuda_direct(
        self,
        multipoles,
        weighted_points,
        layout,
        centers,
        points,
        point_atoms,
    ):
        from model.nao.eval_cuda import auxiliary_local_force_group_cuda

        force = centers.new_zeros(centers.shape)
        point_gradient = points.new_zeros(len(points), 3)
        for angular, channel in enumerate(self.model.channels):
            selection = torch.nonzero(layout.angular == angular).flatten()
            if not selection.numel():
                continue
            atoms = torch.unique(layout.atom[selection], sorted=True)
            atom_lookup = torch.full(
                (len(centers),), -1, dtype=torch.long, device=centers.device
            )
            atom_lookup[atoms] = torch.arange(len(atoms), device=centers.device)
            channels = multipoles.new_zeros(len(atoms), 2 * angular + 1)
            channels[
                atom_lookup[layout.atom[selection]], layout.component[selection]
            ] = multipoles[selection]
            proxy = SimpleNamespace(
                angular=angular,
                atoms=atoms,
                auxiliary_starts=(
                    torch.arange(len(atoms), device=centers.device)
                    * (2 * angular + 1)
                ),
                radial_channels=1,
                angular_channels=2 * angular + 1,
                spacing=channel.spacing,
                cutoff=channel.cutoff,
                coefficients=channel.potential_coefficients[:, None, :],
            )
            force += auxiliary_local_force_group_cuda(
                proxy,
                channels.reshape(-1),
                weighted_points,
                points,
                centers,
                point_atoms,
                exterior_angular=angular,
                point_gradient_buffer=point_gradient,
                include_point_force=False,
            )
        force.index_add_(0, point_atoms, point_gradient)
        return force

    def _component_contracted_force_cuda(
        self,
        multipoles,
        weighted_points,
        layout,
        centers,
        points,
        point_atoms,
        boundary,
    ):
        """Differentiate the same component expansion used by Q/QT.

        Same-component Gaussian fields use the qualified compiled force.
        Each remote local expansion is differentiated in an independent small
        graph, so the live state is one component basis plus O(component)
        samples rather than the global point-by-source derivative tensor.
        """

        plan = self.component_expansion_plan
        if (
            plan is None
            or plan.point_count != len(points)
            or len(plan.point_indices) == 1
        ):
            return self._contracted_force_cuda_direct(
                multipoles,
                weighted_points,
                layout,
                centers,
                points,
                point_atoms,
            )
        force = centers.new_zeros(centers.shape)
        fixed_centers = centers.detach()
        fixed_points = points.detach()
        fixed_multipoles = multipoles.detach()
        fixed_weight = weighted_points.detach()
        for rows, atoms, far, radius in zip(
            plan.point_indices,
            plan.atom_indices,
            plan.far_indices,
            plan.radii,
            strict=True,
        ):
            sub_layout = _select_far_layout(layout, far)
            local_points = fixed_points.index_select(0, rows)
            local_parent = point_atoms.index_select(0, rows)
            local_weight = fixed_weight.index_select(0, rows)
            force.add_(
                self._contracted_force_cuda_direct(
                    fixed_multipoles.index_select(0, far),
                    local_weight,
                    sub_layout,
                    fixed_centers,
                    local_points,
                    local_parent,
                )
            )

            with torch.enable_grad():
                live_centers = fixed_centers.detach().requires_grad_(True)
                origin = live_centers.index_select(0, atoms).mean(0)
                local_offsets = (
                    local_points - fixed_centers.index_select(0, local_parent)
                )
                live_points = live_centers.index_select(
                    0, local_parent
                ) + local_offsets
                samples = origin + radius * plan.directions
                remote_samples = self.apply(
                    fixed_multipoles,
                    layout,
                    live_centers,
                    samples,
                    boundary,
                ) - self.apply(
                    fixed_multipoles.index_select(0, far),
                    sub_layout,
                    live_centers,
                    samples,
                    boundary,
                )
                coefficients = plan.sample_inverse @ remote_samples
                basis = _regular_solid_basis(
                    (live_points - origin) / radius, plan.order
                )
                scalar = torch.dot(
                    local_weight, basis @ coefficients
                )
                (gradient,) = torch.autograd.grad(scalar, live_centers)
            force.sub_(gradient)
            del basis, coefficients, gradient, live_centers, live_points
        return force

    def contracted_force_cuda(
        self, multipoles, weighted_points, layout, centers, points,
        point_atoms, boundary
    ):
        if self.component_expansion_plan is not None:
            return self._component_contracted_force_cuda(
                multipoles,
                weighted_points,
                layout,
                centers,
                points,
                point_atoms,
                boundary,
            )
        return self._contracted_force_cuda_direct(
            multipoles,
            weighted_points,
            layout,
            centers,
            points,
            point_atoms,
        )

    def contracted_source_point_cuda(
        self, multipoles, weighted_points, layout, centers, points, boundary
    ):
        """Return source force and per-point force before owner reduction."""

        del boundary
        from model.nao.eval_cuda import auxiliary_local_force_group_cuda

        force = centers.new_zeros(centers.shape)
        point_force = points.new_zeros(len(points), 3)
        dummy = torch.zeros(len(points), dtype=torch.long, device=points.device)
        for angular, channel in enumerate(self.model.channels):
            selection = torch.nonzero(layout.angular == angular).flatten()
            if not selection.numel():
                continue
            atoms = torch.unique(layout.atom[selection], sorted=True)
            atom_lookup = torch.full(
                (len(centers),), -1, dtype=torch.long, device=centers.device
            )
            atom_lookup[atoms] = torch.arange(len(atoms), device=centers.device)
            channels = multipoles.new_zeros(len(atoms), 2 * angular + 1)
            channels[
                atom_lookup[layout.atom[selection]], layout.component[selection]
            ] = multipoles[selection]
            proxy = SimpleNamespace(
                angular=angular,
                atoms=atoms,
                auxiliary_starts=(
                    torch.arange(len(atoms), device=centers.device)
                    * (2 * angular + 1)
                ),
                radial_channels=1,
                angular_channels=2 * angular + 1,
                spacing=channel.spacing,
                cutoff=channel.cutoff,
                coefficients=channel.potential_coefficients[:, None, :],
            )
            force += auxiliary_local_force_group_cuda(
                proxy,
                channels.reshape(-1),
                weighted_points,
                points,
                centers,
                dummy,
                exterior_angular=angular,
                point_gradient_buffer=point_force,
                include_point_force=False,
            )
        return force, point_force


def _interpolate_with_derivative(coefficients, radius, spacing):
    scaled = radius / spacing
    interval = torch.floor(scaled).long().clamp(0, coefficients.shape[0] - 1)
    coordinate = (scaled - interval).clamp(0.0, 1.0)
    a0, a1, a2, a3 = coefficients[interval].unbind(-1)
    t = coordinate[..., None]
    value = a0 + t * (a1 + t * (a2 + t * a3))
    derivative = (a1 + t * (2.0 * a2 + t * 3.0 * a3)) / spacing
    return value, derivative


def _evaluate_channel_with_derivative(channel, radius):
    value, derivative = _interpolate_with_derivative(
        channel.potential_coefficients[:, None], radius, channel.spacing
    )
    value = value[..., 0]
    derivative = derivative[..., 0]
    outside = radius >= channel.cutoff
    safe = radius.clamp_min(1.0e-30)
    exterior = safe.pow(-(channel.angular + 1))
    exterior_derivative = -(channel.angular + 1) * safe.pow(
        -(channel.angular + 2)
    )
    return (
        torch.where(outside, exterior, value),
        torch.where(outside, exterior_derivative, derivative),
    )


def compile_gaussian_compensation(
    *,
    sigma: float,
    maximum_angular: int = 4,
    spacing: float = 0.002,
    cutoff_sigma: float = 8.0,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> GaussianCompensationModel:
    """Compile normalized derivative-Gaussian charge and potential channels."""

    if sigma <= 0.0:
        raise ValueError("compensation sigma must be positive")
    cutoff = cutoff_sigma * sigma
    intervals = int(math.ceil(cutoff / spacing))
    radius = torch.arange(intervals + 1, dtype=dtype, device=device) * spacing
    gaussian = (2.0 * math.pi * sigma**2) ** -1.5 * torch.exp(-0.5 * radius.square() / sigma**2)
    channels = []
    for angular in range(maximum_angular + 1):
        double_factorial = math.prod(range(1, 2 * angular, 2))
        radial = radius.pow(angular) * gaussian / (double_factorial * sigma ** (2 * angular))
        compiled = compile_compact_multipole_shell(
            atom=0,
            angular=angular,
            radial_density=radial,
            spacing=spacing,
            auxiliary_start=0,
        )
        normalization = compiled.moments[0]
        radial = radial / normalization
        compiled = compile_compact_multipole_shell(
            atom=0,
            angular=angular,
            radial_density=radial,
            spacing=spacing,
            auxiliary_start=0,
        )
        potential = _interpolate(
            compiled.total_coefficients,
            radius,
            compiled.spacing,
        )[:, 0]
        self_metric = torch.trapezoid(radial * potential * radius.square(), radius)
        channels.append(
            GaussianCompensationChannel(
                angular=angular,
                spacing=compiled.spacing,
                cutoff=compiled.cutoff,
                potential_coefficients=compiled.total_coefficients[:, 0],
                density_coefficients=compiled.density_coefficients[:, 0],
                self_metric=self_metric,
            )
        )
    family = f"gaussian-multipole:sigma={sigma:.12g}"
    return GaussianCompensationModel(
        sigma=float(sigma),
        channels=tuple(channels),
        family=family,
    )


def _evaluate_channel(
    channel: GaussianCompensationChannel,
    radius: torch.Tensor,
) -> torch.Tensor:
    values = _interpolate(
        channel.potential_coefficients[:, None],
        radius,
        channel.spacing,
    )[..., 0]
    exterior = radius.clamp_min(1e-30).pow(-(channel.angular + 1))
    return torch.where(radius < channel.cutoff, values, exterior)


def compile_gaussian_local_correction(
    basis: CompactMultipoleBasis,
    execution_plan: MultipoleExecutionPlan,
    model: GaussianCompensationModel,
    *,
    discretization_id: str | None = None,
) -> GaussianLocalCorrection:
    """Compile exact auxiliary potential minus continuous compensation."""

    groups = []
    for group in execution_plan.groups:
        channel = model.channel(group.angular)
        spacing = min(group.spacing, channel.spacing)
        cutoff = max(group.cutoff, channel.cutoff)
        intervals = int(math.ceil(cutoff / spacing))
        radius = (
            torch.arange(
                intervals + 1,
                dtype=group.moments.dtype,
                device=group.moments.device,
            )
            * spacing
        )
        auxiliary_inside = _interpolate(group.total_coefficients, radius, group.spacing)
        auxiliary_exterior = (
            radius.clamp_min(1e-30).pow(-(group.angular + 1))[:, None] * group.moments
        )
        auxiliary = torch.where(
            (radius < group.cutoff)[:, None],
            auxiliary_inside,
            auxiliary_exterior,
        )
        compensation = _evaluate_channel(channel, radius)[:, None] * group.moments
        correction = auxiliary - compensation
        correction[-1] = 0.0
        derivative = torch.gradient(correction, spacing=spacing, dim=0)[0]
        groups.append(
            GaussianCorrectionGroup(
                angular=group.angular,
                atoms=group.atoms,
                auxiliary_starts=group.auxiliary_starts,
                radial_channels=group.radial_channels,
                angular_channels=group.angular_channels,
                spacing=spacing,
                cutoff=float(radius[-1]),
                coefficients=_cubic_hermite(correction, derivative, spacing),
            )
        )
    return GaussianLocalCorrection(
        groups=tuple(groups),
        naux=basis.naux,
        compensation_family=model.family,
        discretization_id=discretization_id,
    )


def _correction_geometry(group, points, centers):
    # Reuse the same implementation and spherical convention as the compact
    # auxiliary execution plan.
    proxy = type(
        "_GroupProxy",
        (),
        {"atoms": group.atoms, "angular": group.angular},
    )
    return _group_geometry(proxy, points, centers)


def _correction_indices(group):
    proxy = type(
        "_GroupProxy",
        (),
        {
            "auxiliary_starts": group.auxiliary_starts,
            "radial_channels": group.radial_channels,
            "angular_channels": group.angular_channels,
        },
    )
    return _group_auxiliary_indices(proxy)
