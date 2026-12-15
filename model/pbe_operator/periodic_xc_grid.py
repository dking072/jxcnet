"""Periodic atom-centred revPBE quadrature driven by a learned grid controller."""

from __future__ import annotations

from dataclasses import dataclass, replace
import itertools
import math
import os
import time

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from model.nao.compact import (
    CompactAOBlocks,
    build_compact_shell_plan,
    build_shell_invariant_compact_plan,
    compile_compact_gaussian_batch_plan,
    compact_shell_group_metadata,
    derive_shell_cutoffs,
    eval_compact_gaussian_batch_blocks,
    eval_compact_gaussian_batch_dense,
)
from model.nao.grid_batches import (
    PaddedLocalGridBatches,
    _gather_local_density,
    _remap_padded_grid_points,
    apply_local_potential_padded,
    assemble_local_potential_padded,
    compile_padded_local_grid_topology,
    compile_padded_support_collocation_topology,
    compact_blocks_to_coo,
    contract_density_first_jet_groups_padded,
    materialize_direct_gaussian_support_collocation,
    materialize_padded_local_grid_batches,
    materialize_padded_support_collocation,
    strip_padded_local_grid_payload,
)
from model.nao.eval_cuda import (
    periodic_becke_values_and_weights_cuda,
    periodic_becke_vjp_cuda,
)
from model.nao.periodic_grid_poisson import (
    PeriodicCompactAODensityMap,
    _padded_periodic_plan_from_coo,
    _spatial_order,
    periodic_image_translations,
)
from model.xc.pbe_torch import (
    revpbe_energy_density,
    revpbe_energy_density_and_first_derivatives,
)
from model.pbe_operator.adaptive_quadrature_v3 import PreparedGridBatch
from model.pbe_operator.periodic_smooth_becke import (
    POLICY as SMOOTH_BECKE_POLICY,
    DEFAULT_INNER_BOHR, DEFAULT_OUTER_BOHR, DEFAULT_SKIN_BOHR,
    smooth_periodic_becke, validate_radii,
)

__all__ = [
    "PeriodicBeckeDiagnostics",
    "PeriodicAtomicXCGridFunctional",
    "PeriodicUniformXCFunctional",
    "periodic_becke_parent_weights",
    "periodic_becke_parent_weights_batch",
]


def _grid_slot_alignment_order(
    point_index: torch.Tensor,
    reference_directions: torch.Tensor,
    current_directions: torch.Tensor,
    *,
    minimum_cosine: float = 0.9,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Match current atom-centred spokes to persistent physical point slots.

    The accepted l=1/l=2 frame is defined only modulo the proper octahedral
    symmetry of the Lebedev rule.  A change of representative can therefore
    permute all direction labels while leaving the physical quadrature exactly
    unchanged.  Persistent AO topology is indexed by points, so comparing the
    two labelings directly spuriously looks like a many-bohr grid motion.

    Return an order such that ``current.index_select(0, order)`` uses the
    reference point slots.  The matching is detached integer topology.  It is
    restricted to a bijection within each atom and carries every radial shell
    of a spoke together; consequently coordinates and weights can be permuted
    by the same order without changing the quadrature or its derivatives.
    """

    point_index = torch.as_tensor(
        point_index, dtype=torch.long, device=current_directions.device
    )
    reference_directions = reference_directions.detach()
    current_directions = current_directions.detach()
    if point_index.ndim != 3:
        raise ValueError("structured point index must have [atom,direction,shell]")
    if reference_directions.shape != current_directions.shape:
        return None, current_directions.new_tensor(-1.0)
    if reference_directions.ndim != 2 or reference_directions.shape[-1] != 3:
        raise ValueError("point directions must have shape [point,3]")
    first_shell = point_index[..., 0]
    # The production Lebedev templates have one common direction count.  Keep
    # an explicit rejection instead of silently manufacturing a non-bijective
    # map if a future heterogeneous angular template pads invalid directions.
    if bool(torch.any(first_shell < 0)):
        return None, current_directions.new_tensor(-1.0)
    reference = reference_directions.index_select(0, first_shell.reshape(-1)).reshape(
        *first_shell.shape, 3
    )
    current = current_directions.index_select(0, first_shell.reshape(-1)).reshape(
        *first_shell.shape, 3
    )
    reference = reference / torch.linalg.vector_norm(
        reference, dim=-1, keepdim=True
    ).clamp_min(1.0e-30)
    current = current / torch.linalg.vector_norm(
        current, dim=-1, keepdim=True
    ).clamp_min(1.0e-30)
    similarity = torch.einsum("adi,aei->ade", reference, current)
    score, current_for_reference = similarity.max(dim=-1)
    expected = torch.arange(
        point_index.shape[1], device=point_index.device, dtype=torch.long
    )
    bijective = torch.all(
        current_for_reference.sort(dim=-1).values == expected[None]
    )
    minimum = score.min()
    if not bool(bijective) or float(minimum) < float(minimum_cosine):
        return None, minimum

    source = point_index.gather(
        1,
        current_for_reference[..., None].expand_as(point_index),
    )
    valid = point_index >= 0
    if not bool(torch.equal(valid, source >= 0)):
        return None, minimum
    order = torch.arange(
        current_directions.shape[0],
        dtype=torch.long,
        device=current_directions.device,
    )
    order[point_index[valid]] = source[valid]
    if not torch.equal(order.sort().values, torch.arange(len(order), device=order.device)):
        return None, minimum
    return order, minimum


@dataclass(frozen=True)
class PeriodicBeckeDiagnostics:
    candidate_count: int
    image_offset_count: int
    minimum_weight: torch.Tensor
    maximum_weight: torch.Tensor
    mean_weight: torch.Tensor


def _concatenate_compact_ao_blocks(
    blocks: tuple[CompactAOBlocks, ...],
) -> CompactAOBlocks:
    """Concatenate image blocks without changing canonical payload order."""

    if not blocks:
        raise ValueError("at least one compact AO block is required")
    group_count = len(blocks[0].values)
    if any(len(value.values) != group_count for value in blocks):
        raise ValueError("compact AO image blocks have inconsistent groups")
    return CompactAOBlocks(
        values=tuple(
            torch.cat([value.values[group] for value in blocks])
            for group in range(group_count)
        ),
        gradients=tuple(
            torch.cat([value.gradients[group] for value in blocks])
            for group in range(group_count)
        ),
        pair_points=tuple(
            torch.cat([value.pair_points[group] for value in blocks])
            for group in range(group_count)
        ),
        pair_shells=tuple(
            torch.cat([value.pair_shells[group] for value in blocks])
            for group in range(group_count)
        ),
    )


def _gaussian_batch_topology_blocks(
    batch_plan,
    *,
    dtype: torch.dtype,
) -> CompactAOBlocks:
    """Shape-valid zero payload carrying only Gaussian shell topology.

    Direct support collocation needs the point/shell incidence to compile its
    padded destinations, but it does not need parent-AO values.  Constructing
    this descriptor from the already compiled Gaussian batch plan avoids one
    otherwise wasted parent-AO evaluation whenever an MD skin is rebuilt.
    """

    values = []
    gradients = []
    points = []
    shells = []
    for group in batch_plan.groups:
        pair_count = int(group.point.numel())
        contraction_count = int(group.coefficients.shape[-1])
        spherical_count = int(group.transform.shape[-1])
        shape = (pair_count, contraction_count, spherical_count)
        values.append(
            torch.zeros(shape, dtype=dtype, device=group.point.device)
        )
        gradients.append(
            torch.zeros(
                pair_count,
                3,
                contraction_count,
                spherical_count,
                dtype=dtype,
                device=group.point.device,
            )
        )
        points.append(group.point)
        shells.append(group.global_shell)
    return CompactAOBlocks(
        values=tuple(values),
        gradients=tuple(gradients),
        pair_points=tuple(points),
        pair_shells=tuple(shells),
    )


def _density_first_jet_from_padded_plan(
    density: torch.Tensor,
    plan: PaddedLocalGridBatches,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Contract a possibly width-bucketed local AO plan exactly.

    Multi-bucket plans deliberately keep only shape metadata in their root
    floating payload.  Every numerical consumer must therefore traverse the
    live leaves rather than assuming that ``plan.values`` owns AO data.
    """

    rho = density.new_empty(plan.point_count)
    gradient = density.new_empty(plan.point_count, 3)
    density_plans = plan.density_buckets or (plan,)
    for density_plan in density_plans:
        local_density = _gather_local_density(
            density,
            density_plan.ao_indices,
            density_plan.ao_mask,
        )
        pair_mask = (
            density_plan.ao_mask[:, :, None]
            & density_plan.ao_mask[:, None, :]
        )
        local_density = local_density * pair_mask
        projected = torch.bmm(
            density_plan.values.to(local_density), local_density
        )
        rho_rows = (projected * density_plan.values.to(projected)).sum(-1)
        gradient_rows = 2.0 * torch.einsum(
            "bpa,bpxa->bpx",
            projected,
            density_plan.gradients.to(projected),
        )
        flat = density_plan.valid_flat_indices
        valid = density_plan.valid_points
        assert flat is not None and valid is not None
        rho = rho.index_copy(
            0, valid, rho_rows.reshape(-1).index_select(0, flat)
        )
        gradient = gradient.index_copy(
            0,
            valid,
            gradient_rows.reshape(-1, 3).index_select(0, flat),
        )
    return rho, gradient


def _native_periodic_vjp_image_plans(
    basis,
    local_plan: PaddedLocalGridBatches,
    shell_plans,
    translations,
) -> tuple[tuple[torch.Tensor, PaddedLocalGridBatches], ...]:
    """Build exact image/shell masks for the procedural periodic AO VJP.

    The forward Gamma AO is a sum over lattice images.  Its cotangent is
    shared by every image, but evaluating every shell in every image would
    restore dense image work.  These masks retain precisely the shell/batch
    incidence already selected by the compact forward planner.  Only shell
    *starts* are marked because the native VJP consumes each complete
    contracted spherical shell from that start.
    """

    if len(shell_plans) != len(translations):
        raise ValueError("periodic shell plans and translations disagree")
    if local_plan.density_buckets:
        raise ValueError("native image masks require one spatial root plan")

    batch_count, _point_width = local_plan.points.shape
    point_batch = torch.empty(
        local_plan.point_count,
        dtype=torch.long,
        device=local_plan.points.device,
    )
    batch_ids = torch.arange(
        batch_count, device=local_plan.points.device
    )[:, None].expand_as(local_plan.points)
    point_batch[local_plan.points[local_plan.point_mask]] = batch_ids[
        local_plan.point_mask
    ]

    ao_column = torch.full(
        (batch_count, int(basis.nao)),
        -1,
        dtype=torch.long,
        device=local_plan.ao_indices.device,
    )
    columns = torch.arange(
        local_plan.ao_indices.shape[1], device=local_plan.ao_indices.device
    )[None].expand_as(local_plan.ao_indices)
    ao_batches = torch.arange(
        batch_count, device=local_plan.ao_indices.device
    )[:, None].expand_as(local_plan.ao_indices)
    ao_column[
        ao_batches[local_plan.ao_mask],
        local_plan.ao_indices[local_plan.ao_mask],
    ] = columns[local_plan.ao_mask]

    starts = []
    cursor = 0
    for shell in basis.shells:
        starts.append(cursor)
        cursor += int(shell.coeffs.shape[1]) * int(
            shell.cart_to_spherical.shape[1]
        )
    shell_starts = torch.as_tensor(
        starts, dtype=torch.long, device=local_plan.ao_indices.device
    )

    output = []
    for translation, shell_plan in zip(translations, shell_plans, strict=True):
        image_mask = torch.zeros_like(local_plan.ao_mask)
        pair_batches = []
        pair_starts = []
        for indices, local_shell, point in zip(
            shell_plan.group_shell_indices,
            shell_plan.group_pair_shell,
            shell_plan.group_pair_point,
            strict=True,
        ):
            if not point.numel():
                continue
            global_shell = indices[local_shell]
            pair_batches.append(point_batch[point])
            pair_starts.append(shell_starts[global_shell])
        if not pair_batches:
            continue
        pair_batches = torch.cat(pair_batches)
        pair_starts = torch.cat(pair_starts)
        pair_columns = ao_column[pair_batches, pair_starts]
        if bool(torch.any(pair_columns < 0)):
            raise RuntimeError("periodic VJP topology omitted an active shell")
        image_mask[pair_batches, pair_columns] = True
        output.append(
            (
                translation,
                replace(
                    local_plan,
                    ao_mask=image_mask,
                    density_buckets=(),
                ),
            )
        )
    return tuple(output)


def _periodic_becke_tile(
    points: torch.Tensor,
    centers: torch.Tensor,
    parent: torch.Tensor,
    cell: torch.Tensor,
    a_matrix: torch.Tensor,
    *,
    candidate_count: int,
    candidate_block: int,
    image_offsets: torch.Tensor,
) -> torch.Tensor:
    """Parent-primary-cell Becke weights with local periodic competitors.

    Candidate zero is always the primary parent center.  Other candidates are
    the nearest periodic images around each primary-cell atom.  The integer
    image selection is a detached neighbor topology; all continuous Becke
    algebra and the selected image coordinates remain differentiable.
    """

    selected_centers, selected_atoms = _periodic_becke_selected_images(
        points,
        centers,
        parent,
        cell,
        candidate_count=candidate_count,
        image_offsets=image_offsets,
    )
    primary_centers = centers.index_select(0, parent)
    primary_atoms = parent
    local_centers = torch.cat((primary_centers[:, None, :], selected_centers), dim=1)
    local_atoms = torch.cat((primary_atoms[:, None], selected_atoms), dim=1)

    point_distance = torch.linalg.vector_norm(
        points[:, None, :] - local_centers, dim=-1
    )
    # Form the normalized Becke cell products in blocks of candidate rows.
    # The former implementation materialized [point,K,K,3] and several
    # [point,K,K] intermediates.  That is harmless for molecular K but makes
    # the exact mixed-force graph dominate memory for periodic K=64.  Each
    # row product is independent, so blocking this axis is algebraically
    # identical and leaves only [point,block,K] temporaries live.
    local_count = local_centers.shape[1]
    column = torch.arange(local_count, device=points.device)[None, None, :]
    log_parts = []
    for candidate_start in range(0, local_count, candidate_block):
        candidate_stop = min(local_count, candidate_start + candidate_block)
        row_index = torch.arange(
            candidate_start,
            candidate_stop,
            device=points.device,
        )[None, :, None]
        diagonal = row_index == column
        pair_vector = (
            local_centers[:, candidate_start:candidate_stop, None, :]
            - local_centers[:, None, :, :]
        )
        # A self-pair has Becke factor one and is removed below.  Mask it
        # before vector_norm as well: differentiating ||0|| twice has an
        # undefined generic-autograd rule even though the result is later
        # discarded by torch.where.
        diagonal_axis = torch.zeros_like(pair_vector)
        diagonal_axis[..., 0] = 1.0
        safe_pair_vector = torch.where(
            diagonal[..., None], diagonal_axis, pair_vector
        )
        pair_distance = torch.linalg.vector_norm(
            safe_pair_vector, dim=-1
        ).clamp_min(
            1.0e-30
        )
        mu = (
            point_distance[:, candidate_start:candidate_stop, None]
            - point_distance[:, None, :]
        ) / pair_distance
        local_a = a_matrix[
            local_atoms[:, candidate_start:candidate_stop, None],
            local_atoms[:, None, :],
        ]
        smooth = mu + local_a * (1.0 - mu.square())
        for _ in range(3):
            smooth = 0.5 * smooth * (3.0 - smooth.square())
        factor = torch.where(
            diagonal, torch.ones_like(smooth), 0.5 * (1.0 - smooth)
        )
        log_parts.append(torch.log(factor.clamp_min(1.0e-30)).sum(dim=-1))
    # This is exactly the normalized Becke product for the selected local
    # image domain, evaluated in log space to avoid W16 underflow.
    log_cell = torch.cat(log_parts, dim=-1)
    return torch.softmax(log_cell, dim=-1)[:, 0]


def _periodic_becke_offsets(
    reference: torch.Tensor, image_extent: int
) -> torch.Tensor:
    return torch.tensor(
        list(
            itertools.product(
                range(-image_extent, image_extent + 1), repeat=3
            )
        ),
        dtype=reference.dtype,
        device=reference.device,
    )


def _periodic_becke_selected_images(
    points: torch.Tensor,
    centers: torch.Tensor,
    parent: torch.Tensor,
    cell: torch.Tensor,
    *,
    candidate_count: int,
    image_offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the exact nearest-image topology with bounded workspace.

    Candidate selection is detached topology. Stream primary-cell atoms and
    retain only the running nearest K image records instead of constructing a
    point-by-all-atoms-by-images tensor. Continuous image coordinates are
    reconstructed from live centers and cell afterwards, preserving their
    ordinary geometry derivatives.

    ``NAO_BECKE_TOPOLOGY_ATOM_BLOCK`` controls only temporary workspace. The
    candidate set and Becke arithmetic do not depend on it.
    """

    best_atoms, best_shifts = _periodic_becke_selected_topology(
        points,
        centers,
        parent,
        cell,
        candidate_count=candidate_count,
        image_offsets=image_offsets,
    )
    selected_centers = centers[best_atoms] + torch.einsum(
        "qki,ij->qkj", best_shifts, cell
    )
    return selected_centers, best_atoms


def _periodic_becke_selected_topology(
    points: torch.Tensor,
    centers: torch.Tensor,
    parent: torch.Tensor,
    cell: torch.Tensor,
    *,
    candidate_count: int,
    image_offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return detached nearest-image atom labels and integer shifts.

    Keeping topology separate from the reconstructed live centres permits an
    MD trajectory to retain a small nearest-neighbour superset inside a skin.
    The continuous Becke value and its force still use the current centres;
    only the already-discrete top-k search is cached.
    """

    atom_count = int(len(centers))
    available = atom_count * int(image_offsets.shape[0])
    selected_count = min(int(candidate_count), available)
    if selected_count < 1:
        raise ValueError("periodic Becke candidate set cannot be empty")
    atom_block = int(os.environ.get("NAO_BECKE_TOPOLOGY_ATOM_BLOCK", "8"))
    if atom_block < 1:
        raise ValueError("NAO_BECKE_TOPOLOGY_ATOM_BLOCK must be positive")

    work_points = points.detach()
    work_centers = centers.detach()
    work_cell = cell.detach()
    work_offsets = image_offsets.detach()
    work_parent = parent.detach()
    inverse_cell = torch.linalg.inv(work_cell)
    point_count = int(len(points))
    best_distance = torch.full(
        (point_count, selected_count),
        float("inf"),
        dtype=points.dtype,
        device=points.device,
    )
    best_atoms = torch.zeros(
        (point_count, selected_count), dtype=torch.long, device=points.device
    )
    best_shifts = torch.zeros(
        (point_count, selected_count, 3),
        dtype=points.dtype,
        device=points.device,
    )
    rows = torch.arange(point_count, device=points.device)[:, None]

    for atom_start in range(0, atom_count, atom_block):
        atom_stop = min(atom_count, atom_start + atom_block)
        block_centers = work_centers[atom_start:atom_stop]
        fractional = torch.einsum(
            "qai,ij->qaj",
            work_points[:, None, :] - block_centers[None, :, :],
            inverse_cell,
        )
        nearest = torch.round(fractional)
        shifts = nearest[:, :, None, :] + work_offsets[None, None, :, :]
        image_centers = block_centers[None, :, None, :] + torch.einsum(
            "qaoi,ij->qaoj", shifts, work_cell
        )
        distance = (work_points[:, None, None, :] - image_centers).square().sum(-1)
        block_atoms = torch.arange(
            atom_start, atom_stop, device=points.device, dtype=torch.long
        )[None, :, None].expand(point_count, -1, work_offsets.shape[0])
        is_zero_shift = shifts.abs().amax(dim=-1) < 0.5
        is_primary = block_atoms == work_parent[:, None, None]
        distance = torch.where(
            is_primary & is_zero_shift,
            torch.full_like(distance, float("inf")),
            distance,
        )

        block_distance = distance.flatten(1)
        block_atoms = block_atoms.flatten(1)
        block_shifts = shifts.flatten(1, 2)
        merged_distance = torch.cat((best_distance, block_distance), dim=1)
        merged_atoms = torch.cat((best_atoms, block_atoms), dim=1)
        merged_shifts = torch.cat((best_shifts, block_shifts), dim=1)
        selected = torch.topk(
            merged_distance,
            selected_count,
            dim=1,
            largest=False,
            sorted=True,
        ).indices
        best_distance = merged_distance[rows, selected]
        best_atoms = merged_atoms[rows, selected]
        best_shifts = merged_shifts[rows, selected]

    return best_atoms, best_shifts


def _periodic_becke_local_candidates(
    points: torch.Tensor,
    centers: torch.Tensor,
    parent: torch.Tensor,
    cell: torch.Tensor,
    *,
    candidate_count: int,
    point_tile: int,
    image_offsets: torch.Tensor,
    candidate_topology: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select the same detached periodic image topology as the authority."""

    if candidate_topology is not None:
        selected_atoms, selected_shifts = candidate_topology
        if selected_atoms.shape != (len(points), int(candidate_count)):
            raise ValueError("cached Becke atom topology has the wrong shape")
        if selected_shifts.shape != (*selected_atoms.shape, 3):
            raise ValueError("cached Becke image topology has the wrong shape")
        selected_centers = centers[selected_atoms] + torch.einsum(
            "qki,ij->qkj", selected_shifts.to(cell), cell
        )
        return (
            torch.cat(
                (centers.index_select(0, parent)[:, None], selected_centers),
                dim=1,
            ),
            torch.cat((parent[:, None], selected_atoms), dim=1),
        )

    center_parts = []
    atom_parts = []
    for start in range(0, len(points), int(point_tile)):
        stop = min(len(points), start + int(point_tile))
        local_points = points[start:stop]
        local_parent = parent[start:stop]
        selected_centers, selected_atoms = _periodic_becke_selected_images(
            local_points,
            centers,
            local_parent,
            cell,
            candidate_count=candidate_count,
            image_offsets=image_offsets,
        )
        center_parts.append(
            torch.cat(
                (centers.index_select(0, local_parent)[:, None], selected_centers),
                dim=1,
            )
        )
        atom_parts.append(
            torch.cat((local_parent[:, None], selected_atoms), dim=1)
        )
    return torch.cat(center_parts), torch.cat(atom_parts)


class _PeriodicBeckeFirstOrder(torch.autograd.Function):
    """Native value/first reverse used by conservative inference only."""

    @staticmethod
    def forward(ctx, points, centers, local_centers, local_atoms, a_matrix):
        requested_dtype = os.environ.get("NAO_BECKE_NATIVE_DTYPE", "fp64")
        if requested_dtype not in {"fp64", "fp32"}:
            raise ValueError("NAO_BECKE_NATIVE_DTYPE must be fp64 or fp32")
        use_fp32 = requested_dtype == "fp32" and points.device.type == "cuda"
        work_dtype = torch.float32 if use_fp32 else points.dtype
        work_points = points.to(dtype=work_dtype)
        work_local_centers = local_centers.to(dtype=work_dtype)
        work_a_matrix = a_matrix.to(dtype=work_dtype)
        values, normalized = periodic_becke_values_and_weights_cuda(
            work_points, work_local_centers, local_atoms, work_a_matrix
        )
        ctx.save_for_backward(
            work_points,
            centers,
            work_local_centers,
            local_atoms,
            work_a_matrix,
            normalized,
        )
        ctx.point_dtype = points.dtype
        return values.to(dtype=points.dtype)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, output_bar):
        (
            points,
            centers,
            local_centers,
            local_atoms,
            a_matrix,
            normalized,
        ) = ctx.saved_tensors
        point_bar, local_center_bar = periodic_becke_vjp_cuda(
            points,
            local_centers,
            local_atoms,
            a_matrix,
            output_bar.to(dtype=points.dtype),
            normalized,
        )
        # Every selected periodic image is an affine copy of one primary-cell
        # centre, ``r_image = r_atom + detached_shift @ cell``.  Sending the
        # large [point,candidate,3] cotangent through the generic gather/top-k
        # graph created dozens of index_put kernels.  Its exact fixed-cell
        # transpose is one segmented sum over the already-saved atom labels.
        center_bar = torch.zeros_like(centers)
        center_bar.index_add_(
            0,
            local_atoms.reshape(-1),
            local_center_bar.to(dtype=centers.dtype).reshape(-1, 3),
        )
        return (
            point_bar.to(dtype=ctx.point_dtype),
            center_bar,
            None,
            None,
            None,
        )


class _PeriodicBeckeVJP(torch.autograd.Function):
    """Small-state VJP whose backward is the exact blocked mixed reverse."""

    @staticmethod
    def forward(
        ctx,
        points,
        centers,
        parent,
        cell,
        a_matrix,
        output_bar,
        candidate_count,
        candidate_block,
        point_tile,
        image_extent,
    ):
        ctx.save_for_backward(points, centers, parent, cell, a_matrix, output_bar)
        ctx.controls = (
            int(candidate_count),
            int(candidate_block),
            int(point_tile),
            int(image_extent),
        )
        offsets = _periodic_becke_offsets(points, int(image_extent))
        point_bar = torch.zeros_like(points)
        center_bar = torch.zeros_like(centers)
        # This forward is invoked from another custom backward and therefore
        # explicitly enables the local first-order authority.  No inner tape
        # escapes this loop.
        with torch.enable_grad():
            for start in range(0, len(points), int(point_tile)):
                stop = min(len(points), start + int(point_tile))
                local_points = points[start:stop].detach().requires_grad_(True)
                local_centers = centers.detach().requires_grad_(True)
                value = _periodic_becke_tile(
                    local_points,
                    local_centers,
                    parent[start:stop],
                    cell.detach(),
                    a_matrix.detach(),
                    candidate_count=int(candidate_count),
                    candidate_block=int(candidate_block),
                    image_offsets=offsets,
                )
                local_point_bar, local_center_bar = torch.autograd.grad(
                    torch.dot(value, output_bar[start:stop].detach()),
                    (local_points, local_centers),
                    create_graph=False,
                )
                point_bar[start:stop] = local_point_bar
                center_bar.add_(local_center_bar)
        return point_bar, center_bar

    @staticmethod
    def backward(ctx, point_bar_bar, center_bar_bar):
        points, centers, parent, cell, a_matrix, output_bar = ctx.saved_tensors
        candidate_count, candidate_block, point_tile, image_extent = ctx.controls
        offsets = _periodic_becke_offsets(points, image_extent)
        if point_bar_bar is None:
            point_bar_bar = torch.zeros_like(points)
        if center_bar_bar is None:
            center_bar_bar = torch.zeros_like(centers)
        point_gradient = torch.zeros_like(points)
        center_gradient = torch.zeros_like(centers)
        output_gradient = torch.zeros_like(output_bar)
        # Each point tile contributes independently to the point bar and
        # additively to the center bar.  Reversing one tile at a time avoids
        # retaining the O(N_point K^2) Becke Hessian graph.
        with torch.enable_grad():
            for start in range(0, len(points), point_tile):
                stop = min(len(points), start + point_tile)
                local_points = points[start:stop].detach().requires_grad_(True)
                local_centers = centers.detach().requires_grad_(True)
                local_output_bar = (
                    output_bar[start:stop].detach().requires_grad_(True)
                )
                value = _periodic_becke_tile(
                    local_points,
                    local_centers,
                    parent[start:stop],
                    cell.detach(),
                    a_matrix.detach(),
                    candidate_count=candidate_count,
                    candidate_block=candidate_block,
                    image_offsets=offsets,
                )
                local_point_bar, local_center_bar = torch.autograd.grad(
                    torch.dot(value, local_output_bar),
                    (local_points, local_centers),
                    create_graph=True,
                )
                dual = torch.dot(
                    local_point_bar.flatten(),
                    point_bar_bar[start:stop].flatten(),
                ) + torch.dot(
                    local_center_bar.flatten(), center_bar_bar.flatten()
                )
                local_point_gradient, local_center_gradient, local_output_gradient = (
                    torch.autograd.grad(
                        dual,
                        (local_points, local_centers, local_output_bar),
                        create_graph=False,
                    )
                )
                point_gradient[start:stop] = local_point_gradient
                center_gradient.add_(local_center_gradient)
                output_gradient[start:stop] = local_output_gradient
        return (
            point_gradient,
            center_gradient,
            None,
            None,
            None,
            output_gradient,
            None,
            None,
            None,
            None,
        )


class _PeriodicBeckeMixed(torch.autograd.Function):
    """Periodic Becke values with a rematerialized exact double backward."""

    @staticmethod
    def forward(
        ctx,
        points,
        centers,
        parent,
        cell,
        a_matrix,
        candidate_count,
        candidate_block,
        point_tile,
        image_extent,
    ):
        ctx.save_for_backward(points, centers, parent, cell, a_matrix)
        ctx.controls = (
            int(candidate_count),
            int(candidate_block),
            int(point_tile),
            int(image_extent),
        )
        offsets = _periodic_becke_offsets(points, int(image_extent))
        parts = []
        for start in range(0, len(points), int(point_tile)):
            stop = min(len(points), start + int(point_tile))
            parts.append(
                _periodic_becke_tile(
                    points[start:stop],
                    centers,
                    parent[start:stop],
                    cell,
                    a_matrix,
                    candidate_count=int(candidate_count),
                    candidate_block=int(candidate_block),
                    image_offsets=offsets,
                )
            )
        return torch.cat(parts)

    @staticmethod
    def backward(ctx, output_bar):
        points, centers, parent, cell, a_matrix = ctx.saved_tensors
        candidate_count, candidate_block, point_tile, image_extent = ctx.controls
        point_bar, center_bar = _PeriodicBeckeVJP.apply(
            points,
            centers,
            parent,
            cell,
            a_matrix,
            output_bar,
            candidate_count,
            candidate_block,
            point_tile,
            image_extent,
        )
        return point_bar, center_bar, None, None, None, None, None, None, None


def periodic_becke_parent_weights(
    points: torch.Tensor,
    centers: torch.Tensor,
    parent: torch.Tensor,
    cell: torch.Tensor,
    a_matrix: torch.Tensor,
    *,
    candidate_count: int = 64,
    candidate_block: int = 8,
    point_tile: int = 256,
    image_extent: int = 1,
    checkpoint_tiles: bool = False,
    custom_mixed: bool = False,
    native_first_order: bool = False,
    candidate_topology: tuple[torch.Tensor, torch.Tensor] | None = None,
    partition_policy: str = "nearest-k",
    smooth_inner_bohr: float = DEFAULT_INNER_BOHR,
    smooth_outer_bohr: float = DEFAULT_OUTER_BOHR,
    smooth_skin_bohr: float = DEFAULT_SKIN_BOHR,
) -> tuple[torch.Tensor, PeriodicBeckeDiagnostics]:
    """Periodic Becke weights for atomic grids centred in one primary cell.

    This low-level oracle retains nearest-K as its compatibility default.
    New PeriodicAtomicXCGridFunctional instances explicitly select the smooth
    radius policy. Nearest-K is not conservative across rank exchanges.
    """

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("periodic Becke points must have shape [point,3]")
    if centers.ndim != 2 or centers.shape[1] != 3 or cell.shape != (3, 3):
        raise ValueError("periodic Becke geometry has inconsistent shapes")
    if parent.shape != (len(points),):
        raise ValueError("periodic Becke parent labels have the wrong shape")
    if (
        candidate_count < 1
        or candidate_block < 1
        or point_tile < 1
        or image_extent < 0
    ):
        raise ValueError("periodic Becke locality controls must be positive")
    if partition_policy == SMOOTH_BECKE_POLICY:
        if candidate_topology is not None:
            raise ValueError("nearest-K cached topology cannot certify a complete smooth-radius domain")
        weights, width, images = smooth_periodic_becke(
            points, centers, parent, cell, a_matrix,
            inner=smooth_inner_bohr, outer=smooth_outer_bohr, skin=smooth_skin_bohr,
            point_tile=point_tile, candidate_block=candidate_block,
            custom_mixed=custom_mixed or native_first_order,
        )
        return weights, PeriodicBeckeDiagnostics(width, images, weights.min(), weights.max(), weights.mean())
    if partition_policy != "nearest-k":
        raise ValueError(f"unknown periodic Becke partition policy: {partition_policy}")
    offsets = _periodic_becke_offsets(points, image_extent)
    if native_first_order and torch.is_grad_enabled():
        if cell.requires_grad:
            raise RuntimeError(
                "native periodic Becke first-order reverse requires a fixed cell"
            )
        local_centers, local_atoms = _periodic_becke_local_candidates(
            points,
            centers,
            parent,
            cell,
            candidate_count=candidate_count,
            point_tile=point_tile,
            image_offsets=offsets,
            candidate_topology=candidate_topology,
        )
        weights = _PeriodicBeckeFirstOrder.apply(
            points, centers, local_centers, local_atoms, a_matrix
        )
    elif custom_mixed and torch.is_grad_enabled():
        if os.environ.get("NAO_PERIODIC_BECKE_COMPILED_MIXED", "0") == "1":
            if cell.requires_grad:
                raise ValueError("Compiled Becke mixed training requires a fixed cell")
            from model.pbe_operator.periodic_becke_mixed_cuda import periodic_becke_mixed_cuda
            local_centers, local_atoms = _periodic_becke_local_candidates(
                points, centers, parent, cell, candidate_count=candidate_count,
                point_tile=point_tile, image_offsets=offsets,
                candidate_topology=candidate_topology)
            weights = periodic_becke_mixed_cuda(points, centers, local_centers, local_atoms, a_matrix)
        else:
            weights = _PeriodicBeckeMixed.apply(
                points,
                centers,
                parent,
                cell,
                a_matrix,
                candidate_count,
                candidate_block,
                point_tile,
                image_extent,
            )
    else:
        parts = []
        for start in range(0, len(points), point_tile):
            stop = min(len(points), start + point_tile)
            if checkpoint_tiles and torch.is_grad_enabled():
                local_parent = parent[start:stop]

                def evaluate(
                    local_points,
                    local_centers,
                    local_cell,
                    local_a,
                    local_parent=local_parent,
                ):
                    return _periodic_becke_tile(
                        local_points,
                        local_centers,
                        local_parent,
                        local_cell,
                        local_a,
                        candidate_count=candidate_count,
                        candidate_block=candidate_block,
                        image_offsets=offsets,
                    )

                parts.append(
                    checkpoint(
                        evaluate,
                        points[start:stop],
                        centers,
                        cell,
                        a_matrix,
                        use_reentrant=False,
                    )
                )
            else:
                parts.append(
                    _periodic_becke_tile(
                        points[start:stop],
                        centers,
                        parent[start:stop],
                        cell,
                        a_matrix,
                        candidate_count=candidate_count,
                        candidate_block=candidate_block,
                        image_offsets=offsets,
                    )
                )
        weights = torch.cat(parts)
    return weights, PeriodicBeckeDiagnostics(
        candidate_count=int(candidate_count),
        image_offset_count=int(len(offsets)),
        minimum_weight=weights.min(),
        maximum_weight=weights.max(),
        mean_weight=weights.mean(),
    )


def _periodic_becke_tile_batch(
    points: torch.Tensor,
    centers: torch.Tensor,
    parent: torch.Tensor,
    cell: torch.Tensor,
    a_matrix: torch.Tensor,
    *,
    candidate_count: int,
    candidate_block: int,
    image_offsets: torch.Tensor,
) -> torch.Tensor:
    """Native homogeneous batch of the ordinary differentiable Becke tile."""

    if points.ndim != 3 or centers.ndim != 3 or points.shape[0] != centers.shape[0]:
        raise ValueError("batched periodic Becke rows have inconsistent shapes")

    def evaluate(local_points, local_centers):
        return _periodic_becke_tile(
            local_points,
            local_centers,
            parent,
            cell,
            a_matrix,
            candidate_count=candidate_count,
            candidate_block=candidate_block,
            image_offsets=image_offsets,
        )

    return torch.vmap(evaluate)(points, centers)


def periodic_becke_parent_weights_batch(
    points: torch.Tensor,
    centers: torch.Tensor,
    parent: torch.Tensor,
    cell: torch.Tensor,
    a_matrix: torch.Tensor,
    *,
    candidate_count: int = 64,
    candidate_block: int = 8,
    point_tile: int = 256,
    image_extent: int = 1,
    checkpoint_tiles: bool = True,
    partition_policy: str = "nearest-k",
    smooth_inner_bohr: float = DEFAULT_INNER_BOHR,
    smooth_outer_bohr: float = DEFAULT_OUTER_BOHR,
    smooth_skin_bohr: float = DEFAULT_SKIN_BOHR,
) -> tuple[torch.Tensor, PeriodicBeckeDiagnostics]:
    """Periodic Becke weights for a native homogeneous geometry batch."""

    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError("batched periodic Becke points need shape [batch,point,3]")
    if (
        centers.ndim != 3
        or centers.shape[-1] != 3
        or centers.shape[0] != points.shape[0]
        or cell.shape != (3, 3)
    ):
        raise ValueError("batched periodic Becke geometry has inconsistent shapes")
    if parent.shape != (points.shape[1],):
        raise ValueError("batched periodic Becke parent labels have the wrong shape")
    if (
        candidate_count < 1
        or candidate_block < 1
        or point_tile < 1
        or image_extent < 0
    ):
        raise ValueError("periodic Becke locality controls must be positive")
    if partition_policy == SMOOTH_BECKE_POLICY:
        rows = [periodic_becke_parent_weights(
            points[i], centers[i], parent, cell, a_matrix,
            candidate_count=candidate_count, candidate_block=candidate_block,
            point_tile=point_tile, image_extent=image_extent, custom_mixed=checkpoint_tiles,
            partition_policy=partition_policy, smooth_inner_bohr=smooth_inner_bohr,
            smooth_outer_bohr=smooth_outer_bohr, smooth_skin_bohr=smooth_skin_bohr,
        ) for i in range(points.shape[0])]
        weights = torch.stack([row[0] for row in rows])
        return weights, PeriodicBeckeDiagnostics(
            max(row[1].candidate_count for row in rows), rows[0][1].image_offset_count,
            weights.min(), weights.max(), weights.mean())
    if partition_policy != "nearest-k":
        raise ValueError(f"unknown periodic Becke partition policy: {partition_policy}")
    if os.environ.get("NAO_PERIODIC_BECKE_COMPILED_MIXED", "0") == "1" and torch.is_grad_enabled():
        # Preserve the native batched controller/loss while dispatching
        # candidate-image ownership independently for each physical cell.
        # The old batch helper bypassed the bounded mixed reverse entirely.
        weights = torch.stack([periodic_becke_parent_weights(
            points[i], centers[i], parent, cell, a_matrix,
            candidate_count=candidate_count, candidate_block=candidate_block,
            point_tile=point_tile, image_extent=image_extent, custom_mixed=True)[0]
            for i in range(points.shape[0])])
        return weights, PeriodicBeckeDiagnostics(
            candidate_count=int(candidate_count), image_offset_count=(2*image_extent+1)**3,
            minimum_weight=weights.min(), maximum_weight=weights.max(), mean_weight=weights.mean())
    offsets = _periodic_becke_offsets(points, image_extent)
    parts = []
    for start in range(0, points.shape[1], point_tile):
        stop = min(points.shape[1], start + point_tile)
        local_parent = parent[start:stop]

        def evaluate(local_points, local_centers, local_parent=local_parent):
            return _periodic_becke_tile_batch(
                local_points,
                local_centers,
                local_parent,
                cell,
                a_matrix,
                candidate_count=candidate_count,
                candidate_block=candidate_block,
                image_offsets=offsets,
            )

        if checkpoint_tiles and torch.is_grad_enabled():
            parts.append(
                checkpoint(
                    evaluate,
                    points[:, start:stop],
                    centers,
                    use_reentrant=False,
                )
            )
        else:
            parts.append(evaluate(points[:, start:stop], centers))
    weights = torch.cat(parts, dim=1)
    return weights, PeriodicBeckeDiagnostics(
        candidate_count=int(candidate_count),
        image_offset_count=int(len(offsets)),
        minimum_weight=weights.min(),
        maximum_weight=weights.max(),
        mean_weight=weights.mean(),
    )


@dataclass(frozen=True)
class _PeriodicPointSet:
    cell: torch.Tensor
    coordinates: torch.Tensor

    @property
    def point_count(self) -> int:
        return int(len(self.coordinates))


class PeriodicAtomicXCGridFunctional(nn.Module):
    """Restricted revPBE energy on a learned periodic atom-centred grid."""

    def __init__(
        self,
        template,
        controller: nn.Module,
        cell: torch.Tensor,
        *,
        compact_relative_amplitude: float = 1.0e-7,
        compact_maximum_radius: float = 14.0,
        coordinate_tile_points: int = 2048,
        contraction_tile_points: int = 32,
        becke_candidates: int = 64,
        becke_candidate_block: int = 16,
        becke_point_tile: int = 256,
        becke_image_extent: int = 1,
        becke_checkpoint_tiles: bool = True,
        becke_custom_mixed: bool = True,
        becke_partition_policy: str = SMOOTH_BECKE_POLICY,
        becke_smooth_inner_bohr: float = DEFAULT_INNER_BOHR,
        becke_smooth_outer_bohr: float = DEFAULT_OUTER_BOHR,
        becke_smooth_skin_bohr: float = DEFAULT_SKIN_BOHR,
        padded_local_dtype: torch.dtype = torch.float32,
        padded_local_topology_skin_bohr: float = 0.0,
    ):
        super().__init__()
        self.template = template
        self.controller = controller
        self.register_buffer("cell", torch.as_tensor(cell, dtype=template.offsets.dtype))
        cutoffs, widths = derive_shell_cutoffs(
            template.basis,
            relative_amplitude=compact_relative_amplitude,
            maximum_radius=compact_maximum_radius,
        )
        self.register_buffer("compact_cutoffs", cutoffs)
        self.register_buffer("compact_switch_widths", widths)
        # ``compact_cutoffs`` is immutable runtime metadata.  Converting its
        # maximum from a CUDA buffer to a Python float in every preparation
        # inserted a hidden device synchronization into both the SCF and
        # force paths.  Cache the scalar while the freshly derived table is
        # still host-resident.
        self._compact_maximum_cutoff_bohr = float(cutoffs.max())
        self.coordinate_tile_points = int(coordinate_tile_points)
        self.contraction_tile_points = int(contraction_tile_points)
        self.becke_candidates = int(becke_candidates)
        self.becke_candidate_block = int(becke_candidate_block)
        self.becke_point_tile = int(becke_point_tile)
        self.becke_image_extent = int(becke_image_extent)
        self.becke_checkpoint_tiles = bool(becke_checkpoint_tiles)
        self.becke_custom_mixed = bool(becke_custom_mixed)
        if becke_partition_policy not in {"nearest-k", SMOOTH_BECKE_POLICY}:
            raise ValueError(f"unknown periodic Becke partition policy: {becke_partition_policy}")
        validate_radii(becke_smooth_inner_bohr, becke_smooth_outer_bohr, becke_smooth_skin_bohr)
        self.becke_partition_policy = becke_partition_policy
        self.becke_smooth_inner_bohr = float(becke_smooth_inner_bohr)
        self.becke_smooth_outer_bohr = float(becke_smooth_outer_bohr)
        self.becke_smooth_skin_bohr = float(becke_smooth_skin_bohr)
        self.becke_native_first_order = False
        if padded_local_topology_skin_bohr < 0.0:
            raise ValueError("padded-local topology skin cannot be negative")
        self.padded_local_topology_skin_bohr = float(
            padded_local_topology_skin_bohr
        )
        self._padded_local_topology_cache = None
        self._periodic_becke_topology_cache = None
        self._grid_gauge_slot_cache = None
        self.last_diagnostics: dict[str, torch.Tensor | float | int] | None = None
        self.last_grid = None
        self.last_atomic_grid_weights = None
        self.profile_prepare_stages = False
        self.last_prepare_stage_seconds: dict[str, float] = {}
        self.last_grid_stage_seconds: dict[str, float] = {}
        self.periodic_ao_backend = "batched-blocks"
        if padded_local_dtype not in {
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        }:
            raise ValueError(
                "padded-local AO storage dtype must be float16, bfloat16, "
                "float32, or float64"
            )
        self.padded_local_dtype = padded_local_dtype
        self._compact_shell_group_metadata = None
        self._periodic_translation_cache_key = None
        self._periodic_translation_cache = None

    def _align_grid_gauge_slots(
        self,
        coordinates: torch.Tensor,
        weights: torch.Tensor,
        raw_weights: torch.Tensor,
        diagnostics: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool, float]:
        """Keep recurring MD point slots stable across cube-gauge relabeling.

        This is deliberately applied at the prepared ML-J/XC boundary rather
        than inside the controller.  The controller retains its canonical
        mathematical ordering, while the local AO executor sees a persistent
        physical ordering suitable for its topology skin.  Only batch-one MD
        execution uses this cache; vectorized training remains untouched.
        """

        shell_invariant_topology = (
            os.environ.get("NAO_AO_TOPOLOGY_MODE", "point").lower() == "shell"
            and os.environ.get("NAO_BECKE_TOPOLOGY_MODE", "point").lower()
            == "parent"
        )
        enabled = (
            os.environ.get("NAO_ALIGN_GRID_GAUGE_SLOTS", "1") == "1"
            and not shell_invariant_topology
        )
        directions = diagnostics.get("_rotated_point_directions")
        if (
            not enabled
            or coordinates.shape[0] != 1
            or directions is None
            or directions.shape != coordinates.shape
            or not hasattr(self.template, "point_index")
        ):
            return coordinates, weights, raw_weights, False, -1.0
        key = (
            tuple(coordinates.shape),
            coordinates.device.type,
            coordinates.device.index,
            coordinates.dtype,
            tuple(self.template.point_index.shape),
        )
        cache = self._grid_gauge_slot_cache
        if cache is None or cache["key"] != key:
            self._grid_gauge_slot_cache = {
                "key": key,
                "directions": directions[0].detach().clone(),
            }
            return coordinates, weights, raw_weights, False, 1.0
        with torch.no_grad():
            order, minimum = _grid_slot_alignment_order(
                self.template.point_index,
                cache["directions"],
                directions[0],
            )
        if order is None:
            # A non-bijective match cannot be a Lebedev gauge permutation.
            # Let the ordinary skin audit reject/rebuild topology rather than
            # weakening its exact support guarantee.
            return coordinates, weights, raw_weights, False, float(minimum)
        identity = torch.arange(len(order), device=order.device)
        changed = not torch.equal(order, identity)
        if not changed:
            return coordinates, weights, raw_weights, False, float(minimum)
        return (
            coordinates.index_select(1, order),
            weights.index_select(1, order),
            raw_weights.index_select(1, order),
            True,
            float(minimum),
        )

    def _cached_becke_candidate_topology(
        self,
        points: torch.Tensor,
        centers: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return a skin-qualified nearest-image superset for recurring MD.

        Nearest-image selection is discrete topology and contributes no force
        derivative.  Repeating its all-atom search at every MD step made the
        Becke preparation quadratic under cell replication.  Cache K+margin
        candidates and re-rank that bounded superset using the current
        detached geometry while the ordinary AO topology skin is valid.
        Continuous Becke values and their VJP still use current live centres.
        """

        if self.becke_partition_policy != "nearest-k":
            return None
        if not self.becke_native_first_order or not torch.is_grad_enabled():
            return None
        skin = float(self.padded_local_topology_skin_bohr)
        if skin <= 0.0:
            return None
        topology_mode = os.environ.get(
            "NAO_BECKE_TOPOLOGY_MODE", "point"
        ).lower()
        if topology_mode not in {"point", "parent"}:
            raise ValueError("Becke topology mode must be point or parent")
        extra = int(os.environ.get("NAO_BECKE_TOPOLOGY_EXTRA", "0"))
        if extra < 0:
            raise ValueError("Becke topology extra candidates cannot be negative")
        track_point_motion = (
            os.environ.get("NAO_BECKE_TOPOLOGY_TRACK_POINTS", "1") == "1"
        )
        offsets = _periodic_becke_offsets(points, self.becke_image_extent)
        available = int(len(centers) * len(offsets))
        retained_count = min(available, self.becke_candidates + extra)
        key = (
            tuple(points.shape),
            tuple(centers.shape),
            points.device.type,
            points.device.index,
            points.dtype,
            int(self.cell._version),
            int(self.becke_candidates),
            int(self.becke_image_extent),
            int(retained_count),
            topology_mode,
            bool(track_point_motion),
        )
        cache = self._periodic_becke_topology_cache
        reusable = cache is not None and cache["key"] == key
        if reusable:
            with torch.no_grad():
                center_motion = torch.linalg.vector_norm(
                    centers.detach() - cache["centers"], dim=-1
                ).max()
                point_motion = (
                    centers.new_zeros(())
                    if topology_mode == "parent" or not track_point_motion
                    else torch.linalg.vector_norm(
                        points.detach() - cache["points"], dim=-1
                    ).max()
                )
                reusable = bool(center_motion + point_motion <= 0.5 * skin)
        if not reusable:
            atom_parts = []
            shift_parts = []
            with torch.no_grad():
                topology_points = centers if topology_mode == "parent" else points
                topology_parent = (
                    torch.arange(
                        len(centers), dtype=torch.long, device=centers.device
                    )
                    if topology_mode == "parent"
                    else self.template.parent_atoms
                )
                for start in range(
                    0, len(topology_points), self.becke_point_tile
                ):
                    stop = min(
                        len(topology_points), start + self.becke_point_tile
                    )
                    atoms, shifts = _periodic_becke_selected_topology(
                        topology_points[start:stop],
                        centers,
                        topology_parent[start:stop],
                        self.cell.to(points),
                        candidate_count=retained_count,
                        image_offsets=offsets,
                    )
                    atom_parts.append(atoms)
                    shift_parts.append(shifts)
                cache = {
                    "key": key,
                    "points": points.detach().clone(),
                    "centers": centers.detach().clone(),
                    "atoms": torch.cat(atom_parts),
                    "shifts": torch.cat(shift_parts),
                }
                self._periodic_becke_topology_cache = cache

        with torch.no_grad():
            atoms = cache["atoms"]
            shifts = cache["shifts"]
            if topology_mode == "parent":
                owner = self.template.parent_atoms
                return atoms.index_select(0, owner), shifts.index_select(0, owner)
            if retained_count == min(self.becke_candidates, available):
                return atoms, shifts
            image_centers = centers.detach()[atoms] + torch.einsum(
                "qki,ij->qkj", shifts.to(points), self.cell.to(points)
            )
            distance = (
                points.detach()[:, None, :] - image_centers
            ).square().sum(-1)
            selected = torch.topk(
                distance,
                min(self.becke_candidates, retained_count),
                dim=1,
                largest=False,
                sorted=True,
            ).indices
            rows = torch.arange(len(points), device=points.device)[:, None]
            return atoms[rows, selected], shifts[rows, selected]

    def release_transient_graph_state(self) -> None:
        """Release diagnostic tensors after a completed force evaluation.

        ``grid_batch`` retains its most recent grid and diagnostics so callers
        can inspect a just-completed calculation.  During a persistent MD
        trajectory those values may belong to the conservative-force graph;
        leaving them attached to the module keeps an otherwise-dead geometry
        tape alive while the next step is assembled.  None of these fields is
        physical state, an SCF initial guess, or immutable topology metadata.

        The controller similarly exposes its most recent transport solely for
        diagnostics.  Clear those records, plus any explicit geometry cache,
        but deliberately retain compiled AO metadata and periodic translation
        topology.  This is graph lifetime management rather than an allocator
        flush and therefore remains suitable for a recurring GPU workload.
        """

        self.last_grid = None
        self.last_atomic_grid_weights = None
        self.last_diagnostics = None
        for module in self.controller.modules():
            for name in (
                "last_transport_grid",
                "last_transport_grids",
                "last_diagnostics",
            ):
                if hasattr(module, name):
                    setattr(module, name, None)
            clear = getattr(module, "clear_geometry_cache", None)
            if clear is not None:
                clear()

    def _periodic_translations(self, positions: torch.Tensor) -> torch.Tensor:
        """Return the immutable compact-AO image list for this fixed cell.

        Translation enumeration performs a singular-value bound and a small
        host-side integer-topology construction.  Those operations depend on
        the cell and compact cutoff, not on the moving atoms/grid.  Repeating
        them in every SCF preparation and force rematerialization introduced
        both CPU work and a CUDA-to-host synchronization.  Keying by the
        buffer version, device, and dtype keeps mutation/device-transfer
        semantics exact while making the recurring MD path tensor-only.
        """

        cell = self.cell.to(positions)
        if cell.requires_grad:
            return periodic_image_translations(
                cell, self._compact_maximum_cutoff_bohr
            )
        key = (
            int(self.cell._version),
            positions.device.type,
            positions.device.index,
            positions.dtype,
        )
        if (
            self._periodic_translation_cache_key != key
            or self._periodic_translation_cache is None
        ):
            self._periodic_translation_cache = periodic_image_translations(
                cell, self._compact_maximum_cutoff_bohr
            ).detach()
            self._periodic_translation_cache_key = key
        return self._periodic_translation_cache

    def grid(
        self, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        coordinates, raw_weights, diagnostics = self.controller(
            positions, self.template, cell=self.cell
        )
        becke_topology = self._cached_becke_candidate_topology(
            coordinates, positions
        )
        partition, becke = periodic_becke_parent_weights(
            coordinates,
            positions,
            self.template.parent_atoms,
            self.cell.to(positions),
            self.template.a_matrix.to(positions),
            candidate_count=self.becke_candidates,
            candidate_block=self.becke_candidate_block,
            point_tile=self.becke_point_tile,
            image_extent=self.becke_image_extent,
            checkpoint_tiles=self.becke_checkpoint_tiles,
            custom_mixed=self.becke_custom_mixed,
            native_first_order=self.becke_native_first_order,
            candidate_topology=becke_topology,
            partition_policy=self.becke_partition_policy,
            smooth_inner_bohr=self.becke_smooth_inner_bohr,
            smooth_outer_bohr=self.becke_smooth_outer_bohr,
            smooth_skin_bohr=self.becke_smooth_skin_bohr,
        )
        weights = raw_weights * partition
        self.last_grid = (coordinates, weights)
        self.last_atomic_grid_weights = raw_weights
        self.last_diagnostics = diagnostics | {
            "periodic_becke_minimum": becke.minimum_weight,
            "periodic_becke_maximum": becke.maximum_weight,
            "periodic_becke_mean": becke.mean_weight,
            "periodic_becke_candidates": becke.candidate_count,
            "periodic_becke_image_offsets": becke.image_offset_count,
        }
        return coordinates, weights, diagnostics

    def grid_batch(
        self,
        positions: torch.Tensor,
        *,
        precomputed_features: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Generate one homogeneous periodic atom-centred grid batch.

        The controller and Becke partition are both evaluated with an
        explicit leading frame dimension.  This is a native vectorized path;
        frames are neither looped through the controller nor accumulated as
        independent optimizer microbatches.
        """

        if positions.ndim != 3 or positions.shape[-1] != 3:
            raise ValueError("periodic XC batch positions need shape [batch,atom,3]")
        grid_stages: dict[str, float] = {}

        def grid_stage(name, operation):
            if not self.profile_prepare_stages:
                return operation()
            if positions.is_cuda:
                torch.cuda.synchronize(positions.device)
            started = time.perf_counter()
            value = operation()
            if positions.is_cuda:
                torch.cuda.synchronize(positions.device)
            grid_stages[name] = time.perf_counter() - started
            return value

        controller_arguments = {"cell": self.cell.to(positions)}
        if precomputed_features is not None:
            controller_arguments["precomputed_features"] = precomputed_features
        coordinates, raw_weights, diagnostics = grid_stage(
            "grid_controller_seconds",
            lambda: self.controller.forward_batch(
                positions,
                self.template,
                **controller_arguments,
            ),
        )
        if self.becke_custom_mixed and torch.is_grad_enabled():
            becke_topology = (
                self._cached_becke_candidate_topology(
                    coordinates[0], positions[0]
                )
                if positions.shape[0] == 1
                else None
            )
            rows = grid_stage(
                "becke_seconds",
                lambda: [
                    periodic_becke_parent_weights(
                        coordinates[frame],
                        positions[frame],
                        self.template.parent_atoms,
                        self.cell.to(positions),
                        self.template.a_matrix.to(positions),
                        candidate_count=self.becke_candidates,
                        candidate_block=self.becke_candidate_block,
                        point_tile=self.becke_point_tile,
                        image_extent=self.becke_image_extent,
                        custom_mixed=True,
                        native_first_order=self.becke_native_first_order,
                        candidate_topology=(
                            becke_topology if frame == 0 else None
                        ),
                        partition_policy=self.becke_partition_policy,
                        smooth_inner_bohr=self.becke_smooth_inner_bohr,
                        smooth_outer_bohr=self.becke_smooth_outer_bohr,
                        smooth_skin_bohr=self.becke_smooth_skin_bohr,
                    )
                    for frame in range(positions.shape[0])
                ],
            )
            partition = torch.stack([row[0] for row in rows])
            becke = PeriodicBeckeDiagnostics(
                candidate_count=max(row[1].candidate_count for row in rows),
                image_offset_count=rows[0][1].image_offset_count,
                minimum_weight=partition.min(),
                maximum_weight=partition.max(),
                mean_weight=partition.mean(),
            )
        else:
            partition, becke = grid_stage(
                "becke_seconds",
                lambda: periodic_becke_parent_weights_batch(
                    coordinates,
                    positions,
                    self.template.parent_atoms,
                    self.cell.to(positions),
                    self.template.a_matrix.to(positions),
                    candidate_count=self.becke_candidates,
                    candidate_block=self.becke_candidate_block,
                    point_tile=self.becke_point_tile,
                    image_extent=self.becke_image_extent,
                    checkpoint_tiles=self.becke_checkpoint_tiles,
                    partition_policy=self.becke_partition_policy,
                    smooth_inner_bohr=self.becke_smooth_inner_bohr,
                    smooth_outer_bohr=self.becke_smooth_outer_bohr,
                    smooth_skin_bohr=self.becke_smooth_skin_bohr,
                ),
            )
        weights = raw_weights * partition
        self.last_grid = (coordinates, weights)
        self.last_atomic_grid_weights = raw_weights
        self.last_grid_stage_seconds = grid_stages
        self.last_diagnostics = diagnostics | {
            "periodic_becke_minimum": becke.minimum_weight,
            "periodic_becke_maximum": becke.maximum_weight,
            "periodic_becke_mean": becke.mean_weight,
            "periodic_becke_candidates": becke.candidate_count,
            "periodic_becke_image_offsets": becke.image_offset_count,
        }
        return coordinates, weights, diagnostics

    def prepare_learned_hartree_batch(
        self,
        positions: torch.Tensor,
        *,
        fixed_coordinates: torch.Tensor | None = None,
        fixed_weights: torch.Tensor | None = None,
        fixed_atomic_weights: torch.Tensor | None = None,
        precomputed_grid_features: list[torch.Tensor] | None = None,
        direct_support_coefficients: torch.Tensor | None = None,
        direct_support_only: bool = False,
        transport_only: bool = False,
        functional_only: bool = False,
    ) -> PreparedGridBatch:
        """Materialize the periodic learned grid and differentiable Gamma AOs.

        This is the qualification path used by periodic ML-J.  Periodic AO
        images are summed into the same primary-cell AO column before density
        contraction, exactly matching a Gamma-point periodic basis.  The
        implementation is deliberately general in atom, point, AO and cell
        size; compact sparse execution can replace the dense boundary later
        without changing the declared learned-Hartree functional.
        """

        if positions.ndim != 3 or positions.shape[-1] != 3:
            raise ValueError("periodic learned-Hartree positions need [batch,atom,3]")
        supplied = (
            fixed_coordinates is not None,
            fixed_weights is not None,
            fixed_atomic_weights is not None,
        )
        if any(supplied) and not all(supplied):
            raise ValueError(
                "fixed periodic grid replay requires coordinates, weights, "
                "and atomic weights together"
            )
        if all(supplied) and precomputed_grid_features is not None:
            raise ValueError(
                "fixed periodic grid replay cannot consume grid features"
            )
        if direct_support_only and direct_support_coefficients is None:
            raise ValueError(
                "direct-support-only preparation requires support coefficients"
            )
        if transport_only and any(supplied):
            raise ValueError(
                "transport-only periodic preparation cannot also use a fixed grid"
            )
        if transport_only and functional_only:
            raise ValueError(
                "periodic preparation cannot be both transport-only and "
                "functional-only"
            )
        stage_seconds: dict[str, float] = {}
        direct_gaussian_support_hits = 0
        direct_gaussian_support_misses = 0
        ao_topology_reused = False
        ao_topology_motion_bohr = -1.0

        def stage(name, operation):
            if not self.profile_prepare_stages:
                return operation()
            if positions.is_cuda:
                torch.cuda.synchronize(positions.device)
            started = time.perf_counter()
            value = operation()
            if positions.is_cuda:
                torch.cuda.synchronize(positions.device)
            stage_seconds[name] = time.perf_counter() - started
            return value

        if all(supplied):
            coordinates = fixed_coordinates
            weights = fixed_weights
            raw_weights = fixed_atomic_weights
            _diagnostics = {}
            if coordinates.shape[:2] != weights.shape or weights.shape != raw_weights.shape:
                raise ValueError("fixed periodic grid replay shapes disagree")
            if coordinates.shape[0] != positions.shape[0]:
                raise ValueError("fixed periodic grid replay batch size disagrees")
        elif transport_only:
            # Point-density transport depends on the moving coordinates and
            # compact AO fields, but not on the Becke/atomic quadrature
            # weights.  The functional reverse has already consumed the exact
            # weight derivative before this replay.  Avoid rebuilding that
            # comparatively expensive partition solely to satisfy the public
            # PreparedGridBatch shape contract; the raw atomic weights below
            # are a shape/dtype-valid placeholder and must not be used for an
            # energy or Fock contraction.
            controller_arguments = {"cell": self.cell.to(positions)}
            if precomputed_grid_features is not None:
                controller_arguments["precomputed_features"] = (
                    precomputed_grid_features
                )
            coordinates, raw_weights, _diagnostics = stage(
                "grid_controller_transport_seconds",
                lambda: self.controller.forward_batch(
                    positions,
                    self.template,
                    **controller_arguments,
                ),
            )
            weights = raw_weights
            self.last_grid = (coordinates, weights)
            self.last_atomic_grid_weights = raw_weights
            self.last_grid_stage_seconds = {
                "grid_controller_seconds": stage_seconds.get(
                    "grid_controller_transport_seconds", 0.0
                ),
                "becke_seconds": 0.0,
            }
            self.last_diagnostics = _diagnostics
        else:
            coordinates, weights, _diagnostics = stage(
                "grid_controller_becke_seconds",
                lambda: self.grid_batch(
                    positions,
                    precomputed_features=precomputed_grid_features,
                ),
            )
            raw_weights = self.last_atomic_grid_weights
            if raw_weights is None:
                raise RuntimeError("periodic atomic-grid weights were not retained")
        if not all(supplied):
            (
                coordinates,
                weights,
                raw_weights,
                gauge_reordered,
                gauge_minimum_cosine,
            ) = stage(
                "grid_gauge_alignment_seconds",
                lambda: self._align_grid_gauge_slots(
                    coordinates,
                    weights,
                    raw_weights,
                    _diagnostics,
                ),
            )
            stage_seconds["grid_gauge_reordered"] = float(gauge_reordered)
            stage_seconds["grid_gauge_minimum_cosine"] = float(
                gauge_minimum_cosine
            )
            self.last_grid = (coordinates, weights)
            self.last_atomic_grid_weights = raw_weights
        batch, point_count = coordinates.shape[:2]
        if functional_only:
            # The functional boundary consumes externally supplied point
            # density/gradient leaves.  Its explicit geometry response needs
            # the controller coordinates and exact quadrature weights, but no
            # AO value, gradient, local plan, or AO translation topology.
            # Shape-valid empty tensors preserve PreparedGridBatch's public
            # contract while avoiding a full compact-collocation forward that
            # would otherwise be detached and discarded immediately.
            atomic_sizes = torch.bincount(
                self.template.parent_atoms,
                minlength=positions.shape[1],
            )
            sentinel = positions.new_empty((), dtype=torch.float32)
            self.last_prepare_stage_seconds = stage_seconds
            self.last_prepare_stage_seconds.update(self.last_grid_stage_seconds)
            return PreparedGridBatch(
                ao=sentinel.new_empty(batch, 0, 0),
                ao_gradient=sentinel.new_empty(batch, 0, 3, 0),
                coordinates=coordinates,
                grid_weights=weights,
                atomic_grid_weights=raw_weights,
                atomic_grid_sizes=atomic_sizes,
                positions=positions,
                point_counts=(point_count,) * batch,
                local_grid=None,
                native_ao_vjp_images=None,
            )
        nao = int(self.template.basis.nao)
        if direct_support_coefficients is not None:
            if self.periodic_ao_backend != "padded-local":
                raise NotImplementedError(
                    "direct support collocation currently requires the "
                    "padded-local periodic AO backend"
                )
            if direct_support_coefficients.ndim != 2 or tuple(
                direct_support_coefficients.shape[:1]
            ) != (nao,):
                raise ValueError(
                    "direct support coefficients must have shape [parent AO, support]"
                )
            if int(direct_support_coefficients.shape[1]) < 1:
                raise ValueError("direct support basis cannot be empty")
        if self._compact_shell_group_metadata is None:
            self._compact_shell_group_metadata = compact_shell_group_metadata(
                self.template.basis, positions.device
            )
        shell_group_metadata = self._compact_shell_group_metadata
        translations = stage(
            "ao_translation_topology_seconds",
            lambda: self._periodic_translations(positions),
        )
        if self.profile_prepare_stages and positions.is_cuda:
            torch.cuda.synchronize(positions.device)
        ao_build_started = time.perf_counter()

        def ao_mark(name: str, started: float) -> float:
            if not self.profile_prepare_stages:
                return started
            if positions.is_cuda:
                torch.cuda.synchronize(positions.device)
            now = time.perf_counter()
            stage_seconds[name] = stage_seconds.get(name, 0.0) + (
                now - started
            )
            return now

        ao_rows = []
        gradient_rows = []
        native_ao_vjp_images = None
        if self.periodic_ao_backend not in {
            "blocks",
            "batched-blocks",
            "padded-local",
            "dense",
        }:
            raise ValueError(
                f"unknown periodic AO backend: {self.periodic_ao_backend}"
            )
        local_grid = None
        if self.periodic_ao_backend == "padded-local":
            if batch != 1:
                raise NotImplementedError(
                    "periodic padded-local inference currently requires batch one"
                )
            # Build one spatial chunk at a time.  The former implementation
            # evaluated every (chunk, lattice-image) job simultaneously and
            # retained all COO topology before padding the first chunk.  Its
            # *construction* peak therefore grew like the complete supercell
            # even though the resulting execution plan was local.  Each final
            # chunk below is identical; only the temporary live range changes.
            chunk_plans = []
            direct_support_chunk_plans = []
            chunk_image_plans = []
            topology_skin = self.padded_local_topology_skin_bohr
            ao_topology_mode = os.environ.get(
                "NAO_AO_TOPOLOGY_MODE", "point"
            ).lower()
            if ao_topology_mode not in {"point", "shell"}:
                raise ValueError("AO topology mode must be point or shell")
            topology_cache = self._padded_local_topology_cache
            global_spatial_chunks = (
                os.environ.get("NAO_GLOBAL_SPATIAL_COORDINATE_CHUNKS", "0")
                == "1"
            )
            reuse_topology = False
            if (
                topology_cache is not None
                and topology_skin > 0.0
                and topology_cache.get("mode", "point") == ao_topology_mode
                and topology_cache["positions"].shape == positions[0].shape
                and topology_cache["coordinates"].shape
                == coordinates[0].shape
            ):
                with torch.no_grad():
                    displacement = positions[0] - topology_cache["positions"]
                    if ao_topology_mode == "shell":
                        # Admission depends only on owner--source relative
                        # vectors.  The exact maximum pairwise change is a
                        # translation-invariant skin certificate and remains
                        # inexpensive for atom-centred local cells.
                        relative_motion = torch.linalg.vector_norm(
                            displacement[:, None] - displacement[None], dim=-1
                        ).max()
                        center_motion = relative_motion
                        point_motion = relative_motion.new_zeros(())
                        reuse_topology = bool(relative_motion <= topology_skin)
                    else:
                        track_ao_points = (
                            os.environ.get(
                                "NAO_AO_TOPOLOGY_TRACK_POINTS", "1"
                            )
                            == "1"
                        )
                        center_motion = torch.linalg.vector_norm(
                            displacement, dim=-1
                        ).max()
                        point_motion = center_motion.new_zeros(())
                        if track_ao_points:
                            point_motion = torch.linalg.vector_norm(
                                coordinates[0] - topology_cache["coordinates"],
                                dim=-1,
                            ).max()
                        reuse_topology = bool(
                            center_motion + point_motion
                            <= 0.5 * topology_skin
                        )
                    ao_topology_reused = reuse_topology
                    if self.profile_prepare_stages:
                        ao_topology_motion_bohr = float(
                            center_motion + point_motion
                        )
            direct_support_pattern = (
                None
                if direct_support_coefficients is None
                else direct_support_coefficients.detach().ne(0)
            )
            if reuse_topology and direct_support_pattern is not None:
                cached_pattern = topology_cache.get("support_pattern")
                same_support_pattern = (
                    cached_pattern is not None
                    and cached_pattern.shape == direct_support_pattern.shape
                    and torch.equal(cached_pattern, direct_support_pattern)
                )
                if not same_support_pattern:
                    # Parent AO admission is still reusable.  Only the
                    # support destination map depends on the contraction's
                    # structural zeros.
                    for cached_chunk in topology_cache["chunks"]:
                        cached_chunk.pop("support_topology", None)
                    topology_cache["support_pattern"] = (
                        direct_support_pattern.detach().clone()
                    )
            chunk_contexts = []
            chunk_offsets = tuple(
                range(0, point_count, self.coordinate_tile_points)
            )
            if (
                reuse_topology
                and len(topology_cache["chunks"]) != len(chunk_offsets)
            ):
                reuse_topology = False
            if reuse_topology:
                # A cached topology owns the point permutation used to build
                # every local AO union.  Reusing that immutable permutation is
                # both graph-stable and avoids a Morton sort on every MD step.
                # Shell-union topologies are invariant to an octahedral
                # frame-gauge permutation, so cached integer point slots stay
                # canonical even when matched physical directions permute.
                cached_chunk_point_indices = tuple(
                    cached_chunk.get(
                        "point_indices",
                        torch.arange(
                            start,
                            min(point_count, start + self.coordinate_tile_points),
                            dtype=torch.long,
                            device=coordinates.device,
                        ),
                    )
                    for start, cached_chunk in zip(
                        chunk_offsets,
                        topology_cache["chunks"],
                        strict=True,
                    )
                )
                chunk_point_indices = cached_chunk_point_indices
            elif global_spatial_chunks:
                # Spatially order the *complete* physical grid before
                # applying the bounded-memory coordinate tiling.  Sorting
                # independently inside atom-ordered coordinate slices makes
                # a nominally local 32-point contraction collect remote
                # learned-grid tails.  Its active AO width then grows with the
                # replicated system size even though the Gaussian support is
                # strictly local.  Slicing one global Morton order preserves
                # bounded construction memory while keeping every runtime AO
                # batch spatially local.
                global_spatial_order = _spatial_order(coordinates[0])
                chunk_point_indices = tuple(
                    global_spatial_order[
                        start : min(
                            point_count,
                            start + self.coordinate_tile_points,
                        )
                    ]
                    for start in chunk_offsets
                )
            else:
                chunk_point_indices = tuple(
                    torch.arange(
                        start,
                        min(
                            point_count,
                            start + self.coordinate_tile_points,
                        ),
                        dtype=torch.long,
                        device=coordinates.device,
                    )
                    for start in chunk_offsets
                )
            serial_chunk_indices = tuple(range(len(chunk_point_indices)))
            cached_chunk_batch = int(
                os.environ.get("NAO_COMPACT_CACHED_CHUNK_BATCH", "1")
            )
            if cached_chunk_batch < 1:
                raise ValueError("cached compact chunk batch must be positive")
            if reuse_topology and cached_chunk_batch > 1:
                group_plan_cache = topology_cache.setdefault(
                    "gaussian_group_plans", {}
                )
                for first_chunk in range(
                    0, len(chunk_point_indices), cached_chunk_batch
                ):
                    last_chunk = min(
                        len(chunk_point_indices),
                        first_chunk + cached_chunk_batch,
                    )
                    ao_substage_started = time.perf_counter()
                    group_contexts = topology_cache["chunks"][
                        first_chunk:last_chunk
                    ]
                    group_coordinates = []
                    group_shell_plans = []
                    job_counts = []
                    for local_index, cached_chunk in enumerate(group_contexts):
                        point_indices = chunk_point_indices[
                            first_chunk + local_index
                        ]
                        start = chunk_offsets[first_chunk + local_index]
                        stop = min(
                            point_count, start + self.coordinate_tile_points
                        )
                        local_coordinates = (
                            coordinates[0].index_select(0, point_indices)
                            if global_spatial_chunks
                            else coordinates[0, start:stop]
                        )
                        chunk_translations = cached_chunk["translations"]
                        group_coordinates.extend(
                            local_coordinates - translation
                            for translation in chunk_translations
                        )
                        chunk_shell_plans = cached_chunk["shell_plans"]
                        group_shell_plans.extend(chunk_shell_plans)
                        job_counts.append(len(chunk_shell_plans))
                    group_key = (first_chunk, last_chunk)
                    gaussian_batch_plan = group_plan_cache.get(group_key)
                    if gaussian_batch_plan is None:
                        gaussian_batch_plan = compile_compact_gaussian_batch_plan(
                            self.template.basis, tuple(group_shell_plans)
                        )
                        group_plan_cache[group_key] = gaussian_batch_plan
                    maximum_job_points = max(
                        row.shape[0] for row in group_coordinates
                    )
                    padded_coordinates = torch.stack(
                        [
                            torch.nn.functional.pad(
                                row,
                                (
                                    0,
                                    0,
                                    0,
                                    maximum_job_points - row.shape[0],
                                ),
                            )
                            for row in group_coordinates
                        ]
                    )
                    ao_substage_started = ao_mark(
                        "ao_plan_seconds", ao_substage_started
                    )
                    job_atom_coordinates = positions[:1].expand(
                        len(group_shell_plans), -1, -1
                    ).contiguous()
                    raw_support_fused = bool(
                        direct_support_only
                        and direct_support_coefficients is not None
                        and os.environ.get(
                            "NAO_FUSED_DIRECT_GAUSSIAN_SUPPORT_COLLOCATION", "0"
                        )
                        == "1"
                        and all(
                            cached.get("support_topology") is not None
                            for cached in group_contexts
                        )
                    )
                    if direct_support_only and direct_support_coefficients is not None:
                        if raw_support_fused:
                            direct_gaussian_support_hits += 1
                        else:
                            direct_gaussian_support_misses += 1
                    group_blocks = None
                    if not raw_support_fused:
                        group_blocks = eval_compact_gaussian_batch_blocks(
                            self.template.basis,
                            job_atom_coordinates,
                            padded_coordinates,
                            tuple(group_shell_plans),
                            batch_plan=gaussian_batch_plan,
                        )
                    ao_substage_started = ao_mark(
                        "ao_evaluation_seconds", ao_substage_started
                    )
                    job_cursor = 0
                    for local_index, cached_chunk in enumerate(group_contexts):
                        point_indices = chunk_point_indices[
                            first_chunk + local_index
                        ]
                        job_stop = job_cursor + job_counts[local_index]
                        combined_blocks = None
                        if not raw_support_fused:
                            combined_blocks = _concatenate_compact_ao_blocks(
                                group_blocks[job_cursor:job_stop]
                            )
                            if combined_blocks.values[0].dtype != self.padded_local_dtype:
                                combined_blocks = replace(
                                    combined_blocks,
                                    values=tuple(
                                        value.to(dtype=self.padded_local_dtype)
                                        for value in combined_blocks.values
                                    ),
                                    gradients=tuple(
                                        value.to(dtype=self.padded_local_dtype)
                                        for value in combined_blocks.gradients
                                    ),
                                )
                        local_plan = None
                        if not direct_support_only:
                            local_plan = materialize_padded_local_grid_batches(
                                combined_blocks, cached_chunk["topology"]
                            )
                        if direct_support_coefficients is not None:
                            support_topology = cached_chunk.get(
                                "support_topology"
                            )
                            if support_topology is None:
                                support_topology = (
                                    compile_padded_support_collocation_topology(
                                        self.template.basis,
                                        combined_blocks,
                                        cached_chunk["topology"],
                                        direct_support_coefficients,
                                    )
                                )
                                cached_chunk["support_topology"] = (
                                    support_topology
                                )
                            if raw_support_fused:
                                pair_offsets = tuple(
                                    sum(group.counts[:job_cursor])
                                    for group in gaussian_batch_plan.groups
                                )
                                direct_plan = materialize_direct_gaussian_support_collocation(
                                    padded_coordinates,
                                    job_atom_coordinates,
                                    gaussian_batch_plan,
                                    group_shell_plans[0].cutoffs,
                                    group_shell_plans[0].switch_widths,
                                    direct_support_coefficients,
                                    support_topology,
                                    group_pair_offsets=pair_offsets,
                                )
                            else:
                                direct_plan = materialize_padded_support_collocation(
                                    combined_blocks,
                                    direct_support_coefficients,
                                    support_topology,
                                )
                            direct_support_chunk_plans.append(
                                _remap_padded_grid_points(
                                    direct_plan, point_indices, point_count
                                )
                            )
                        job_cursor = job_stop
                        local_image_plans = cached_chunk["image_plans"]
                        if local_plan is not None:
                            chunk_plans.append(
                                _remap_padded_grid_points(
                                    local_plan, point_indices, point_count
                                )
                            )
                        chunk_image_plans.append(
                            tuple(
                                (
                                    translation,
                                    _remap_padded_grid_points(
                                        image_plan,
                                        point_indices,
                                        point_count,
                                    ),
                                )
                                for translation, image_plan in local_image_plans
                            )
                        )
                    ao_substage_started = ao_mark(
                        "ao_padding_seconds", ao_substage_started
                    )
                    ao_substage_started = ao_mark(
                        "ao_vjp_topology_seconds", ao_substage_started
                    )
                    ao_mark("ao_remap_seconds", ao_substage_started)
                serial_chunk_indices = ()
            for chunk_index in serial_chunk_indices:
                ao_substage_started = time.perf_counter()
                point_indices = chunk_point_indices[chunk_index]
                start = chunk_offsets[chunk_index]
                stop = min(
                    point_count, start + self.coordinate_tile_points
                )
                local_coordinates = (
                    coordinates[0].index_select(0, point_indices)
                    if global_spatial_chunks
                    else coordinates[0, start:stop]
                )
                chunk_coordinates = []
                if reuse_topology:
                    cached_chunk = topology_cache["chunks"][chunk_index]
                    chunk_shell_plans = cached_chunk["shell_plans"]
                    chunk_translations = cached_chunk["translations"]
                    gaussian_batch_plan = cached_chunk["gaussian_batch_plan"]
                    chunk_coordinates = [
                        local_coordinates - translation
                        for translation in chunk_translations
                    ]
                else:
                    chunk_shell_plans = []
                    chunk_translations = []
                    admission_cutoffs = self.compact_cutoffs.to(positions)
                    if topology_skin > 0.0:
                        admission_cutoffs = admission_cutoffs + topology_skin
                    for translation in translations:
                        shifted = local_coordinates - translation
                        if ao_topology_mode == "shell":
                            shell_plan = build_shell_invariant_compact_plan(
                                self.template.basis,
                                positions[0],
                                local_coordinates,
                                self.template.parent_atoms.index_select(
                                    0, point_indices
                                ),
                                admission_cutoffs,
                                self.compact_switch_widths.to(positions),
                                image_translation=translation,
                                shell_group_metadata=shell_group_metadata,
                            )
                        else:
                            shell_plan = build_compact_shell_plan(
                                self.template.basis,
                                positions[0],
                                shifted,
                                admission_cutoffs,
                                self.compact_switch_widths.to(positions),
                                shell_group_metadata=shell_group_metadata,
                            )
                        if shell_plan.active_point_shell_pairs == 0:
                            continue
                        # The skin expands only the discrete candidate list.
                        # AO values and derivatives retain the qualified
                        # physical compact envelope exactly.
                        shell_plan = replace(
                            shell_plan,
                            cutoffs=self.compact_cutoffs.to(positions),
                        )
                        chunk_coordinates.append(shifted)
                        chunk_shell_plans.append(shell_plan)
                        chunk_translations.append(translation)
                ao_substage_started = ao_mark(
                    "ao_plan_seconds", ao_substage_started
                )
                if not chunk_shell_plans:
                    raise RuntimeError(
                        "periodic learned-Hartree chunk has no active AOs"
                    )
                if not reuse_topology:
                    gaussian_batch_plan = compile_compact_gaussian_batch_plan(
                        self.template.basis, tuple(chunk_shell_plans)
                    )
                maximum_job_points = max(
                    row.shape[0] for row in chunk_coordinates
                )
                padded_coordinates = torch.stack(
                    [
                        torch.nn.functional.pad(
                            row,
                            (0, 0, 0, maximum_job_points - row.shape[0]),
                        )
                        for row in chunk_coordinates
                    ]
                )
                job_atom_coordinates = positions[:1].expand(
                    len(chunk_shell_plans), -1, -1
                ).contiguous()
                support_topology = (
                    cached_chunk.get("support_topology")
                    if reuse_topology
                    else None
                )
                raw_support_fused = bool(
                    reuse_topology
                    and direct_support_only
                    and direct_support_coefficients is not None
                    and support_topology is not None
                    and os.environ.get(
                        "NAO_FUSED_DIRECT_GAUSSIAN_SUPPORT_COLLOCATION", "0"
                    )
                    == "1"
                )
                topology_only_direct_support = bool(
                    not reuse_topology
                    and direct_support_only
                    and direct_support_coefficients is not None
                    and os.environ.get(
                        "NAO_FUSED_DIRECT_GAUSSIAN_SUPPORT_COLLOCATION", "0"
                    )
                    == "1"
                )
                if direct_support_only and direct_support_coefficients is not None:
                    if raw_support_fused:
                        direct_gaussian_support_hits += 1
                    else:
                        direct_gaussian_support_misses += 1
                chunk_blocks = None
                if not raw_support_fused and not topology_only_direct_support:
                    chunk_blocks = eval_compact_gaussian_batch_blocks(
                        self.template.basis,
                        job_atom_coordinates,
                        padded_coordinates,
                        tuple(chunk_shell_plans),
                        batch_plan=gaussian_batch_plan,
                    )
                ao_substage_started = ao_mark(
                    "ao_evaluation_seconds", ao_substage_started
                )
                combined_blocks = None
                if topology_only_direct_support:
                    combined_blocks = _gaussian_batch_topology_blocks(
                        gaussian_batch_plan,
                        dtype=self.padded_local_dtype,
                    )
                elif not raw_support_fused:
                    combined_blocks = _concatenate_compact_ao_blocks(
                        chunk_blocks
                    )
                    if combined_blocks.values[0].dtype != self.padded_local_dtype:
                        combined_blocks = replace(
                            combined_blocks,
                            values=tuple(
                                value.to(dtype=self.padded_local_dtype)
                                for value in combined_blocks.values
                            ),
                            gradients=tuple(
                                value.to(dtype=self.padded_local_dtype)
                                for value in combined_blocks.gradients
                            ),
                        )
                ao_substage_started = ao_mark(
                    "ao_coo_seconds", ao_substage_started
                )
                local_point_count = int(point_indices.numel())
                if reuse_topology:
                    local_plan = (
                        None
                        if direct_support_only
                        else materialize_padded_local_grid_batches(
                            combined_blocks,
                            cached_chunk["topology"],
                        )
                    )
                    local_image_plans = cached_chunk["image_plans"]
                else:
                    point, local_ao, value, gradient = compact_blocks_to_coo(
                        self.template.basis, combined_blocks
                    )
                    if point.numel() == 0:
                        raise RuntimeError(
                            "periodic learned-Hartree chunk has no AO payload"
                        )
                    local_plan = _padded_periodic_plan_from_coo(
                        point=point,
                        ao=local_ao,
                        value=value.to(dtype=self.padded_local_dtype),
                        gradient=gradient.to(dtype=self.padded_local_dtype),
                        point_count=local_point_count,
                        nao=nao,
                        # Keep the already-qualified 32-point production cap,
                        # but honor a smaller requested contraction tile.  A
                        # local AO set is the union over every point in this
                        # batch; ignoring ``contraction_tile_points`` here
                        # made that union unnecessarily wide and prevented
                        # W16 -> W32 locality studies from changing the actual
                        # execution topology.
                        batch_size=min(
                            self.contraction_tile_points,
                            32,
                            local_point_count,
                        ),
                        point_order=(
                            torch.arange(
                                local_point_count,
                                dtype=torch.long,
                                device=coordinates.device,
                            )
                            if global_spatial_chunks
                            else _spatial_order(local_coordinates)
                        ),
                    )
                ao_substage_started = ao_mark(
                    "ao_padding_seconds", ao_substage_started
                )
                if not reuse_topology:
                    stripped_plan = strip_padded_local_grid_payload(
                        replace(local_plan, density_buckets=())
                    )
                    local_image_plans = _native_periodic_vjp_image_plans(
                        self.template.basis,
                        stripped_plan,
                        tuple(chunk_shell_plans),
                        tuple(chunk_translations),
                    )
                    topology = compile_padded_local_grid_topology(
                        self.template.basis,
                        combined_blocks,
                        strip_padded_local_grid_payload(local_plan),
                    )
                    support_topology = None
                    if direct_support_coefficients is not None:
                        support_topology = (
                            compile_padded_support_collocation_topology(
                                self.template.basis,
                                combined_blocks,
                                topology, direct_support_coefficients
                            )
                        )
                    chunk_contexts.append(
                        {
                            "shell_plans": tuple(chunk_shell_plans),
                            "translations": tuple(chunk_translations),
                            "gaussian_batch_plan": gaussian_batch_plan,
                            "image_plans": local_image_plans,
                            "topology": topology,
                            **(
                                {"support_topology": support_topology}
                                if support_topology is not None
                                else {}
                            ),
                            **(
                                {
                                    "point_indices": point_indices.detach().clone()
                                }
                                if global_spatial_chunks
                                else {}
                            ),
                        }
                    )
                if direct_support_coefficients is not None:
                    if support_topology is None:
                        support_topology = (
                            compile_padded_support_collocation_topology(
                                self.template.basis,
                                combined_blocks,
                                cached_chunk["topology"],
                                direct_support_coefficients,
                            )
                        )
                        cached_chunk["support_topology"] = support_topology
                    if raw_support_fused or topology_only_direct_support:
                        direct_plan = materialize_direct_gaussian_support_collocation(
                            padded_coordinates,
                            job_atom_coordinates,
                            gaussian_batch_plan,
                            chunk_shell_plans[0].cutoffs,
                            chunk_shell_plans[0].switch_widths,
                            direct_support_coefficients,
                            support_topology,
                        )
                    else:
                        direct_plan = materialize_padded_support_collocation(
                            combined_blocks,
                            direct_support_coefficients,
                            support_topology,
                        )
                    direct_support_chunk_plans.append(
                        _remap_padded_grid_points(
                            direct_plan, point_indices, point_count
                        )
                    )
                ao_substage_started = ao_mark(
                    "ao_vjp_topology_seconds", ao_substage_started
                )
                if not direct_support_only:
                    chunk_plans.append(
                        _remap_padded_grid_points(
                            local_plan, point_indices, point_count
                        )
                    )
                chunk_image_plans.append(
                    tuple(
                        (
                            translation,
                            _remap_padded_grid_points(
                                image_plan, point_indices, point_count
                            ),
                        )
                        for translation, image_plan in local_image_plans
                    )
                )
                ao_mark("ao_remap_seconds", ao_substage_started)
            if not reuse_topology and topology_skin > 0.0:
                self._padded_local_topology_cache = {
                    "mode": ao_topology_mode,
                    "positions": positions[0].detach().clone(),
                    "coordinates": coordinates[0].detach().clone(),
                    "chunks": tuple(chunk_contexts),
                    **(
                        {
                            "support_pattern": (
                                direct_support_pattern.detach().clone()
                            )
                        }
                        if direct_support_pattern is not None
                        else {}
                    ),
                }
            exemplar = (
                direct_support_chunk_plans[0].values
                if direct_support_only
                else chunk_plans[0].values
            )
            empty_long = torch.empty(
                0, 0, dtype=torch.long, device=coordinates.device
            )
            empty_bool = torch.empty(
                0, 0, dtype=torch.bool, device=coordinates.device
            )
            empty_valid = torch.empty(
                0, dtype=torch.long, device=coordinates.device
            )
            local_grid = None
            if not direct_support_only:
                local_grid = PaddedLocalGridBatches(
                    points=empty_long,
                    point_mask=empty_bool,
                    ao_indices=empty_long,
                    ao_mask=empty_bool,
                    values=exemplar.new_empty(0, 0, 0),
                    gradients=exemplar.new_empty(0, 0, 3, 0),
                    point_count=point_count,
                    nao=nao,
                    batch_size=min(
                        self.contraction_tile_points,
                        32,
                        point_count,
                    ),
                    valid_flat_indices=empty_valid,
                    valid_points=empty_valid,
                    density_buckets=tuple(chunk_plans),
                )
            direct_support_grid = None
            if direct_support_coefficients is not None:
                if len(direct_support_chunk_plans) != len(chunk_point_indices):
                    raise RuntimeError(
                        "direct support collocation omitted a spatial chunk"
                    )
                support_exemplar = direct_support_chunk_plans[0].values
                support_rank = int(direct_support_coefficients.shape[1])
                direct_support_grid = PaddedLocalGridBatches(
                    points=empty_long,
                    point_mask=empty_bool,
                    ao_indices=empty_long,
                    ao_mask=empty_bool,
                    values=support_exemplar.new_empty(0, 0, 0),
                    gradients=support_exemplar.new_empty(0, 0, 3, 0),
                    point_count=point_count,
                    nao=support_rank,
                    batch_size=min(
                        self.contraction_tile_points,
                        32,
                        point_count,
                    ),
                    valid_flat_indices=empty_valid,
                    valid_points=empty_valid,
                    density_buckets=tuple(direct_support_chunk_plans),
                )
            native_ao_vjp_images = tuple(chunk_image_plans)
            sentinel = exemplar.new_empty((), dtype=torch.float32)
            ao_rows = [sentinel.new_empty(0, nao)]
            gradient_rows = [sentinel.new_empty(0, 3, nao)]
        elif self.periodic_ao_backend == "batched-blocks":
            job_coordinates = []
            job_plans = []
            job_frames = []
            job_starts = []
            for frame in range(batch):
                for start in range(
                    0, point_count, self.coordinate_tile_points
                ):
                    stop = min(
                        point_count, start + self.coordinate_tile_points
                    )
                    local_coordinates = coordinates[frame, start:stop]
                    for translation in translations:
                        shifted = local_coordinates - translation
                        plan = build_compact_shell_plan(
                            self.template.basis,
                            positions[frame],
                            shifted,
                            self.compact_cutoffs.to(positions),
                            self.compact_switch_widths.to(positions),
                            shell_group_metadata=shell_group_metadata,
                        )
                        if plan.active_point_shell_pairs == 0:
                            continue
                        job_coordinates.append(shifted)
                        job_plans.append(plan)
                        job_frames.append(frame)
                        job_starts.append(start)
            if not job_plans:
                raise RuntimeError(
                    "periodic learned-Hartree grid has no active AOs"
                )
            maximum_job_points = max(row.shape[0] for row in job_coordinates)
            padded_coordinates = torch.stack(
                [
                    torch.nn.functional.pad(
                        row,
                        (0, 0, 0, maximum_job_points - row.shape[0]),
                    )
                    for row in job_coordinates
                ]
            )
            job_frame_tensor = torch.as_tensor(
                job_frames, dtype=torch.long, device=positions.device
            )
            job_atom_coordinates = positions.index_select(
                0, job_frame_tensor
            )
            job_blocks = eval_compact_gaussian_batch_blocks(
                self.template.basis,
                job_atom_coordinates,
                padded_coordinates,
                tuple(job_plans),
            )
            flat_indices = []
            flat_values = []
            flat_gradients = []
            local_entries: dict[
                tuple[int, int],
                tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
            ] = {}
            for frame, start, blocks in zip(
                job_frames, job_starts, job_blocks, strict=True
            ):
                point, local_ao, value, gradient = compact_blocks_to_coo(
                    self.template.basis, blocks
                )
                if point.numel() == 0:
                    continue
                if self.periodic_ao_backend == "padded-local":
                    point_rows, ao_rows_local, value_rows, gradient_rows_local = (
                        local_entries.setdefault(
                            (int(frame), int(start)), ([], [], [], [])
                        )
                    )
                    point_rows.append(point)
                    ao_rows_local.append(local_ao)
                    value_rows.append(value)
                    gradient_rows_local.append(gradient)
                else:
                    flat_indices.append(
                        ((frame * point_count + start + point) * nao + local_ao)
                    )
                    flat_values.append(value)
                    flat_gradients.append(gradient)
            if self.periodic_ao_backend == "padded-local":
                if batch != 1:
                    raise NotImplementedError(
                        "periodic padded-local inference currently requires batch one"
                    )
                chunk_plans = []
                for (_frame, start), (
                    point_rows,
                    ao_rows_local,
                    value_rows,
                    gradient_rows_local,
                ) in sorted(local_entries.items()):
                    stop = min(point_count, start + self.coordinate_tile_points)
                    local_point_count = stop - start
                    local_plan = _padded_periodic_plan_from_coo(
                        point=torch.cat(point_rows),
                        ao=torch.cat(ao_rows_local),
                        # Compact AO fields are a numerical quadrature
                        # boundary, not the variational SCF matrix
                        # representation.  FP32 activates tensor-core local
                        # GEMMs; assembled SCF matrices remain FP64.
                        value=torch.cat(value_rows).to(
                            dtype=self.padded_local_dtype
                        ),
                        gradient=torch.cat(gradient_rows_local).to(
                            dtype=self.padded_local_dtype
                        ),
                        point_count=local_point_count,
                        nao=nao,
                        batch_size=min(32, local_point_count),
                        point_order=_spatial_order(
                            coordinates[0, start:stop]
                        ),
                    )
                    chunk_plans.append(
                        _remap_padded_grid_points(
                            local_plan,
                            torch.arange(
                                start,
                                stop,
                                dtype=torch.long,
                                device=coordinates.device,
                            ),
                            point_count,
                        )
                    )
                exemplar = chunk_plans[0].values
                empty_long = torch.empty(
                    0, 0, dtype=torch.long, device=coordinates.device
                )
                empty_bool = torch.empty(
                    0, 0, dtype=torch.bool, device=coordinates.device
                )
                empty_valid = torch.empty(
                    0, dtype=torch.long, device=coordinates.device
                )
                local_grid = PaddedLocalGridBatches(
                    points=empty_long,
                    point_mask=empty_bool,
                    ao_indices=empty_long,
                    ao_mask=empty_bool,
                    values=exemplar.new_empty(0, 0, 0),
                    gradients=exemplar.new_empty(0, 0, 3, 0),
                    point_count=point_count,
                    nao=nao,
                    batch_size=min(32, point_count),
                    valid_flat_indices=empty_valid,
                    valid_points=empty_valid,
                    density_buckets=tuple(chunk_plans),
                )
                # The physical AO boundary resides entirely in ``local_grid``.
                # Shape-valid empty sentinels keep PreparedGridBatch's public
                # contract stable without materializing [point,global-AO].
                sentinel = exemplar.new_empty((), dtype=torch.float32)
                ao_rows = [sentinel.new_empty(0, nao)]
                gradient_rows = [sentinel.new_empty(0, 3, nao)]
            else:
                index = torch.cat(flat_indices)
                value = torch.cat(flat_values)
                gradient = torch.cat(flat_gradients)
                flat_ao = value.new_zeros(batch * point_count * nao).index_add(
                    0, index, value
                )
                flat_gradient = gradient.new_zeros(
                    batch * point_count * nao, 3
                ).index_add(0, index, gradient)
                ao_rows = list(flat_ao.reshape(batch, point_count, nao))
                gradient_rows = list(
                    flat_gradient.reshape(batch, point_count, nao, 3).permute(
                        0, 1, 3, 2
                    )
                )
        elif self.periodic_ao_backend == "dense":
            dense_ao = coordinates.new_zeros(batch, point_count, nao)
            dense_gradient = coordinates.new_zeros(
                batch, 3, point_count, nao
            )
            for translation in translations:
                shifted = coordinates - translation
                plans = tuple(
                    build_compact_shell_plan(
                        self.template.basis,
                        positions[frame],
                        shifted[frame],
                        self.compact_cutoffs.to(positions),
                        self.compact_switch_widths.to(positions),
                        shell_group_metadata=shell_group_metadata,
                    )
                    for frame in range(batch)
                )
                if not any(plan.active_point_shell_pairs for plan in plans):
                    continue
                local_ao, local_gradient = eval_compact_gaussian_batch_dense(
                    self.template.basis, positions, shifted, plans
                )
                dense_ao = dense_ao + local_ao
                dense_gradient = dense_gradient + local_gradient
            ao_rows = [dense_ao[frame] for frame in range(batch)]
            gradient_rows = [
                dense_gradient[frame].permute(1, 0, 2)
                for frame in range(batch)
            ]
        else:
            for frame in range(batch):
                flat_indices = []
                flat_values = []
                flat_gradients = []
                for start in range(0, point_count, self.coordinate_tile_points):
                    stop = min(point_count, start + self.coordinate_tile_points)
                    local_coordinates = coordinates[frame, start:stop]
                    for translation in translations:
                        plan = build_compact_shell_plan(
                            self.template.basis,
                            positions[frame],
                            local_coordinates - translation,
                            self.compact_cutoffs.to(positions),
                            self.compact_switch_widths.to(positions),
                            shell_group_metadata=shell_group_metadata,
                        )
                        if plan.active_point_shell_pairs == 0:
                            continue
                        blocks = eval_compact_gaussian_batch_blocks(
                            self.template.basis,
                            positions[frame : frame + 1],
                            (local_coordinates - translation).unsqueeze(0),
                            (plan,),
                        )[0]
                        point, ao, value, gradient = compact_blocks_to_coo(
                            self.template.basis, blocks
                        )
                        if point.numel() == 0:
                            continue
                        flat_indices.append((point + start) * nao + ao)
                        flat_values.append(value)
                        flat_gradients.append(gradient)
                if not flat_indices:
                    raise RuntimeError(
                        "periodic learned-Hartree grid has no active AOs"
                    )
                index = torch.cat(flat_indices)
                value = torch.cat(flat_values)
                gradient = torch.cat(flat_gradients)
                flat_ao = value.new_zeros(point_count * nao).index_add(
                    0, index, value
                )
                flat_gradient = gradient.new_zeros(
                    point_count * nao, 3
                ).index_add(0, index, gradient)
                ao_rows.append(flat_ao.reshape(point_count, nao))
                gradient_rows.append(
                    flat_gradient.reshape(point_count, nao, 3).transpose(1, 2)
                )
        if self.profile_prepare_stages:
            if positions.is_cuda:
                torch.cuda.synchronize(positions.device)
            stage_seconds["ao_compact_evaluation_seconds"] = (
                time.perf_counter() - ao_build_started
            )
            stage_seconds["ao_direct_gaussian_support_hits"] = float(
                direct_gaussian_support_hits
            )
            stage_seconds["ao_direct_gaussian_support_misses"] = float(
                direct_gaussian_support_misses
            )
            stage_seconds["ao_topology_reused"] = float(ao_topology_reused)
            stage_seconds["ao_topology_motion_bohr"] = float(
                ao_topology_motion_bohr
            )
        ao = stage("ao_stack_seconds", lambda: torch.stack(ao_rows))
        ao_gradient = stage(
            "ao_gradient_stack_seconds", lambda: torch.stack(gradient_rows)
        )
        atomic_sizes = torch.bincount(
            self.template.parent_atoms,
            minlength=positions.shape[1],
        )
        self.last_prepare_stage_seconds = stage_seconds
        self.last_prepare_stage_seconds.update(self.last_grid_stage_seconds)
        return PreparedGridBatch(
            ao=ao,
            ao_gradient=ao_gradient,
            coordinates=coordinates,
            grid_weights=weights,
            atomic_grid_weights=raw_weights,
            atomic_grid_sizes=atomic_sizes,
            positions=positions,
            point_counts=(point_count,) * batch,
            local_grid=local_grid,
            direct_support_grid=(
                direct_support_grid
                if self.periodic_ao_backend == "padded-local"
                else None
            ),
            direct_support_coefficients=direct_support_coefficients,
            native_ao_vjp_images=native_ao_vjp_images,
        )

    @staticmethod
    def density_and_gradient_from_prepared_batch(
        density: torch.Tensor,
        prepared: PreparedGridBatch,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Contract one shared AO boundary into density and its first jet."""

        if density.ndim != 3 or prepared.ao.ndim != 3:
            raise ValueError("periodic prepared XC needs batched density and AO tensors")
        if prepared.ao.shape[0] not in {1, density.shape[0]}:
            raise ValueError("periodic prepared XC batch dimensions differ")
        if getattr(prepared, "local_grid", None) is not None:
            rho, gradient = contract_density_first_jet_groups_padded(
                density, prepared.local_grid
            )
            return rho, gradient
        ao = prepared.ao.to(density)
        ao_gradient = prepared.ao_gradient.to(density)
        if ao.shape[0] == 1 and density.shape[0] != 1:
            ao = ao.expand(density.shape[0], -1, -1)
            ao_gradient = ao_gradient.expand(density.shape[0], -1, -1, -1)
        projected = torch.bmm(ao, density)
        rho = torch.sum(projected * ao.to(projected), dim=-1)
        gradient = 2.0 * torch.einsum(
            "bpa,bpxa->bpx", projected, ao_gradient.to(projected)
        )
        return rho, gradient

    @staticmethod
    def energy_from_density_gradient_batch(
        rho: torch.Tensor,
        gradient: torch.Tensor,
        prepared: PreparedGridBatch,
    ) -> torch.Tensor:
        """Evaluate revPBE from an already-contracted density first jet."""

        if gradient.shape != (*rho.shape, 3):
            raise ValueError("periodic density gradient has the wrong shape")
        sigma = gradient.square().sum(dim=-1)
        weights = prepared.grid_weights.reshape_as(rho).to(rho)
        energy_density = weights * revpbe_energy_density(rho, sigma)
        # The deployed point fields are intentionally FP32, but a total XC
        # energy is a reduction over tens of thousands of points.  Keep an
        # opt-in FP64 accumulator for force/energy finite-difference
        # qualification without changing either the point algebra or its
        # derivatives.
        accumulation_dtype = (
            torch.float64
            if os.environ.get("NAO_HXC_ENERGY_ACCUMULATION_FP64", "0") == "1"
            else None
        )
        return torch.sum(
            energy_density, dim=-1, dtype=accumulation_dtype
        )

    @staticmethod
    def energy_point_adjoints_from_density_gradient_batch(
        rho: torch.Tensor,
        gradient: torch.Tensor,
        prepared: PreparedGridBatch,
        *,
        create_graph: bool = False,
        retain_graph: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return XC energy and its pointwise ``rho``/``grad rho`` adjoints.

        SCF already owns a materialized AO boundary.  Differentiating this
        tiny point functional and assembling its AO cotangent directly avoids
        a second reverse through the dense AO-density contraction.
        """

        del retain_graph
        sigma = gradient.square().sum(dim=-1)
        energy_density, v_density, v_sigma = (
            revpbe_energy_density_and_first_derivatives(rho, sigma)
        )
        weights = prepared.grid_weights.reshape_as(rho).to(rho)
        accumulation_dtype = (
            torch.float64
            if os.environ.get("NAO_HXC_ENERGY_ACCUMULATION_FP64", "0") == "1"
            else None
        )
        energy = torch.sum(
            weights * energy_density,
            dim=-1,
            dtype=accumulation_dtype,
        )
        rho_adjoint = weights * v_density
        gradient_adjoint = (
            2.0 * weights[..., None] * v_sigma[..., None] * gradient
        )
        if not create_graph:
            rho_adjoint = rho_adjoint.detach()
            gradient_adjoint = gradient_adjoint.detach()
        return energy, rho_adjoint, gradient_adjoint

    @staticmethod
    def fock_from_point_adjoints_batch(
        rho_adjoint: torch.Tensor,
        gradient_adjoint: torch.Tensor,
        prepared: PreparedGridBatch,
    ) -> torch.Tensor:
        """Pull point-density first-jet adjoints back to symmetric AO space."""

        if getattr(prepared, "local_grid", None) is not None:
            matrices = []
            for direction in range(int(rho_adjoint.shape[0])):
                matrix = assemble_local_potential_padded(
                    prepared.local_grid,
                    torch.ones_like(rho_adjoint[direction]),
                    rho_adjoint[direction],
                    gradient_field=gradient_adjoint[direction],
                    accumulation_backend="triton",
                )
                matrices.append(matrix.to(rho_adjoint))
            return torch.stack(matrices)
        ao = prepared.ao.to(rho_adjoint)
        ao_gradient = prepared.ao_gradient.to(rho_adjoint)
        if ao.shape[0] == 1 and rho_adjoint.shape[0] != 1:
            ao = ao.expand(rho_adjoint.shape[0], -1, -1)
            ao_gradient = ao_gradient.expand(
                rho_adjoint.shape[0], -1, -1, -1
            )
        right = rho_adjoint[..., None] * ao + 2.0 * torch.einsum(
            "bpx,bpxa->bpa", gradient_adjoint, ao_gradient
        )
        fock = torch.bmm(ao.transpose(1, 2), right)
        return 0.5 * (fock + fock.transpose(1, 2))

    @staticmethod
    def operator_action_from_point_adjoints_batch(
        rho_adjoint: torch.Tensor,
        gradient_adjoint: torch.Tensor,
        prepared: PreparedGridBatch,
        coefficients: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the symmetric point operator to selected AO columns."""

        if getattr(prepared, "local_grid", None) is not None:
            if rho_adjoint.shape[0] != 1:
                raise NotImplementedError(
                    "periodic padded-local operator action requires batch one"
                )
            action = apply_local_potential_padded(
                prepared.local_grid,
                torch.ones_like(rho_adjoint[0]),
                rho_adjoint[0],
                coefficients,
                gradient_field=gradient_adjoint[0],
            )
            return action.to(rho_adjoint).unsqueeze(0)
        matrix = PeriodicAtomicXCGridFunctional.fock_from_point_adjoints_batch(
            rho_adjoint,
            gradient_adjoint,
            prepared,
        )
        return matrix @ coefficients.unsqueeze(0)

    @staticmethod
    def energy_from_prepared_batch(
        density: torch.Tensor,
        prepared: PreparedGridBatch,
    ) -> torch.Tensor:
        """Evaluate revPBE from an already-materialized periodic AO boundary.

        Periodic joint J+XC training needs the same physical 16/8 points for
        both operators.  Reusing this boundary avoids a second controller,
        Becke and AO evaluation and, more importantly, guarantees that the J
        and XC force derivatives see precisely the same moving quadrature.
        """

        rho, gradient = (
            PeriodicAtomicXCGridFunctional.density_and_gradient_from_prepared_batch(
                density, prepared
            )
        )
        return PeriodicAtomicXCGridFunctional.energy_from_density_gradient_batch(
            rho, gradient, prepared
        )

    def _energy_sparse_tile_batch(
        self,
        density: torch.Tensor,
        positions: torch.Tensor,
        coordinates: torch.Tensor,
        weights: torch.Tensor,
        image_translations: torch.Tensor,
    ) -> torch.Tensor:
        """Fused-launch, sparse-locality energy for one geometry-batch tile."""

        batch, point_count = coordinates.shape[:2]
        point_parts: list[list[torch.Tensor]] = [[] for _ in range(batch)]
        ao_parts: list[list[torch.Tensor]] = [[] for _ in range(batch)]
        value_parts: list[list[torch.Tensor]] = [[] for _ in range(batch)]
        gradient_parts: list[list[torch.Tensor]] = [[] for _ in range(batch)]
        for translation in image_translations:
            shifted = coordinates - translation
            plans = tuple(
                build_compact_shell_plan(
                    self.template.basis,
                    positions[frame],
                    shifted[frame],
                    self.compact_cutoffs.to(positions),
                    self.compact_switch_widths.to(positions),
                )
                for frame in range(batch)
            )
            if not any(plan.active_point_shell_pairs for plan in plans):
                continue
            blocks = eval_compact_gaussian_batch_blocks(
                self.template.basis, positions, shifted, plans
            )
            for frame, local_blocks in enumerate(blocks):
                point, ao, value, gradient = compact_blocks_to_coo(
                    self.template.basis, local_blocks
                )
                if point.numel() == 0:
                    continue
                point_parts[frame].append(point)
                ao_parts[frame].append(ao)
                value_parts[frame].append(value)
                gradient_parts[frame].append(gradient)

        energies = []
        for frame in range(batch):
            if not point_parts[frame]:
                raise RuntimeError("periodic XC batch tile has no active compact AOs")
            plan = _padded_periodic_plan_from_coo(
                point=torch.cat(point_parts[frame]),
                ao=torch.cat(ao_parts[frame]),
                value=torch.cat(value_parts[frame]),
                gradient=torch.cat(gradient_parts[frame]),
                point_count=point_count,
                nao=self.template.basis.nao,
                batch_size=min(self.contraction_tile_points, point_count),
            )
            # The locality planner may replace the root floating payload by
            # shape-only storage and place the live AO values in width-bucketed
            # leaves.  That is essential for bounded W32 memory, but the native
            # B2 training path historically consumed only the root.  Reading a
            # shape-only root silently produced a zero XC functional whenever a
            # tile contained more than one active-width bucket.  Contract every
            # live leaf and scatter its physical point rows back into the tile;
            # the one-bucket case remains the original calculation exactly.
            rho, gradient = _density_first_jet_from_padded_plan(
                density[frame], plan
            )
            sigma = gradient.square().sum(dim=-1)
            energies.append(
                torch.dot(
                    weights[frame], revpbe_energy_density(rho, sigma)
                )
            )
        return torch.stack(energies)

    def energy_batch(
        self,
        density: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Return independent XC energies for a native homogeneous batch.

        The expensive geometry controller is evaluated once for the complete
        batch.  Each compact-AO frame is then rematerialized independently so
        its sparse local plans are preserved and no dense ``point x nao``
        image tensor is introduced.  The returned vector still defines one
        coherent native-batch objective and one optimizer update.
        """

        if density.ndim != 3 or positions.ndim != 3:
            raise ValueError("periodic XC batch inputs need rank three")
        if density.shape[0] != positions.shape[0]:
            raise ValueError("periodic XC density and geometry batches differ")
        coordinates, weights, _diagnostics = self.grid_batch(positions)

        orders = torch.stack(
            [_spatial_order(coordinates[frame]) for frame in range(density.shape[0])]
        )
        translations = self._periodic_translations(positions)
        energy = density.new_zeros(density.shape[0])
        for start in range(0, coordinates.shape[1], self.coordinate_tile_points):
            stop = min(coordinates.shape[1], start + self.coordinate_tile_points)
            indices = orders[:, start:stop]
            local_coordinates = torch.gather(
                coordinates,
                1,
                indices[:, :, None].expand(-1, -1, 3),
            )
            local_weights = torch.gather(weights, 1, indices)
            energy = energy + self._energy_sparse_tile_batch(
                density,
                positions,
                local_coordinates,
                local_weights,
                translations,
            )
        return energy

    def energy(
        self,
        density: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        coordinates, weights, _diagnostics = self.grid(positions)
        point_set = _PeriodicPointSet(
            cell=self.cell.to(positions), coordinates=coordinates
        )
        density_map = PeriodicCompactAODensityMap(
            self.template.basis,
            positions,
            point_set,
            self.compact_cutoffs.to(positions),
            self.compact_switch_widths.to(positions),
            coordinate_tile_points=self.coordinate_tile_points,
            contraction_tile_points=self.contraction_tile_points,
        )
        rho, gradient = density_map.density_and_gradient(density)
        sigma = gradient.square().sum(dim=-1)
        return torch.dot(weights, revpbe_energy_density(rho, sigma))

    def energies(
        self,
        densities: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate several densities on one shared learned grid/AO plan.

        This is the exact grouped-density analogue of :meth:`energy`.  It is
        primarily used by the adaptive-basis teacher-Fock control variate,
        whose projected and reference XC matrices share the same geometry.
        """

        if densities.ndim != 3:
            raise ValueError("grouped XC densities need shape [group,nao,nao]")
        coordinates, weights, _diagnostics = self.grid(positions)
        point_set = _PeriodicPointSet(
            cell=self.cell.to(positions), coordinates=coordinates
        )
        density_map = PeriodicCompactAODensityMap(
            self.template.basis,
            positions,
            point_set,
            self.compact_cutoffs.to(positions),
            self.compact_switch_widths.to(positions),
            coordinate_tile_points=self.coordinate_tile_points,
            contraction_tile_points=self.contraction_tile_points,
        )
        rho, gradient = density_map.density_and_gradient_groups(densities)
        sigma = gradient.square().sum(dim=-1)
        energy_density = revpbe_energy_density(rho, sigma)
        return torch.einsum("p,gp->g", weights, energy_density)

    def materialize_vxc(
        self,
        density: torch.Tensor,
        positions: torch.Tensor,
        *,
        create_graph: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        live_density = density.detach().requires_grad_(True)
        energy = self.energy(live_density, positions)
        (fock,) = torch.autograd.grad(
            energy,
            live_density,
            create_graph=create_graph,
            retain_graph=create_graph,
        )
        return 0.5 * (fock + fock.T), energy

    def energy_vxc_force(
        self,
        density: torch.Tensor,
        positions: torch.Tensor,
        *,
        create_graph: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return learned-grid XC energy, AO matrix, and analytic fixed-P force."""

        if not positions.requires_grad:
            raise ValueError("periodic XC force positions must require gradients")
        live_density = density.detach().requires_grad_(True)
        energy = self.energy(live_density, positions)
        vxc, geometry_gradient = torch.autograd.grad(
            energy,
            (live_density, positions),
            create_graph=create_graph,
            retain_graph=create_graph,
        )
        return energy, 0.5 * (vxc + vxc.T), -geometry_gradient


class PeriodicUniformXCFunctional(nn.Module):
    """Dense uniform-grid revPBE authority for a fixed periodic AO basis.

    This class is deliberately independent of the learned quadrature.  It is
    used to materialize the dense XC energy, AO matrix, and fixed-density
    analytic force that define the teacher residual for grid-controller
    training.  The Cartesian mesh is fixed in fractional cell coordinates;
    only the periodic AO image sum moves with the nuclei.
    """

    def __init__(
        self,
        basis,
        cell: torch.Tensor,
        mesh_shape: tuple[int, int, int],
        *,
        compact_relative_amplitude: float = 1.0e-9,
        compact_maximum_radius: float = 18.0,
        coordinate_tile_points: int = 4096,
        contraction_tile_points: int = 32,
    ):
        super().__init__()
        from model.nao.periodic_grid_poisson import (
            build_periodic_poisson_mesh,
        )

        self.basis = basis
        self.register_buffer("cell", torch.as_tensor(cell))
        self.mesh_shape = tuple(int(value) for value in mesh_shape)
        self.compact_relative_amplitude = float(compact_relative_amplitude)
        self.compact_maximum_radius = float(compact_maximum_radius)
        self.coordinate_tile_points = int(coordinate_tile_points)
        self.contraction_tile_points = int(contraction_tile_points)
        self._build_periodic_poisson_mesh = build_periodic_poisson_mesh
        cutoffs, widths = derive_shell_cutoffs(
            basis,
            relative_amplitude=self.compact_relative_amplitude,
            maximum_radius=self.compact_maximum_radius,
        )
        self.register_buffer("compact_cutoffs", cutoffs)
        self.register_buffer("compact_switch_widths", widths)
        self.last_density_map: PeriodicCompactAODensityMap | None = None
        self.last_density: torch.Tensor | None = None
        self.last_gradient: torch.Tensor | None = None

    def _density_map(self, positions: torch.Tensor) -> PeriodicCompactAODensityMap:
        mesh = self._build_periodic_poisson_mesh(
            self.cell.to(positions), self.mesh_shape
        )
        return PeriodicCompactAODensityMap(
            self.basis,
            positions,
            mesh,
            self.compact_cutoffs.to(positions),
            self.compact_switch_widths.to(positions),
            coordinate_tile_points=self.coordinate_tile_points,
            contraction_tile_points=self.contraction_tile_points,
        )

    def energy(self, density: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        density_map = self._density_map(positions)
        rho, gradient = density_map.density_and_gradient(density)
        sigma = gradient.square().sum(dim=-1)
        energy = density_map.mesh.volume_element * revpbe_energy_density(
            rho, sigma
        ).sum()
        self.last_density_map = density_map
        self.last_density = rho
        self.last_gradient = gradient
        return energy

    def energy_vxc_force(
        self,
        density: torch.Tensor,
        positions: torch.Tensor,
        *,
        create_graph: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return dense XC energy, AO matrix, and analytic fixed-P force."""

        if not positions.requires_grad:
            raise ValueError("periodic XC force positions must require gradients")
        live_density = density.detach().requires_grad_(True)
        if create_graph:
            energy = self.energy(live_density, positions)
            vxc, geometry_gradient = torch.autograd.grad(
                energy,
                (live_density, positions),
                create_graph=True,
                retain_graph=True,
            )
            return energy, 0.5 * (vxc + vxc.T), -geometry_gradient

        # Dense targets are constants during controller training.  Reverse
        # each spatial tile immediately so the uniform-mesh AO graph never
        # spans the complete W16 cell.
        density_map = self._density_map(positions)
        energy = density.new_zeros(())
        vxc = torch.zeros_like(density)
        geometry_gradient = torch.zeros_like(positions)
        dvol = density_map.mesh.volume_element
        for _points, rho, gradient in density_map.density_and_gradient_tiles(
            live_density
        ):
            sigma = gradient.square().sum(dim=-1)
            tile_energy = dvol * revpbe_energy_density(rho, sigma).sum()
            tile_vxc, tile_geometry_gradient = torch.autograd.grad(
                tile_energy,
                (live_density, positions),
                retain_graph=False,
                create_graph=False,
            )
            energy = energy + tile_energy.detach()
            vxc = vxc + tile_vxc.detach()
            geometry_gradient = geometry_gradient + tile_geometry_gradient.detach()
        self.last_density_map = density_map
        self.last_density = None
        self.last_gradient = None
        return energy, 0.5 * (vxc + vxc.T), -geometry_gradient
