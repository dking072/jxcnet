"""Spatial batches and local AO-pair contractions for compact orbitals."""

from __future__ import annotations

from dataclasses import dataclass, replace
import os

import torch
from torch.utils.checkpoint import checkpoint

from model.nao.compact import CompactAOBlocks
from model.nao.block_matrix import BlockDiagonalAOMatrix


def _padded_compute_dtype(dtype: torch.dtype) -> torch.dtype:
    """Arithmetic dtype for a compact AO payload storage dtype.

    Half precision is useful as an immutable field-storage format on large
    cells, but the density/Fock contractions remain FP32.  Keeping this
    choice here prevents a storage optimization from silently changing the
    numerical SCF contract.
    """

    return torch.float32 if dtype in {torch.float16, torch.bfloat16} else dtype


def _runtime_width_bucket() -> int:
    """Return the general AO/support-width bucket used by local kernels.

    A warp-sized default minimizes padded pair work.  Larger multiples can
    reduce launch fragmentation on large cells; exposing the choice as an
    execution-policy knob lets deployment tune that tradeoff without changing
    the physical compact-support topology.
    """

    width = int(os.environ.get("NAO_LOCAL_GRID_WIDTH_BUCKET", "32"))
    if width < 1 or width % 32:
        raise ValueError("local-grid width bucket must be a positive multiple of 32")
    return width


def _coalesced_fock_root(
    plan: "PaddedLocalGridBatches",
) -> "PaddedLocalGridBatches | None":
    """Return the exact root payload when its bounded scratch is permitted.

    Periodic construction retains one contiguous root payload and exposes
    bounded runtime views through ``density_buckets``.  Dispatching every
    view is memory conservative, but incurs dozens of small GEMM and scatter
    launches per SCF Fock build.  For a small enough root, execute the same
    algebra as one batched contraction.  The opt-in budget is expressed in
    MiB and estimates the ``[batch, AO, AO]`` FP32 output plus its much smaller
    right-hand AO field.  A zero budget preserves the conservative execution
    exactly.

    Descriptor-only component roots have no payload and are never eligible.
    This criterion depends only on tensor shape and a memory budget, not on a
    molecule, element, or basis name.
    """

    budget_mib = float(os.environ.get("NAO_COALESCED_FOCK_SCRATCH_MIB", "0"))
    if budget_mib <= 0.0 or not plan.density_buckets:
        return None
    if plan.values.ndim != 3 or plan.values.numel() == 0:
        return None
    if plan.values.numel() > 1 and any(
        stride == 0 for stride in plan.values.stride()
    ):
        # Topology templates preserve payload *shapes* with a one-element,
        # zero-stride expanded tensor.  They are descriptor roots, not a
        # coalesced physical field.  Executing one as a fast root silently
        # replaces every AO value by the template sentinel.
        return None
    compute_bytes = torch.empty(
        (), dtype=_padded_compute_dtype(plan.values.dtype)
    ).element_size()
    batch_count, point_tile, maximum_ao = map(int, plan.values.shape)
    scratch_bytes = int(compute_bytes) * batch_count * (
        maximum_ao * maximum_ao + point_tile * maximum_ao
    )
    if scratch_bytes > int(budget_mib * 1024 * 1024):
        return None
    return replace(plan, density_buckets=())


def _coalesced_density_root(
    plan: "PaddedLocalGridBatches",
    group_count: int,
) -> "PaddedLocalGridBatches | None":
    """Return a root payload when its exact density gather fits the budget."""

    budget_mib = float(
        os.environ.get("NAO_COALESCED_DENSITY_SCRATCH_MIB", "0")
    )
    if budget_mib <= 0.0 or not plan.density_buckets:
        return None
    if plan.values.ndim != 3 or plan.values.numel() == 0:
        return None
    if plan.values.numel() > 1 and any(
        stride == 0 for stride in plan.values.stride()
    ):
        return None
    compute_bytes = torch.empty(
        (), dtype=_padded_compute_dtype(plan.values.dtype)
    ).element_size()
    # The dominant allocation is the gathered [group,batch,AO,AO] density.
    # Include the projected [group,batch,point,AO] field in the estimate.
    batch_count, point_tile, maximum_ao = map(int, plan.values.shape)
    scratch_bytes = int(compute_bytes) * int(group_count) * batch_count * (
        maximum_ao * maximum_ao + point_tile * maximum_ao
    )
    if scratch_bytes > int(budget_mib * 1024 * 1024):
        return None
    return replace(plan, density_buckets=())


def _matrix_exemplar(
    matrix: torch.Tensor | BlockDiagonalAOMatrix,
) -> torch.Tensor:
    return matrix.blocks[0] if isinstance(matrix, BlockDiagonalAOMatrix) else matrix


def _gather_local_density(
    density: torch.Tensor | BlockDiagonalAOMatrix,
    indices: torch.Tensor,
    ao_mask: torch.Tensor,
) -> torch.Tensor:
    """Gather tile-local density blocks from dense or component storage."""

    if not isinstance(density, BlockDiagonalAOMatrix):
        return density[indices[:, :, None], indices[:, None, :]]
    if indices.ndim != 2 or ao_mask.shape != indices.shape:
        raise ValueError("padded AO indices/mask have inconsistent shapes")
    if indices.shape[0] == 0 or indices.shape[1] == 0:
        return density.blocks[0].new_zeros(
            indices.shape[0], indices.shape[1], indices.shape[1]
        )
    if not bool(torch.all(ao_mask[:, 0])):
        raise ValueError("every compact AO tile must contain one active AO")
    ao_component = density.block_of_ao[indices]
    local_indices = density.local_of_ao[indices]
    gathered = density.blocks[0].new_zeros(
        indices.shape[0], indices.shape[1], indices.shape[1]
    )
    row_component = ao_component[:, :, None]
    column_component = ao_component[:, None, :]
    pair_mask = ao_mask[:, :, None] & ao_mask[:, None, :]
    pair_mask = pair_mask & (row_component == column_component)
    row_local = local_indices[:, :, None].expand_as(gathered)
    column_local = local_indices[:, None, :].expand_as(gathered)
    for component in torch.unique(ao_component[ao_mask]).tolist():
        selected = pair_mask & (row_component == int(component))
        block = density.blocks[int(component)]
        gathered[selected] = block[
            row_local[selected], column_local[selected]
        ]
    return gathered


def _grouped_density_first_jet(
    values: torch.Tensor,
    gradients: torch.Tensor,
    grouped_density: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate grouped rho/gradient/tau rows through one tile traversal."""

    projected = torch.einsum("bpa,gbac->gbpc", values, grouped_density)
    density = torch.einsum("gbpa,bpa->gbp", projected, values)
    gradient = 2.0 * torch.einsum("gbpa,bpxa->gbpx", projected, gradients)
    derivative_projected = torch.einsum(
        "bpxa,gbac->gbpxc", gradients, grouped_density
    )
    kinetic = 0.5 * torch.einsum(
        "gbpxa,bpxa->gbp", derivative_projected, gradients
    )
    return density, gradient, kinetic


def _padded_valid_indices(
    plan: "PaddedLocalGridBatches",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return static flattened-mask and physical-point indices.

    Boolean indexing launches a data-dependent ``nonzero`` kernel and cannot
    be CUDA-graph captured.  Padded plans are immutable, so materialize these
    indices once during the uncaptured warmup and reuse them thereafter.
    """

    if plan.valid_flat_indices is None or plan.valid_points is None:
        if plan.point_mask.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("padded grid plan must be warmed before CUDA capture")
        flat = torch.nonzero(plan.point_mask.reshape(-1), as_tuple=False).flatten()
        return flat, plan.points.reshape(-1).index_select(0, flat)
    return plan.valid_flat_indices, plan.valid_points


@dataclass(frozen=True)
class LocalGridBatch:
    """One compact point batch and its union of active AOs."""

    points: torch.Tensor
    ao_indices: torch.Tensor
    values: torch.Tensor  # point, local AO
    gradients: torch.Tensor  # point, xyz, local AO


@dataclass(frozen=True)
class LocalGridBatchPlan:
    batches: tuple[LocalGridBatch, ...]
    point_count: int
    nao: int
    batch_size: int
    spatial_order: torch.Tensor

    @property
    def active_pair_work(self) -> int:
        return sum(
            int(batch.values.shape[0] * batch.values.shape[1] ** 2)
            for batch in self.batches
        )

    @property
    def dense_pair_work(self) -> int:
        return self.point_count * self.nao * self.nao


@dataclass(frozen=True)
class PaddedLocalGridBatches:
    """Static padded representation suitable for batched GEMMs/CUDA graphs."""

    points: torch.Tensor
    point_mask: torch.Tensor
    ao_indices: torch.Tensor
    ao_mask: torch.Tensor
    values: torch.Tensor
    gradients: torch.Tensor
    point_count: int
    nao: int
    batch_size: int
    valid_flat_indices: torch.Tensor | None = None
    valid_points: torch.Tensor | None = None
    # Rows selected from the immediate spatial root.  Runtime width buckets
    # may reorder/non-contiguously select point batches; retaining this small
    # integer map lets the analytic periodic AO reverse apply the identical
    # selection to its per-image masks without rediscovering topology.
    root_rows: torch.Tensor | None = None
    density_buckets: tuple["PaddedLocalGridBatches", ...] = ()

    @property
    def active_pair_work(self) -> int:
        if self.density_buckets:
            return sum(bucket.active_pair_work for bucket in self.density_buckets)
        active_points = self.point_mask.sum(1)
        active_aos = self.ao_mask.sum(1)
        return int((active_points * active_aos.square()).sum())

    @property
    def padded_pair_work(self) -> int:
        if self.density_buckets:
            return sum(bucket.padded_pair_work for bucket in self.density_buckets)
        return int(self.point_mask.sum()) * int(self.values.shape[-1]) ** 2


@dataclass(frozen=True)
class PaddedLocalGridTopology:
    """Geometry-stable padded layout and COO scatter for an MD skin."""

    template: PaddedLocalGridBatches
    coo_order: torch.Tensor
    entry_batch: torch.Tensor
    entry_row: torch.Tensor
    entry_column: torch.Tensor
    bucket_selection: tuple[torch.Tensor, ...]
    bucket_width: tuple[int, ...]
    # Direct COO-to-runtime-bucket scatter maps.  These avoid materializing a
    # maximum-width root AO/gradient tensor merely to slice it into the much
    # narrower persistent width classes on large periodic cells.
    bucket_entry_selection: tuple[torch.Tensor, ...]
    bucket_entry_batch: tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class SupportCollocationShellTopology:
    """One shell-block contribution to a local support-grid leaf."""

    group_index: int
    pair_index: torch.Tensor
    parent_ao: torch.Tensor
    support_ao: torch.Tensor
    destination_batch: torch.Tensor
    destination_row: torch.Tensor
    destination_column: torch.Tensor


@dataclass(frozen=True)
class SupportCollocationGroupTopology:
    """Shape-compatible shell terms executed as one batched contraction.

    Direct support collocation used to launch one small matrix product and
    scatter for every shell term.  That was tolerable for one W16 cell but
    crossed into launch-bound execution when the cell was replicated.  Terms
    in this descriptor share their source block, parent-shell width, and
    active-support width.  Their point rows can consequently be concatenated
    and evaluated by one batched contraction without changing sparsity or
    numerical algebra.
    """

    group_index: int
    pair_index: torch.Tensor
    point_term: torch.Tensor
    parent_ao: torch.Tensor
    support_ao: torch.Tensor
    coefficient_mask: torch.Tensor
    value_destination: torch.Tensor
    gradient_destination: torch.Tensor


@dataclass(frozen=True)
class SupportCollocationLeafTopology:
    """Static shell-block maps for one local support-grid leaf."""

    terms: tuple[SupportCollocationShellTopology, ...]
    groups: tuple[SupportCollocationGroupTopology, ...]


@dataclass(frozen=True)
class PaddedSupportCollocationTopology:
    """Direct parent-source to local-support collocation plan.

    The plan expands only structurally nonzero parent/support coefficient
    pairs.  It therefore never owns a point-by-parent or point-by-global-
    support field; all destinations are local support columns in one padded
    spatial leaf.
    """

    parent: PaddedLocalGridTopology
    template: PaddedLocalGridBatches
    leaves: tuple[SupportCollocationLeafTopology, ...]


def detach_padded_local_grid_batches(
    plan: PaddedLocalGridBatches,
) -> PaddedLocalGridBatches:
    """Detach only floating payloads while sharing immutable tile topology."""

    buckets = tuple(
        detach_padded_local_grid_batches(bucket)
        for bucket in plan.density_buckets
    )
    return PaddedLocalGridBatches(
        points=plan.points,
        point_mask=plan.point_mask,
        ao_indices=plan.ao_indices,
        ao_mask=plan.ao_mask,
        values=plan.values.detach(),
        gradients=plan.gradients.detach(),
        point_count=plan.point_count,
        nao=plan.nao,
        batch_size=plan.batch_size,
        valid_flat_indices=plan.valid_flat_indices,
        valid_points=plan.valid_points,
        root_rows=plan.root_rows,
        density_buckets=buckets,
    )


def contract_padded_local_grid_to_support(
    plan: PaddedLocalGridBatches,
    coefficients: torch.Tensor,
    *,
    coalesce_runtime_leaves: bool = True,
) -> PaddedLocalGridBatches:
    """Contract a parent local-grid plan into local support-AO tiles.

    ``coefficients`` is usually atom-block sparse.  A dense global
    ``points x support`` field would therefore carry an unnecessary system
    dimension and grow quadratically under cell replication.  This routine
    keeps only support columns touched by the parent AOs in each spatial tile
    and reuses the existing padded-local density/Fock kernels unchanged.

    The support topology is inferred from exact structural zeros in the
    contraction.  Values remain differentiable with respect to the nonzero
    coefficients; only the discrete locality pattern is detached.
    """

    if coefficients.ndim != 2:
        raise ValueError("local support contraction requires one coefficient matrix")
    if int(coefficients.shape[0]) != int(plan.nao):
        raise ValueError("support coefficients and local parent plan disagree")
    support_rank = int(coefficients.shape[1])
    if support_rank < 1:
        raise ValueError("support basis must contain at least one function")
    pattern = coefficients.detach().ne(0)

    def contract(current: PaddedLocalGridBatches) -> PaddedLocalGridBatches:
        if current.density_buckets:
            children = tuple(contract(child) for child in current.density_buckets)
            batch_count = int(current.values.shape[0])
            point_width = int(current.values.shape[1])
            return PaddedLocalGridBatches(
                points=current.points,
                point_mask=current.point_mask,
                ao_indices=current.ao_indices.new_empty(batch_count, 0),
                ao_mask=current.ao_mask.new_empty(batch_count, 0),
                values=current.values.new_empty(batch_count, point_width, 0),
                gradients=current.gradients.new_empty(
                    batch_count, point_width, 3, 0
                ),
                point_count=current.point_count,
                nao=support_rank,
                batch_size=current.batch_size,
                valid_flat_indices=current.valid_flat_indices,
                valid_points=current.valid_points,
                root_rows=current.root_rows,
                density_buckets=children,
            )

        parent_indices = current.ao_indices
        parent_mask = current.ao_mask
        # Boolean pattern gathering is intentionally separated from floating
        # coefficient gathering: materializing [tile,parent,global-support]
        # in FP64 would erase much of the memory benefit at W64.
        active = pattern[parent_indices]
        active = (active & parent_mask[:, :, None]).any(dim=1)
        counts = active.sum(dim=1)
        maximum = int(counts.max().item()) if counts.numel() else 0
        if maximum < 1:
            raise ValueError("one local AO tile has no active support function")
        global_columns = torch.arange(
            support_rank, dtype=torch.long, device=parent_indices.device
        )[None, :].expand_as(active)
        packed = torch.where(active, global_columns, support_rank).sort(dim=1).values
        support_indices = packed[:, :maximum]
        support_mask = support_indices < support_rank
        safe_support_indices = support_indices.clamp_max(support_rank - 1)

        local_coefficients = coefficients[
            parent_indices[:, :, None], safe_support_indices[:, None, :]
        ]
        local_coefficients = local_coefficients.to(current.values)
        local_coefficients = local_coefficients * (
            parent_mask[:, :, None] & support_mask[:, None, :]
        )
        values = torch.bmm(current.values, local_coefficients)
        gradients = torch.einsum(
            "bpxa,bas->bpxs", current.gradients, local_coefficients
        )
        values = values * (
            current.point_mask[:, :, None] & support_mask[:, None, :]
        )
        gradients = gradients * (
            current.point_mask[:, :, None, None]
            & support_mask[:, None, None, :]
        )
        return PaddedLocalGridBatches(
            points=current.points,
            point_mask=current.point_mask,
            ao_indices=safe_support_indices,
            ao_mask=support_mask,
            values=values,
            gradients=gradients,
            point_count=current.point_count,
            nao=support_rank,
            batch_size=current.batch_size,
            valid_flat_indices=current.valid_flat_indices,
            valid_points=current.valid_points,
            root_rows=current.root_rows,
        )

    transformed = contract(plan)
    if not coalesce_runtime_leaves or not transformed.density_buckets:
        return transformed

    def physical_leaves(current: PaddedLocalGridBatches):
        if current.density_buckets:
            for child in current.density_buckets:
                yield from physical_leaves(child)
        elif current.values.ndim == 3 and current.values.shape[0] != 0:
            yield current

    # Construction point chunks are a peak-memory policy, not a recurring
    # execution policy.  Once the much narrower support payload exists, merge
    # those fragments by warp-sized support width.  This keeps exact tile
    # locality but replaces O(chunks*widths) Python/GEMM dispatch with one leaf
    # per support-width class.
    leaves = tuple(physical_leaves(transformed))
    merged = _merge_padded_leaf_batches(leaves)
    return replace(transformed, density_buckets=merged)


def strip_padded_local_grid_payload(
    plan: PaddedLocalGridBatches,
) -> PaddedLocalGridBatches:
    """Retain topology and payload shapes without owning AO field storage.

    A differentiable MD/training topology needs the integer layout and the
    shapes of its value/gradient buffers, but not any frame's floating AO
    payload.  ``Tensor.detach()`` is insufficient because it shares the same
    multi-GiB storage.  Zero-stride expanded one-element tensors preserve the
    shape contract used by :func:`materialize_padded_local_grid_batches`
    while keeping only O(1) floating storage.  This template is intentionally
    read-only and must not be passed to the in-place deployment refresh.
    """

    buckets = tuple(
        strip_padded_local_grid_payload(bucket)
        for bucket in plan.density_buckets
    )

    def shape_only(value: torch.Tensor) -> torch.Tensor:
        return value.new_empty(1).expand(value.shape)

    return PaddedLocalGridBatches(
        points=plan.points,
        point_mask=plan.point_mask,
        ao_indices=plan.ao_indices,
        ao_mask=plan.ao_mask,
        values=shape_only(plan.values),
        gradients=shape_only(plan.gradients),
        point_count=plan.point_count,
        nao=plan.nao,
        batch_size=plan.batch_size,
        valid_flat_indices=plan.valid_flat_indices,
        valid_points=plan.valid_points,
        root_rows=plan.root_rows,
        density_buckets=buckets,
    )


def move_padded_local_grid_batches(
    plan: PaddedLocalGridBatches,
    device: torch.device | str,
    *,
    want_gradient: bool = True,
) -> PaddedLocalGridBatches:
    """Move one immutable padded payload without changing global indexing.

    Component-streamed force plans may live on host memory between passes.  A
    component is brought to the accelerator only while its density or force
    contraction is active, bounding device storage independently of the number
    of disconnected molecules.
    """

    device = torch.device(device)
    buckets = tuple(
        move_padded_local_grid_batches(
            bucket, device, want_gradient=want_gradient
        )
        for bucket in plan.density_buckets
    )
    gradients = (
        plan.gradients.to(device=device)
        if want_gradient
        else plan.values.new_empty(
            *plan.gradients.shape[:2],
            0,
            plan.gradients.shape[-1],
            device=device,
        )
    )
    return PaddedLocalGridBatches(
        points=plan.points.to(device=device),
        point_mask=plan.point_mask.to(device=device),
        ao_indices=plan.ao_indices.to(device=device),
        ao_mask=plan.ao_mask.to(device=device),
        values=plan.values.to(device=device),
        gradients=gradients,
        point_count=plan.point_count,
        nao=plan.nao,
        batch_size=plan.batch_size,
        valid_flat_indices=(
            None
            if plan.valid_flat_indices is None
            else plan.valid_flat_indices.to(device=device)
        ),
        valid_points=(
            None
            if plan.valid_points is None
            else plan.valid_points.to(device=device)
        ),
        root_rows=(
            None if plan.root_rows is None else plan.root_rows.to(device=device)
        ),
        density_buckets=buckets,
    )


def dense_ao_fields_from_padded(
    plan: PaddedLocalGridBatches,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Materialize the exact global AO fields from a compact padded plan.

    This is useful for a fixed-geometry SCF loop: one dense AO boundary avoids
    repeatedly gathering tile-local density blocks, while the conservative
    force can retain the compact live boundary.  The conversion is topology
    agnostic and sums all periodic-image/component contributions exactly.
    """

    roots = plan.density_buckets or (plan,)
    payloads: list[PaddedLocalGridBatches] = []
    for root in roots:
        if root.density_buckets:
            # Width-class leaves are the physical runtime payload.  They may
            # be views of a legacy root or own compact storage while the root
            # is a zero-stride topology descriptor; both layouts cover each
            # point batch exactly once.
            payloads.extend(root.density_buckets)
        elif root.values.ndim == 3 and root.values.shape[0] != 0:
            payloads.append(root)
    if not payloads:
        raise ValueError("padded grid plan has no physical AO payload")
    exemplar = payloads[0].values
    compute_dtype = _padded_compute_dtype(exemplar.dtype)
    dense = torch.zeros(
        plan.point_count,
        plan.nao,
        dtype=compute_dtype,
        device=exemplar.device,
    )
    dense_gradient_ao = torch.zeros(
        plan.point_count,
        plan.nao,
        3,
        dtype=compute_dtype,
        device=exemplar.device,
    )
    for root in payloads:
        values = root.values.to(dtype=compute_dtype)
        gradients = root.gradients.to(dtype=compute_dtype)
        destination = (
            root.points[:, :, None] * int(plan.nao)
            + root.ao_indices[:, None, :]
        )
        active = root.point_mask[:, :, None] & root.ao_mask[:, None, :]
        dense.reshape(-1).index_add_(
            0,
            destination[active],
            values[active],
        )
        for axis in range(3):
            axis_destination = destination[active] * 3 + axis
            # Accumulate through [point,AO,xyz] so the flattened destination
            # has a contiguous Cartesian stride.
            dense_gradient_ao.reshape(-1).index_add_(
                0,
                axis_destination,
                gradients[:, :, axis, :][active],
            )
    return dense, dense_gradient_ao.permute(0, 2, 1)


def _shell_starts(basis, device):
    starts = []
    offset = 0
    for shell in basis.shells:
        starts.append(offset)
        offset += (2 * shell.angular + 1) * shell.coeffs.shape[1]
    return torch.tensor(starts, dtype=torch.long, device=device)


def _compact_blocks_to_coo_raw(basis, blocks: CompactAOBlocks):
    """Flatten packed shell blocks without a geometry-independent sort."""

    device = blocks.values[0].device
    starts = _shell_starts(basis, device)
    point_rows = []
    ao_rows = []
    value_rows = []
    gradient_rows = []
    for group_index, (values, points, shells) in enumerate(
        zip(blocks.values, blocks.pair_points, blocks.pair_shells, strict=True)
    ):
        width = values.shape[1] * values.shape[2]
        columns = starts[shells, None] + torch.arange(width, device=device)[None]
        point_rows.append(points[:, None].expand(-1, width).reshape(-1))
        ao_rows.append(columns.reshape(-1))
        value_rows.append(values.reshape(-1))
        if blocks.gradients:
            gradient_rows.append(
                blocks.gradients[group_index]
                .permute(0, 2, 3, 1)
                .reshape(-1, 3)
            )
    point = torch.cat(point_rows)
    ao = torch.cat(ao_rows)
    value = torch.cat(value_rows)
    gradient = (
        torch.cat(gradient_rows)
        if gradient_rows
        else value.new_empty(value.shape[0], 0)
    )
    return point, ao, value, gradient


def _compact_blocks_payload_raw(blocks: CompactAOBlocks):
    """Flatten only geometry-dependent COO payloads in canonical group order.

    A persistent MD topology already owns point/AO indices.  Reconstructing
    those indices on every geometry refresh was pure lifecycle overhead; the
    block evaluator preserves group and entry ordering inside an MD skin.
    """

    value_rows = [values.reshape(-1) for values in blocks.values]
    value = torch.cat(value_rows)
    if not blocks.gradients:
        return value, value.new_empty(value.shape[0], 0)
    gradient = torch.cat(
        [
            gradients.permute(0, 2, 3, 1).reshape(-1, 3)
            for gradients in blocks.gradients
        ]
    )
    return value, gradient


def compact_blocks_to_coo(basis, blocks: CompactAOBlocks):
    """Flatten packed shell blocks into sorted point/AO COO arrays."""

    point, ao, value, gradient = _compact_blocks_to_coo_raw(basis, blocks)
    order = torch.argsort(point * basis.nao + ao)
    return point[order], ao[order], value[order], gradient[order]


def _spatial_order(coordinates: torch.Tensor) -> torch.Tensor:
    """Device-side 3-D Morton order using ten quantized bits per axis."""

    minimum = coordinates.amin(0)
    span = (coordinates.amax(0) - minimum).clamp_min(1.0e-12)
    quantized = (((coordinates - minimum) / span) * 1023.0).long().clamp(0, 1023)

    def spread(value):
        value = value & 0x3FF
        value = (value | (value << 16)) & 0x30000FF
        value = (value | (value << 8)) & 0x300F00F
        value = (value | (value << 4)) & 0x30C30C3
        value = (value | (value << 2)) & 0x9249249
        return value

    code = spread(quantized[:, 0]) | (spread(quantized[:, 1]) << 1) | (
        spread(quantized[:, 2]) << 2
    )
    return torch.argsort(code)


def build_local_grid_batches(
    basis,
    blocks: CompactAOBlocks,
    coordinates: torch.Tensor,
    *,
    batch_size: int = 64,
    spatial_sort: bool = True,
) -> LocalGridBatchPlan:
    """Convert packed shells into small dense point/local-AO batches."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    point, ao, value, gradient = compact_blocks_to_coo(basis, blocks)
    order = (
        _spatial_order(coordinates)
        if spatial_sort
        else torch.arange(len(coordinates), device=coordinates.device)
    )
    batches = []
    for start in range(0, len(order), batch_size):
        points = order[start : start + batch_size]
        selected = torch.isin(point, points)
        local_point = point[selected]
        local_ao = ao[selected]
        active_ao, inverse_ao = torch.unique(
            local_ao, sorted=True, return_inverse=True
        )
        # Map global point ids into batch-row ids.
        point_map = torch.full(
            (len(coordinates),), -1, dtype=torch.long, device=coordinates.device
        )
        point_map[points] = torch.arange(len(points), device=coordinates.device)
        row = point_map[local_point]
        local_values = value.new_zeros(len(points), len(active_ao))
        local_values[row, inverse_ao] = value[selected]
        local_gradients = value.new_zeros(len(points), 3, len(active_ao))
        if gradient.shape[1]:
            local_gradients[row, :, inverse_ao] = gradient[selected]
        batches.append(
            LocalGridBatch(
                points=points,
                ao_indices=active_ao,
                values=local_values,
                gradients=local_gradients,
            )
        )
    return LocalGridBatchPlan(
        batches=tuple(batches),
        point_count=len(coordinates),
        nao=basis.nao,
        batch_size=batch_size,
        spatial_order=order,
    )


def build_padded_local_grid_batches(
    basis,
    blocks: CompactAOBlocks,
    coordinates: torch.Tensor,
    *,
    batch_size: int = 64,
    spatial_sort: bool = True,
) -> PaddedLocalGridBatches:
    """Build all spatial batches with one global point/AO unique operation."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    point, ao, value, gradient = compact_blocks_to_coo(basis, blocks)
    order = (
        _spatial_order(coordinates)
        if spatial_sort
        else torch.arange(len(coordinates), device=coordinates.device)
    )
    batch_count = (len(order) + batch_size - 1) // batch_size
    padded_count = batch_count * batch_size
    padded_points = torch.zeros(
        padded_count, dtype=torch.long, device=coordinates.device
    )
    padded_points[: len(order)] = order
    point_mask = torch.arange(
        padded_count, device=coordinates.device
    ) < len(order)
    point_rank = torch.empty_like(order)
    point_rank[order] = torch.arange(len(order), device=coordinates.device)
    entry_rank = point_rank[point]
    entry_batch = torch.div(entry_rank, batch_size, rounding_mode="floor")
    entry_row = entry_rank.remainder(batch_size)
    key = entry_batch * basis.nao + ao
    unique_key, inverse = torch.unique(
        key, sorted=True, return_inverse=True
    )
    unique_batch = torch.div(unique_key, basis.nao, rounding_mode="floor")
    counts = torch.bincount(unique_batch, minlength=batch_count)
    # The complete padded plan is also the shape contract for compiled force
    # kernels.  An exact geometry-dependent maximum caused Triton to compile
    # a new AO/Hessian VJP whenever an MD step changed that maximum by one.
    # Bucket to a stable warp-sized width; masks preserve the exact active
    # set while trajectories within the bucket reuse one compiled artifact.
    active_maximum_ao = int(counts.max())
    maximum_ao = ((active_maximum_ao + 31) // 32) * 32
    starts = counts.cumsum(0) - counts
    unique_column = torch.arange(
        len(unique_key), device=coordinates.device
    ) - starts[unique_batch]
    entry_column = unique_column[inverse]
    ao_indices = torch.zeros(
        batch_count,
        maximum_ao,
        dtype=torch.long,
        device=coordinates.device,
    )
    ao_mask = torch.zeros(
        batch_count,
        maximum_ao,
        dtype=torch.bool,
        device=coordinates.device,
    )
    ao_indices[unique_batch, unique_column] = unique_key.remainder(basis.nao)
    ao_mask[unique_batch, unique_column] = True
    values = value.new_zeros(batch_count, batch_size, maximum_ao)
    values[entry_batch, entry_row, entry_column] = value
    gradient_components = int(gradient.shape[1])
    gradients = value.new_zeros(
        batch_count, batch_size, gradient_components, maximum_ao
    )
    if gradient_components:
        gradients[entry_batch, entry_row, :, entry_column] = gradient
    plan_point_mask = point_mask.reshape(batch_count, batch_size)
    plan_points = padded_points.reshape(batch_count, batch_size)
    plan_valid_flat = torch.nonzero(
        plan_point_mask.reshape(-1), as_tuple=False
    ).flatten()
    plan = PaddedLocalGridBatches(
        points=plan_points,
        point_mask=plan_point_mask,
        ao_indices=ao_indices,
        ao_mask=ao_mask,
        values=values,
        gradients=gradients,
        point_count=len(coordinates),
        nao=basis.nao,
        batch_size=batch_size,
        valid_flat_indices=plan_valid_flat,
        valid_points=plan_points.reshape(-1).index_select(0, plan_valid_flat),
    )
    # Preserve one spatial topology for force kernels, but group the repeated
    # SCF density/Vxc contractions by active-AO width.  The previous global
    # maximum padded every WC30 tile to the single widest neighborhood.
    active_width = ao_mask.sum(1)
    width_class = torch.div(
        active_width.add(31), 32, rounding_mode="floor"
    ).clamp_min(1)
    buckets = []
    for category in torch.unique(width_class, sorted=True):
        selected = torch.nonzero(width_class == category).flatten()
        width = int(active_width[selected].max())
        bucket_points = plan.points[selected]
        bucket_mask = plan.point_mask[selected]
        bucket_valid_flat = torch.nonzero(
            bucket_mask.reshape(-1), as_tuple=False
        ).flatten()
        buckets.append(
            PaddedLocalGridBatches(
                points=bucket_points,
                point_mask=bucket_mask,
                ao_indices=plan.ao_indices[selected, :width],
                ao_mask=plan.ao_mask[selected, :width],
                values=plan.values[selected, :, :width],
                gradients=plan.gradients[selected, :, :, :width],
                point_count=plan.point_count,
                nao=plan.nao,
                batch_size=plan.batch_size,
                valid_flat_indices=bucket_valid_flat,
                valid_points=bucket_points.reshape(-1).index_select(
                    0, bucket_valid_flat
                ),
                root_rows=selected,
            )
        )
    return PaddedLocalGridBatches(
        points=plan.points,
        point_mask=plan.point_mask,
        ao_indices=plan.ao_indices,
        ao_mask=plan.ao_mask,
        values=plan.values,
        gradients=plan.gradients,
        point_count=plan.point_count,
        nao=plan.nao,
        batch_size=plan.batch_size,
        valid_flat_indices=plan.valid_flat_indices,
        valid_points=plan.valid_points,
        density_buckets=tuple(buckets),
    )


def _remap_padded_grid_points(
    plan: PaddedLocalGridBatches,
    global_points: torch.Tensor,
    global_point_count: int,
) -> PaddedLocalGridBatches:
    """Lift one component-local padded plan into global point numbering."""

    remapped_buckets = tuple(
        _remap_padded_grid_points(bucket, global_points, global_point_count)
        for bucket in plan.density_buckets
    )
    points = global_points[plan.points]
    valid_points = (
        None
        if plan.valid_points is None
        else global_points[plan.valid_points]
    )
    return PaddedLocalGridBatches(
        points=points,
        point_mask=plan.point_mask,
        ao_indices=plan.ao_indices,
        ao_mask=plan.ao_mask,
        values=plan.values,
        gradients=plan.gradients,
        point_count=global_point_count,
        nao=plan.nao,
        batch_size=plan.batch_size,
        valid_flat_indices=plan.valid_flat_indices,
        valid_points=valid_points,
        root_rows=plan.root_rows,
        density_buckets=remapped_buckets,
    )


def _merge_padded_leaf_batches(
    leaves: tuple[PaddedLocalGridBatches, ...],
) -> tuple[PaddedLocalGridBatches, ...]:
    """Coalesce construction chunks into stable runtime width buckets.

    Component point streaming must not become component *execution*
    streaming: retaining every 4096-point construction fragment multiplies
    Python dispatch and host/device copies during every SCF Fock build.  Once
    a fragment has been offloaded, merge its immutable CPU leaves by the same
    warp-sized AO-width class used by the unchunked builder.  This may copy
    host memory transiently, but never recreates the CUDA construction peak.
    """

    if not leaves:
        return ()
    grouped: dict[int, list[PaddedLocalGridBatches]] = {}
    for leaf in leaves:
        if leaf.density_buckets:
            raise ValueError("component leaf merger received a nested plan")
        granularity = _runtime_width_bucket()
        width_class = (
            int(leaf.values.shape[-1]) + granularity - 1
        ) // granularity
        grouped.setdefault(width_class, []).append(leaf)

    merged = []
    for width_class in sorted(grouped):
        group = grouped[width_class]
        if len(group) == 1:
            merged.append(group[0])
            continue
        width = max(int(leaf.values.shape[-1]) for leaf in group)

        def pad_last(tensor: torch.Tensor, fill_value=0):
            if tensor.shape[-1] == width:
                return tensor
            padded = tensor.new_full((*tensor.shape[:-1], width), fill_value)
            padded[..., : tensor.shape[-1]] = tensor
            return padded

        points = torch.cat([leaf.points for leaf in group], dim=0)
        point_mask = torch.cat([leaf.point_mask for leaf in group], dim=0)
        ao_indices = torch.cat(
            [pad_last(leaf.ao_indices) for leaf in group], dim=0
        )
        ao_mask = torch.cat(
            [pad_last(leaf.ao_mask, False) for leaf in group], dim=0
        )
        values = torch.cat([pad_last(leaf.values) for leaf in group], dim=0)
        gradients = torch.cat(
            [pad_last(leaf.gradients) for leaf in group], dim=0
        )
        valid_flat = torch.nonzero(
            point_mask.reshape(-1), as_tuple=False
        ).flatten()
        merged.append(
            PaddedLocalGridBatches(
                points=points,
                point_mask=point_mask,
                ao_indices=ao_indices,
                ao_mask=ao_mask,
                values=values,
                gradients=gradients,
                point_count=group[0].point_count,
                nao=group[0].nao,
                batch_size=group[0].batch_size,
                valid_flat_indices=valid_flat,
                valid_points=points.reshape(-1).index_select(0, valid_flat),
            )
        )
    return tuple(merged)


def build_component_padded_local_grid_batches(
    basis,
    atom_coords: torch.Tensor,
    grid_coords: torch.Tensor,
    point_atoms: torch.Tensor,
    cutoffs: torch.Tensor,
    switch_widths: torch.Tensor,
    atom_components,
    *,
    batch_size: int = 256,
    spatial_sort: bool = True,
    want_gradient: bool = True,
    offload_to_cpu: bool = False,
    storage_dtype: torch.dtype | None = None,
    retain_shell_plans: bool = True,
    construction_point_chunk_size: int | None = 8192,
) -> tuple[PaddedLocalGridBatches, tuple]:
    """Build exact compact AO payloads one disconnected molecule at a time.

    The former global constructor simultaneously retained packed shell
    blocks, their flattened COO copy, and the padded output for every
    component.  This routine completes and releases those temporaries one
    bounded point chunk at a time.  Final point and AO indices remain global,
    so all density and Fock contractions are algebraically unchanged.

    ``construction_point_chunk_size`` bounds construction scratch only.  It
    does not prune AO support or change the physical tile size consumed by the
    density/force kernels.  A value of ``None`` retains the older one-chunk-per-
    component construction for small-system diagnostics.
    """

    from model.nao.compact import (
        build_compact_shell_plan,
        compact_shell_group_metadata,
        eval_compact_gaussian,
    )

    if point_atoms.shape != (len(grid_coords),):
        raise ValueError("point ownership must have shape [point]")
    if (
        construction_point_chunk_size is not None
        and construction_point_chunk_size <= 0
    ):
        raise ValueError("construction point chunk size must be positive")
    atom_component = torch.full(
        (len(atom_coords),), -1, dtype=torch.long, device=atom_coords.device
    )
    for component_index, atom_values in enumerate(atom_components):
        atoms = torch.as_tensor(
            atom_values, dtype=torch.long, device=atom_coords.device
        )
        atom_component[atoms] = component_index
    if bool(torch.any(atom_component < 0)):
        raise ValueError("atom components must partition all centers")

    shell_group_metadata = compact_shell_group_metadata(
        basis, grid_coords.device
    )
    component_group_rows: list[list[torch.Tensor]] = [
        [] for _ in atom_components
    ]
    for _indices, group_atoms in shell_group_metadata:
        group_component = atom_component.index_select(0, group_atoms)
        order = torch.argsort(group_component, stable=True)
        counts = torch.bincount(
            group_component, minlength=len(atom_components)
        ).detach().cpu().tolist()
        for component_index, rows in enumerate(torch.split(order, counts)):
            component_group_rows[component_index].append(rows)

    component_plans = []
    shell_plans = []
    for component_index in range(len(atom_components)):
        component_plan_start = len(component_plans)
        rows = torch.nonzero(
            atom_component[point_atoms] == component_index, as_tuple=False
        ).flatten()
        point_chunk_size = (
            len(rows)
            if construction_point_chunk_size is None
            else construction_point_chunk_size
        )
        active_atoms = torch.as_tensor(
            atom_components[component_index],
            dtype=torch.long,
            device=atom_coords.device,
        )
        for point_start in range(0, len(rows), point_chunk_size):
            chunk_rows = rows[point_start : point_start + point_chunk_size]
            local_coordinates = grid_coords.index_select(0, chunk_rows)
            shell_plan = build_compact_shell_plan(
                basis,
                atom_coords,
                local_coordinates,
                cutoffs,
                switch_widths,
                active_atoms=active_atoms,
                shell_group_metadata=shell_group_metadata,
                active_group_rows=tuple(
                    component_group_rows[component_index]
                ),
            )
            blocks = eval_compact_gaussian(
                basis,
                atom_coords,
                local_coordinates,
                shell_plan,
                want_gradient=want_gradient,
            )
            local_plan = build_padded_local_grid_batches(
                basis,
                blocks,
                local_coordinates,
                batch_size=batch_size,
                spatial_sort=spatial_sort,
            )
            remapped = _remap_padded_grid_points(
                local_plan, chunk_rows, len(grid_coords)
            )
            # Retain the width-bucket leaves rather than both the chunk root
            # and copied bucket payloads.  Advanced indexing in
            # ``build_padded_local_grid_batches`` makes each bucket an owning
            # tensor, so keeping the root silently doubles the AO values and
            # (for force-capable plans) triples that penalty again through
            # gradients.  Consumers already dispatch over ``density_buckets``
            # and therefore need only these bounded-width leaves.
            leaves = remapped.density_buckets or (remapped,)
            if storage_dtype is not None:
                leaves = tuple(
                    replace(
                        leaf,
                        values=leaf.values.to(dtype=storage_dtype),
                        gradients=leaf.gradients.to(dtype=storage_dtype),
                    )
                    for leaf in leaves
                )
            if offload_to_cpu:
                component_plans.extend(
                    move_padded_local_grid_batches(leaf, "cpu")
                    for leaf in leaves
                )
            else:
                component_plans.extend(leaves)
            if retain_shell_plans:
                shell_plans.append(shell_plan)
            del blocks, local_plan, remapped, leaves, local_coordinates
        if offload_to_cpu:
            merged = _merge_padded_leaf_batches(
                tuple(component_plans[component_plan_start:])
            )
            component_plans[component_plan_start:] = merged
            if grid_coords.is_cuda:
                # A component is the natural lifecycle boundary.  Emptying
                # the allocator after every point chunk serialized dozens of
                # otherwise independent construction kernels at large copy
                # count.  The bounded chunk limits live scratch; one release
                # after the completed host transfer keeps the next component
                # from overlapping cached construction segments.
                torch.cuda.empty_cache()

    # The root is a descriptor-only dispatcher.  All physical payloads live
    # in the component buckets and no global padded AO tensor is allocated.
    empty_points = torch.empty(
        0, batch_size, dtype=torch.long, device=grid_coords.device
    )
    empty_mask = torch.empty(
        0, batch_size, dtype=torch.bool, device=grid_coords.device
    )
    empty_ao = torch.empty(0, 0, dtype=torch.long, device=grid_coords.device)
    empty_ao_mask = torch.empty(
        0, 0, dtype=torch.bool, device=grid_coords.device
    )
    empty_values = grid_coords.new_empty(0, batch_size, 0)
    gradient_components = 3 if want_gradient else 0
    empty_gradients = grid_coords.new_empty(
        0, batch_size, gradient_components, 0
    )
    root = PaddedLocalGridBatches(
        points=empty_points,
        point_mask=empty_mask,
        ao_indices=empty_ao,
        ao_mask=empty_ao_mask,
        values=empty_values,
        gradients=empty_gradients,
        point_count=len(grid_coords),
        nao=basis.nao,
        batch_size=batch_size,
        valid_flat_indices=torch.empty(
            0, dtype=torch.long, device=grid_coords.device
        ),
        valid_points=torch.empty(
            0, dtype=torch.long, device=grid_coords.device
        ),
        density_buckets=tuple(component_plans),
    )
    return root, tuple(shell_plans)


def compile_padded_local_grid_topology(
    basis,
    blocks: CompactAOBlocks,
    plan: PaddedLocalGridBatches,
) -> PaddedLocalGridTopology:
    """Compile the fixed COO-to-padded scatter used inside an MD skin."""

    point, ao, _value, _gradient = _compact_blocks_to_coo_raw(basis, blocks)
    order = torch.argsort(point * basis.nao + ao)
    point = point[order]
    ao = ao[order]
    batch_count, batch_size = plan.points.shape
    point_batch = torch.empty(
        plan.point_count, dtype=torch.long, device=point.device
    )
    point_row = torch.empty_like(point_batch)
    batch_ids = torch.arange(batch_count, device=point.device)[:, None].expand_as(
        plan.points
    )
    row_ids = torch.arange(batch_size, device=point.device)[None].expand_as(
        plan.points
    )
    valid_points = plan.point_mask
    point_batch[plan.points[valid_points]] = batch_ids[valid_points]
    point_row[plan.points[valid_points]] = row_ids[valid_points]
    ao_column = torch.full(
        (batch_count, basis.nao), -1, dtype=torch.long, device=point.device
    )
    columns = torch.arange(plan.ao_indices.shape[1], device=point.device)[None]
    columns = columns.expand_as(plan.ao_indices)
    ao_batch_ids = torch.arange(batch_count, device=point.device)[:, None].expand_as(
        plan.ao_indices
    )
    ao_column[
        ao_batch_ids[plan.ao_mask], plan.ao_indices[plan.ao_mask]
    ] = columns[plan.ao_mask]
    entry_batch = point_batch[point]
    entry_row = point_row[point]
    entry_column = ao_column[entry_batch, ao]
    if bool(torch.any(entry_column < 0)):
        raise RuntimeError("padded topology omitted an active COO entry")
    active_width = plan.ao_mask.sum(1)
    selections = []
    widths = []
    bucket_entry_selections = []
    bucket_entry_batches = []
    if plan.density_buckets:
        # Preserve the declared execution topology exactly.  Periodic plans
        # may use non-contiguous width-class row selections; the explicit map
        # avoids rediscovering them from point IDs on every MD refresh.
        root_first_point = plan.points[:, 0]
        for bucket in plan.density_buckets:
            selected = bucket.root_rows
            if selected is None:
                selected = torch.nonzero(
                    torch.isin(root_first_point, bucket.points[:, 0]),
                    as_tuple=False,
                ).flatten()
            if len(selected) != len(bucket.points):
                raise RuntimeError(
                    "padded density bucket is not a root-row selection"
                )
            selections.append(selected)
            widths.append(int(bucket.values.shape[-1]))
            root_to_bucket = torch.full(
                (batch_count,), -1, dtype=torch.long, device=point.device
            )
            root_to_bucket[selected] = torch.arange(
                len(selected), dtype=torch.long, device=point.device
            )
            local_entry_batch = root_to_bucket[entry_batch]
            entry_selection = torch.nonzero(
                local_entry_batch >= 0, as_tuple=False
            ).flatten()
            bucket_entry_selections.append(entry_selection)
            bucket_entry_batches.append(
                local_entry_batch.index_select(0, entry_selection)
            )
    else:
        granularity = _runtime_width_bucket()
        width_class = torch.div(
            active_width.add(granularity - 1),
            granularity,
            rounding_mode="floor",
        ).clamp_min(1)
        for category in torch.unique(width_class, sorted=True):
            selected = torch.nonzero(width_class == category).flatten()
            selections.append(selected)
            widths.append(int(active_width[selected].max()))
    return PaddedLocalGridTopology(
        template=plan,
        coo_order=order,
        entry_batch=entry_batch,
        entry_row=entry_row,
        entry_column=entry_column,
        bucket_selection=tuple(selections),
        bucket_width=tuple(widths),
        bucket_entry_selection=tuple(bucket_entry_selections),
        bucket_entry_batch=tuple(bucket_entry_batches),
    )


def compile_padded_support_collocation_topology(
    basis,
    blocks: CompactAOBlocks,
    parent: PaddedLocalGridTopology,
    coefficients: torch.Tensor,
) -> PaddedSupportCollocationTopology:
    """Compile direct sparse collocation into a support basis.

    ``contract_padded_local_grid_to_support`` is the algebraic authority, but
    first materializes a parent padded field.  This compiler reuses its exact
    support topology and records where each source AO contribution lands so
    recurring frames can bypass that parent boundary entirely.
    """

    if coefficients.ndim != 2:
        raise ValueError("support collocation requires one coefficient matrix")
    if int(coefficients.shape[0]) != int(parent.template.nao):
        raise ValueError("support coefficients and parent topology disagree")
    support_template = contract_padded_local_grid_to_support(
        parent.template,
        coefficients.detach(),
        coalesce_runtime_leaves=True,
    )
    support_leaves = (
        support_template.density_buckets
        if support_template.density_buckets
        else (support_template,)
    )

    point_to_leaf = torch.full(
        (int(parent.template.point_count),),
        -1,
        dtype=torch.long,
        device=coefficients.device,
    )
    point_to_batch = torch.full_like(point_to_leaf, -1)
    point_to_row = torch.full_like(point_to_leaf, -1)
    for leaf_index, leaf in enumerate(support_leaves):
        batch_count, point_width = leaf.points.shape
        batch = torch.arange(
            batch_count, dtype=torch.long, device=coefficients.device
        )[:, None].expand(-1, point_width)
        row = torch.arange(
            point_width, dtype=torch.long, device=coefficients.device
        )[None, :].expand(batch_count, -1)
        physical = leaf.point_mask
        points = leaf.points[physical]
        if bool(torch.any(point_to_leaf[points] >= 0)):
            raise ValueError("a physical point appears in multiple support leaves")
        point_to_leaf[points] = int(leaf_index)
        point_to_batch[points] = batch[physical]
        point_to_row[points] = row[physical]
    if bool(torch.any(point_to_leaf < 0)):
        raise ValueError("support topology omitted one or more physical points")

    root = parent.template
    # One bounded lookup table per runtime leaf maps a global support index to
    # its local padded column.  Shell-block contractions below therefore emit
    # one value per (point,support), rather than expanding every constituent
    # parent-AO/support product.  That is the essential direct-collocation
    # compression for contracted spherical shells.
    support_columns = []
    for leaf in support_leaves:
        batch_count, local_width = leaf.ao_indices.shape
        support_rank = int(coefficients.shape[1])
        support_column = torch.full(
            (batch_count, support_rank),
            -1,
            dtype=torch.long,
            device=coefficients.device,
        )
        batch_ids = torch.arange(
            batch_count, dtype=torch.long, device=coefficients.device
        )[:, None].expand(-1, local_width)
        local_columns = torch.arange(
            local_width, dtype=torch.long, device=coefficients.device
        )[None, :].expand(batch_count, -1)
        active = leaf.ao_mask
        support_column[
            batch_ids[active], leaf.ao_indices[active]
        ] = local_columns[active]
        support_columns.append(support_column)

    starts = _shell_starts(basis, coefficients.device)
    pattern = coefficients.detach().ne(0)
    terms_by_leaf: list[list[SupportCollocationShellTopology]] = [
        [] for _ in support_leaves
    ]
    for group_index, (values, points, shells) in enumerate(
        zip(blocks.values, blocks.pair_points, blocks.pair_shells, strict=True)
    ):
        shell_width = int(values.shape[1] * values.shape[2])
        for shell in torch.unique(shells, sorted=True):
            pair_index = torch.nonzero(shells == shell, as_tuple=False).flatten()
            parent_ao = starts[shell] + torch.arange(
                shell_width, dtype=torch.long, device=coefficients.device
            )
            active_support = pattern.index_select(0, parent_ao).any(dim=0)
            support_ao = torch.nonzero(
                active_support, as_tuple=False
            ).flatten()
            if support_ao.numel() == 0:
                continue
            physical_point = points.index_select(0, pair_index)
            pair_leaf = point_to_leaf.index_select(0, physical_point)
            pair_batch = point_to_batch.index_select(0, physical_point)
            pair_row = point_to_row.index_select(0, physical_point)
            for leaf_index in torch.unique(pair_leaf, sorted=True):
                leaf_selected = torch.nonzero(
                    pair_leaf == leaf_index, as_tuple=False
                ).flatten()
                selected_pair = pair_index.index_select(0, leaf_selected)
                selected_batch = pair_batch.index_select(0, leaf_selected)
                destination_column = support_columns[int(leaf_index)][
                    selected_batch[:, None], support_ao[None, :]
                ]
                if bool(torch.any(destination_column < 0)):
                    raise RuntimeError(
                        "support collocation destination is not unique"
                    )
                terms_by_leaf[int(leaf_index)].append(
                    SupportCollocationShellTopology(
                        group_index=int(group_index),
                        pair_index=selected_pair,
                        parent_ao=parent_ao,
                        support_ao=support_ao,
                        destination_batch=selected_batch,
                        destination_row=pair_row.index_select(
                            0, leaf_selected
                        ),
                        destination_column=destination_column,
                    )
                )
    leaf_plans = []
    for leaf, terms in zip(support_leaves, terms_by_leaf, strict=True):
        # Batch terms only when their dense contraction shapes agree.  This
        # grouping depends solely on the compiled sparse topology and remains
        # valid for arbitrary elements, basis inventories, and system sizes.
        grouped_terms: dict[
            tuple[int, int, int], list[SupportCollocationShellTopology]
        ] = {}
        for term in terms:
            key = (
                int(term.group_index),
                int(term.parent_ao.numel()),
                int(term.support_ao.numel()),
            )
            grouped_terms.setdefault(key, []).append(term)
        point_width = int(leaf.values.shape[1])
        local_width = int(leaf.values.shape[2])
        groups = []
        for (group_index, _parent_width, support_width), members in (
            grouped_terms.items()
        ):
            pair_index = torch.cat(
                tuple(term.pair_index for term in members), dim=0
            )
            point_term = torch.cat(
                tuple(
                    torch.full(
                        (int(term.pair_index.numel()),),
                        term_index,
                        dtype=torch.long,
                        device=coefficients.device,
                    )
                    for term_index, term in enumerate(members)
                ),
                dim=0,
            )
            parent_ao = torch.stack(
                tuple(term.parent_ao for term in members), dim=0
            )
            support_ao = torch.stack(
                tuple(term.support_ao for term in members), dim=0
            )
            coefficient_mask = pattern[
                parent_ao[:, :, None], support_ao[:, None, :]
            ]
            destination_batch = torch.cat(
                tuple(term.destination_batch for term in members), dim=0
            )
            destination_row = torch.cat(
                tuple(term.destination_row for term in members), dim=0
            )
            destination_column = torch.cat(
                tuple(term.destination_column for term in members), dim=0
            )
            value_destination = (
                (destination_batch[:, None] * point_width
                 + destination_row[:, None])
                * local_width
                + destination_column
            )
            axes = torch.arange(
                3, dtype=torch.long, device=coefficients.device
            )[None, :, None]
            gradient_destination = (
                ((destination_batch[:, None, None] * point_width
                  + destination_row[:, None, None]) * 3 + axes)
                * local_width
                + destination_column[:, None, :]
            )
            groups.append(
                SupportCollocationGroupTopology(
                    group_index=group_index,
                    pair_index=pair_index,
                    point_term=point_term,
                    parent_ao=parent_ao,
                    support_ao=support_ao,
                    coefficient_mask=coefficient_mask,
                    value_destination=value_destination,
                    gradient_destination=gradient_destination,
                )
            )
        leaf_plans.append(
            SupportCollocationLeafTopology(
                terms=tuple(terms), groups=tuple(groups)
            )
        )
    return PaddedSupportCollocationTopology(
        parent=parent,
        template=strip_padded_local_grid_payload(support_template),
        leaves=tuple(leaf_plans),
    )


def materialize_padded_support_collocation(
    blocks: CompactAOBlocks,
    coefficients: torch.Tensor,
    topology: PaddedSupportCollocationTopology,
) -> PaddedLocalGridBatches:
    """Collocate support AOs directly from compact source-AO blocks.

    The floating source payload is consumed once and scattered immediately
    into local support columns.  Both the AO values and the live support
    coefficients remain differentiable; only the precompiled sparsity and
    destination maps are discrete.
    """

    if coefficients.ndim != 2 or coefficients.shape != (
        topology.parent.template.nao,
        topology.template.nao,
    ):
        raise ValueError("support coefficients and collocation plan disagree")
    template_leaves = (
        topology.template.density_buckets
        if topology.template.density_buckets
        else (topology.template,)
    )
    if len(template_leaves) != len(topology.leaves):
        raise RuntimeError("support collocation leaf metadata is inconsistent")
    materialized = []
    fused_cuda = bool(
        os.environ.get("NAO_FUSED_DIRECT_SUPPORT_COLLOCATION", "0") == "1"
        and coefficients.device.type == "cuda"
        and blocks.values[0].dtype == torch.float32
        and not coefficients.requires_grad
    )
    fused_group = None
    fused_coefficients = None
    if fused_cuda:
        from model.nao.eval_cuda import (
            direct_support_collocation_group_cuda,
        )

        fused_group = direct_support_collocation_group_cuda
        fused_coefficients = coefficients.detach().to(
            dtype=blocks.values[0].dtype
        ).contiguous()
    for template, leaf in zip(
        template_leaves, topology.leaves, strict=True
    ):
        exemplar = blocks.values[0]
        values = exemplar.new_zeros(template.values.shape)
        gradients = exemplar.new_zeros(template.gradients.shape)
        for group in leaf.groups:
            if fused_group is not None:
                fused_group(
                    blocks.values[group.group_index].detach(),
                    blocks.gradients[group.group_index].detach(),
                    fused_coefficients,
                    group,
                    values,
                    gradients,
                )
                continue
            source = blocks.values[group.group_index].index_select(
                0, group.pair_index
            )
            source = source.reshape(len(group.pair_index), -1)
            coefficient = coefficients[
                group.parent_ao[:, :, None], group.support_ao[:, None, :]
            ].to(source)
            coefficient = coefficient * group.coefficient_mask.to(source)
            point_coefficient = coefficient.index_select(0, group.point_term)
            contribution = torch.bmm(
                source.unsqueeze(1), point_coefficient
            ).squeeze(1)
            values.reshape(-1).index_add_(
                0,
                group.value_destination.reshape(-1),
                contribution.reshape(-1),
            )
            if blocks.gradients:
                source_gradient = blocks.gradients[
                    group.group_index
                ].index_select(0, group.pair_index)
                source_gradient = source_gradient.reshape(
                    len(group.pair_index), 3, -1
                )
                gradient_contribution = torch.einsum(
                    "pxa,pas->pxs", source_gradient, point_coefficient
                )
                gradients.reshape(-1).index_add_(
                    0,
                    group.gradient_destination.reshape(-1),
                    gradient_contribution.reshape(-1),
                )
        materialized.append(
            replace(
                template,
                values=values,
                gradients=gradients,
                density_buckets=(),
            )
        )
    if topology.template.density_buckets:
        return replace(
            topology.template, density_buckets=tuple(materialized)
        )
    return materialized[0]


def materialize_direct_gaussian_support_collocation(
    grid_coords: torch.Tensor,
    atom_coords: torch.Tensor,
    gaussian_batch_plan,
    cutoffs: torch.Tensor,
    widths: torch.Tensor,
    coefficients: torch.Tensor,
    topology: PaddedSupportCollocationTopology,
    *,
    group_pair_offsets: tuple[int, ...] | None = None,
) -> PaddedLocalGridBatches:
    """Evaluate active Gaussian shells directly into support-function fields.

    Unlike :func:`materialize_padded_support_collocation`, this path never
    builds ``CompactAOBlocks`` for the parent basis.  The immutable Gaussian
    pair plan and support scatter topology meet inside one fused CUDA kernel.
    It is an inference path: exact source-center/point response is supplied by
    the existing procedural AO VJP, and support-coefficient response is
    handled by the stationary support contraction.
    """

    if coefficients.ndim != 2 or coefficients.shape != (
        topology.parent.template.nao,
        topology.template.nao,
    ):
        raise ValueError("support coefficients and collocation plan disagree")
    if coefficients.requires_grad:
        raise ValueError("direct Gaussian support coefficients must be detached")
    if grid_coords.ndim != 3 or atom_coords.ndim != 3:
        raise ValueError("direct Gaussian support coordinates must be batched")
    group_count = len(gaussian_batch_plan.groups)
    offsets = (
        (0,) * group_count
        if group_pair_offsets is None
        else tuple(int(value) for value in group_pair_offsets)
    )
    if len(offsets) != group_count:
        raise ValueError("one Gaussian pair offset per shape group is required")

    from model.nao.eval_cuda import (
        direct_gaussian_support_collocation_group_cuda,
    )

    template_leaves = (
        topology.template.density_buckets
        if topology.template.density_buckets
        else (topology.template,)
    )
    if len(template_leaves) != len(topology.leaves):
        raise RuntimeError("support collocation leaf metadata is inconsistent")
    coefficients = coefficients.detach().to(dtype=torch.float32).contiguous()
    materialized = []
    for template, leaf in zip(template_leaves, topology.leaves, strict=True):
        values = torch.zeros(
            template.values.shape,
            dtype=torch.float32,
            device=grid_coords.device,
        )
        gradients = torch.zeros(
            template.gradients.shape,
            dtype=torch.float32,
            device=grid_coords.device,
        )
        for group in leaf.groups:
            direct_gaussian_support_collocation_group_cuda(
                grid_coords,
                atom_coords,
                gaussian_batch_plan.groups[group.group_index],
                cutoffs,
                widths,
                coefficients,
                group,
                values,
                gradients,
                pair_offset=offsets[group.group_index],
            )
        materialized.append(
            replace(
                template,
                values=values,
                gradients=gradients,
                density_buckets=(),
            )
        )
    if topology.template.density_buckets:
        return replace(topology.template, density_buckets=tuple(materialized))
    return materialized[0]


def refresh_padded_local_grid_batches_(
    basis,
    blocks: CompactAOBlocks,
    topology: PaddedLocalGridTopology,
) -> PaddedLocalGridBatches:
    """Refresh only field values in a persistent padded topology in place."""

    value, gradient = _compact_blocks_payload_raw(blocks)
    order = topology.coo_order
    if len(value) != len(order):
        raise ValueError("active compact topology changed inside its MD skin")
    value = value[order]
    gradient = gradient[order]
    plan = topology.template
    root_is_descriptor = (
        plan.values.numel() > 1
        and plan.values.untyped_storage().nbytes() == plan.values.element_size()
    )
    if root_is_descriptor and plan.density_buckets:
        for bucket, entry_selection, local_entry_batch in zip(
            plan.density_buckets,
            topology.bucket_entry_selection,
            topology.bucket_entry_batch,
            strict=True,
        ):
            bucket.values.zero_().index_put_(
                (
                    local_entry_batch,
                    topology.entry_row.index_select(0, entry_selection),
                    topology.entry_column.index_select(0, entry_selection),
                ),
                value.index_select(0, entry_selection),
                accumulate=True,
            )
            bucket.gradients.zero_()
            if gradient.shape[1]:
                selected_gradient = gradient.index_select(0, entry_selection)
                bucket.gradients.index_put_(
                    (
                        local_entry_batch[:, None].expand(
                            -1, gradient.shape[1]
                        ),
                        topology.entry_row.index_select(0, entry_selection)[
                            :, None
                        ].expand(-1, gradient.shape[1]),
                        torch.arange(
                            gradient.shape[1], device=gradient.device
                        )[None, :].expand(len(entry_selection), -1),
                        topology.entry_column.index_select(
                            0, entry_selection
                        )[:, None].expand(-1, gradient.shape[1]),
                    ),
                    selected_gradient,
                    accumulate=True,
                )
        return plan
    # Width-class periodic plans intentionally retain no maximum-width root
    # payload.  Reconstruct that root only as a transient scatter workspace,
    # then refresh the compact persistent leaves below.  Legacy plans keep the
    # in-place path and therefore preserve their allocation identity.
    root_values = (
        value.new_zeros(plan.values.shape)
        if root_is_descriptor
        else plan.values.zero_()
    )
    # Periodic images can contribute to the same physical (point, AO) slot.
    # The original COO construction sums those entries; a topology refresh
    # must preserve that reduction rather than let the last image win.
    root_values.index_put_(
        (
            topology.entry_batch,
            topology.entry_row,
            topology.entry_column,
        ),
        value,
        accumulate=True,
    )
    root_gradients = (
        gradient.new_zeros(plan.gradients.shape)
        if root_is_descriptor
        else plan.gradients.zero_()
    )
    if gradient.shape[1]:
        root_gradients.index_put_(
            (
                topology.entry_batch[:, None].expand(-1, gradient.shape[1]),
                topology.entry_row[:, None].expand(-1, gradient.shape[1]),
                torch.arange(gradient.shape[1], device=gradient.device)[
                    None, :
                ].expand(len(gradient), -1),
                topology.entry_column[:, None].expand(-1, gradient.shape[1]),
            ),
            gradient,
            accumulate=True,
        )
    for bucket, selected, width in zip(
        plan.density_buckets,
        topology.bucket_selection,
        topology.bucket_width,
        strict=True,
    ):
        bucket.values.copy_(root_values[selected, :, :width])
        bucket.gradients.copy_(root_gradients[selected, :, :, :width])
    return plan


def materialize_padded_local_grid_batches(
    blocks: CompactAOBlocks,
    topology: PaddedLocalGridTopology,
) -> PaddedLocalGridBatches:
    """Differentiably scatter current fields into an immutable topology.

    Training JVPs must retain derivatives of values and gradients but never
    need to differentiate sorting, unique AO unions, or descriptor creation.
    Unlike the in-place MD refresh above, this returns fresh value tensors so
    functorch can safely transform it while all integer topology stays fixed.
    """

    value, gradient = _compact_blocks_payload_raw(blocks)
    order = topology.coo_order
    if len(value) != len(order):
        raise ValueError("active compact topology changed inside its skin")
    value = value[order]
    gradient = gradient[order]
    template = topology.template

    if template.density_buckets:
        buckets = []
        for template_bucket, entry_selection, local_entry_batch in zip(
            template.density_buckets,
            topology.bucket_entry_selection,
            topology.bucket_entry_batch,
            strict=True,
        ):
            selected_row = topology.entry_row.index_select(0, entry_selection)
            selected_column = topology.entry_column.index_select(
                0, entry_selection
            )
            selected_value = value.index_select(0, entry_selection)
            values = selected_value.new_zeros(template_bucket.values.shape).index_put(
                (local_entry_batch, selected_row, selected_column),
                selected_value,
                accumulate=True,
            )
            gradients = gradient.new_zeros(template_bucket.gradients.shape)
            if gradient.shape[1]:
                selected_gradient = gradient.index_select(0, entry_selection)
                gradients = gradients.index_put(
                    (
                        local_entry_batch[:, None].expand(
                            -1, gradient.shape[1]
                        ),
                        selected_row[:, None].expand(-1, gradient.shape[1]),
                        torch.arange(
                            gradient.shape[1], device=gradient.device
                        )[None, :].expand(len(entry_selection), -1),
                        selected_column[:, None].expand(
                            -1, gradient.shape[1]
                        ),
                    ),
                    selected_gradient,
                    accumulate=True,
                )
            buckets.append(
                replace(
                    template_bucket,
                    values=values,
                    gradients=gradients,
                    density_buckets=(),
                )
            )
        return replace(template, density_buckets=tuple(buckets))

    values = value.new_zeros(template.values.shape).index_put(
        (
            topology.entry_batch,
            topology.entry_row,
            topology.entry_column,
        ),
        value,
        accumulate=True,
    )
    gradients = gradient.new_zeros(template.gradients.shape)
    if gradient.shape[1]:
        gradients = gradients.index_put(
            (
                topology.entry_batch[:, None].expand(-1, gradient.shape[1]),
                topology.entry_row[:, None].expand(-1, gradient.shape[1]),
                torch.arange(gradient.shape[1], device=gradient.device)[
                    None, :
                ].expand(len(gradient), -1),
                topology.entry_column[:, None].expand(-1, gradient.shape[1]),
            ),
            gradient,
            accumulate=True,
        )
    plan = PaddedLocalGridBatches(
        points=template.points,
        point_mask=template.point_mask,
        ao_indices=template.ao_indices,
        ao_mask=template.ao_mask,
        values=values,
        gradients=gradients,
        point_count=template.point_count,
        nao=template.nao,
        batch_size=template.batch_size,
        valid_flat_indices=template.valid_flat_indices,
        valid_points=template.valid_points,
    )
    buckets = tuple(
        PaddedLocalGridBatches(
            points=plan.points[selected],
            point_mask=plan.point_mask[selected],
            ao_indices=plan.ao_indices[selected, :width],
            ao_mask=plan.ao_mask[selected, :width],
            values=plan.values[selected, :, :width],
            gradients=plan.gradients[selected, :, :, :width],
            point_count=plan.point_count,
            nao=plan.nao,
            batch_size=plan.batch_size,
            valid_flat_indices=template_bucket.valid_flat_indices,
            valid_points=template_bucket.valid_points,
            root_rows=template_bucket.root_rows,
        )
        for selected, width, template_bucket in zip(
            topology.bucket_selection,
            topology.bucket_width,
            template.density_buckets,
            strict=True,
        )
    )
    return PaddedLocalGridBatches(
        points=plan.points,
        point_mask=plan.point_mask,
        ao_indices=plan.ao_indices,
        ao_mask=plan.ao_mask,
        values=plan.values.new_empty(1).expand(plan.values.shape),
        gradients=plan.gradients.new_empty(1).expand(plan.gradients.shape),
        point_count=plan.point_count,
        nao=plan.nao,
        batch_size=plan.batch_size,
        valid_flat_indices=plan.valid_flat_indices,
        valid_points=plan.valid_points,
        density_buckets=buckets,
    )


def padded_local_grid_from_payload(
    topology: PaddedLocalGridTopology,
    values: torch.Tensor,
    gradients: torch.Tensor,
) -> PaddedLocalGridBatches:
    """Rebind differentiable fields to an immutable padded topology.

    Exact force/Fock fusion returns the already evaluated tile payload as an
    auxiliary output of the force scalar.  Rebinding it avoids a second NAO
    collocation while preserving the same local execution plan.
    """

    template = topology.template
    if values.shape != template.values.shape:
        raise ValueError("padded local value payload shape mismatch")
    if gradients.shape != template.gradients.shape:
        raise ValueError("padded local gradient payload shape mismatch")
    plan = PaddedLocalGridBatches(
        points=template.points,
        point_mask=template.point_mask,
        ao_indices=template.ao_indices,
        ao_mask=template.ao_mask,
        values=values,
        gradients=gradients,
        point_count=template.point_count,
        nao=template.nao,
        batch_size=template.batch_size,
        valid_flat_indices=template.valid_flat_indices,
        valid_points=template.valid_points,
    )
    buckets = tuple(
        PaddedLocalGridBatches(
            points=plan.points[selected],
            point_mask=plan.point_mask[selected],
            ao_indices=plan.ao_indices[selected, :width],
            ao_mask=plan.ao_mask[selected, :width],
            values=plan.values[selected, :, :width],
            gradients=plan.gradients[selected, :, :, :width],
            point_count=plan.point_count,
            nao=plan.nao,
            batch_size=plan.batch_size,
            valid_flat_indices=template_bucket.valid_flat_indices,
            valid_points=template_bucket.valid_points,
            root_rows=template_bucket.root_rows,
        )
        for selected, width, template_bucket in zip(
            topology.bucket_selection,
            topology.bucket_width,
            template.density_buckets,
            strict=True,
        )
    )
    return PaddedLocalGridBatches(
        points=plan.points,
        point_mask=plan.point_mask,
        ao_indices=plan.ao_indices,
        ao_mask=plan.ao_mask,
        values=plan.values.new_empty(1).expand(plan.values.shape),
        gradients=plan.gradients.new_empty(1).expand(plan.gradients.shape),
        point_count=plan.point_count,
        nao=plan.nao,
        batch_size=plan.batch_size,
        valid_flat_indices=plan.valid_flat_indices,
        valid_points=plan.valid_points,
        density_buckets=buckets,
    )


def contract_density_descriptors(
    density: torch.Tensor,
    plan: LocalGridBatchPlan,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Contract local AO blocks into density, gradient, and kinetic density."""

    rho = density.new_empty(plan.point_count)
    rho_gradient = density.new_empty(plan.point_count, 3)
    tau = density.new_empty(plan.point_count)
    for batch in plan.batches:
        local_density = density[batch.ao_indices[:, None], batch.ao_indices[None]]
        projected = batch.values @ local_density
        rho[batch.points] = (projected * batch.values).sum(-1)
        rho_gradient[batch.points] = 2.0 * torch.einsum(
            "pa,pxa->px", projected, batch.gradients
        )
        tau[batch.points] = 0.5 * sum(
            (
                (batch.gradients[:, axis] @ local_density)
                * batch.gradients[:, axis]
            ).sum(-1)
            for axis in range(3)
        )
    return rho, rho_gradient, tau


def contract_density_descriptors_padded(
    density: torch.Tensor | BlockDiagonalAOMatrix,
    plan: PaddedLocalGridBatches,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized descriptor contraction for static padded batches."""

    exemplar = _matrix_exemplar(density)
    if plan.density_buckets:
        rho = exemplar.new_empty(plan.point_count)
        rho_gradient = exemplar.new_empty(plan.point_count, 3)
        tau = exemplar.new_empty(plan.point_count)
        for stored_bucket in plan.density_buckets:
            bucket = (
                stored_bucket
                if stored_bucket.values.device == exemplar.device
                else move_padded_local_grid_batches(
                    stored_bucket, exemplar.device, want_gradient=True
                )
            )
            local_rho, local_gradient, local_tau = (
                contract_density_descriptors_padded(density, bucket)
            )
            _flat, valid = _padded_valid_indices(bucket)
            rho = rho.index_copy(0, valid, local_rho.index_select(0, valid))
            rho_gradient = rho_gradient.index_copy(
                0, valid, local_gradient.index_select(0, valid)
            )
            tau = tau.index_copy(0, valid, local_tau.index_select(0, valid))
            del local_rho, local_gradient, local_tau, bucket
        return rho, rho_gradient, tau

    indices = plan.ao_indices
    local_density = _gather_local_density(density, indices, plan.ao_mask)
    pair_mask = plan.ao_mask[:, :, None] & plan.ao_mask[:, None, :]
    local_density = local_density * pair_mask
    values = plan.values.to(local_density)
    gradients = plan.gradients.to(local_density)
    projected = torch.bmm(values, local_density)
    rho_batch = (projected * values).sum(-1)
    gradient_batch = 2.0 * torch.einsum(
        "bpa,bpxa->bpx", projected, gradients
    )
    tau_batch = 0.5 * sum(
        (
            torch.bmm(gradients[:, :, axis], local_density)
            * gradients[:, :, axis]
        ).sum(-1)
        for axis in range(3)
    )
    valid_flat, valid_points = _padded_valid_indices(plan)
    rho = exemplar.new_empty(plan.point_count)
    rho_gradient = exemplar.new_empty(plan.point_count, 3)
    tau = exemplar.new_empty(plan.point_count)
    rho = rho.index_copy(
        0, valid_points, rho_batch.reshape(-1).index_select(0, valid_flat)
    )
    rho_gradient = rho_gradient.index_copy(
        0,
        valid_points,
        gradient_batch.reshape(-1, 3).index_select(0, valid_flat),
    )
    tau = tau.index_copy(
        0, valid_points, tau_batch.reshape(-1).index_select(0, valid_flat)
    )
    return rho, rho_gradient, tau


def contract_density_descriptor_groups_padded(
    densities: torch.Tensor,
    plan: PaddedLocalGridBatches,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Contract several density matrices through one shared tile traversal.

    The leading dimension commonly contains alpha/beta spin densities.  The
    operation is also useful for primal/tangent density groups.  It avoids
    loading the same compact AO values and gradients once per group.
    """

    if densities.ndim != 3 or densities.shape[1:] != (plan.nao, plan.nao):
        raise ValueError("grouped density matrices disagree with the grid plan")
    group_count = int(densities.shape[0])
    if plan.density_buckets:
        rho = densities.new_empty(group_count, plan.point_count)
        rho_gradient = densities.new_empty(group_count, plan.point_count, 3)
        tau = densities.new_empty(group_count, plan.point_count)
        for stored_bucket in plan.density_buckets:
            bucket = (
                stored_bucket
                if stored_bucket.values.device == densities.device
                else move_padded_local_grid_batches(
                    stored_bucket, densities.device, want_gradient=True
                )
            )
            local_rho, local_gradient, local_tau = (
                contract_density_descriptor_groups_padded(densities, bucket)
            )
            _flat, valid = _padded_valid_indices(bucket)
            rho = rho.index_copy(1, valid, local_rho.index_select(1, valid))
            rho_gradient = rho_gradient.index_copy(
                1, valid, local_gradient.index_select(1, valid)
            )
            tau = tau.index_copy(1, valid, local_tau.index_select(1, valid))
            del local_rho, local_gradient, local_tau, bucket
        return rho, rho_gradient, tau

    indices = plan.ao_indices
    grouped_density = densities[
        :, indices[:, :, None], indices[:, None, :]
    ]
    pair_mask = plan.ao_mask[:, :, None] & plan.ao_mask[:, None, :]
    grouped_density = grouped_density * pair_mask[None]
    rho_rows, gradient_rows, tau_rows = _grouped_density_first_jet(
        plan.values, plan.gradients, grouped_density
    )
    valid_flat, valid_points = _padded_valid_indices(plan)
    rho = densities.new_empty(group_count, plan.point_count).index_copy(
        1,
        valid_points,
        rho_rows.reshape(group_count, -1).index_select(1, valid_flat),
    )
    rho_gradient = densities.new_empty(
        group_count, plan.point_count, 3
    ).index_copy(
        1,
        valid_points,
        gradient_rows.reshape(group_count, -1, 3).index_select(1, valid_flat),
    )
    tau = densities.new_empty(group_count, plan.point_count).index_copy(
        1,
        valid_points,
        tau_rows.reshape(group_count, -1).index_select(1, valid_flat),
    )
    return rho, rho_gradient, tau


def contract_density_first_jet_groups_padded(
    densities: torch.Tensor,
    plan: PaddedLocalGridBatches,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Grouped density value/gradient contraction without unused kinetic work."""

    if densities.ndim != 3 or densities.shape[1:] != (plan.nao, plan.nao):
        raise ValueError("grouped density matrices disagree with the grid plan")
    group_count = int(densities.shape[0])
    fused_inference = (
        os.environ.get("NAO_FUSED_LOCAL_DENSITY", "0") == "1"
        and densities.device.type == "cuda"
        and densities.dtype == torch.float32
        and not torch.is_grad_enabled()
    )
    if fused_inference:
        from model.nao.eval_cuda import (
            contract_local_density_first_jet_cuda,
        )

        # Runtime width buckets form an exact disjoint partition of physical
        # points.  Let every fused leaf write directly into the same global
        # outputs rather than allocating, gathering and index-copying an
        # intermediate first jet for each leaf.
        rho = densities.new_empty(group_count, plan.point_count)
        rho_gradient = densities.new_empty(group_count, plan.point_count, 3)

        def leaves(root: PaddedLocalGridBatches):
            for child in root.density_buckets or (root,):
                if child.density_buckets:
                    yield from leaves(child)
                else:
                    yield child

        for stored_leaf in leaves(plan):
            leaf = (
                stored_leaf
                if stored_leaf.values.device == densities.device
                else move_padded_local_grid_batches(
                    stored_leaf, densities.device, want_gradient=True
                )
            )
            contract_local_density_first_jet_cuda(
                densities,
                leaf.values,
                leaf.gradients,
                leaf.points,
                leaf.point_mask,
                leaf.ao_indices,
                leaf.ao_mask,
                plan.point_count,
                rho=rho,
                rho_gradient=rho_gradient,
            )
        return rho, rho_gradient
    if plan.density_buckets:
        coalesced = _coalesced_density_root(plan, group_count)
        if coalesced is not None:
            return contract_density_first_jet_groups_padded(
                densities, coalesced
            )
        work_densities = densities.to(
            dtype=_padded_compute_dtype(plan.values.dtype)
        )
        rho = work_densities.new_empty(group_count, plan.point_count)
        rho_gradient = work_densities.new_empty(
            group_count, plan.point_count, 3
        )
        for stored_bucket in plan.density_buckets:
            bucket = (
                stored_bucket
                if stored_bucket.values.device == densities.device
                else move_padded_local_grid_batches(
                    stored_bucket, densities.device, want_gradient=True
                )
            )
            local_rho, local_gradient = contract_density_first_jet_groups_padded(
                work_densities, bucket
            )
            _flat, valid = _padded_valid_indices(bucket)
            rho = rho.index_copy(1, valid, local_rho.index_select(1, valid))
            rho_gradient = rho_gradient.index_copy(
                1, valid, local_gradient.index_select(1, valid)
            )
        return rho, rho_gradient

    def leaf(
        local_densities: torch.Tensor,
        local_values: torch.Tensor,
        local_gradients: torch.Tensor,
        local_indices: torch.Tensor,
        local_pair_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        local_values = local_values.to(dtype=local_densities.dtype)
        local_gradients = local_gradients.to(dtype=local_densities.dtype)
        grouped_density = local_densities[
            :, local_indices[:, :, None], local_indices[:, None, :]
        ]
        grouped_density = grouped_density * local_pair_mask[None]
        projected = torch.einsum(
            "bpa,gbac->gbpc", local_values, grouped_density
        )
        rho_rows = torch.einsum(
            "gbpa,bpa->gbp", projected, local_values
        )
        gradient_rows = 2.0 * torch.einsum(
            "gbpa,bpxa->gbpx", projected, local_gradients
        )
        return rho_rows, gradient_rows

    indices = plan.ao_indices
    pair_mask = plan.ao_mask[:, :, None] & plan.ao_mask[:, None, :]

    # Cached/refreshed periodic topologies can outlive the construction-time
    # scratch policy that originally bucketed them.  Enforce the same bound
    # at the consuming contraction as a final authority: an oversized leaf
    # is split only along its independent padded-batch dimension.  This is an
    # execution partition, not a numerical approximation, and prevents one
    # stale/coalesced width class from allocating O(batch * width**2) beside
    # live neural force graphs on larger cells.
    arithmetic_bytes = torch.empty(
        (), dtype=_padded_compute_dtype(plan.values.dtype)
    ).element_size()
    leaf_budget_mib = float(
        os.environ.get("NAO_LOCAL_DENSITY_BUCKET_SCRATCH_MIB", "128")
    )
    if leaf_budget_mib <= 0.0:
        raise ValueError("local density scratch budget must be positive")
    bytes_per_batch = max(
        1,
        int(group_count)
        * int(indices.shape[1])
        * int(indices.shape[1])
        * int(arithmetic_bytes),
    )
    maximum_leaf_batches = max(
        1, int(leaf_budget_mib * 1024**2) // bytes_per_batch
    )
    if int(indices.shape[0]) > maximum_leaf_batches:
        work_densities = densities.to(
            dtype=_padded_compute_dtype(plan.values.dtype)
        )
        rho = work_densities.new_empty(group_count, plan.point_count)
        rho_gradient = work_densities.new_empty(
            group_count, plan.point_count, 3
        )
        for start in range(0, int(indices.shape[0]), maximum_leaf_batches):
            stop = min(start + maximum_leaf_batches, int(indices.shape[0]))
            local_values = plan.values[start:stop]
            local_gradients = plan.gradients[start:stop]
            local_indices = indices[start:stop]
            local_pair_mask = pair_mask[start:stop]
            needs_local_reverse = torch.is_grad_enabled() and (
                work_densities.requires_grad
                or local_values.requires_grad
                or local_gradients.requires_grad
            )
            if needs_local_reverse:
                rho_rows, gradient_rows = checkpoint(
                    leaf,
                    work_densities,
                    local_values,
                    local_gradients,
                    local_indices,
                    local_pair_mask,
                    use_reentrant=False,
                )
            else:
                rho_rows, gradient_rows = leaf(
                    work_densities,
                    local_values,
                    local_gradients,
                    local_indices,
                    local_pair_mask,
                )
            local_point_mask = plan.point_mask[start:stop]
            valid_flat = torch.nonzero(
                local_point_mask.reshape(-1), as_tuple=False
            ).flatten()
            valid_points = plan.points[start:stop].reshape(-1).index_select(
                0, valid_flat
            )
            rho = rho.index_copy(
                1,
                valid_points,
                rho_rows.reshape(group_count, -1).index_select(1, valid_flat),
            )
            rho_gradient = rho_gradient.index_copy(
                1,
                valid_points,
                gradient_rows.reshape(group_count, -1, 3).index_select(
                    1, valid_flat
                ),
            )
        return rho, rho_gradient

    needs_geometry_reverse = torch.is_grad_enabled() and (
        densities.requires_grad
        or plan.values.requires_grad
        or plan.gradients.requires_grad
    )
    if needs_geometry_reverse:
        # The gathered [group,tile,AO,AO] block is much larger than the
        # physical local AO fields.  Retaining one for every spatial tile
        # made the nominally local W32 force tape larger than its dense
        # counterpart.  Non-reentrant checkpointing rematerializes one
        # bounded tile during reverse and remains compatible with mixed
        # derivatives used in training.
        rho_rows, gradient_rows = checkpoint(
            leaf,
            densities,
            plan.values,
            plan.gradients,
            indices,
            pair_mask,
            use_reentrant=False,
        )
    else:
        rho_rows, gradient_rows = leaf(
            densities,
            plan.values,
            plan.gradients,
            indices,
            pair_mask,
        )
    valid_flat, valid_points = _padded_valid_indices(plan)
    rho = densities.new_empty(group_count, plan.point_count).index_copy(
        1,
        valid_points,
        rho_rows.reshape(group_count, -1).index_select(1, valid_flat),
    )
    rho_gradient = densities.new_empty(
        group_count, plan.point_count, 3
    ).index_copy(
        1,
        valid_points,
        gradient_rows.reshape(group_count, -1, 3).index_select(1, valid_flat),
    )
    return rho, rho_gradient


def contract_density_padded(
    density: torch.Tensor | BlockDiagonalAOMatrix,
    plan: PaddedLocalGridBatches,
) -> torch.Tensor:
    """Value-only density contraction for Hartree and local scalar terms."""

    exemplar = _matrix_exemplar(density)
    if plan.density_buckets:
        work_density = (
            density.to(dtype=_padded_compute_dtype(plan.values.dtype))
            if isinstance(density, torch.Tensor)
            else density
        )
        work_exemplar = _matrix_exemplar(work_density)
        rho = work_exemplar.new_empty(plan.point_count)
        for stored_bucket in plan.density_buckets:
            bucket = (
                stored_bucket
                if stored_bucket.values.device == exemplar.device
                else move_padded_local_grid_batches(
                    stored_bucket, exemplar.device, want_gradient=False
                )
            )
            local = contract_density_padded(work_density, bucket)
            _flat, valid = _padded_valid_indices(bucket)
            rho = rho.index_copy(0, valid, local.index_select(0, valid))
            del local, bucket
        return rho

    indices = plan.ao_indices
    pair_mask = plan.ao_mask[:, :, None] & plan.ao_mask[:, None, :]

    def leaf(local_density_matrix, local_values):
        local_density = _gather_local_density(
            local_density_matrix, indices, plan.ao_mask
        )
        local_density = local_density * pair_mask
        values = local_values.to(local_density)
        projected = torch.bmm(values, local_density)
        return (projected * values).sum(-1)

    if (
        isinstance(density, torch.Tensor)
        and torch.is_grad_enabled()
        and (density.requires_grad or plan.values.requires_grad)
    ):
        rho_batch = checkpoint(
            leaf,
            density,
            plan.values,
            use_reentrant=False,
        )
    else:
        rho_batch = leaf(density, plan.values)
    valid_flat, valid_points = _padded_valid_indices(plan)
    rho = exemplar.new_empty(plan.point_count)
    return rho.index_copy(
        0, valid_points, rho_batch.reshape(-1).index_select(0, valid_flat)
    )


def project_density_values_padded(
    density: torch.Tensor | BlockDiagonalAOMatrix,
    plan: PaddedLocalGridBatches,
) -> torch.Tensor:
    """Return ``phi @ P`` in one padded compact-AO tile layout.

    This is the value-only force counterpart of
    :func:`project_density_orbitals_padded`.  It supports both dense and
    disconnected block storage and deliberately retains the padded layout so
    the analytic AO-coordinate VJP can consume it without a global AO field.
    """

    if plan.density_buckets:
        raise ValueError("density-value projection requires one force root plan")
    local_density = _gather_local_density(
        density, plan.ao_indices, plan.ao_mask
    )
    pair_mask = plan.ao_mask[:, :, None] & plan.ao_mask[:, None, :]
    local_density = local_density * pair_mask
    values = plan.values.to(local_density)
    projected = torch.bmm(values, local_density)
    valid = plan.point_mask[:, :, None] & plan.ao_mask[:, None, :]
    return projected * valid


def project_density_orbitals_padded(
    density: torch.Tensor,
    plan: PaddedLocalGridBatches,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``phi @ P`` and ``grad(phi) @ P`` in the packed AO layout.

    These are the only orbital projections required to form the XC functional's AO value
    and gradient cotangents.  Keeping them in ``[tile,point,local-AO]`` form
    avoids the quadratic ``[global-point,global-AO]`` force workspace on large
    compact systems.
    """

    indices = plan.ao_indices
    local_density = density[
        indices[:, :, None], indices[:, None, :]
    ]
    pair_mask = plan.ao_mask[:, :, None] & plan.ao_mask[:, None, :]
    local_density = local_density * pair_mask
    values = plan.values.to(local_density)
    gradients = plan.gradients.to(local_density)
    projected = torch.bmm(values, local_density)
    projected_gradient = torch.einsum(
        "bpxa,bac->bpxc", gradients, local_density
    )
    valid = plan.point_mask[:, :, None] & plan.ao_mask[:, None, :]
    projected = projected * valid
    projected_gradient = projected_gradient * valid[:, :, None, :]
    return projected, projected_gradient


def project_orbitals_padded(
    coefficients: torch.Tensor,
    plan: PaddedLocalGridBatches,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project arbitrary orbital columns through active-AO spatial tiles.

    This is the local counterpart of ``ao @ coefficients`` used by projected
    OV/VV training losses.  It intentionally materializes only the requested
    point-by-orbital result; the much larger point-by-global-AO field never
    exists.  Geometry gradients remain exact through the padded AO payloads.
    """

    orbital_count = int(coefficients.shape[1])
    values = coefficients.new_zeros(plan.point_count, orbital_count)
    gradients = coefficients.new_zeros(3, plan.point_count, orbital_count)
    plans = plan.density_buckets or (plan,)
    for local in plans:
        local_coefficients = coefficients.index_select(
            0, local.ao_indices.reshape(-1)
        ).reshape(*local.ao_indices.shape, orbital_count)
        local_coefficients = local_coefficients * local.ao_mask[:, :, None]
        local_values = torch.bmm(
            local.values.to(coefficients), local_coefficients
        )
        local_gradients = torch.einsum(
            "bpxa,bai->bpxi",
            local.gradients.to(coefficients),
            local_coefficients,
        )
        valid_flat, valid_points = _padded_valid_indices(local)
        values = values.index_copy(
            0,
            valid_points,
            local_values.reshape(-1, orbital_count).index_select(0, valid_flat),
        )
        gradients = gradients.index_copy(
            1,
            valid_points,
            local_gradients.reshape(-1, 3, orbital_count)
            .index_select(0, valid_flat)
            .permute(1, 0, 2),
        )
    return values, gradients


def contract_projected_directions_padded(
    directions,
    plan: PaddedLocalGridBatches,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Contract low-rank AO-density directions entirely inside local tiles.

    ``directions`` contains ``(coordinate, left, right)`` triples describing
    ``left @ coordinate @ right.T``.  Only scalar density, gradient, and tau
    corrections are scattered back to the physical point order; potentially
    enormous global occupied/virtual orbital fields never become live.
    """

    density, gradient, kinetic = contract_projected_direction_groups_padded(
        [directions], plan
    )
    return density[0], gradient[0], kinetic[0]


def contract_projected_direction_groups_padded(
    direction_groups,
    plan: PaddedLocalGridBatches,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Contract several spin/direction groups with shared orbital fields."""

    exemplar = next(
        (group[0][0] for group in direction_groups if group), plan.values
    )
    group_count = len(direction_groups)
    density = exemplar.new_zeros(group_count, plan.point_count)
    gradient = exemplar.new_zeros(group_count, 3, plan.point_count)
    kinetic = exemplar.new_zeros(group_count, plan.point_count)
    plans = plan.density_buckets or (plan,)
    for local in plans:
        coefficient_cache = {}

        def local_coefficients(coefficients):
            key = (
                coefficients.untyped_storage().data_ptr(),
                coefficients.storage_offset(),
                tuple(coefficients.shape),
                tuple(coefficients.stride()),
            )
            cached = coefficient_cache.get(key)
            if cached is None:
                cached = coefficients.to(exemplar).index_select(
                    0, local.ao_indices.reshape(-1)
                ).reshape(
                    *local.ao_indices.shape, int(coefficients.shape[1])
                )
                cached = cached * local.ao_mask[:, :, None]
                coefficient_cache[key] = cached
            return cached

        density_blocks = []
        for directions in direction_groups:
            density_block_total = exemplar.new_zeros(
                local.ao_indices.shape[0],
                local.ao_indices.shape[1],
                local.ao_indices.shape[1],
            )
            for coordinate, left, right in directions:
                left_local = local_coefficients(left)
                right_local = local_coefficients(right)
                coordinate_local = coordinate.to(exemplar)
                # Contract the global projected-orbital direction into the
                # bounded active-AO tile before touching grid points.  This is
                # exactly 0.5*(L X R^T + R X^T L^T), but its live dimensions
                # are [tile,active-AO,active-AO] rather than
                # [point,occupied/virtual].
                density_block = torch.matmul(
                    torch.matmul(left_local, coordinate_local),
                    right_local.transpose(1, 2),
                )
                density_block = 0.5 * (
                    density_block + density_block.transpose(1, 2)
                )
                density_block_total = density_block_total + density_block
            density_blocks.append(density_block_total)

        # Fuse all projected-Fock direction groups through the tile payload.
        # This changes G separate point-by-AO traversals into one grouped
        # contraction while retaining bounded [group,tile,active,active]
        # storage and exact additive semantics.
        grouped_density = torch.stack(density_blocks)
        (
            local_density_rows,
            local_gradient_rows,
            local_kinetic_rows,
        ) = _grouped_density_first_jet(
            local.values, local.gradients, grouped_density
        )
        valid_flat, valid_points = _padded_valid_indices(local)
        density = density.index_copy(
            1,
            valid_points,
            local_density_rows.reshape(group_count, -1)
            .index_select(1, valid_flat),
        )
        gradient = gradient.index_copy(
            2,
            valid_points,
            local_gradient_rows.reshape(group_count, -1, 3)
            .index_select(1, valid_flat)
            .permute(0, 2, 1),
        )
        kinetic = kinetic.index_copy(
            1,
            valid_points,
            local_kinetic_rows.reshape(group_count, -1)
            .index_select(1, valid_flat),
        )
    return density, gradient, kinetic


def materialize_dense_ao_fields(
    plan: PaddedLocalGridBatches,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand a small-system packed plan into point-major AO fields."""

    values = plan.values.new_zeros(plan.point_count, plan.nao)
    gradients = plan.values.new_zeros(plan.point_count, 3, plan.nao)
    batch_count, padded_points = plan.points.shape
    maximum_ao = plan.ao_indices.shape[1]
    batch = torch.arange(batch_count, device=plan.values.device)[:, None, None]
    row = torch.arange(padded_points, device=plan.values.device)[None, :, None]
    column = torch.arange(maximum_ao, device=plan.values.device)[None, None, :]
    valid = plan.point_mask[:, :, None] & plan.ao_mask[:, None, :]
    point_index = plan.points[:, :, None].expand(-1, -1, maximum_ao)[valid]
    ao_index = plan.ao_indices[:, None, :].expand(-1, padded_points, -1)[valid]
    values[point_index, ao_index] = plan.values[batch, row, column].expand(
        -1, padded_points, -1
    )[valid]
    if plan.gradients.shape[2] == 3:
        for axis in range(3):
            gradients[point_index, axis, ao_index] = plan.gradients[
                batch, row, axis, column
            ].expand(-1, padded_points, -1)[valid]
    return values, gradients


def materialize_dense_ao_hessians(
    basis,
    blocks,
    *,
    point_count: int | None = None,
) -> torch.Tensor:
    """Expand active compact AO Hessian blocks for the dense-small plan."""

    if blocks.hessians is None:
        raise ValueError("compact AO blocks do not contain Hessians")
    exemplar = blocks.values[0]
    if point_count is None:
        point_count = 0
        for points in blocks.pair_points:
            if points.numel():
                point_count = max(point_count, int(points.max().item()) + 1)
    hessians = exemplar.new_zeros(point_count, 3, 3, int(basis.nao))
    shell_offsets = []
    cursor = 0
    for shell in basis.shells:
        shell_offsets.append(cursor)
        cursor += int(shell.coeffs.shape[1]) * int(shell.cart_to_spherical.shape[1])
    for group_hessian, points, shells in zip(
        blocks.hessians,
        blocks.pair_points,
        blocks.pair_shells,
        strict=True,
    ):
        for local_shell in torch.unique(shells):
            mask = shells == local_shell
            shell_index = int(local_shell)
            start = shell_offsets[shell_index]
            width = int(group_hessian.shape[-2] * group_hessian.shape[-1])
            hessians[points[mask], :, :, start : start + width] = (
                group_hessian[mask].reshape(-1, 3, 3, width)
            )
    return hessians


def assemble_local_potential(
    plan: LocalGridBatchPlan,
    weights: torch.Tensor,
    scalar_field: torch.Tensor,
    *,
    gradient_field: torch.Tensor | None = None,
    tau_field: torch.Tensor | None = None,
) -> torch.Tensor:
    """Adjoint of descriptor contraction with respect to the AO density."""

    matrix = weights.new_zeros(plan.nao, plan.nao)
    for batch in plan.batches:
        points = batch.points
        value = batch.values
        weighted_scalar = weights[points] * scalar_field[points]
        local = value.T @ (weighted_scalar[:, None] * value)
        if gradient_field is not None:
            weighted_gradient = weights[points, None] * gradient_field[points]
            for axis in range(3):
                gradient = batch.gradients[:, axis]
                cross = gradient.T @ (
                    weighted_gradient[:, axis, None] * value
                )
                local = local + cross + cross.T
        if tau_field is not None:
            weighted_tau = 0.5 * weights[points] * tau_field[points]
            for axis in range(3):
                gradient = batch.gradients[:, axis]
                local = local + gradient.T @ (weighted_tau[:, None] * gradient)
        indices = batch.ao_indices
        matrix.index_put_(
            (indices[:, None], indices[None]),
            local,
            accumulate=True,
        )
    return 0.5 * (matrix + matrix.T)


def assemble_local_potential_padded(
    plan: PaddedLocalGridBatches,
    weights: torch.Tensor,
    scalar_field: torch.Tensor,
    *,
    gradient_field: torch.Tensor | None = None,
    tau_field: torch.Tensor | None = None,
    accumulation_backend: str = "torch",
    block_partition: BlockDiagonalAOMatrix | None = None,
) -> torch.Tensor | BlockDiagonalAOMatrix:
    """Vectorized local-potential blocks followed by one sparse accumulation."""

    if plan.density_buckets:
        coalesced = (
            _coalesced_fock_root(plan)
            if block_partition is None and accumulation_backend == "triton"
            else None
        )
        if coalesced is not None:
            return assemble_local_potential_padded(
                coalesced,
                weights,
                scalar_field,
                gradient_field=gradient_field,
                tau_field=tau_field,
                accumulation_backend=accumulation_backend,
                block_partition=None,
            )
        if block_partition is None and accumulation_backend == "triton":
            # Accumulate every local leaf directly into one persistent global
            # matrix.  The previous recursive implementation allocated and
            # added a full [NAO,NAO] matrix for every runtime bucket.  That is
            # harmless at W16 but turns a local Fock build into O(bucket*NAO^2)
            # work for W32/W48.
            from model.nao.eval_cuda import (
                accumulate_local_blocks_cuda,
                assemble_local_potential_cuda,
            )

            # Stored AO payloads may be FP16/BF16 while every contraction is
            # accumulated in the field/SCF compute dtype.  Seeding the global
            # matrix from ``plan.values`` incorrectly forced a half output and
            # made the exact mixed-storage path incompatible with its FP32
            # local blocks.
            matrix = torch.zeros(
                plan.nao,
                plan.nao,
                dtype=_padded_compute_dtype(plan.values.dtype),
                device=plan.values.device,
            )

            def leaves(root):
                for child in root.density_buckets or (root,):
                    if child.density_buckets:
                        yield from leaves(child)
                    else:
                        yield child

            fock_budget_mib = float(
                os.environ.get("NAO_LOCAL_FOCK_BUCKET_SCRATCH_MIB", "128")
            )
            if fock_budget_mib <= 0.0:
                raise ValueError("local Fock scratch budget must be positive")

            def bounded_leaves(bucket):
                batch_count = int(bucket.values.shape[0])
                width = int(bucket.values.shape[-1])
                compute_bytes = torch.empty(
                    (), dtype=_padded_compute_dtype(bucket.values.dtype)
                ).element_size()
                # ``contract_local_potential_blocks_padded`` owns both the
                # local GEMM result and the masked result briefly.  Bound
                # those quadratic payloads independently of whatever cached
                # topology produced this leaf.
                bytes_per_batch = max(
                    1, 2 * width * width * int(compute_bytes)
                )
                maximum_batches = max(
                    1, int(fock_budget_mib * 1024**2) // bytes_per_batch
                )
                if batch_count <= maximum_batches:
                    yield bucket
                    return
                for start in range(0, batch_count, maximum_batches):
                    stop = min(start + maximum_batches, batch_count)
                    point_mask = bucket.point_mask[start:stop]
                    valid_flat = torch.nonzero(
                        point_mask.reshape(-1), as_tuple=False
                    ).flatten()
                    points = bucket.points[start:stop]
                    yield replace(
                        bucket,
                        points=points,
                        point_mask=point_mask,
                        ao_indices=bucket.ao_indices[start:stop],
                        ao_mask=bucket.ao_mask[start:stop],
                        values=bucket.values[start:stop],
                        gradients=bucket.gradients[start:stop],
                        valid_flat_indices=valid_flat,
                        valid_points=points.reshape(-1).index_select(
                            0, valid_flat
                        ),
                        root_rows=(
                            None
                            if bucket.root_rows is None
                            else bucket.root_rows[start:stop]
                        ),
                        density_buckets=(),
                    )

            for stored_bucket in leaves(plan):
                for bucket in bounded_leaves(stored_bucket):
                    fused_inputs = (
                        bucket.values,
                        bucket.gradients,
                        weights,
                        scalar_field,
                        gradient_field,
                        tau_field,
                    )
                    if (
                        os.environ.get("NAO_FUSED_LOCAL_FOCK", "0") == "1"
                        and not torch.is_grad_enabled()
                        and not any(
                            value is not None and value.requires_grad
                            for value in fused_inputs
                        )
                    ):
                        assemble_local_potential_cuda(
                            bucket.values,
                            bucket.gradients,
                            bucket.points,
                            bucket.point_mask,
                            bucket.ao_indices,
                            bucket.ao_mask,
                            weights,
                            scalar_field,
                            plan.nao,
                            gradient_field=gradient_field,
                            tau_field=tau_field,
                            output=matrix,
                            symmetrize=False,
                        )
                        continue
                    local = contract_local_potential_blocks_padded(
                        bucket,
                        weights,
                        scalar_field,
                        gradient_field=gradient_field,
                        tau_field=tau_field,
                    )
                    accumulate_local_blocks_cuda(
                        local,
                        bucket.ao_indices,
                        bucket.ao_mask,
                        plan.nao,
                        output=matrix,
                        symmetrize=False,
                    )
                    del local
            return 0.5 * (matrix + matrix.mT)
        matrix = (
            weights.new_zeros(plan.nao, plan.nao)
            if block_partition is None
            else block_partition.zeros_like()
        )
        for stored_bucket in plan.density_buckets:
            bucket = (
                stored_bucket
                if stored_bucket.values.device == weights.device
                else move_padded_local_grid_batches(
                    stored_bucket,
                    weights.device,
                    want_gradient=(
                        gradient_field is not None or tau_field is not None
                    ),
                )
            )
            current = assemble_local_potential_padded(
                bucket,
                weights,
                scalar_field,
                gradient_field=gradient_field,
                tau_field=tau_field,
                accumulation_backend=accumulation_backend,
                block_partition=block_partition,
            )
            if block_partition is None:
                matrix.add_(current)
            else:
                matrix = matrix + current
            del current, bucket
        return 0.5 * (matrix + matrix.mT)

    local = contract_local_potential_blocks_padded(
        plan,
        weights,
        scalar_field,
        gradient_field=gradient_field,
        tau_field=tau_field,
    )
    return accumulate_local_potential_blocks(
        plan,
        local,
        backend=accumulation_backend,
        block_partition=block_partition,
    )


def apply_local_potential_padded(
    plan: PaddedLocalGridBatches,
    weights: torch.Tensor,
    scalar_field: torch.Tensor,
    coefficients: torch.Tensor,
    *,
    gradient_field: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply a local scalar/GGA operator without assembling its AO matrix.

    Basis-stationarity forces need ``V @ C_occ``, not the complete dense
    parent-space ``V``.  Evaluating that action inside every compact tile
    preserves the exact symmetric GGA operator while replacing quadratic AO
    block outputs by ``[local AO, occupied]`` outputs.  This is especially
    valuable for direct support SCF, where assembling a parent Fock solely to
    form the support-coefficient cotangent defeats much of the compression.
    """

    if coefficients.ndim != 2 or coefficients.shape[0] != plan.nao:
        raise ValueError("local-potential action coefficients have wrong shape")
    if weights.ndim != 1 or scalar_field.shape != weights.shape:
        raise ValueError("local-potential action point fields have wrong shape")
    if gradient_field is not None and gradient_field.shape != (
        len(weights),
        3,
    ):
        raise ValueError("local-potential action gradient field has wrong shape")
    result = coefficients.new_zeros(plan.nao, coefficients.shape[1])

    def leaves(root: PaddedLocalGridBatches):
        for child in root.density_buckets or (root,):
            if child.density_buckets:
                yield from leaves(child)
            else:
                yield child

    for local in leaves(plan):
        indices = local.ao_indices
        ao_mask = local.ao_mask
        point_mask = local.point_mask
        local_coefficients = coefficients.index_select(
            0, indices.reshape(-1)
        ).reshape(*indices.shape, coefficients.shape[1])
        local_coefficients = local_coefficients * ao_mask[..., None]
        values = local.values.to(coefficients)
        gradients = local.gradients.to(coefficients)
        orbital_values = torch.bmm(values, local_coefficients)
        points = local.points
        valid_point = point_mask.to(coefficients)
        scalar = (
            weights.index_select(0, points.reshape(-1))
            * scalar_field.index_select(0, points.reshape(-1))
        ).reshape_as(points).to(coefficients)
        scalar = scalar * valid_point
        right = scalar[..., None] * orbital_values
        local_result = torch.einsum("bpa,bpi->bai", values, right)
        if gradient_field is not None:
            orbital_gradients = torch.einsum(
                "bpxa,bai->bpxi", gradients, local_coefficients
            )
            point_gradient = gradient_field.index_select(
                0, points.reshape(-1)
            ).reshape(*points.shape, 3).to(coefficients)
            point_weight = weights.index_select(
                0, points.reshape(-1)
            ).reshape_as(points).to(coefficients)
            point_gradient = (
                point_gradient
                * point_weight[..., None]
                * valid_point[..., None]
            )
            local_result = local_result + torch.einsum(
                "bpa,bpx,bpxi->bai",
                values,
                point_gradient,
                orbital_gradients,
            )
            local_result = local_result + torch.einsum(
                "bpxa,bpx,bpi->bai",
                gradients,
                point_gradient,
                orbital_values,
            )
        local_result = local_result * ao_mask[..., None]
        result.index_add_(
            0,
            indices.reshape(-1),
            local_result.reshape(-1, coefficients.shape[1]),
        )
    return result


def contract_orbitals_first_jet_padded(
    coefficients: torch.Tensor,
    plan: PaddedLocalGridBatches,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate selected orbitals and their gradients on a local AO plan.

    Response theory naturally works with occupied and virtual orbital values,
    not a dense AO density-response matrix.  This contraction traverses the
    same compact-support tiles as the density/Fock kernels and returns only
    ``[point, orbital]`` fields.  At fixed locality its storage and arithmetic
    therefore grow linearly with system size for a fixed number of selected
    orbitals per local response block.

    The routine is exact for the supplied compact AO plan; it introduces no
    additional cutoff or numerical approximation.
    """

    if coefficients.ndim != 2 or coefficients.shape[0] != plan.nao:
        raise ValueError("local orbital coefficients have wrong shape")
    orbital_count = int(coefficients.shape[1])
    values_out = coefficients.new_empty(plan.point_count, orbital_count)
    gradients_out = coefficients.new_empty(
        plan.point_count, 3, orbital_count
    )

    def leaves(root: PaddedLocalGridBatches):
        for child in root.density_buckets or (root,):
            if child.density_buckets:
                yield from leaves(child)
            else:
                yield child

    for stored_leaf in leaves(plan):
        leaf = (
            stored_leaf
            if stored_leaf.values.device == coefficients.device
            else move_padded_local_grid_batches(
                stored_leaf, coefficients.device, want_gradient=True
            )
        )
        indices = leaf.ao_indices
        local_coefficients = coefficients.index_select(
            0, indices.reshape(-1)
        ).reshape(*indices.shape, orbital_count)
        local_coefficients = local_coefficients * leaf.ao_mask[..., None]
        local_values = torch.bmm(
            leaf.values.to(coefficients), local_coefficients
        )
        local_gradients = torch.einsum(
            "bpxa,bai->bpxi",
            leaf.gradients.to(coefficients),
            local_coefficients,
        )
        valid_flat, valid_points = _padded_valid_indices(leaf)
        values_out = values_out.index_copy(
            0,
            valid_points,
            local_values.reshape(-1, orbital_count).index_select(
                0, valid_flat
            ),
        )
        gradients_out = gradients_out.index_copy(
            0,
            valid_points,
            local_gradients.reshape(-1, 3, orbital_count).index_select(
                0, valid_flat
            ),
        )
    return values_out, gradients_out


def contract_orbital_values_padded(
    coefficients: torch.Tensor,
    plan: PaddedLocalGridBatches,
) -> torch.Tensor:
    """Evaluate selected orbitals without allocating their point gradients.

    This is the response-density fitting counterpart of
    :func:`contract_orbitals_first_jet_padded`.  RIS transition projections
    need only orbital values; at large occupied rank the unused three-vector
    field is otherwise one of the dominant persistent allocations.
    """

    if coefficients.ndim != 2 or coefficients.shape[0] != plan.nao:
        raise ValueError("local orbital coefficients have wrong shape")
    orbital_count = int(coefficients.shape[1])
    values_out = coefficients.new_empty(plan.point_count, orbital_count)

    def leaves(root: PaddedLocalGridBatches):
        for child in root.density_buckets or (root,):
            if child.density_buckets:
                yield from leaves(child)
            else:
                yield child

    for stored_leaf in leaves(plan):
        leaf = (
            stored_leaf
            if stored_leaf.values.device == coefficients.device
            else move_padded_local_grid_batches(
                stored_leaf, coefficients.device, want_gradient=False
            )
        )
        indices = leaf.ao_indices
        local_coefficients = coefficients.index_select(
            0, indices.reshape(-1)
        ).reshape(*indices.shape, orbital_count)
        local_coefficients = local_coefficients * leaf.ao_mask[..., None]
        local_values = torch.bmm(
            leaf.values.to(coefficients), local_coefficients
        )
        valid_flat, valid_points = _padded_valid_indices(leaf)
        selected_values = local_values.reshape(-1, orbital_count).index_select(
            0, valid_flat
        )
        if coefficients.requires_grad:
            values_out = values_out.index_copy(0, valid_points, selected_values)
        else:
            # RIS orbitals are a detached SCF endpoint.  The former out-of-place
            # update recopied the complete [point,orbital] field once per local
            # leaf (more than one thousand times at W64), even though the leaf
            # point sets are disjoint.  A single preallocated destination is
            # the exact fixed-state contraction and avoids that quadratic
            # output traffic.
            values_out.index_copy_(0, valid_points, selected_values)
    return values_out


def contract_local_potential_blocks_padded(
    plan: PaddedLocalGridBatches,
    weights: torch.Tensor,
    scalar_field: torch.Tensor,
    *,
    gradient_field: torch.Tensor | None = None,
    tau_field: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return dense local AO blocks without global matrix accumulation."""

    safe_points = plan.points
    point_mask = plan.point_mask
    compute_dtype = _padded_compute_dtype(plan.values.dtype)
    value = plan.values.to(dtype=compute_dtype)
    gradients = plan.gradients.to(dtype=compute_dtype)
    # Form one right-hand AO field and defer Hermitian symmetrization until
    # after sparse accumulation.  For a GGA first-jet adjoint,
    #
    #   sym[V^T(s V + 2 sum_x g_x G_x)]
    #     = V^T s V + sum_x (V^T g_x G_x + G_x^T g_x V).
    #
    # The former implementation evaluated the right-hand side with four
    # separate AO-by-AO GEMMs and retained another full local matrix for each
    # Cartesian cross term.  This evaluates the identical symmetric Fock
    # contribution with one GEMM and an AO-field-sized workspace.
    weighted_scalar = (
        weights[safe_points].to(dtype=value.dtype)
        * scalar_field[safe_points].to(dtype=value.dtype)
        * point_mask
    )
    right = weighted_scalar[:, :, None] * value
    if gradient_field is not None:
        weighted_gradient = (
            weights[safe_points, None].to(dtype=value.dtype)
            * gradient_field[safe_points].to(dtype=value.dtype)
            * point_mask[:, :, None]
        )
        for axis in range(3):
            derivative = gradients[:, :, axis]
            right = right + (
                2.0
                * weighted_gradient[:, :, axis, None]
                * derivative
            )
    local = torch.bmm(value.transpose(1, 2), right)
    if tau_field is not None:
        weighted_tau = (
            0.5
            * weights[safe_points].to(dtype=value.dtype)
            * tau_field[safe_points].to(dtype=value.dtype)
            * point_mask
        )
        for axis in range(3):
            derivative = gradients[:, :, axis]
            local.add_(
                torch.bmm(
                    derivative.transpose(1, 2),
                    weighted_tau[:, :, None] * derivative,
                )
            )
    pair_mask = plan.ao_mask[:, :, None] & plan.ao_mask[:, None, :]
    return local * pair_mask


def accumulate_local_potential_blocks(
    plan: PaddedLocalGridBatches,
    local: torch.Tensor,
    *,
    backend: str = "torch",
    block_partition: BlockDiagonalAOMatrix | None = None,
) -> torch.Tensor | BlockDiagonalAOMatrix:
    """Accumulate local AO blocks into the current dense-SCF matrix format."""

    if backend == "triton" and block_partition is None:
        from model.nao.eval_cuda import (
            accumulate_local_blocks_cuda,
        )

        return accumulate_local_blocks_cuda(
            local, plan.ao_indices, plan.ao_mask, plan.nao
        )
    if backend not in {"torch", "triton"}:
        raise ValueError("accumulation backend must be 'torch' or 'triton'")
    pair_mask = plan.ao_mask[:, :, None] & plan.ao_mask[:, None, :]
    if block_partition is not None:
        if plan.ao_indices.shape[0] == 0 or plan.ao_indices.shape[1] == 0:
            return block_partition.zeros_like()
        if not bool(torch.all(plan.ao_mask[:, 0])):
            raise ValueError("every compact AO tile must contain one active AO")
        ao_component = block_partition.block_of_ao[plan.ao_indices]
        local_indices = block_partition.local_of_ao[plan.ao_indices]
        blocks = [torch.zeros_like(value) for value in block_partition.blocks]
        row_component = ao_component[:, :, None]
        column_component = ao_component[:, None, :]
        local_pair_mask = pair_mask & (row_component == column_component)
        rows = local_indices[:, :, None].expand_as(local)
        columns = local_indices[:, None, :].expand_as(local)
        for component in torch.unique(ao_component[plan.ao_mask]).tolist():
            selected_mask = local_pair_mask & (
                row_component == int(component)
            )
            blocks[int(component)].index_put_(
                (rows[selected_mask], columns[selected_mask]),
                local[selected_mask],
                accumulate=True,
            )
        return block_partition.with_blocks(
            tuple(0.5 * (value + value.mT) for value in blocks)
        )
    rows = plan.ao_indices[:, :, None].expand_as(local)
    columns = plan.ao_indices[:, None, :].expand_as(local)
    matrix = local.new_zeros(plan.nao, plan.nao)
    matrix.index_put_(
        (rows[pair_mask], columns[pair_mask]),
        local[pair_mask],
        accumulate=True,
    )
    return 0.5 * (matrix + matrix.T)
