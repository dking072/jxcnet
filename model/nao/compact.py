"""Finite-support shell plans and matched compact AO evaluators.

The compact interface deliberately returns packed point--shell blocks rather
than a dense ``[grid,nao]`` array.  Materialising the latter would throw away
the locality benefit before density/Fock contractions can use it.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import torch
from torch.autograd.function import once_differentiable

from model.nao.radial_spline import evaluate_quintic



@dataclass(frozen=True)
class CompactShellPlan:
    """Packed active point--shell pairs grouped by Gaussian shell shape."""

    group_shell_indices: tuple[torch.Tensor, ...]
    group_pair_shell: tuple[torch.Tensor, ...]
    group_pair_point: tuple[torch.Tensor, ...]
    cutoffs: torch.Tensor
    switch_widths: torch.Tensor
    point_count: int
    nao: int

    @property
    def active_point_shell_pairs(self) -> int:
        return sum(int(value.numel()) for value in self.group_pair_point)

    @property
    def dense_point_shell_pairs(self) -> int:
        return int(self.point_count * self.cutoffs.numel())

    @property
    def active_fraction(self) -> float:
        return self.active_point_shell_pairs / max(1, self.dense_point_shell_pairs)


@dataclass(frozen=True)
class CompactAOBlocks:
    """Values/gradients for active pairs; one tensor per shell-shape group."""

    values: tuple[torch.Tensor, ...]  # pair, contraction, spherical
    gradients: tuple[torch.Tensor, ...]  # pair, xyz, contraction, spherical
    pair_points: tuple[torch.Tensor, ...]
    pair_shells: tuple[torch.Tensor, ...]  # global shell index
    hessians: tuple[torch.Tensor, ...] | None = None


@dataclass(frozen=True)
class CompactGaussianBatchGroupPlan:
    """Immutable gather topology for one Gaussian shell-shape group."""

    counts: tuple[int, ...]
    local_shell: torch.Tensor
    point: torch.Tensor
    frame: torch.Tensor
    global_shell: torch.Tensor
    atoms: torch.Tensor
    exponents: torch.Tensor
    coefficients: torch.Tensor
    powers: torch.Tensor
    transform: torch.Tensor


@dataclass(frozen=True)
class CompactGaussianBatchPlan:
    """Compiled per-image gather topology for recurring Gaussian AO batches.

    A persistent MD topology keeps the active point--shell pairs fixed inside
    its skin.  Concatenating those integer lists and rebuilding the frame rows
    on every geometry is pure dispatch/allocation overhead, particularly for
    replicated cells with many image jobs.  This plan owns only immutable
    integer metadata; values and derivatives remain fully geometry-live.
    """

    groups: tuple[CompactGaussianBatchGroupPlan, ...]


def compile_compact_gaussian_batch_plan(
    basis,
    plans: tuple[CompactShellPlan, ...],
) -> CompactGaussianBatchPlan:
    """Compile immutable gathers shared by recurring Gaussian AO evaluations."""

    if not plans:
        raise ValueError("one nonempty compact shell-plan batch is required")
    group_count = len(plans[0].group_shell_indices)
    if any(len(plan.group_shell_indices) != group_count for plan in plans):
        raise ValueError("compact Gaussian block plans have different groups")
    groups = []
    for group_index in range(group_count):
        counts = tuple(
            int(plan.group_pair_shell[group_index].numel()) for plan in plans
        )
        local_shell = torch.cat(
            [plan.group_pair_shell[group_index] for plan in plans]
        )
        point = torch.cat([plan.group_pair_point[group_index] for plan in plans])
        frame = torch.cat(
            [
                torch.full_like(plan.group_pair_point[group_index], index)
                for index, plan in enumerate(plans)
            ]
        )
        indices = plans[0].group_shell_indices[group_index]
        if any(
            plan.group_shell_indices[group_index].data_ptr()
            != indices.data_ptr()
            and not torch.equal(plan.group_shell_indices[group_index], indices)
            for plan in plans[1:]
        ):
            raise ValueError("compact Gaussian block shell ordering differs")
        groups.append(
            CompactGaussianBatchGroupPlan(
                counts=counts,
                local_shell=local_shell,
                point=point,
                frame=frame,
                global_shell=indices[local_shell],
                atoms=torch.as_tensor(
                    [basis.shells[int(index)].ia for index in indices],
                    dtype=torch.long,
                    device=indices.device,
                ),
                exponents=torch.stack(
                    [basis.shells[int(index)].exps for index in indices]
                ),
                coefficients=torch.stack(
                    [basis.shells[int(index)].coeffs for index in indices]
                ),
                powers=torch.as_tensor(
                    basis.shells[int(indices[0])].cartesian_powers,
                    dtype=torch.int32,
                    device=indices.device,
                ).contiguous(),
                transform=basis.shells[int(indices[0])].cart_to_spherical.to(
                    device=indices.device
                ).contiguous(),
            )
        )
    return CompactGaussianBatchPlan(groups=tuple(groups))


def _raw_radial(shell, radius: torch.Tensor):
    exponential = torch.exp(-radius[:, None] ** 2 * shell.exps[None])
    weighted = exponential[:, :, None] * shell.coeffs[None]
    value = weighted.sum(1)
    first = (
        -2.0
        * radius[:, None, None]
        * shell.exps[None, :, None]
        * weighted
    ).sum(1)
    return value, first


def derive_shell_cutoffs(
    basis,
    *,
    relative_amplitude: float = 1.0e-7,
    maximum_radius: float = 18.0,
    scan_spacing: float = 0.002,
    minimum_switch_width: float = 0.4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Conservative shell cutoffs from the radial AO envelope.

    This is an amplitude screen used for the locality campaign, not a fitted
    electronic approximation.  End-to-end energy/force certification remains
    the acceptance gate.
    """

    if not 0.0 < relative_amplitude < 1.0:
        raise ValueError("relative_amplitude must lie in (0,1)")
    cutoffs = []
    widths = []
    templates: dict[tuple, tuple[float, float]] = {}
    for shell in basis.shells:
        fingerprint = (
            int(shell.angular),
            hashlib.sha1(
                shell.exps.detach().cpu().numpy().tobytes()
                + shell.coeffs.detach().cpu().numpy().tobytes()
            ).hexdigest(),
        )
        cached = templates.get(fingerprint)
        if cached is not None:
            cutoff, width = cached
            cutoffs.append(cutoff)
            widths.append(width)
            continue
        radius = torch.arange(
            0.0,
            maximum_radius + scan_spacing,
            scan_spacing,
            dtype=shell.exps.dtype,
            device=shell.exps.device,
        )
        radial, _ = _raw_radial(shell, radius)
        envelope = radial.abs().amax(-1) * radius.pow(shell.angular)
        threshold = relative_amplitude * envelope.max()
        active = torch.nonzero(envelope >= threshold).flatten()
        last = float(radius[active[-1]]) if active.numel() else 0.0
        width = max(float(minimum_switch_width), 0.1 * last)
        cutoff = min(float(maximum_radius), last + width)
        width = min(width, max(cutoff, scan_spacing))
        templates[fingerprint] = (cutoff, width)
        cutoffs.append(cutoff)
        widths.append(width)
    reference = basis.shells[0].exps
    return (
        torch.tensor(cutoffs, dtype=reference.dtype, device=reference.device),
        torch.tensor(widths, dtype=reference.dtype, device=reference.device),
    )


def shell_cutoff_errors(
    basis,
    cutoffs: torch.Tensor,
    switch_widths: torch.Tensor,
    *,
    maximum_radius: float = 25.0,
    spacing: float = 0.002,
) -> dict[str, torch.Tensor]:
    """Numerical self-norm and kinetic-energy perturbations per shell.

    Angular normalization cancels from these relative radial diagnostics.
    They are inexpensive pre-gates; molecular overlap, energy, and force
    errors remain the final certification.
    """

    norm_errors = []
    kinetic_errors = []
    for index, shell in enumerate(basis.shells):
        radius = torch.arange(
            0.0,
            maximum_radius + spacing,
            spacing,
            dtype=shell.exps.dtype,
            device=shell.exps.device,
        )
        g, gp = _raw_radial(shell, radius)
        envelope, envelope_first = smooth_compact_envelope(
            radius, cutoffs[index], switch_widths[index]
        )
        power = radius[:, None].pow(shell.angular)
        radial = g * power
        compact = g * envelope[:, None] * power
        if shell.angular:
            lower = radius[:, None].pow(shell.angular - 1)
            derivative = gp * power + shell.angular * g * lower
            compact_derivative = (
                (gp * envelope[:, None] + g * envelope_first[:, None]) * power
                + shell.angular * g * envelope[:, None] * lower
            )
        else:
            derivative = gp
            compact_derivative = gp * envelope[:, None] + g * envelope_first[:, None]
        measure = radius[:, None].square()
        norm = torch.trapezoid(radial.square() * measure, radius, dim=0)
        compact_norm = torch.trapezoid(compact.square() * measure, radius, dim=0)
        angular = shell.angular * (shell.angular + 1)
        kinetic_density = derivative.square() * measure + angular * radial.square()
        compact_kinetic_density = (
            compact_derivative.square() * measure + angular * compact.square()
        )
        kinetic = torch.trapezoid(kinetic_density, radius, dim=0)
        compact_kinetic = torch.trapezoid(
            compact_kinetic_density, radius, dim=0
        )
        norm_errors.append(((compact_norm - norm) / norm.clamp_min(1e-30)).abs())
        kinetic_errors.append(
            ((compact_kinetic - kinetic) / kinetic.clamp_min(1e-30)).abs()
        )
    return {
        "relative_self_norm": torch.cat(norm_errors),
        "relative_self_kinetic": torch.cat(kinetic_errors),
    }


def smooth_compact_envelope(
    radius: torch.Tensor,
    cutoff: torch.Tensor,
    width: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """C2 quintic switch and its radius derivative."""

    start = cutoff - width
    coordinate = ((radius - start) / width).clamp(0.0, 1.0)
    smooth = 6.0 * coordinate**5 - 15.0 * coordinate**4 + 10.0 * coordinate**3
    value = torch.where(radius <= start, torch.ones_like(radius), 1.0 - smooth)
    value = torch.where(radius >= cutoff, torch.zeros_like(radius), value)
    derivative = -(
        30.0 * coordinate**4 - 60.0 * coordinate**3 + 30.0 * coordinate**2
    ) / width
    interior = (radius > start) & (radius < cutoff)
    return value, torch.where(interior, derivative, torch.zeros_like(derivative))


def smooth_compact_envelope_second(
    radius: torch.Tensor,
    cutoff: torch.Tensor,
    width: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """C2 quintic switch with its first two radius derivatives."""

    value, first = smooth_compact_envelope(radius, cutoff, width)
    start = cutoff - width
    coordinate = ((radius - start) / width).clamp(0.0, 1.0)
    second = -(
        120.0 * coordinate**3
        - 180.0 * coordinate**2
        + 60.0 * coordinate
    ) / width.square()
    interior = (radius > start) & (radius < cutoff)
    return value, first, torch.where(
        interior, second, torch.zeros_like(second)
    )


def compact_shell_group_metadata(basis, device) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    """Compile immutable global shell indices/centers by evaluation shape."""

    from model.grids.ao import _shell_shape_groups

    return tuple(
        (
            torch.tensor(
                [index for index, _ in group],
                dtype=torch.long,
                device=device,
            ),
            torch.tensor(
                [shell.ia for _, shell in group],
                dtype=torch.long,
                device=device,
            ),
        )
        for group in _shell_shape_groups(basis)
    )


def build_compact_shell_plan(
    basis,
    atom_coords: torch.Tensor,
    grid_coords: torch.Tensor,
    cutoffs: torch.Tensor,
    switch_widths: torch.Tensor,
    *,
    active_atoms: torch.Tensor | None = None,
    shell_group_metadata: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    | None = None,
    active_group_rows: tuple[torch.Tensor, ...] | None = None,
) -> CompactShellPlan:
    """Build an exact packed active-pair list for one geometry.

    ``active_atoms`` is an admission accelerator for disconnected component
    grids.  It does not introduce another physical cutoff: callers may supply
    it only when compact support has already proved that no point in the
    requested grid domain can overlap a shell on an omitted atom.  Pair shell
    indices retain their global-basis convention, so every downstream density
    and force contraction remains unchanged.
    """

    shell_groups = []
    pair_shell_groups = []
    pair_point_groups = []
    metadata = (
        compact_shell_group_metadata(basis, grid_coords.device)
        if shell_group_metadata is None
        else shell_group_metadata
    )
    if active_group_rows is not None and len(active_group_rows) != len(metadata):
        raise ValueError("active shell-group rows have inconsistent length")
    for group_index, (indices, atoms) in enumerate(metadata):
        admitted_group_rows = None
        admitted_atoms = atoms
        admitted_indices = indices
        if active_group_rows is not None:
            admitted_group_rows = active_group_rows[group_index].to(
                dtype=torch.long, device=grid_coords.device
            )
            admitted_atoms = atoms.index_select(0, admitted_group_rows)
            admitted_indices = indices.index_select(0, admitted_group_rows)
        elif active_atoms is not None:
            active_atoms = torch.as_tensor(
                active_atoms, dtype=torch.long, device=grid_coords.device
            )
            admitted_group_rows = torch.nonzero(
                torch.isin(atoms, active_atoms), as_tuple=False
            ).flatten()
            admitted_atoms = atoms.index_select(0, admitted_group_rows)
            admitted_indices = indices.index_select(0, admitted_group_rows)
        if admitted_atoms.numel() == 0:
            local_shell = torch.empty(
                0, dtype=torch.long, device=grid_coords.device
            )
            point = torch.empty_like(local_shell)
        else:
            radius2 = (
                grid_coords[None] - atom_coords[admitted_atoms, None]
            ).square().sum(-1)
            admitted_cutoffs = cutoffs[admitted_indices]
            local_shell, point = torch.nonzero(
                radius2 < admitted_cutoffs[:, None].square(), as_tuple=True
            )
        # Keep only admitted global shell ids in a component plan.  Earlier
        # versions kept the full shape group and remapped ``local_shell`` into
        # it.  Pair admission was local, but evaluation then restacked every
        # shell's primitive tensors for every disconnected component, making
        # construction quadratic in copy count.  ``admitted_indices`` are
        # still global shell ids, so downstream AO columns and force ownership
        # are unchanged.
        shell_groups.append(admitted_indices)
        pair_shell_groups.append(local_shell)
        pair_point_groups.append(point)
    return CompactShellPlan(
        group_shell_indices=tuple(shell_groups),
        group_pair_shell=tuple(pair_shell_groups),
        group_pair_point=tuple(pair_point_groups),
        cutoffs=cutoffs,
        switch_widths=switch_widths,
        point_count=int(grid_coords.shape[0]),
        nao=int(basis.nao),
    )


def build_shell_invariant_compact_plan(
    basis,
    atom_coords: torch.Tensor,
    grid_coords: torch.Tensor,
    point_owners: torch.Tensor,
    cutoffs: torch.Tensor,
    switch_widths: torch.Tensor,
    *,
    image_translation: torch.Tensor | None = None,
    shell_group_metadata: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    | None = None,
) -> CompactShellPlan:
    """Build a direction-independent candidate plan for atom-centred shells.

    For a point at radius ``r`` from its owner atom A, a source shell centred
    on periodic image B+T can overlap the point only if

        |R_B + T - R_A| < cutoff_B + r.

    The test is independent of the angular direction.  Consequently every
    Lebedev point on one owner/radial shell receives the same conservative
    source-shell candidates, and an octahedral relabeling cannot invalidate
    persistent integer topology.  The evaluator still applies the exact
    compact envelope point by point; admitted false positives change cost,
    never values or derivatives.

    ``cutoffs`` may include an MD skin for topology admission.  Store the
    physical cutoffs in the returned plan before evaluation, as for
    :func:`build_compact_shell_plan`.
    """

    if atom_coords.ndim != 2 or atom_coords.shape[-1] != 3:
        raise ValueError("atom coordinates must have shape [atom,3]")
    if grid_coords.ndim != 2 or grid_coords.shape[-1] != 3:
        raise ValueError("grid coordinates must have shape [point,3]")
    point_owners = torch.as_tensor(
        point_owners, dtype=torch.long, device=grid_coords.device
    )
    if point_owners.shape != (grid_coords.shape[0],):
        raise ValueError("point owners must have one entry per grid point")
    if point_owners.numel() and (
        bool(torch.any(point_owners < 0))
        or bool(torch.any(point_owners >= atom_coords.shape[0]))
    ):
        raise ValueError("point owner index is outside the atom range")
    translation = (
        grid_coords.new_zeros(3)
        if image_translation is None
        else torch.as_tensor(
            image_translation, dtype=grid_coords.dtype, device=grid_coords.device
        )
    )
    if translation.shape != (3,):
        raise ValueError("image translation must be a Cartesian vector")

    owner_centres = atom_coords.index_select(0, point_owners)
    point_radii = torch.linalg.vector_norm(grid_coords - owner_centres, dim=-1)
    metadata = (
        compact_shell_group_metadata(basis, grid_coords.device)
        if shell_group_metadata is None
        else shell_group_metadata
    )
    shell_groups = []
    pair_shell_groups = []
    pair_point_groups = []
    for indices, atoms in metadata:
        source_centres = atom_coords.index_select(0, atoms) + translation
        centre_distance = torch.linalg.vector_norm(
            source_centres[:, None] - owner_centres[None], dim=-1
        )
        local_shell, point = torch.nonzero(
            centre_distance
            < cutoffs.index_select(0, indices)[:, None] + point_radii[None],
            as_tuple=True,
        )
        shell_groups.append(indices)
        pair_shell_groups.append(local_shell)
        pair_point_groups.append(point)
    return CompactShellPlan(
        group_shell_indices=tuple(shell_groups),
        group_pair_shell=tuple(pair_shell_groups),
        group_pair_point=tuple(pair_point_groups),
        cutoffs=cutoffs,
        switch_widths=switch_widths,
        point_count=int(grid_coords.shape[0]),
        nao=int(basis.nao),
    )


def _pair_polynomial(shell, displacement, *, want_gradient):
    from model.grids.ao import (
        _group_monomials_with_derivatives,
        _monomial_values,
    )

    if not want_gradient:
        return _monomial_values(shell, displacement), None
    # Reuse the convention-certified solid-polynomial implementation by adding
    # a singleton shell dimension.
    value, gradient, _ = _group_monomials_with_derivatives(
        shell.cartesian_powers,
        displacement[None],
        want_hessian=False,
    )
    return value[0], gradient[0]


def _assemble_pairs(shell, displacement, radial, radial_first, *, want_gradient=True):
    polynomial, polynomial_gradient = _pair_polynomial(
        shell, displacement, want_gradient=want_gradient
    )
    radius = torch.linalg.vector_norm(displacement, dim=-1)
    inverse = torch.where(radius > 1.0e-14, radius.reciprocal(), torch.zeros_like(radius))
    unit = displacement * inverse[:, None]
    values = []
    gradients = []
    for contraction in range(radial.shape[-1]):
        value = radial[:, contraction, None] * polynomial
        cart_to_spherical = shell.cart_to_spherical.to(
            device=displacement.device, dtype=displacement.dtype
        )
        values.append(value @ cart_to_spherical)
        if want_gradient:
            gradient = (
                radial_first[:, contraction, None, None]
                * unit[:, :, None]
                * polynomial[:, None]
                + radial[:, contraction, None, None]
                * polynomial_gradient.permute(1, 0, 2)
            )
            gradients.append(
                torch.einsum("pxk,kq->pxq", gradient, cart_to_spherical)
            )
    return (
        torch.stack(values, 1),
        torch.stack(gradients, 2) if want_gradient else None,
    )


def _nao_pair_radial(table, table_id, local_shell, radius, spacing):
    intervals = table.shape[1]
    index = torch.floor(radius / spacing).long().clamp(0, intervals - 1)
    local = (radius / spacing - index).clamp(0.0, 1.0)
    # Shells in a shape group have the same contraction count, but the flat
    # pair list can address a different table for every row.
    coefficients = table[table_id[local_shell], index]
    value, first, _ = evaluate_quintic(coefficients, local[:, None], spacing)
    return value, first


def eval_compact_nao(
    compiled, atom_coords, grid_coords, plan, *, want_gradient: bool = True
):
    """Evaluate compiled NAOs only for the active point--shell pairs."""

    value_groups = []
    gradient_groups = []
    global_groups = []
    for group_index, (indices, local_shell, point) in enumerate(zip(
        plan.group_shell_indices,
        plan.group_pair_shell,
        plan.group_pair_point,
        strict=True,
    )):
        global_shell = indices[local_shell]
        exemplar = compiled.gaussian_basis.shells[
            compiled.group_indices[group_index][0]
        ]
        atoms = compiled.group_atoms[group_index]
        displacement = grid_coords[point] - atom_coords[atoms[local_shell]]
        radius = torch.linalg.vector_norm(displacement, dim=-1)
        radial, first = _nao_pair_radial(
            compiled.group_unique_tables[group_index],
            compiled.group_table_ids[group_index],
            local_shell,
            radius,
            compiled.spacing,
        )
        envelope, envelope_first = smooth_compact_envelope(
            radius, plan.cutoffs[global_shell], plan.switch_widths[global_shell]
        )
        original = radial
        radial = original * envelope[:, None]
        first = first * envelope[:, None] + original * envelope_first[:, None]
        value, gradient = _assemble_pairs(
            exemplar,
            displacement,
            radial,
            first,
            want_gradient=want_gradient,
        )
        value_groups.append(value)
        if want_gradient:
            gradient_groups.append(gradient)
        global_groups.append(global_shell)
    return CompactAOBlocks(
        tuple(value_groups),
        tuple(gradient_groups),
        plan.group_pair_point,
        tuple(global_groups),
    )


def eval_compact_nao_batch_dense(
    compiled,
    atom_coords: torch.Tensor,
    grid_coords: torch.Tensor,
    plans: tuple[CompactShellPlan, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate a homogeneous molecular batch with one launch chain per group.

    The original dense training route invoked every radial/angular group once
    per frame.  That makes launch and Python overhead grow directly with batch
    size.  Here active pairs from all frames are concatenated by immutable
    shell shape, evaluated together, and scattered into the batched dense
    fields.  The implementation remains ordinary differentiable Torch so the
    exact directional force JVP and mixed controller VJP are preserved.
    """

    if atom_coords.ndim != 3 or grid_coords.ndim != 3:
        raise ValueError("compact NAO batch evaluation expects rank-3 inputs")
    batch, point_count = grid_coords.shape[:2]
    if len(plans) != batch:
        raise ValueError("one compact shell plan is required per frame")
    if not plans:
        empty = grid_coords.new_zeros(batch, point_count, compiled.nao)
        return empty, empty.new_zeros(batch, 3, point_count, compiled.nao)

    basis = compiled.gaussian_basis
    flat_values = grid_coords.new_zeros(batch * point_count, basis.nao)
    flat_gradients = grid_coords.new_zeros(3, batch * point_count, basis.nao)
    starts = []
    offset = 0
    for shell in basis.shells:
        starts.append(offset)
        offset += (2 * shell.angular + 1) * shell.coeffs.shape[1]
    starts = torch.as_tensor(starts, dtype=torch.long, device=grid_coords.device)
    plan_cutoffs = torch.stack([plan.cutoffs for plan in plans])
    plan_widths = torch.stack([plan.switch_widths for plan in plans])

    group_count = len(compiled.group_indices)
    for group_index in range(group_count):
        local_shell_rows = []
        point_rows = []
        frame_rows = []
        for frame, plan in enumerate(plans):
            local_shell = plan.group_pair_shell[group_index]
            point = plan.group_pair_point[group_index]
            local_shell_rows.append(local_shell)
            point_rows.append(point)
            frame_rows.append(torch.full_like(point, frame))
        local_shell = torch.cat(local_shell_rows)
        point = torch.cat(point_rows)
        frame = torch.cat(frame_rows)
        indices = plans[0].group_shell_indices[group_index]
        global_shell = indices[local_shell]
        atoms = compiled.group_atoms[group_index]
        displacement = (
            grid_coords[frame, point]
            - atom_coords[frame, atoms[local_shell]]
        )
        radius = torch.linalg.vector_norm(displacement, dim=-1)
        radial, first = _nao_pair_radial(
            compiled.group_unique_tables[group_index],
            compiled.group_table_ids[group_index],
            local_shell,
            radius,
            compiled.spacing,
        )
        cutoffs = plan_cutoffs[frame, global_shell]
        widths = plan_widths[frame, global_shell]
        envelope, envelope_first = smooth_compact_envelope(
            radius, cutoffs, widths
        )
        raw = radial
        radial = raw * envelope[:, None]
        first = first * envelope[:, None] + raw * envelope_first[:, None]
        exemplar = basis.shells[compiled.group_indices[group_index][0]]
        value, gradient = _assemble_pairs(
            exemplar,
            displacement,
            radial,
            first,
            want_gradient=True,
        )
        width = value.shape[1] * value.shape[2]
        columns = starts[global_shell, None] + torch.arange(
            width, device=grid_coords.device
        )[None]
        flat_point = frame * point_count + point
        flat_values[flat_point[:, None], columns] = value.reshape(-1, width)
        transposed = gradient.permute(1, 0, 2, 3)
        for axis in range(3):
            flat_gradients[axis, flat_point[:, None], columns] = transposed[
                axis
            ].reshape(-1, width)

    return (
        flat_values.reshape(batch, point_count, basis.nao),
        flat_gradients.reshape(3, batch, point_count, basis.nao).permute(
            1, 0, 2, 3
        ),
    )


def eval_compact_gaussian_batch_dense(
    basis,
    atom_coords: torch.Tensor,
    grid_coords: torch.Tensor,
    plans: tuple[CompactShellPlan, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate an exact Gaussian AO batch with fused shell-shape launches.

    This is the Gaussian counterpart of :func:`eval_compact_nao_batch_dense`.
    It preserves one independent compact topology per geometry, while active
    pairs with the same immutable shell shape are evaluated in one launch
    chain across the complete homogeneous batch.  No frame is accumulated or
    detached: the returned tensors retain the exact geometry graph required
    by force-loss mixed reverse mode.
    """

    if atom_coords.ndim != 3 or grid_coords.ndim != 3:
        raise ValueError("compact Gaussian batch evaluation expects rank-3 inputs")
    batch, point_count = grid_coords.shape[:2]
    if len(plans) != batch:
        raise ValueError("one compact shell plan is required per frame")
    if not plans:
        empty = grid_coords.new_zeros(batch, point_count, basis.nao)
        return empty, empty.new_zeros(batch, 3, point_count, basis.nao)

    flat_values = grid_coords.new_zeros(batch * point_count, basis.nao)
    flat_gradients = grid_coords.new_zeros(3, batch * point_count, basis.nao)
    starts = []
    offset = 0
    for shell in basis.shells:
        starts.append(offset)
        offset += (2 * shell.angular + 1) * shell.coeffs.shape[1]
    starts = torch.as_tensor(starts, dtype=torch.long, device=grid_coords.device)
    plan_cutoffs = torch.stack([plan.cutoffs for plan in plans])
    plan_widths = torch.stack([plan.switch_widths for plan in plans])

    group_count = len(plans[0].group_shell_indices)
    if any(len(plan.group_shell_indices) != group_count for plan in plans):
        raise ValueError("compact Gaussian batch plans have different shell groups")
    for group_index in range(group_count):
        local_shell_rows = []
        point_rows = []
        frame_rows = []
        for frame, plan in enumerate(plans):
            local_shell = plan.group_pair_shell[group_index]
            point = plan.group_pair_point[group_index]
            local_shell_rows.append(local_shell)
            point_rows.append(point)
            frame_rows.append(torch.full_like(point, frame))
        local_shell = torch.cat(local_shell_rows)
        if local_shell.numel() == 0:
            continue
        point = torch.cat(point_rows)
        frame = torch.cat(frame_rows)
        indices = plans[0].group_shell_indices[group_index]
        if any(
            plan.group_shell_indices[group_index].data_ptr()
            != indices.data_ptr()
            and not torch.equal(
                plan.group_shell_indices[group_index], indices
            )
            for plan in plans[1:]
        ):
            raise ValueError("compact Gaussian batch shell-group ordering differs")
        global_shell = indices[local_shell]
        atoms = torch.as_tensor(
            [basis.shells[int(index)].ia for index in indices],
            dtype=torch.long,
            device=grid_coords.device,
        )
        displacement = (
            grid_coords[frame, point]
            - atom_coords[frame, atoms[local_shell]]
        )
        radius = torch.linalg.vector_norm(displacement, dim=-1)
        exponents = torch.stack([basis.shells[int(index)].exps for index in indices])
        coefficients = torch.stack(
            [basis.shells[int(index)].coeffs for index in indices]
        )
        exponential = torch.exp(
            -radius[:, None].square() * exponents[local_shell]
        )
        weighted = exponential[:, :, None] * coefficients[local_shell]
        radial = weighted.sum(1)
        first = (
            -2.0
            * radius[:, None, None]
            * exponents[local_shell, :, None]
            * weighted
        ).sum(1)
        cutoffs = plan_cutoffs[frame, global_shell]
        widths = plan_widths[frame, global_shell]
        envelope, envelope_first = smooth_compact_envelope(
            radius, cutoffs, widths
        )
        raw = radial
        radial = raw * envelope[:, None]
        first = first * envelope[:, None] + raw * envelope_first[:, None]
        exemplar = basis.shells[int(indices[0])]
        value, gradient = _assemble_pairs(
            exemplar,
            displacement,
            radial,
            first,
            want_gradient=True,
        )
        width = value.shape[1] * value.shape[2]
        columns = starts[global_shell, None] + torch.arange(
            width, device=grid_coords.device
        )[None]
        flat_point = frame * point_count + point
        flat_values[flat_point[:, None], columns] = value.reshape(-1, width)
        transposed = gradient.permute(1, 0, 2, 3)
        for axis in range(3):
            flat_gradients[axis, flat_point[:, None], columns] = transposed[
                axis
            ].reshape(-1, width)

    return (
        flat_values.reshape(batch, point_count, basis.nao),
        flat_gradients.reshape(3, batch, point_count, basis.nao).permute(
            1, 0, 2, 3
        ),
    )


def eval_compact_gaussian_batch_blocks(
    basis,
    atom_coords: torch.Tensor,
    grid_coords: torch.Tensor,
    plans: tuple[CompactShellPlan, ...],
    *,
    batch_plan: CompactGaussianBatchPlan | None = None,
) -> tuple[CompactAOBlocks, ...]:
    """Fused Gaussian AO launches with sparse per-frame block outputs.

    Active pairs sharing one immutable shell shape are evaluated together
    across all frames.  Results are split back into compact blocks without
    ever materializing a dense ``batch x point x nao`` tensor.
    """

    if atom_coords.ndim != 3 or grid_coords.ndim != 3:
        raise ValueError("compact Gaussian block batch expects rank-3 inputs")
    batch = grid_coords.shape[0]
    if len(plans) != batch or batch == 0:
        raise ValueError("one nonempty compact shell-plan batch is required")
    group_count = len(plans[0].group_shell_indices)
    if any(len(plan.group_shell_indices) != group_count for plan in plans):
        raise ValueError("compact Gaussian block plans have different groups")
    if batch_plan is None:
        batch_plan = compile_compact_gaussian_batch_plan(basis, plans)
    if len(batch_plan.groups) != group_count:
        raise ValueError("compiled Gaussian batch plan has the wrong group count")
    values: list[list[torch.Tensor]] = [[] for _ in range(batch)]
    gradients: list[list[torch.Tensor]] = [[] for _ in range(batch)]
    global_shells: list[list[torch.Tensor]] = [[] for _ in range(batch)]
    # All image jobs in this evaluator share the same physical compact shell
    # envelope.  Avoid stacking an identical shell table for every image on
    # every MD step.
    plan_cutoffs = plans[0].cutoffs
    plan_widths = plans[0].switch_widths
    if any(
        plan.cutoffs.data_ptr() != plan_cutoffs.data_ptr()
        and not torch.equal(plan.cutoffs, plan_cutoffs)
        for plan in plans[1:]
    ) or any(
        plan.switch_widths.data_ptr() != plan_widths.data_ptr()
        and not torch.equal(plan.switch_widths, plan_widths)
        for plan in plans[1:]
    ):
        raise ValueError("compact Gaussian batch shell envelopes differ")

    for group_index, group_plan in enumerate(batch_plan.groups):
        counts = group_plan.counts
        local_shell = group_plan.local_shell
        point = group_plan.point
        frame = group_plan.frame
        indices = plans[0].group_shell_indices[group_index]
        exemplar = basis.shells[int(indices[0])]
        if local_shell.numel() == 0:
            contraction_count = int(exemplar.coeffs.shape[1])
            spherical_count = 2 * int(exemplar.angular) + 1
            empty_value = grid_coords.new_empty(
                0, contraction_count, spherical_count
            )
            empty_gradient = grid_coords.new_empty(
                0, 3, contraction_count, spherical_count
            )
            for index in range(batch):
                values[index].append(empty_value)
                gradients[index].append(empty_gradient)
                global_shells[index].append(indices.new_empty(0))
            continue
        global_shell = group_plan.global_shell
        atoms = group_plan.atoms
        displacement = (
            grid_coords[frame, point]
            - atom_coords[frame, atoms[local_shell]]
        )
        radius = torch.linalg.vector_norm(displacement, dim=-1)
        exponents = group_plan.exponents
        coefficients = group_plan.coefficients
        exponential = torch.exp(-radius[:, None].square() * exponents[local_shell])
        weighted = exponential[:, :, None] * coefficients[local_shell]
        radial = weighted.sum(1)
        first = (
            -2.0
            * radius[:, None, None]
            * exponents[local_shell, :, None]
            * weighted
        ).sum(1)
        envelope, envelope_first = smooth_compact_envelope(
            radius,
            plan_cutoffs[global_shell],
            plan_widths[global_shell],
        )
        raw = radial
        radial = raw * envelope[:, None]
        first = first * envelope[:, None] + raw * envelope_first[:, None]
        value, gradient = _assemble_pairs(
            exemplar,
            displacement,
            radial,
            first,
            want_gradient=True,
        )
        value_rows = value.split(counts)
        gradient_rows = gradient.split(counts)
        shell_rows = global_shell.split(counts)
        for index in range(batch):
            values[index].append(value_rows[index])
            gradients[index].append(gradient_rows[index])
            global_shells[index].append(shell_rows[index])

    return tuple(
        CompactAOBlocks(
            tuple(values[index]),
            tuple(gradients[index]),
            plans[index].group_pair_point,
            tuple(global_shells[index]),
        )
        for index in range(batch)
    )


def eval_compact_gaussian(
    basis,
    atom_coords,
    grid_coords,
    plan,
    *,
    want_gradient: bool = True,
    want_hessian: bool = False,
):
    """Matched procedural compact-Gaussian evaluator."""

    value_groups = []
    gradient_groups = []
    hessian_groups = []
    global_groups = []
    for indices, local_shell, point in zip(
        plan.group_shell_indices,
        plan.group_pair_shell,
        plan.group_pair_point,
        strict=True,
    ):
        global_shell = indices[local_shell]
        exemplar = basis.shells[int(indices[0])]
        atoms = torch.tensor(
            [basis.shells[int(i)].ia for i in indices], device=grid_coords.device
        )
        displacement = grid_coords[point] - atom_coords[atoms[local_shell]]
        radius = torch.linalg.vector_norm(displacement, dim=-1)
        # Same-shape groups share primitive/contraction shapes; gather the
        # parameters once and evaluate every active pair procedurally.
        exponents = torch.stack([basis.shells[int(i)].exps for i in indices])
        coefficients = torch.stack([basis.shells[int(i)].coeffs for i in indices])
        exponential = torch.exp(-radius[:, None].square() * exponents[local_shell])
        weighted = exponential[:, :, None] * coefficients[local_shell]
        radial = weighted.sum(1)
        first = (
            -2.0
            * radius[:, None, None]
            * exponents[local_shell, :, None]
            * weighted
        ).sum(1)
        second = (
            (
                4.0
                * radius[:, None, None].square()
                * exponents[local_shell, :, None].square()
                - 2.0 * exponents[local_shell, :, None]
            )
            * weighted
        ).sum(1)
        envelope, envelope_first, envelope_second = (
            smooth_compact_envelope_second(
                radius,
                plan.cutoffs[global_shell],
                plan.switch_widths[global_shell],
            )
        )
        original = radial
        original_first = first
        original_second = second
        radial = original * envelope[:, None]
        first = (
            original_first * envelope[:, None]
            + original * envelope_first[:, None]
        )
        second = (
            original_second * envelope[:, None]
            + 2.0 * original_first * envelope_first[:, None]
            + original * envelope_second[:, None]
        )
        if want_hessian:
            from model.nao.eval_reference import _assemble_group

            value, gradient, hessian = _assemble_group(
                [exemplar],
                displacement[None],
                radial[None],
                first[None],
                second[None],
                want_hessian=True,
            )
            value = value[0]
            gradient = gradient[0].permute(1, 0, 2, 3)
            hessian = hessian[0].permute(2, 0, 1, 3, 4)
        else:
            value, gradient = _assemble_pairs(
                exemplar,
                displacement,
                radial,
                first,
                want_gradient=want_gradient,
            )
            hessian = None
        value_groups.append(value)
        if want_gradient:
            gradient_groups.append(gradient)
        if want_hessian:
            hessian_groups.append(hessian)
        global_groups.append(global_shell)
    return CompactAOBlocks(
        tuple(value_groups),
        tuple(gradient_groups),
        plan.group_pair_point,
        tuple(global_groups),
        tuple(hessian_groups) if want_hessian else None,
    )


class _CompactValueFusedVJP(torch.autograd.Function):
    """First-order coordinate VJP without retaining the AO construction graph."""

    @staticmethod
    def forward(ctx, atom_coords, grid_coords, backend, representation, plan):
        evaluator = (
            eval_compact_nao if backend == "nao" else eval_compact_gaussian
        )
        blocks = evaluator(
            representation,
            atom_coords,
            grid_coords,
            plan,
            want_gradient=True,
        )
        basis = (
            representation.gaussian_basis if backend == "nao" else representation
        )
        shell_atoms = torch.tensor(
            [shell.ia for shell in basis.shells],
            dtype=torch.long,
            device=grid_coords.device,
        )
        ctx.save_for_backward(*blocks.gradients)
        ctx.pair_points = blocks.pair_points
        ctx.pair_atoms = tuple(
            shell_atoms[shell] for shell in blocks.pair_shells
        )
        ctx.atom_count = atom_coords.shape[0]
        ctx.point_count = grid_coords.shape[0]
        return tuple(blocks.values)

    @staticmethod
    @once_differentiable
    def backward(ctx, *cotangents):
        gradients = ctx.saved_tensors
        reference = gradients[0]
        atom_gradient = reference.new_zeros(ctx.atom_count, 3)
        point_gradient = reference.new_zeros(ctx.point_count, 3)
        for cotangent, spatial, points, atoms in zip(
            cotangents,
            gradients,
            ctx.pair_points,
            ctx.pair_atoms,
            strict=True,
        ):
            if cotangent is None:
                continue
            pair_gradient = torch.einsum(
                "pcs,pxcs->px", cotangent, spatial
            )
            point_gradient.index_add_(0, points, pair_gradient)
            atom_gradient.index_add_(0, atoms, -pair_gradient)
        return atom_gradient, point_gradient, None, None, None


def eval_compact_values_fused_vjp(
    representation,
    atom_coords: torch.Tensor,
    grid_coords: torch.Tensor,
    plan: CompactShellPlan,
    *,
    backend: str,
) -> CompactAOBlocks:
    """Packed values with a custom first-order coordinate VJP.

    This deployment path intentionally does not support force-loss double
    backward.  Use ``eval_compact_nao``/``eval_compact_gaussian`` for training
    that differentiates through nuclear forces.
    """

    if backend not in {"nao", "gaussian"}:
        raise ValueError("backend must be 'nao' or 'gaussian'")
    values = _CompactValueFusedVJP.apply(
        atom_coords, grid_coords, backend, representation, plan
    )
    shell_groups = []
    for indices, local_shell in zip(
        plan.group_shell_indices, plan.group_pair_shell, strict=True
    ):
        shell_groups.append(indices[local_shell])
    return CompactAOBlocks(
        tuple(values), (), plan.group_pair_point, tuple(shell_groups)
    )


def compact_checksum(blocks: CompactAOBlocks) -> torch.Tensor:
    """Scalar exercising values and gradients without dense AO materialisation."""

    total = blocks.values[0].new_zeros(())
    count = 0
    for value, gradient in zip(blocks.values, blocks.gradients, strict=True):
        total = total + value.square().sum() + gradient.square().sum()
        count += value.numel() + gradient.numel()
    return total / max(1, count)


def compact_value_checksum(blocks: CompactAOBlocks) -> torch.Tensor:
    """Value-only scalar used by density and coordinate-VJP benchmarks."""

    total = sum(value.square().sum() for value in blocks.values)
    count = sum(value.numel() for value in blocks.values)
    return total / max(1, count)


def compact_to_dense(basis, blocks: CompactAOBlocks, point_count: int):
    """Reconstruct dense AO tensors for certification only."""

    device = blocks.values[0].device
    dtype = blocks.values[0].dtype
    values = torch.zeros(point_count, basis.nao, dtype=dtype, device=device)
    gradients = (
        torch.zeros(3, point_count, basis.nao, dtype=dtype, device=device)
        if blocks.gradients
        else None
    )
    starts = []
    offset = 0
    for shell in basis.shells:
        starts.append(offset)
        offset += (2 * shell.angular + 1) * shell.coeffs.shape[1]
    for group_index, (value, point, shell) in enumerate(
        zip(blocks.values, blocks.pair_points, blocks.pair_shells, strict=True)
    ):
        width = value.shape[1] * value.shape[2]
        columns = (
            torch.tensor(starts, device=device)[shell, None]
            + torch.arange(width, device=device)[None]
        )
        values[point[:, None], columns] = value.reshape(-1, width)
        if gradients is not None:
            gradient = blocks.gradients[group_index].permute(1, 0, 2, 3)
            for axis in range(3):
                gradients[axis, point[:, None], columns] = gradient[axis].reshape(
                    -1, width
                )
    return values, gradients


def locality_statistics(basis, plan: CompactShellPlan) -> dict[str, float | int]:
    """Point-shell, active-AO, and conservative AO-pair work estimates."""

    active_ao = 0
    points = torch.zeros(plan.point_count, dtype=torch.long, device=plan.cutoffs.device)
    for indices, local_shell, point in zip(
        plan.group_shell_indices,
        plan.group_pair_shell,
        plan.group_pair_point,
        strict=True,
    ):
        shell_sizes = torch.tensor(
            [
                (2 * basis.shells[int(index)].angular + 1)
                * basis.shells[int(index)].coeffs.shape[1]
                for index in indices
            ],
            device=points.device,
        )
        contribution = shell_sizes[local_shell]
        points.scatter_add_(0, point, contribution)
        active_ao += int(contribution.sum())
    dense_ao = plan.point_count * basis.nao
    active_pairs = int(points.square().sum())
    dense_pairs = plan.point_count * basis.nao * basis.nao
    return {
        "active_point_shell_pairs": plan.active_point_shell_pairs,
        "dense_point_shell_pairs": plan.dense_point_shell_pairs,
        "point_shell_fraction": plan.active_fraction,
        "active_point_ao": active_ao,
        "dense_point_ao": dense_ao,
        "point_ao_fraction": active_ao / max(1, dense_ao),
        "active_point_ao_pairs": active_pairs,
        "dense_point_ao_pairs": dense_pairs,
        "point_ao_pair_fraction": active_pairs / max(1, dense_pairs),
        "mean_active_ao": float(points.float().mean()),
        "max_active_ao": int(points.max()),
    }
