"""Small fused CUDA/Triton kernels for compact NAO deployment."""

from __future__ import annotations

import os
from collections import OrderedDict
from types import SimpleNamespace
import weakref

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU/reference environments
    triton = None
    tl = None

_AUXILIARY_POWER_CACHE = {}
_AUXILIARY_GROUP_PACK_CACHE = {}
_AUXILIARY_COMPLETE_GROUP_PACK_CACHE = {}
_PRIMARY_GAUSSIAN_GROUP_CACHE = {}
_PERIODIC_PRIMARY_VJP_INCIDENCE_CACHE = OrderedDict()


def _periodic_primary_vjp_incidence_plan(group, grid_plan, image_plans):
    """Cache immutable image/shell incidence for persistent periodic VJPs."""

    watched = [grid_plan.ao_indices, group["start_to_shell"]]
    key_parts = [id(value) for value in watched]
    for translation, image_plan in image_plans:
        watched.extend((translation, image_plan.ao_indices, image_plan.ao_mask))
        key_parts.extend(
            (id(translation), id(image_plan.ao_indices), id(image_plan.ao_mask))
        )
    key = tuple(key_parts)
    cached = _PERIODIC_PRIMARY_VJP_INCIDENCE_CACHE.get(key)
    if cached is not None and all(
        reference() is value
        for reference, value in zip(cached[0], watched, strict=True)
    ):
        _PERIODIC_PRIMARY_VJP_INCIDENCE_CACHE.move_to_end(key)
        return cached[1]

    batch_rows = []
    local_starts = []
    group_shells = []
    pair_atoms = []
    pair_translations = []
    for translation, image_plan in image_plans:
        if (
            image_plan.points.shape != grid_plan.points.shape
            or image_plan.ao_indices.shape != grid_plan.ao_indices.shape
        ):
            raise ValueError("periodic image plan shape differs from root")
        mapped_shell = group["start_to_shell"][image_plan.ao_indices]
        active_shell = image_plan.ao_mask & (mapped_shell >= 0)
        pair_position = torch.nonzero(active_shell, as_tuple=False)
        if not len(pair_position):
            continue
        pair_batch = pair_position[:, 0]
        pair_local_start = pair_position[:, 1]
        pair_shell = mapped_shell[active_shell]
        pair_atom = group["atoms"][pair_shell]
        batch_rows.append(pair_batch)
        local_starts.append(pair_local_start)
        group_shells.append(pair_shell)
        pair_atoms.append(pair_atom)
        pair_translations.append(
            translation.to(
                device=pair_atom.device,
            )
            .reshape(1, 3)
            .expand(len(pair_atom), -1)
        )
    if not batch_rows:
        result = None
    else:
        result = (
            torch.cat(batch_rows).contiguous(),
            torch.cat(local_starts).contiguous(),
            torch.cat(group_shells).contiguous(),
            torch.cat(pair_atoms).contiguous(),
            torch.cat(pair_translations).contiguous(),
        )
    _PERIODIC_PRIMARY_VJP_INCIDENCE_CACHE[key] = (
        tuple(weakref.ref(value) for value in watched),
        result,
    )
    while len(_PERIODIC_PRIMARY_VJP_INCIDENCE_CACHE) > 64:
        _PERIODIC_PRIMARY_VJP_INCIDENCE_CACHE.popitem(last=False)
    return result


if triton is not None:

    @triton.jit
    def _small_integer_power(value, exponent):
        square = value * value
        cube = square * value
        fourth = square * square
        fifth = fourth * value
        return tl.where(
            exponent == 0,
            1.0,
            tl.where(
                exponent == 1,
                value,
                tl.where(
                    exponent == 2,
                    square,
                    tl.where(
                        exponent == 3,
                        cube,
                        tl.where(exponent == 4, fourth, fifth),
                    ),
                ),
            ),
        )

    @triton.jit
    def _auxiliary_local_force_kernel(
        points,
        centers,
        weighted,
        group_atoms,
        auxiliary_starts,
        coefficients,
        radial_table,
        table_offsets,
        spacings,
        cutoffs,
        interval_counts,
        powers,
        transform,
        source_scratch,
        point_gradient,
        point_count,
        radial_channels: tl.constexpr,
        angular_channels: tl.constexpr,
        cartesian_channels: tl.constexpr,
        exterior_angular: tl.constexpr,
        tiles: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        tile = tl.program_id(0)
        atom_component = tl.program_id(1)
        group_atom = atom_component // 3
        component = atom_component % 3
        point = tile * BLOCK + tl.arange(0, BLOCK)
        active = point < point_count
        atom = tl.load(group_atoms + group_atom)
        start = tl.load(auxiliary_starts + group_atom)
        table_offset = tl.load(table_offsets + group_atom)
        spacing = tl.load(spacings + group_atom)
        cutoff = tl.load(cutoffs + group_atom)
        intervals = tl.load(interval_counts + group_atom)
        dx = tl.load(points + point * 3, mask=active, other=0.0) - tl.load(
            centers + atom * 3
        )
        dy = tl.load(points + point * 3 + 1, mask=active, other=0.0) - tl.load(
            centers + atom * 3 + 1
        )
        dz = tl.load(points + point * 3 + 2, mask=active, other=0.0) - tl.load(
            centers + atom * 3 + 2
        )
        radius = tl.sqrt(dx * dx + dy * dy + dz * dz)
        safe_radius = tl.maximum(radius, 1.0e-30)
        ux, uy, uz = dx / safe_radius, dy / safe_radius, dz / safe_radius
        scaled = radius / spacing
        interval = tl.minimum(tl.maximum(tl.floor(scaled).to(tl.int32), 0), intervals - 1)
        coordinate = tl.minimum(tl.maximum(scaled - interval, 0.0), 1.0)
        inside = active & (radius < cutoff)
        total_gradient = tl.zeros((BLOCK,), dtype=tl.float64)
        for radial in tl.static_range(radial_channels):
            table_base = table_offset + (interval * radial_channels + radial) * 4
            a0 = tl.load(radial_table + table_base, mask=inside, other=0.0)
            a1 = tl.load(radial_table + table_base + 1, mask=inside, other=0.0)
            a2 = tl.load(radial_table + table_base + 2, mask=inside, other=0.0)
            a3 = tl.load(radial_table + table_base + 3, mask=inside, other=0.0)
            radial_value = a0 + coordinate * (
                a1 + coordinate * (a2 + coordinate * a3)
            )
            radial_derivative = (
                a1 + coordinate * (2.0 * a2 + coordinate * 3.0 * a3)
            ) / spacing
            if exterior_angular >= 0:
                inverse = 1.0 / safe_radius
                exterior = _small_integer_power(
                    inverse, exterior_angular + 1
                )
                exterior_derivative = -(exterior_angular + 1) * exterior * inverse
                radial_value = tl.where(inside, radial_value, exterior)
                radial_derivative = tl.where(
                    inside, radial_derivative, exterior_derivative
                )
            for spherical in tl.static_range(angular_channels):
                harmonic = tl.zeros((BLOCK,), dtype=tl.float64)
                dux = tl.zeros((BLOCK,), dtype=tl.float64)
                duy = tl.zeros((BLOCK,), dtype=tl.float64)
                duz = tl.zeros((BLOCK,), dtype=tl.float64)
                for cartesian in tl.static_range(cartesian_channels):
                    px = tl.load(powers + cartesian * 3)
                    py = tl.load(powers + cartesian * 3 + 1)
                    pz = tl.load(powers + cartesian * 3 + 2)
                    matrix = tl.load(transform + cartesian * angular_channels + spherical)
                    monomial = _small_integer_power(ux, px) * _small_integer_power(uy, py) * _small_integer_power(uz, pz)
                    harmonic += matrix * monomial
                    dux += matrix * px * _small_integer_power(ux, tl.maximum(px - 1, 0)) * _small_integer_power(uy, py) * _small_integer_power(uz, pz)
                    duy += matrix * py * _small_integer_power(ux, px) * _small_integer_power(uy, tl.maximum(py - 1, 0)) * _small_integer_power(uz, pz)
                    duz += matrix * pz * _small_integer_power(ux, px) * _small_integer_power(uy, py) * _small_integer_power(uz, tl.maximum(pz - 1, 0))
                dot = dux * ux + duy * uy + duz * uz
                angular_gradient = tl.where(
                    component == 0,
                    (dux - dot * ux) / safe_radius,
                    tl.where(
                        component == 1,
                        (duy - dot * uy) / safe_radius,
                        (duz - dot * uz) / safe_radius,
                    ),
                )
                unit_component = tl.where(
                    component == 0, ux, tl.where(component == 1, uy, uz)
                )
                coefficient = tl.load(
                    coefficients
                    + start
                    + radial * angular_channels
                    + spherical
                )
                total_gradient += coefficient * (
                    radial_derivative * harmonic * unit_component
                    + radial_value * angular_gradient
                )
        valid_contribution = active if exterior_angular >= 0 else inside
        contribution = tl.where(valid_contribution, tl.load(weighted + point, mask=active) * total_gradient, 0.0)
        tl.store(
            source_scratch + atom_component * tiles + tile,
            tl.sum(contribution, axis=0),
        )
        tl.atomic_add(
            point_gradient + point * 3 + component,
            -contribution,
            mask=active,
        )

    @triton.jit
    def _auxiliary_complete_fields_kernel(
        points,
        centers,
        group_atoms,
        auxiliary_starts,
        local_table,
        local_spacing,
        local_cutoff,
        local_intervals,
        global_table,
        global_spacing,
        global_cutoff,
        global_intervals,
        moments,
        powers,
        transform,
        fields,
        point_count,
        naux: tl.constexpr,
        radial_channels: tl.constexpr,
        angular_channels: tl.constexpr,
        cartesian_channels: tl.constexpr,
        exterior_angular: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        tile = tl.program_id(0)
        group_atom = tl.program_id(1)
        point = tile * BLOCK + tl.arange(0, BLOCK)
        active = point < point_count
        atom = tl.load(group_atoms + group_atom)
        start = tl.load(auxiliary_starts + group_atom)
        dx = tl.load(points + point * 3, mask=active, other=0.0) - tl.load(
            centers + atom * 3
        )
        dy = tl.load(points + point * 3 + 1, mask=active, other=0.0) - tl.load(
            centers + atom * 3 + 1
        )
        dz = tl.load(points + point * 3 + 2, mask=active, other=0.0) - tl.load(
            centers + atom * 3 + 2
        )
        radius = tl.sqrt(dx * dx + dy * dy + dz * dz)
        safe_radius = tl.maximum(radius, 1.0e-30)
        ux, uy, uz = dx / safe_radius, dy / safe_radius, dz / safe_radius
        local_scaled = radius / local_spacing
        local_interval = tl.minimum(
            tl.maximum(tl.floor(local_scaled).to(tl.int32), 0),
            local_intervals - 1,
        )
        local_q = tl.minimum(tl.maximum(local_scaled - local_interval, 0.0), 1.0)
        global_scaled = radius / global_spacing
        global_interval = tl.minimum(
            tl.maximum(tl.floor(global_scaled).to(tl.int32), 0),
            global_intervals - 1,
        )
        global_q = tl.minimum(tl.maximum(global_scaled - global_interval, 0.0), 1.0)
        gb = global_interval * 4
        g0 = tl.load(global_table + gb)
        g1 = tl.load(global_table + gb + 1)
        g2 = tl.load(global_table + gb + 2)
        g3 = tl.load(global_table + gb + 3)
        global_radial = g0 + global_q * (g1 + global_q * (g2 + global_q * g3))
        exterior = _small_integer_power(1.0 / safe_radius, exterior_angular + 1)
        global_radial = tl.where(radius < global_cutoff, global_radial, exterior)
        for radial in tl.static_range(radial_channels):
            lb = (local_interval * radial_channels + radial) * 4
            l0 = tl.load(local_table + lb)
            l1 = tl.load(local_table + lb + 1)
            l2 = tl.load(local_table + lb + 2)
            l3 = tl.load(local_table + lb + 3)
            local_radial = l0 + local_q * (l1 + local_q * (l2 + local_q * l3))
            local_radial = tl.where(radius < local_cutoff, local_radial, 0.0)
            for spherical in tl.static_range(angular_channels):
                harmonic = tl.zeros((BLOCK,), dtype=tl.float64)
                for cartesian in tl.static_range(cartesian_channels):
                    px = tl.load(powers + cartesian * 3)
                    py = tl.load(powers + cartesian * 3 + 1)
                    pz = tl.load(powers + cartesian * 3 + 2)
                    matrix = tl.load(transform + cartesian * angular_channels + spherical)
                    harmonic += matrix * _small_integer_power(ux, px) * _small_integer_power(uy, py) * _small_integer_power(uz, pz)
                auxiliary = start + radial * angular_channels + spherical
                value = harmonic * (
                    local_radial
                    + tl.load(moments + auxiliary) * global_radial
                )
                tl.store(fields + point * naux + auxiliary, value, mask=active)

    @triton.jit
    def _auxiliary_complete_apply_kernel(
        points, centers, group_atoms, auxiliary_starts, coefficients,
        local_table, local_spacing, local_cutoff, local_intervals,
        global_table, global_spacing, global_cutoff, global_intervals,
        moments, powers, transform, potential, point_count,
        radial_channels: tl.constexpr,
        angular_channels: tl.constexpr,
        cartesian_channels: tl.constexpr,
        exterior_angular: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        tile = tl.program_id(0)
        group_atom = tl.program_id(1)
        point = tile * BLOCK + tl.arange(0, BLOCK)
        active = point < point_count
        atom = tl.load(group_atoms + group_atom)
        start = tl.load(auxiliary_starts + group_atom)
        dx = tl.load(points + point * 3, mask=active, other=0.0) - tl.load(centers + atom * 3)
        dy = tl.load(points + point * 3 + 1, mask=active, other=0.0) - tl.load(centers + atom * 3 + 1)
        dz = tl.load(points + point * 3 + 2, mask=active, other=0.0) - tl.load(centers + atom * 3 + 2)
        radius = tl.sqrt(dx * dx + dy * dy + dz * dz)
        safe_radius = tl.maximum(radius, 1.0e-30)
        ux, uy, uz = dx / safe_radius, dy / safe_radius, dz / safe_radius
        local_scaled = radius / local_spacing
        local_interval = tl.minimum(tl.maximum(tl.floor(local_scaled).to(tl.int32), 0), local_intervals - 1)
        local_q = tl.minimum(tl.maximum(local_scaled - local_interval, 0.0), 1.0)
        global_scaled = radius / global_spacing
        global_interval = tl.minimum(tl.maximum(tl.floor(global_scaled).to(tl.int32), 0), global_intervals - 1)
        global_q = tl.minimum(tl.maximum(global_scaled - global_interval, 0.0), 1.0)
        gb = global_interval * 4
        g0 = tl.load(global_table + gb)
        g1 = tl.load(global_table + gb + 1)
        g2 = tl.load(global_table + gb + 2)
        g3 = tl.load(global_table + gb + 3)
        global_radial = g0 + global_q * (g1 + global_q * (g2 + global_q * g3))
        exterior = _small_integer_power(1.0 / safe_radius, exterior_angular + 1)
        global_radial = tl.where(radius < global_cutoff, global_radial, exterior)
        total = tl.zeros((BLOCK,), dtype=tl.float64)
        for radial in tl.static_range(radial_channels):
            lb = (local_interval * radial_channels + radial) * 4
            l0 = tl.load(local_table + lb)
            l1 = tl.load(local_table + lb + 1)
            l2 = tl.load(local_table + lb + 2)
            l3 = tl.load(local_table + lb + 3)
            local_radial = l0 + local_q * (l1 + local_q * (l2 + local_q * l3))
            local_radial = tl.where(radius < local_cutoff, local_radial, 0.0)
            for spherical in tl.static_range(angular_channels):
                harmonic = tl.zeros((BLOCK,), dtype=tl.float64)
                for cartesian in tl.static_range(cartesian_channels):
                    px = tl.load(powers + cartesian * 3)
                    py = tl.load(powers + cartesian * 3 + 1)
                    pz = tl.load(powers + cartesian * 3 + 2)
                    matrix = tl.load(transform + cartesian * angular_channels + spherical)
                    harmonic += matrix * _small_integer_power(ux, px) * _small_integer_power(uy, py) * _small_integer_power(uz, pz)
                auxiliary = start + radial * angular_channels + spherical
                value = harmonic * (local_radial + tl.load(moments + auxiliary) * global_radial)
                total += tl.load(coefficients + auxiliary) * value
        tl.atomic_add(potential + point, total, mask=active)

    @triton.jit
    def _auxiliary_complete_transpose_kernel(
        points, centers, weighted, group_atoms, auxiliary_starts,
        local_table, local_spacing, local_cutoff, local_intervals,
        global_table, global_spacing, global_cutoff, global_intervals,
        moments, powers, transform, scratch, point_count, tiles: tl.constexpr,
        radial_channels: tl.constexpr,
        angular_channels: tl.constexpr,
        cartesian_channels: tl.constexpr,
        exterior_angular: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        tile = tl.program_id(0)
        group_atom = tl.program_id(1)
        point = tile * BLOCK + tl.arange(0, BLOCK)
        active = point < point_count
        atom = tl.load(group_atoms + group_atom)
        start = tl.load(auxiliary_starts + group_atom)
        dx = tl.load(points + point * 3, mask=active, other=0.0) - tl.load(centers + atom * 3)
        dy = tl.load(points + point * 3 + 1, mask=active, other=0.0) - tl.load(centers + atom * 3 + 1)
        dz = tl.load(points + point * 3 + 2, mask=active, other=0.0) - tl.load(centers + atom * 3 + 2)
        radius = tl.sqrt(dx * dx + dy * dy + dz * dz)
        safe_radius = tl.maximum(radius, 1.0e-30)
        ux, uy, uz = dx / safe_radius, dy / safe_radius, dz / safe_radius
        local_scaled = radius / local_spacing
        local_interval = tl.minimum(tl.maximum(tl.floor(local_scaled).to(tl.int32), 0), local_intervals - 1)
        local_q = tl.minimum(tl.maximum(local_scaled - local_interval, 0.0), 1.0)
        global_scaled = radius / global_spacing
        global_interval = tl.minimum(tl.maximum(tl.floor(global_scaled).to(tl.int32), 0), global_intervals - 1)
        global_q = tl.minimum(tl.maximum(global_scaled - global_interval, 0.0), 1.0)
        gb = global_interval * 4
        g0 = tl.load(global_table + gb)
        g1 = tl.load(global_table + gb + 1)
        g2 = tl.load(global_table + gb + 2)
        g3 = tl.load(global_table + gb + 3)
        global_radial = g0 + global_q * (g1 + global_q * (g2 + global_q * g3))
        exterior = _small_integer_power(1.0 / safe_radius, exterior_angular + 1)
        global_radial = tl.where(radius < global_cutoff, global_radial, exterior)
        weight = tl.load(weighted + point, mask=active, other=0.0)
        for radial in tl.static_range(radial_channels):
            lb = (local_interval * radial_channels + radial) * 4
            l0 = tl.load(local_table + lb)
            l1 = tl.load(local_table + lb + 1)
            l2 = tl.load(local_table + lb + 2)
            l3 = tl.load(local_table + lb + 3)
            local_radial = l0 + local_q * (l1 + local_q * (l2 + local_q * l3))
            local_radial = tl.where(radius < local_cutoff, local_radial, 0.0)
            for spherical in tl.static_range(angular_channels):
                harmonic = tl.zeros((BLOCK,), dtype=tl.float64)
                for cartesian in tl.static_range(cartesian_channels):
                    px = tl.load(powers + cartesian * 3)
                    py = tl.load(powers + cartesian * 3 + 1)
                    pz = tl.load(powers + cartesian * 3 + 2)
                    matrix = tl.load(transform + cartesian * angular_channels + spherical)
                    harmonic += matrix * _small_integer_power(ux, px) * _small_integer_power(uy, py) * _small_integer_power(uz, pz)
                auxiliary = start + radial * angular_channels + spherical
                value = harmonic * (local_radial + tl.load(moments + auxiliary) * global_radial)
                tl.store(scratch + auxiliary * tiles + tile, tl.sum(weight * value, axis=0))

    @triton.jit
    def _auxiliary_complete_force_kernel(
        points,
        centers,
        weighted,
        group_atoms,
        auxiliary_starts,
        coefficients,
        local_table,
        local_spacing,
        local_cutoff,
        local_intervals,
        global_table,
        global_spacing,
        global_cutoff,
        global_intervals,
        moments,
        powers,
        transform,
        source_force,
        point_gradient,
        point_count,
        radial_channels: tl.constexpr,
        angular_channels: tl.constexpr,
        cartesian_channels: tl.constexpr,
        exterior_angular: tl.constexpr,
        tiles: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        tile = tl.program_id(0)
        atom_component = tl.program_id(1)
        group_atom = atom_component // 3
        component = atom_component % 3
        point = tile * BLOCK + tl.arange(0, BLOCK)
        active = point < point_count
        atom = tl.load(group_atoms + group_atom)
        start = tl.load(auxiliary_starts + group_atom)
        dx = tl.load(points + point * 3, mask=active, other=0.0) - tl.load(centers + atom * 3)
        dy = tl.load(points + point * 3 + 1, mask=active, other=0.0) - tl.load(centers + atom * 3 + 1)
        dz = tl.load(points + point * 3 + 2, mask=active, other=0.0) - tl.load(centers + atom * 3 + 2)
        radius = tl.sqrt(dx * dx + dy * dy + dz * dz)
        safe_radius = tl.maximum(radius, 1.0e-30)
        ux, uy, uz = dx / safe_radius, dy / safe_radius, dz / safe_radius

        local_scaled = radius / local_spacing
        local_interval = tl.minimum(tl.maximum(tl.floor(local_scaled).to(tl.int32), 0), local_intervals - 1)
        local_q = tl.minimum(tl.maximum(local_scaled - local_interval, 0.0), 1.0)
        local_inside = active & (radius < local_cutoff)
        global_scaled = radius / global_spacing
        global_interval = tl.minimum(tl.maximum(tl.floor(global_scaled).to(tl.int32), 0), global_intervals - 1)
        global_q = tl.minimum(tl.maximum(global_scaled - global_interval, 0.0), 1.0)
        global_inside = active & (radius < global_cutoff)
        gb = global_interval * 4
        g0 = tl.load(global_table + gb, mask=active, other=0.0)
        g1 = tl.load(global_table + gb + 1, mask=active, other=0.0)
        g2 = tl.load(global_table + gb + 2, mask=active, other=0.0)
        g3 = tl.load(global_table + gb + 3, mask=active, other=0.0)
        global_radial = g0 + global_q * (g1 + global_q * (g2 + global_q * g3))
        global_derivative = (g1 + global_q * (2.0 * g2 + global_q * 3.0 * g3)) / global_spacing
        inverse = 1.0 / safe_radius
        exterior = _small_integer_power(inverse, exterior_angular + 1)
        exterior_derivative = -(exterior_angular + 1) * exterior * inverse
        global_radial = tl.where(global_inside, global_radial, exterior)
        global_derivative = tl.where(global_inside, global_derivative, exterior_derivative)

        total_gradient = tl.zeros((BLOCK,), dtype=tl.float64)
        for radial in tl.static_range(radial_channels):
            lb = (local_interval * radial_channels + radial) * 4
            l0 = tl.load(local_table + lb, mask=local_inside, other=0.0)
            l1 = tl.load(local_table + lb + 1, mask=local_inside, other=0.0)
            l2 = tl.load(local_table + lb + 2, mask=local_inside, other=0.0)
            l3 = tl.load(local_table + lb + 3, mask=local_inside, other=0.0)
            local_radial = l0 + local_q * (l1 + local_q * (l2 + local_q * l3))
            local_derivative = (l1 + local_q * (2.0 * l2 + local_q * 3.0 * l3)) / local_spacing
            local_radial = tl.where(local_inside, local_radial, 0.0)
            local_derivative = tl.where(local_inside, local_derivative, 0.0)
            for spherical in tl.static_range(angular_channels):
                harmonic = tl.zeros((BLOCK,), dtype=tl.float64)
                dux = tl.zeros((BLOCK,), dtype=tl.float64)
                duy = tl.zeros((BLOCK,), dtype=tl.float64)
                duz = tl.zeros((BLOCK,), dtype=tl.float64)
                for cartesian in tl.static_range(cartesian_channels):
                    px = tl.load(powers + cartesian * 3)
                    py = tl.load(powers + cartesian * 3 + 1)
                    pz = tl.load(powers + cartesian * 3 + 2)
                    matrix = tl.load(transform + cartesian * angular_channels + spherical)
                    harmonic += matrix * _small_integer_power(ux, px) * _small_integer_power(uy, py) * _small_integer_power(uz, pz)
                    dux += matrix * px * _small_integer_power(ux, tl.maximum(px - 1, 0)) * _small_integer_power(uy, py) * _small_integer_power(uz, pz)
                    duy += matrix * py * _small_integer_power(ux, px) * _small_integer_power(uy, tl.maximum(py - 1, 0)) * _small_integer_power(uz, pz)
                    duz += matrix * pz * _small_integer_power(ux, px) * _small_integer_power(uy, py) * _small_integer_power(uz, tl.maximum(pz - 1, 0))
                dot = dux * ux + duy * uy + duz * uz
                angular_gradient = tl.where(component == 0, (dux - dot * ux) / safe_radius, tl.where(component == 1, (duy - dot * uy) / safe_radius, (duz - dot * uz) / safe_radius))
                unit_component = tl.where(component == 0, ux, tl.where(component == 1, uy, uz))
                auxiliary = start + radial * angular_channels + spherical
                moment = tl.load(moments + auxiliary)
                radial_value = local_radial + moment * global_radial
                radial_derivative = local_derivative + moment * global_derivative
                coefficient = tl.load(coefficients + auxiliary)
                total_gradient += coefficient * (radial_derivative * harmonic * unit_component + radial_value * angular_gradient)
        contribution = tl.where(active, tl.load(weighted + point, mask=active) * total_gradient, 0.0)
        tl.atomic_add(source_force + atom * 3 + component, tl.sum(contribution, axis=0))
        tl.atomic_add(point_gradient + point * 3 + component, -contribution, mask=active)

    @triton.jit
    def _auxiliary_complete_force_vector_kernel(
        points,
        centers,
        weighted,
        group_atoms,
        auxiliary_starts,
        coefficients,
        local_table,
        local_spacing,
        local_cutoff,
        local_intervals,
        global_table,
        global_spacing,
        global_cutoff,
        global_intervals,
        moments,
        powers,
        transform,
        source_force,
        point_gradient,
        point_count,
        radial_channels: tl.constexpr,
        angular_channels: tl.constexpr,
        cartesian_channels: tl.constexpr,
        exterior_angular: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Three-component auxiliary reverse without repeated radial work."""

        tile = tl.program_id(0)
        group_atom = tl.program_id(1)
        point = tile * BLOCK + tl.arange(0, BLOCK)
        active = point < point_count
        atom = tl.load(group_atoms + group_atom)
        start = tl.load(auxiliary_starts + group_atom)
        dx = tl.load(points + point * 3, mask=active, other=0.0) - tl.load(centers + atom * 3)
        dy = tl.load(points + point * 3 + 1, mask=active, other=0.0) - tl.load(centers + atom * 3 + 1)
        dz = tl.load(points + point * 3 + 2, mask=active, other=0.0) - tl.load(centers + atom * 3 + 2)
        radius = tl.sqrt(dx * dx + dy * dy + dz * dz)
        safe_radius = tl.maximum(radius, 1.0e-30)
        ux, uy, uz = dx / safe_radius, dy / safe_radius, dz / safe_radius

        local_scaled = radius / local_spacing
        local_interval = tl.minimum(tl.maximum(tl.floor(local_scaled).to(tl.int32), 0), local_intervals - 1)
        local_q = tl.minimum(tl.maximum(local_scaled - local_interval, 0.0), 1.0)
        local_inside = active & (radius < local_cutoff)
        global_scaled = radius / global_spacing
        global_interval = tl.minimum(tl.maximum(tl.floor(global_scaled).to(tl.int32), 0), global_intervals - 1)
        global_q = tl.minimum(tl.maximum(global_scaled - global_interval, 0.0), 1.0)
        global_inside = active & (radius < global_cutoff)
        gb = global_interval * 4
        g0 = tl.load(global_table + gb, mask=active, other=0.0)
        g1 = tl.load(global_table + gb + 1, mask=active, other=0.0)
        g2 = tl.load(global_table + gb + 2, mask=active, other=0.0)
        g3 = tl.load(global_table + gb + 3, mask=active, other=0.0)
        global_radial = g0 + global_q * (g1 + global_q * (g2 + global_q * g3))
        global_derivative = (g1 + global_q * (2.0 * g2 + global_q * 3.0 * g3)) / global_spacing
        inverse = 1.0 / safe_radius
        exterior = _small_integer_power(inverse, exterior_angular + 1)
        exterior_derivative = -(exterior_angular + 1) * exterior * inverse
        global_radial = tl.where(global_inside, global_radial, exterior)
        global_derivative = tl.where(global_inside, global_derivative, exterior_derivative)

        total_x = tl.zeros((BLOCK,), dtype=tl.float64)
        total_y = tl.zeros((BLOCK,), dtype=tl.float64)
        total_z = tl.zeros((BLOCK,), dtype=tl.float64)
        for radial in tl.static_range(radial_channels):
            lb = (local_interval * radial_channels + radial) * 4
            l0 = tl.load(local_table + lb, mask=local_inside, other=0.0)
            l1 = tl.load(local_table + lb + 1, mask=local_inside, other=0.0)
            l2 = tl.load(local_table + lb + 2, mask=local_inside, other=0.0)
            l3 = tl.load(local_table + lb + 3, mask=local_inside, other=0.0)
            local_radial = l0 + local_q * (l1 + local_q * (l2 + local_q * l3))
            local_derivative = (l1 + local_q * (2.0 * l2 + local_q * 3.0 * l3)) / local_spacing
            local_radial = tl.where(local_inside, local_radial, 0.0)
            local_derivative = tl.where(local_inside, local_derivative, 0.0)
            for spherical in tl.static_range(angular_channels):
                harmonic = tl.zeros((BLOCK,), dtype=tl.float64)
                dux = tl.zeros((BLOCK,), dtype=tl.float64)
                duy = tl.zeros((BLOCK,), dtype=tl.float64)
                duz = tl.zeros((BLOCK,), dtype=tl.float64)
                for cartesian in tl.static_range(cartesian_channels):
                    px = tl.load(powers + cartesian * 3)
                    py = tl.load(powers + cartesian * 3 + 1)
                    pz = tl.load(powers + cartesian * 3 + 2)
                    matrix = tl.load(transform + cartesian * angular_channels + spherical)
                    harmonic += matrix * _small_integer_power(ux, px) * _small_integer_power(uy, py) * _small_integer_power(uz, pz)
                    dux += matrix * px * _small_integer_power(ux, tl.maximum(px - 1, 0)) * _small_integer_power(uy, py) * _small_integer_power(uz, pz)
                    duy += matrix * py * _small_integer_power(ux, px) * _small_integer_power(uy, tl.maximum(py - 1, 0)) * _small_integer_power(uz, pz)
                    duz += matrix * pz * _small_integer_power(ux, px) * _small_integer_power(uy, py) * _small_integer_power(uz, tl.maximum(pz - 1, 0))
                dot = dux * ux + duy * uy + duz * uz
                angular_x = (dux - dot * ux) / safe_radius
                angular_y = (duy - dot * uy) / safe_radius
                angular_z = (duz - dot * uz) / safe_radius
                auxiliary = start + radial * angular_channels + spherical
                moment = tl.load(moments + auxiliary)
                radial_value = local_radial + moment * global_radial
                radial_derivative = local_derivative + moment * global_derivative
                coefficient = tl.load(coefficients + auxiliary)
                common = coefficient * radial_derivative * harmonic
                angular_common = coefficient * radial_value
                total_x += common * ux + angular_common * angular_x
                total_y += common * uy + angular_common * angular_y
                total_z += common * uz + angular_common * angular_z
        weight = tl.load(weighted + point, mask=active, other=0.0)
        contribution_x = tl.where(active, weight * total_x, 0.0)
        contribution_y = tl.where(active, weight * total_y, 0.0)
        contribution_z = tl.where(active, weight * total_z, 0.0)
        tl.atomic_add(source_force + atom * 3, tl.sum(contribution_x, axis=0))
        tl.atomic_add(source_force + atom * 3 + 1, tl.sum(contribution_y, axis=0))
        tl.atomic_add(source_force + atom * 3 + 2, tl.sum(contribution_z, axis=0))
        tl.atomic_add(point_gradient + point * 3, -contribution_x, mask=active)
        tl.atomic_add(point_gradient + point * 3 + 1, -contribution_y, mask=active)
        tl.atomic_add(point_gradient + point * 3 + 2, -contribution_z, mask=active)

    @triton.jit
    def _auxiliary_complete_force_packed_vector_kernel(
        points,
        centers,
        weighted,
        group_atoms,
        auxiliary_starts,
        coefficients,
        local_table,
        local_table_offsets,
        local_spacings,
        local_cutoffs,
        local_interval_counts,
        global_table,
        global_spacing,
        global_cutoff,
        global_intervals,
        moments,
        powers,
        transform,
        source_force,
        point_gradient,
        point_count,
        radial_channels: tl.constexpr,
        angular_channels: tl.constexpr,
        cartesian_channels: tl.constexpr,
        exterior_angular: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Complete auxiliary reverse for packed same-angular radial tables."""

        tile = tl.program_id(0)
        instance = tl.program_id(1)
        point = tile * BLOCK + tl.arange(0, BLOCK)
        active = point < point_count
        atom = tl.load(group_atoms + instance)
        start = tl.load(auxiliary_starts + instance)
        table_offset = tl.load(local_table_offsets + instance)
        local_spacing = tl.load(local_spacings + instance)
        local_cutoff = tl.load(local_cutoffs + instance)
        local_intervals = tl.load(local_interval_counts + instance)
        dx = tl.load(points + point * 3, mask=active, other=0.0) - tl.load(centers + atom * 3)
        dy = tl.load(points + point * 3 + 1, mask=active, other=0.0) - tl.load(centers + atom * 3 + 1)
        dz = tl.load(points + point * 3 + 2, mask=active, other=0.0) - tl.load(centers + atom * 3 + 2)
        radius = tl.sqrt(dx * dx + dy * dy + dz * dz)
        safe_radius = tl.maximum(radius, 1.0e-30)
        ux, uy, uz = dx / safe_radius, dy / safe_radius, dz / safe_radius

        local_scaled = radius / local_spacing
        local_interval = tl.minimum(tl.maximum(tl.floor(local_scaled).to(tl.int32), 0), local_intervals - 1)
        local_q = tl.minimum(tl.maximum(local_scaled - local_interval, 0.0), 1.0)
        local_inside = active & (radius < local_cutoff)
        global_scaled = radius / global_spacing
        global_interval = tl.minimum(tl.maximum(tl.floor(global_scaled).to(tl.int32), 0), global_intervals - 1)
        global_q = tl.minimum(tl.maximum(global_scaled - global_interval, 0.0), 1.0)
        global_inside = active & (radius < global_cutoff)
        gb = global_interval * 4
        g0 = tl.load(global_table + gb, mask=active, other=0.0)
        g1 = tl.load(global_table + gb + 1, mask=active, other=0.0)
        g2 = tl.load(global_table + gb + 2, mask=active, other=0.0)
        g3 = tl.load(global_table + gb + 3, mask=active, other=0.0)
        global_radial = g0 + global_q * (g1 + global_q * (g2 + global_q * g3))
        global_derivative = (g1 + global_q * (2.0 * g2 + global_q * 3.0 * g3)) / global_spacing
        inverse = 1.0 / safe_radius
        exterior = _small_integer_power(inverse, exterior_angular + 1)
        exterior_derivative = -(exterior_angular + 1) * exterior * inverse
        global_radial = tl.where(global_inside, global_radial, exterior)
        global_derivative = tl.where(global_inside, global_derivative, exterior_derivative)

        total_x = tl.zeros((BLOCK,), dtype=tl.float64)
        total_y = tl.zeros((BLOCK,), dtype=tl.float64)
        total_z = tl.zeros((BLOCK,), dtype=tl.float64)
        for radial in tl.static_range(radial_channels):
            lb = table_offset + (local_interval * radial_channels + radial) * 4
            l0 = tl.load(local_table + lb, mask=local_inside, other=0.0)
            l1 = tl.load(local_table + lb + 1, mask=local_inside, other=0.0)
            l2 = tl.load(local_table + lb + 2, mask=local_inside, other=0.0)
            l3 = tl.load(local_table + lb + 3, mask=local_inside, other=0.0)
            local_radial = l0 + local_q * (l1 + local_q * (l2 + local_q * l3))
            local_derivative = (l1 + local_q * (2.0 * l2 + local_q * 3.0 * l3)) / local_spacing
            local_radial = tl.where(local_inside, local_radial, 0.0)
            local_derivative = tl.where(local_inside, local_derivative, 0.0)
            for spherical in tl.static_range(angular_channels):
                harmonic = tl.zeros((BLOCK,), dtype=tl.float64)
                dux = tl.zeros((BLOCK,), dtype=tl.float64)
                duy = tl.zeros((BLOCK,), dtype=tl.float64)
                duz = tl.zeros((BLOCK,), dtype=tl.float64)
                for cartesian in tl.static_range(cartesian_channels):
                    px = tl.load(powers + cartesian * 3)
                    py = tl.load(powers + cartesian * 3 + 1)
                    pz = tl.load(powers + cartesian * 3 + 2)
                    matrix = tl.load(transform + cartesian * angular_channels + spherical)
                    harmonic += matrix * _small_integer_power(ux, px) * _small_integer_power(uy, py) * _small_integer_power(uz, pz)
                    dux += matrix * px * _small_integer_power(ux, tl.maximum(px - 1, 0)) * _small_integer_power(uy, py) * _small_integer_power(uz, pz)
                    duy += matrix * py * _small_integer_power(ux, px) * _small_integer_power(uy, tl.maximum(py - 1, 0)) * _small_integer_power(uz, pz)
                    duz += matrix * pz * _small_integer_power(ux, px) * _small_integer_power(uy, py) * _small_integer_power(uz, tl.maximum(pz - 1, 0))
                dot = dux * ux + duy * uy + duz * uz
                angular_x = (dux - dot * ux) / safe_radius
                angular_y = (duy - dot * uy) / safe_radius
                angular_z = (duz - dot * uz) / safe_radius
                auxiliary = start + radial * angular_channels + spherical
                moment = tl.load(moments + auxiliary)
                radial_value = local_radial + moment * global_radial
                radial_derivative = local_derivative + moment * global_derivative
                coefficient = tl.load(coefficients + auxiliary)
                common = coefficient * radial_derivative * harmonic
                angular_common = coefficient * radial_value
                total_x += common * ux + angular_common * angular_x
                total_y += common * uy + angular_common * angular_y
                total_z += common * uz + angular_common * angular_z
        weight = tl.load(weighted + point, mask=active, other=0.0)
        contribution_x = tl.where(active, weight * total_x, 0.0)
        contribution_y = tl.where(active, weight * total_y, 0.0)
        contribution_z = tl.where(active, weight * total_z, 0.0)
        tl.atomic_add(source_force + atom * 3, tl.sum(contribution_x, axis=0))
        tl.atomic_add(source_force + atom * 3 + 1, tl.sum(contribution_y, axis=0))
        tl.atomic_add(source_force + atom * 3 + 2, tl.sum(contribution_z, axis=0))
        tl.atomic_add(point_gradient + point * 3, -contribution_x, mask=active)
        tl.atomic_add(point_gradient + point * 3 + 1, -contribution_y, mask=active)
        tl.atomic_add(point_gradient + point * 3 + 2, -contribution_z, mask=active)

    @triton.jit
    def _radius_becke_first_jet_kernel(
        points,
        centers,
        point_direction,
        center_direction,
        candidates,
        candidate_valid,
        a_matrix,
        values,
        tangents,
        point_count,
        atom_count,
        WIDTH: tl.constexpr,
    ):
        """Generic local-Becke value and one-direction first jet."""

        point = tl.program_id(0)
        lane = tl.arange(0, WIDTH)
        point_active = point < point_count
        candidate = tl.load(
            candidates + point * WIDTH + lane, mask=point_active, other=0
        )
        valid = tl.load(
            candidate_valid + point * WIDTH + lane,
            mask=point_active,
            other=0,
        ).to(tl.int1)

        px = tl.load(points + point * 3, mask=point_active, other=0.0)
        py = tl.load(points + point * 3 + 1, mask=point_active, other=0.0)
        pz = tl.load(points + point * 3 + 2, mask=point_active, other=0.0)
        pdx = tl.load(point_direction + point * 3, mask=point_active, other=0.0)
        pdy = tl.load(point_direction + point * 3 + 1, mask=point_active, other=0.0)
        pdz = tl.load(point_direction + point * 3 + 2, mask=point_active, other=0.0)

        cx = tl.load(centers + candidate * 3, mask=valid, other=0.0)
        cy = tl.load(centers + candidate * 3 + 1, mask=valid, other=0.0)
        cz = tl.load(centers + candidate * 3 + 2, mask=valid, other=0.0)
        cdx = tl.load(center_direction + candidate * 3, mask=valid, other=0.0)
        cdy = tl.load(center_direction + candidate * 3 + 1, mask=valid, other=0.0)
        cdz = tl.load(center_direction + candidate * 3 + 2, mask=valid, other=0.0)
        rx, ry, rz = px - cx, py - cy, pz - cz
        radius = tl.sqrt(rx * rx + ry * ry + rz * rz)
        safe_radius = tl.maximum(radius, 1.0e-30)
        radius_dot = (
            rx * (pdx - cdx) + ry * (pdy - cdy) + rz * (pdz - cdz)
        ) / safe_radius

        zero = radius * 0.0
        log_cell = zero
        logarithmic_dot = zero
        tiny = 1.0e-30
        for j in tl.range(0, WIDTH):
            valid_j = tl.load(
                candidate_valid + point * WIDTH + j,
                mask=point_active,
                other=0,
            ).to(tl.int1)
            candidate_j = tl.load(
                candidates + point * WIDTH + j,
                mask=point_active,
                other=0,
            )
            jx = tl.load(centers + candidate_j * 3, mask=valid_j, other=0.0)
            jy = tl.load(centers + candidate_j * 3 + 1, mask=valid_j, other=0.0)
            jz = tl.load(centers + candidate_j * 3 + 2, mask=valid_j, other=0.0)
            jdx = tl.load(
                center_direction + candidate_j * 3,
                mask=valid_j,
                other=0.0,
            )
            jdy = tl.load(
                center_direction + candidate_j * 3 + 1,
                mask=valid_j,
                other=0.0,
            )
            jdz = tl.load(
                center_direction + candidate_j * 3 + 2,
                mask=valid_j,
                other=0.0,
            )
            rjx, rjy, rjz = px - jx, py - jy, pz - jz
            radius_j = tl.sqrt(rjx * rjx + rjy * rjy + rjz * rjz)
            safe_radius_j = tl.maximum(radius_j, 1.0e-30)
            radius_j_dot = (
                rjx * (pdx - jdx)
                + rjy * (pdy - jdy)
                + rjz * (pdz - jdz)
            ) / safe_radius_j

            dx, dy, dz = cx - jx, cy - jy, cz - jz
            pair_radius = tl.sqrt(dx * dx + dy * dy + dz * dz)
            pair_active = valid & valid_j & (lane != j)
            safe_pair = tl.where(
                pair_active, tl.maximum(pair_radius, 1.0e-30), 1.0
            )
            pair_dot = (
                dx * (cdx - jdx)
                + dy * (cdy - jdy)
                + dz * (cdz - jdz)
            ) / safe_pair
            difference = radius - radius_j
            difference_dot = radius_dot - radius_j_dot
            mu = difference / safe_pair
            mu_dot = (
                difference_dot / safe_pair
                - difference * pair_dot / (safe_pair * safe_pair)
            )
            adjustment = tl.load(
                a_matrix + candidate * atom_count + candidate_j,
                mask=valid & valid_j,
                other=0.0,
            )
            smooth = mu + adjustment * (1.0 - mu * mu)
            smooth_dot = (1.0 - 2.0 * adjustment * mu) * mu_dot
            for _ in tl.static_range(3):
                smooth_dot = 1.5 * (1.0 - smooth * smooth) * smooth_dot
                smooth = 0.5 * smooth * (3.0 - smooth * smooth)
            factor = tl.where(pair_active, 0.5 * (1.0 - smooth), 1.0)
            factor_dot = tl.where(pair_active, -0.5 * smooth_dot, 0.0)
            safe_factor = tl.maximum(factor, tiny)
            log_cell += tl.where(pair_active, tl.log(safe_factor), 0.0)
            logarithmic_dot += factor_dot / safe_factor

        # A finite log-zero keeps higher-order/generated implementations free
        # of inf-inf intermediates while exp(-1e30) remains exactly zero in
        # every supported precision.
        masked_log_cell = tl.where(valid, log_cell, -1.0e30)
        maximum = tl.max(masked_log_cell, axis=0)
        cell = tl.where(valid, tl.exp(masked_log_cell - maximum), 0.0)
        total = tl.sum(cell, axis=0)
        normalized = cell / total
        value = tl.sum(tl.where(lane == 0, normalized, 0.0), axis=0)
        mean_logarithmic_dot = tl.sum(
            normalized * logarithmic_dot, axis=0
        )
        owner_logarithmic_dot = tl.sum(
            tl.where(lane == 0, logarithmic_dot, 0.0), axis=0
        )
        tangent = value * (owner_logarithmic_dot - mean_logarithmic_dot)
        tl.store(values + point, value, mask=point_active)
        tl.store(tangents + point, tangent, mask=point_active)

    @triton.jit
    def _periodic_becke_value_kernel(
        points,
        local_centers,
        local_atoms,
        a_matrix,
        values,
        normalized_values,
        point_count,
        atom_count,
        ACTIVE_WIDTH: tl.constexpr,
        WIDTH: tl.constexpr,
    ):
        """Exact packed periodic-Becke values for preselected image centers."""

        point = tl.program_id(0)
        lane = tl.arange(0, WIDTH)
        point_active = point < point_count
        valid = point_active & (lane < ACTIVE_WIDTH)
        base = (point * ACTIVE_WIDTH + lane) * 3
        cx = tl.load(local_centers + base, mask=valid, other=0.0)
        cy = tl.load(local_centers + base + 1, mask=valid, other=0.0)
        cz = tl.load(local_centers + base + 2, mask=valid, other=0.0)
        atom = tl.load(
            local_atoms + point * ACTIVE_WIDTH + lane,
            mask=valid,
            other=0,
        )
        px = tl.load(points + point * 3, mask=point_active, other=0.0)
        py = tl.load(points + point * 3 + 1, mask=point_active, other=0.0)
        pz = tl.load(points + point * 3 + 2, mask=point_active, other=0.0)
        rx, ry, rz = px - cx, py - cy, pz - cz
        radius = tl.sqrt(rx * rx + ry * ry + rz * rz)
        log_cell = radius * 0.0
        tiny = 1.0e-30
        for j in tl.range(0, ACTIVE_WIDTH):
            jbase = (point * ACTIVE_WIDTH + j) * 3
            jx = tl.load(local_centers + jbase, mask=point_active, other=0.0)
            jy = tl.load(local_centers + jbase + 1, mask=point_active, other=0.0)
            jz = tl.load(local_centers + jbase + 2, mask=point_active, other=0.0)
            atom_j = tl.load(
                local_atoms + point * ACTIVE_WIDTH + j,
                mask=point_active,
                other=0,
            )
            rjx, rjy, rjz = px - jx, py - jy, pz - jz
            radius_j = tl.sqrt(rjx * rjx + rjy * rjy + rjz * rjz)
            dx, dy, dz = cx - jx, cy - jy, cz - jz
            pair_radius = tl.sqrt(dx * dx + dy * dy + dz * dz)
            pair_active = valid & (lane != j)
            safe_pair = tl.where(
                pair_active, tl.maximum(pair_radius, tiny), 1.0
            )
            mu = (radius - radius_j) / safe_pair
            adjustment = tl.load(
                a_matrix + atom * atom_count + atom_j,
                mask=pair_active,
                other=0.0,
            )
            smooth = mu + adjustment * (1.0 - mu * mu)
            for _ in tl.static_range(3):
                smooth = 0.5 * smooth * (3.0 - smooth * smooth)
            factor = tl.where(pair_active, 0.5 * (1.0 - smooth), 1.0)
            log_cell += tl.where(
                pair_active, tl.log(tl.maximum(factor, tiny)), 0.0
            )
        masked = tl.where(valid, log_cell, -1.0e30)
        maximum = tl.max(masked, axis=0)
        cell = tl.where(valid, tl.exp(masked - maximum), 0.0)
        normalized = cell / tl.sum(cell, axis=0)
        owner = tl.sum(tl.where(lane == 0, normalized, 0.0), axis=0)
        tl.store(values + point, owner, mask=point_active)
        tl.store(
            normalized_values + point * ACTIVE_WIDTH + lane,
            normalized,
            mask=valid,
        )

    @triton.jit
    def _periodic_becke_vjp_kernel(
        points,
        local_centers,
        local_atoms,
        a_matrix,
        output_bar,
        normalized_values,
        point_bar,
        center_bar,
        point_count,
        atom_count,
        ACTIVE_WIDTH: tl.constexpr,
        WIDTH: tl.constexpr,
    ):
        """Exact first reverse of packed periodic-Becke values."""

        point = tl.program_id(0)
        lane = tl.arange(0, WIDTH)
        point_active = point < point_count
        valid = point_active & (lane < ACTIVE_WIDTH)
        base = (point * ACTIVE_WIDTH + lane) * 3
        cx = tl.load(local_centers + base, mask=valid, other=0.0)
        cy = tl.load(local_centers + base + 1, mask=valid, other=0.0)
        cz = tl.load(local_centers + base + 2, mask=valid, other=0.0)
        atom = tl.load(
            local_atoms + point * ACTIVE_WIDTH + lane,
            mask=valid,
            other=0,
        )
        px = tl.load(points + point * 3, mask=point_active, other=0.0)
        py = tl.load(points + point * 3 + 1, mask=point_active, other=0.0)
        pz = tl.load(points + point * 3 + 2, mask=point_active, other=0.0)
        rx, ry, rz = px - cx, py - cy, pz - cz
        radius = tl.sqrt(rx * rx + ry * ry + rz * rz)
        safe_radius = tl.maximum(radius, 1.0e-30)
        ux, uy, uz = rx / safe_radius, ry / safe_radius, rz / safe_radius
        normalized = tl.load(
            normalized_values + point * ACTIVE_WIDTH + lane,
            mask=valid,
            other=0.0,
        )
        owner = tl.load(
            normalized_values + point * ACTIVE_WIDTH,
            mask=point_active,
            other=0.0,
        )
        tiny = 1.0e-30
        upstream = tl.load(output_bar + point, mask=point_active, other=0.0)
        scalar_zero = tl.sum(radius * 0.0, axis=0)
        point_gx = scalar_zero
        point_gy = scalar_zero
        point_gz = scalar_zero
        center_gx = radius * 0.0
        center_gy = radius * 0.0
        center_gz = radius * 0.0
        for j in tl.range(0, ACTIVE_WIDTH):
            jbase = (point * ACTIVE_WIDTH + j) * 3
            jx = tl.load(local_centers + jbase, mask=point_active, other=0.0)
            jy = tl.load(local_centers + jbase + 1, mask=point_active, other=0.0)
            jz = tl.load(local_centers + jbase + 2, mask=point_active, other=0.0)
            atom_j = tl.load(
                local_atoms + point * ACTIVE_WIDTH + j,
                mask=point_active,
                other=0,
            )
            rjx, rjy, rjz = px - jx, py - jy, pz - jz
            radius_j = tl.sqrt(rjx * rjx + rjy * rjy + rjz * rjz)
            safe_radius_j = tl.maximum(radius_j, tiny)
            ujx, ujy, ujz = (
                rjx / safe_radius_j,
                rjy / safe_radius_j,
                rjz / safe_radius_j,
            )
            dx, dy, dz = cx - jx, cy - jy, cz - jz
            pair_radius = tl.sqrt(dx * dx + dy * dy + dz * dz)
            pair_active = valid & (lane < j)
            safe_pair = tl.where(
                pair_active, tl.maximum(pair_radius, tiny), 1.0
            )
            ex, ey, ez = dx / safe_pair, dy / safe_pair, dz / safe_pair
            mu = (radius - radius_j) / safe_pair
            adjustment = tl.load(
                a_matrix + atom * atom_count + atom_j,
                mask=pair_active,
                other=0.0,
            )
            smooth = mu + adjustment * (1.0 - mu * mu)
            derivative = 1.0 - 2.0 * adjustment * mu
            for _ in tl.static_range(3):
                derivative *= 1.5 * (1.0 - smooth * smooth)
                smooth = 0.5 * smooth * (3.0 - smooth * smooth)
            factor_i = tl.maximum(0.5 * (1.0 - smooth), tiny)
            factor_j = tl.maximum(0.5 * (1.0 + smooth), tiny)
            normalized_j = tl.load(
                normalized_values + point * ACTIVE_WIDTH + j,
                mask=point_active,
                other=0.0,
            )
            quotient = owner * (
                (tl.where(lane == 0, 1.0, 0.0) - normalized)
                * (-0.5 / factor_i)
                + (tl.where(j == 0, 1.0, 0.0) - normalized_j)
                * (0.5 / factor_j)
            )
            common = tl.where(
                pair_active,
                upstream * quotient * derivative / safe_pair,
                0.0,
            )
            pgx = common * (ux - ujx)
            pgy = common * (uy - ujy)
            pgz = common * (uz - ujz)
            cix = common * (-ux - mu * ex)
            ciy = common * (-uy - mu * ey)
            ciz = common * (-uz - mu * ez)
            cjx = common * (ujx + mu * ex)
            cjy = common * (ujy + mu * ey)
            cjz = common * (ujz + mu * ez)
            point_gx += tl.sum(pgx, axis=0)
            point_gy += tl.sum(pgy, axis=0)
            point_gz += tl.sum(pgz, axis=0)
            center_gx += tl.where(pair_active, cix, 0.0)
            center_gy += tl.where(pair_active, ciy, 0.0)
            center_gz += tl.where(pair_active, ciz, 0.0)
            center_gx += tl.where(
                lane == j, tl.sum(tl.where(pair_active, cjx, 0.0), axis=0), 0.0
            )
            center_gy += tl.where(
                lane == j, tl.sum(tl.where(pair_active, cjy, 0.0), axis=0), 0.0
            )
            center_gz += tl.where(
                lane == j, tl.sum(tl.where(pair_active, cjz, 0.0), axis=0), 0.0
            )
        tl.store(point_bar + point * 3, point_gx, mask=point_active)
        tl.store(point_bar + point * 3 + 1, point_gy, mask=point_active)
        tl.store(point_bar + point * 3 + 2, point_gz, mask=point_active)
        tl.store(center_bar + base, center_gx, mask=valid)
        tl.store(center_bar + base + 1, center_gy, mask=valid)
        tl.store(center_bar + base + 2, center_gz, mask=valid)

    @triton.jit
    def _radius_becke_first_jet_transpose_kernel(
        points,
        centers,
        point_direction,
        center_direction,
        candidates,
        candidate_valid,
        a_matrix,
        value_bar,
        tangent_bar,
        point_bar,
        point_direction_bar,
        point_count,
        atom_count,
        WIDTH: tl.constexpr,
        DIM: tl.constexpr,
    ):
        """Contract the exact local-Becke first-jet mixed transpose.

        Each scalar carries ``(value, directional, grad, grad_directional)``.
        Only the final six point cotangents are stored; no Jacobian or Hessian
        tensor is materialized.
        """

        point = tl.program_id(0)
        lane = tl.arange(0, WIDTH)
        point_active = point < point_count
        candidate = tl.load(
            candidates + point * WIDTH + lane, mask=point_active, other=0
        )
        valid = tl.load(
            candidate_valid + point * WIDTH + lane,
            mask=point_active,
            other=0,
        ).to(tl.int1)

        px = tl.load(points + point * 3, mask=point_active, other=0.0)
        py = tl.load(points + point * 3 + 1, mask=point_active, other=0.0)
        pz = tl.load(points + point * 3 + 2, mask=point_active, other=0.0)
        pdx = tl.load(point_direction + point * 3, mask=point_active, other=0.0)
        pdy = tl.load(point_direction + point * 3 + 1, mask=point_active, other=0.0)
        pdz = tl.load(point_direction + point * 3 + 2, mask=point_active, other=0.0)

        cx = tl.load(centers + candidate * 3, mask=valid, other=0.0)
        cy = tl.load(centers + candidate * 3 + 1, mask=valid, other=0.0)
        cz = tl.load(centers + candidate * 3 + 2, mask=valid, other=0.0)
        cdx = tl.load(center_direction + candidate * 3, mask=valid, other=0.0)
        cdy = tl.load(center_direction + candidate * 3 + 1, mask=valid, other=0.0)
        cdz = tl.load(center_direction + candidate * 3 + 2, mask=valid, other=0.0)
        rx, ry, rz = px - cx, py - cy, pz - cz
        radius = tl.sqrt(rx * rx + ry * ry + rz * rz)
        safe_radius = tl.maximum(radius, 1.0e-30)
        ux, uy, uz = rx / safe_radius, ry / safe_radius, rz / safe_radius
        dx0, dy0, dz0 = pdx - cdx, pdy - cdy, pdz - cdz
        radius_dot = ux * dx0 + uy * dy0 + uz * dz0
        unit = tl.where(DIM == 0, ux, tl.where(DIM == 1, uy, uz))
        directional_component = tl.where(
            DIM == 0, dx0, tl.where(DIM == 1, dy0, dz0)
        )
        radius_dot_grad = (
            directional_component - unit * radius_dot
        ) / safe_radius

        zero = radius * 0.0
        log_cell = zero
        log_dot = zero
        log_grad = zero
        log_dot_grad = zero
        tiny = 1.0e-30
        for j in tl.range(0, WIDTH):
            valid_j = tl.load(
                candidate_valid + point * WIDTH + j,
                mask=point_active,
                other=0,
            ).to(tl.int1)
            candidate_j = tl.load(
                candidates + point * WIDTH + j,
                mask=point_active,
                other=0,
            )
            jx = tl.load(centers + candidate_j * 3, mask=valid_j, other=0.0)
            jy = tl.load(centers + candidate_j * 3 + 1, mask=valid_j, other=0.0)
            jz = tl.load(centers + candidate_j * 3 + 2, mask=valid_j, other=0.0)
            jdx = tl.load(
                center_direction + candidate_j * 3,
                mask=valid_j,
                other=0.0,
            )
            jdy = tl.load(
                center_direction + candidate_j * 3 + 1,
                mask=valid_j,
                other=0.0,
            )
            jdz = tl.load(
                center_direction + candidate_j * 3 + 2,
                mask=valid_j,
                other=0.0,
            )
            rjx, rjy, rjz = px - jx, py - jy, pz - jz
            radius_j = tl.sqrt(rjx * rjx + rjy * rjy + rjz * rjz)
            safe_radius_j = tl.maximum(radius_j, 1.0e-30)
            ujx, ujy, ujz = (
                rjx / safe_radius_j,
                rjy / safe_radius_j,
                rjz / safe_radius_j,
            )
            djx, djy, djz = pdx - jdx, pdy - jdy, pdz - jdz
            radius_j_dot = ujx * djx + ujy * djy + ujz * djz
            unit_j = tl.where(DIM == 0, ujx, tl.where(DIM == 1, ujy, ujz))
            directional_j_component = tl.where(
                DIM == 0, djx, tl.where(DIM == 1, djy, djz)
            )
            radius_j_dot_grad = (
                directional_j_component - unit_j * radius_j_dot
            ) / safe_radius_j

            pair_x, pair_y, pair_z = cx - jx, cy - jy, cz - jz
            pair_radius = tl.sqrt(
                pair_x * pair_x + pair_y * pair_y + pair_z * pair_z
            )
            pair_active = valid & valid_j & (lane != j)
            safe_pair = tl.where(
                pair_active, tl.maximum(pair_radius, 1.0e-30), 1.0
            )
            pair_dot = (
                pair_x * (cdx - jdx)
                + pair_y * (cdy - jdy)
                + pair_z * (cdz - jdz)
            ) / safe_pair
            difference = radius - radius_j
            difference_dot = radius_dot - radius_j_dot
            difference_grad = unit - unit_j
            difference_dot_grad = radius_dot_grad - radius_j_dot_grad
            inverse_pair = 1.0 / safe_pair
            mu = difference * inverse_pair
            mu_dot = (
                difference_dot * inverse_pair
                - difference * pair_dot * inverse_pair * inverse_pair
            )
            mu_grad = difference_grad * inverse_pair
            mu_dot_grad = (
                difference_dot_grad * inverse_pair
                - difference_grad * pair_dot * inverse_pair * inverse_pair
            )
            adjustment = tl.load(
                a_matrix + candidate * atom_count + candidate_j,
                mask=valid & valid_j,
                other=0.0,
            )
            first = 1.0 - 2.0 * adjustment * mu
            smooth = mu + adjustment * (1.0 - mu * mu)
            smooth_dot = first * mu_dot
            smooth_grad = first * mu_grad
            smooth_dot_grad = (
                first * mu_dot_grad
                - 2.0 * adjustment * mu_dot * mu_grad
            )
            for _ in tl.static_range(3):
                first = 1.5 * (1.0 - smooth * smooth)
                second = -3.0 * smooth
                old_dot = smooth_dot
                old_grad = smooth_grad
                smooth_dot_grad = (
                    first * smooth_dot_grad + second * old_grad * old_dot
                )
                smooth_grad = first * old_grad
                smooth_dot = first * old_dot
                smooth = 0.5 * smooth * (3.0 - smooth * smooth)

            factor = tl.where(pair_active, 0.5 * (1.0 - smooth), 1.0)
            factor_dot = tl.where(pair_active, -0.5 * smooth_dot, 0.0)
            factor_grad = tl.where(pair_active, -0.5 * smooth_grad, 0.0)
            factor_dot_grad = tl.where(
                pair_active, -0.5 * smooth_dot_grad, 0.0
            )
            unclamped = pair_active & (factor > tiny)
            safe_factor = tl.maximum(factor, tiny)
            # The clamped branch is constant. Use a unit denominator there so
            # predicated FP32 arithmetic cannot evaluate 0*1e30 or inf-inf
            # before the final select.
            derivative_factor = tl.where(unclamped, factor, 1.0)
            inverse_factor = 1.0 / derivative_factor
            log_cell += tl.where(pair_active, tl.log(safe_factor), 0.0)
            local_log_dot = tl.where(unclamped, factor_dot * inverse_factor, 0.0)
            local_log_grad = tl.where(
                unclamped, factor_grad * inverse_factor, 0.0
            )
            log_dot += local_log_dot
            log_grad += local_log_grad
            log_dot_grad += tl.where(
                unclamped,
                factor_dot_grad * inverse_factor
                - local_log_grad * local_log_dot,
                0.0,
            )

        masked_log_cell = tl.where(valid, log_cell, -1.0e30)
        maximum = tl.max(masked_log_cell, axis=0)
        cell = tl.where(valid, tl.exp(masked_log_cell - maximum), 0.0)
        total = tl.sum(cell, axis=0)
        normalized = cell / total
        value = tl.sum(tl.where(lane == 0, normalized, 0.0), axis=0)
        mean_dot = tl.sum(normalized * log_dot, axis=0)
        mean_grad = tl.sum(normalized * log_grad, axis=0)
        owner_dot = tl.sum(tl.where(lane == 0, log_dot, 0.0), axis=0)
        owner_grad = tl.sum(tl.where(lane == 0, log_grad, 0.0), axis=0)
        owner_dot_grad = tl.sum(
            tl.where(lane == 0, log_dot_grad, 0.0), axis=0
        )
        grad_value = value * (owner_grad - mean_grad)
        mean_dot_grad = tl.sum(
            normalized
            * ((log_grad - mean_grad) * log_dot + log_dot_grad),
            axis=0,
        )
        dot_residual = owner_dot - mean_dot
        grad_dot = grad_value * dot_residual + value * (
            owner_dot_grad - mean_dot_grad
        )
        vb = tl.load(value_bar + point, mask=point_active, other=0.0)
        db = tl.load(tangent_bar + point, mask=point_active, other=0.0)
        tl.store(
            point_bar + point * 3 + DIM,
            vb * grad_value + db * grad_dot,
            mask=point_active,
        )
        tl.store(
            point_direction_bar + point * 3 + DIM,
            db * grad_value,
            mask=point_active,
        )

    @triton.jit
    def _radius_becke_nuclear_force_kernel(
        points,
        centers,
        parents,
        candidates,
        candidate_valid,
        a_matrix,
        raw_weights,
        density,
        hartree,
        charges,
        output,
        buffered_output,
        point_count,
        atom_count,
        WIDTH: tl.constexpr,
        ACTIVE_WIDTH: tl.constexpr,
        ATOM_WIDTH: tl.constexpr,
        BUFFERED: tl.constexpr,
        FP32_CELL: tl.constexpr,
        FP32_DERIVATIVE: tl.constexpr,
    ):
        """Contract one moving-grid Becke/nuclear point directly to forces."""

        point = tl.program_id(0)
        lane = tl.arange(0, WIDTH)
        point_active = point < point_count
        parent = tl.load(parents + point, mask=point_active, other=0)
        px64 = tl.load(points + point * 3, mask=point_active, other=0.0)
        py64 = tl.load(points + point * 3 + 1, mask=point_active, other=0.0)
        pz64 = tl.load(points + point * 3 + 2, mask=point_active, other=0.0)
        px, py, pz = px64, py64, pz64
        if FP32_CELL:
            px = px.to(tl.float32)
            py = py.to(tl.float32)
            pz = pz.to(tl.float32)

        candidate = tl.load(
            candidates + point * WIDTH + lane, mask=point_active, other=0
        )
        valid = tl.load(
            candidate_valid + point * WIDTH + lane,
            mask=point_active,
            other=0,
        ).to(tl.int1)
        cx64 = tl.load(centers + candidate * 3, mask=valid, other=0.0)
        cy64 = tl.load(centers + candidate * 3 + 1, mask=valid, other=0.0)
        cz64 = tl.load(centers + candidate * 3 + 2, mask=valid, other=0.0)
        cx, cy, cz = cx64, cy64, cz64
        if FP32_CELL:
            cx = cx.to(tl.float32)
            cy = cy.to(tl.float32)
            cz = cz.to(tl.float32)
        rx, ry, rz = px - cx, py - cy, pz - cz
        radius = tl.sqrt(rx * rx + ry * ry + rz * rz)

        # Seed loop-carried accumulators from the selected cell precision.
        zero64 = radius * 0.0
        cell = tl.where(valid, zero64 + 1.0, zero64)
        # ``WIDTH`` is the power-of-two vector storage width required by
        # Triton.  The admitted candidate list is generally shorter (aspirin:
        # 21 atoms stored in 32 lanes).  Iterating only ACTIVE_WIDTH retains
        # the exact masks and arithmetic while avoiding padded pair work in
        # both O(width**2) traversals.
        for j in tl.static_range(0, ACTIVE_WIDTH):
            valid_j = tl.load(
                candidate_valid + point * WIDTH + j,
                mask=point_active,
                other=0,
            ).to(tl.int1)
            candidate_j = tl.load(
                candidates + point * WIDTH + j,
                mask=point_active,
                other=0,
            )
            jx = tl.load(centers + candidate_j * 3, mask=valid_j, other=0.0)
            jy = tl.load(centers + candidate_j * 3 + 1, mask=valid_j, other=0.0)
            jz = tl.load(centers + candidate_j * 3 + 2, mask=valid_j, other=0.0)
            if FP32_CELL:
                jx = jx.to(tl.float32)
                jy = jy.to(tl.float32)
                jz = jz.to(tl.float32)
            rjx, rjy, rjz = px - jx, py - jy, pz - jz
            radius_j = tl.sqrt(rjx * rjx + rjy * rjy + rjz * rjz)
            dx, dy, dz = cx - jx, cy - jy, cz - jz
            pair_radius = tl.maximum(tl.sqrt(dx * dx + dy * dy + dz * dz), 1.0e-30)
            mu = (radius - radius_j) / pair_radius
            adjustment = tl.load(
                a_matrix + candidate * atom_count + candidate_j,
                mask=valid & valid_j,
                other=0.0,
            )
            if FP32_CELL:
                adjustment = adjustment.to(tl.float32)
            smooth = mu + adjustment * (1.0 - mu * mu)
            for _ in tl.static_range(3):
                smooth = 0.5 * smooth * (3.0 - smooth * smooth)
            pair_active = valid & valid_j & (lane != j)
            cell *= tl.where(pair_active, 0.5 * (1.0 - smooth), 1.0)

        if FP32_CELL:
            cell_sum = tl.maximum(tl.sum(cell, axis=0), 1.0e-30)
        else:
            cell_sum = tl.maximum(tl.sum(cell, axis=0), 1.0e-300)
        normalized = cell / cell_sum
        owner_weight = tl.sum(tl.where(lane == 0, normalized, 0.0), axis=0)

        # Re-materialize the point/candidate geometry at the precision chosen
        # for the derivative traversal.  This lets the partition-product and
        # its derivative be qualified independently instead of forcing the
        # less accurate all-FP32 path.
        px, py, pz = px64, py64, pz64
        cx, cy, cz = cx64, cy64, cz64
        if FP32_DERIVATIVE:
            px = px.to(tl.float32)
            py = py.to(tl.float32)
            pz = pz.to(tl.float32)
            cx = cx.to(tl.float32)
            cy = cy.to(tl.float32)
            cz = cz.to(tl.float32)
        rx, ry, rz = px - cx, py - cy, pz - cz
        radius = tl.sqrt(rx * rx + ry * ry + rz * rz)
        safe_radius = tl.maximum(radius, 1.0e-30)
        ux, uy, uz = rx / safe_radius, ry / safe_radius, rz / safe_radius

        # Bare nuclear potential and its explicit point/center derivative.
        # The Becke candidate width and the global bare-nuclear width are
        # independent.  A component-local partition can have 21 candidates
        # while the exact bare field still contains 42, 84, ... nuclei.
        # Reusing ``lane`` here silently truncated the latter to WIDTH.
        if BUFFERED:
            atom_lane = candidate
            atom_active = valid
            ax, ay, az = cx64, cy64, cz64
        else:
            atom_lane = tl.arange(0, ATOM_WIDTH)
            atom_active = atom_lane < atom_count
            ax = tl.load(centers + atom_lane * 3, mask=atom_active, other=0.0)
            ay = tl.load(centers + atom_lane * 3 + 1, mask=atom_active, other=0.0)
            az = tl.load(centers + atom_lane * 3 + 2, mask=atom_active, other=0.0)
        arx, ary, arz = px64 - ax, py64 - ay, pz64 - az
        atom_radius = tl.maximum(
            tl.sqrt(arx * arx + ary * ary + arz * arz), 1.0e-30
        )
        charge = tl.load(charges + atom_lane, mask=atom_active, other=0.0)
        bare = -tl.sum(tl.where(atom_active, charge / atom_radius, 0.0), axis=0)
        raw = tl.load(raw_weights + point, mask=point_active, other=0.0)
        rho = tl.load(density + point, mask=point_active, other=0.0)
        vh = tl.load(hartree + point, mask=point_active, other=0.0)
        scalar = raw * rho * (vh + bare)

        derivative_zero = radius * 0.0
        scalar_zero64 = tl.sum(derivative_zero, axis=0)
        point_gx = scalar_zero64
        point_gy = scalar_zero64
        point_gz = scalar_zero64
        center_gx = derivative_zero
        center_gy = derivative_zero
        center_gz = derivative_zero
        for j in tl.static_range(0, ACTIVE_WIDTH):
            valid_j = tl.load(
                candidate_valid + point * WIDTH + j,
                mask=point_active,
                other=0,
            ).to(tl.int1)
            candidate_j = tl.load(
                candidates + point * WIDTH + j,
                mask=point_active,
                other=0,
            )
            jx = tl.load(centers + candidate_j * 3, mask=valid_j, other=0.0)
            jy = tl.load(centers + candidate_j * 3 + 1, mask=valid_j, other=0.0)
            jz = tl.load(centers + candidate_j * 3 + 2, mask=valid_j, other=0.0)
            if FP32_DERIVATIVE:
                jx = jx.to(tl.float32)
                jy = jy.to(tl.float32)
                jz = jz.to(tl.float32)
            rjx, rjy, rjz = px - jx, py - jy, pz - jz
            radius_j = tl.maximum(tl.sqrt(rjx * rjx + rjy * rjy + rjz * rjz), 1.0e-30)
            ujx, ujy, ujz = rjx / radius_j, rjy / radius_j, rjz / radius_j
            dx, dy, dz = cx - jx, cy - jy, cz - jz
            pair_radius = tl.maximum(tl.sqrt(dx * dx + dy * dy + dz * dz), 1.0e-30)
            ex, ey, ez = dx / pair_radius, dy / pair_radius, dz / pair_radius
            mu = (radius - radius_j) / pair_radius
            adjustment = tl.load(
                a_matrix + candidate * atom_count + candidate_j,
                mask=valid & valid_j,
                other=0.0,
            )
            if FP32_DERIVATIVE:
                adjustment = adjustment.to(tl.float32)
            smooth = mu + adjustment * (1.0 - mu * mu)
            ds = 1.0 - 2.0 * adjustment * mu
            for _ in tl.static_range(3):
                ds *= 1.5 * (1.0 - smooth * smooth)
                smooth = 0.5 * smooth * (3.0 - smooth * smooth)
            if FP32_DERIVATIVE:
                factor_i = tl.maximum(0.5 * (1.0 - smooth), 1.0e-30)
                factor_j = tl.maximum(0.5 * (1.0 + smooth), 1.0e-30)
            else:
                factor_i = tl.maximum(0.5 * (1.0 - smooth), 1.0e-300)
                factor_j = tl.maximum(0.5 * (1.0 + smooth), 1.0e-300)
            normalized_j = tl.sum(
                tl.where(lane == j, normalized, 0.0), axis=0
            )
            quotient = owner_weight * (
                (tl.where(lane == 0, 1.0, 0.0) - normalized)
                * (-0.5 / factor_i)
                + (tl.where(j == 0, 1.0, 0.0) - normalized_j)
                * (0.5 / factor_j)
            )
            pair_active = valid & valid_j & (lane < j)
            if FP32_DERIVATIVE:
                common = tl.where(
                    pair_active,
                    scalar.to(tl.float32) * quotient * ds / pair_radius,
                    0.0,
                )
            else:
                common = tl.where(
                    pair_active, scalar * quotient * ds / pair_radius, 0.0
                )
            pgx = common * (ux - ujx)
            pgy = common * (uy - ujy)
            pgz = common * (uz - ujz)
            cix = common * (-ux - mu * ex)
            ciy = common * (-uy - mu * ey)
            ciz = common * (-uz - mu * ez)
            cjx = common * (ujx + mu * ex)
            cjy = common * (ujy + mu * ey)
            cjz = common * (ujz + mu * ez)
            # Accumulate the O(WIDTH**2) pair derivatives in registers.  The
            # old implementation issued six global FP64 atomics per local
            # pair, which dominated aspirin despite inexpensive arithmetic.
            # Each candidate appears exactly once, so one atomic per
            # candidate/component is sufficient after the pair loop.
            center_gx += tl.where(pair_active, -cix, 0.0)
            center_gy += tl.where(pair_active, -ciy, 0.0)
            center_gz += tl.where(pair_active, -ciz, 0.0)
            center_gx += tl.where(
                lane == j, tl.sum(tl.where(pair_active, -cjx, 0.0), axis=0), 0.0
            )
            center_gy += tl.where(
                lane == j, tl.sum(tl.where(pair_active, -cjy, 0.0), axis=0), 0.0
            )
            center_gz += tl.where(
                lane == j, tl.sum(tl.where(pair_active, -cjz, 0.0), axis=0), 0.0
            )
            point_gx += tl.sum(pgx, axis=0)
            point_gy += tl.sum(pgy, axis=0)
            point_gz += tl.sum(pgz, axis=0)

        bare_scale = raw * owner_weight * rho
        inverse_cube = 1.0 / (atom_radius * atom_radius * atom_radius)
        bgx = tl.where(atom_active, bare_scale * charge * arx * inverse_cube, 0.0)
        bgy = tl.where(atom_active, bare_scale * charge * ary * inverse_cube, 0.0)
        bgz = tl.where(atom_active, bare_scale * charge * arz * inverse_cube, 0.0)
        if BUFFERED:
            # Candidate zero is the parent.  With a complete candidate set,
            # every nuclear center occurs exactly once in this lane vector,
            # so both the Becke-center and bare-center terms can be stored
            # without atomics.  A second tiled kernel performs the reduction.
            parent_x = tl.where(
                lane == 0, -point_gx - tl.sum(bgx, axis=0), 0.0
            )
            parent_y = tl.where(
                lane == 0, -point_gy - tl.sum(bgy, axis=0), 0.0
            )
            parent_z = tl.where(
                lane == 0, -point_gz - tl.sum(bgz, axis=0), 0.0
            )
            base = (point * WIDTH + lane) * 3
            tl.store(
                buffered_output + base,
                center_gx + bgx + parent_x,
                mask=point_active & valid,
            )
            tl.store(
                buffered_output + base + 1,
                center_gy + bgy + parent_y,
                mask=point_active & valid,
            )
            tl.store(
                buffered_output + base + 2,
                center_gz + bgz + parent_z,
                mask=point_active & valid,
            )
        else:
            tl.atomic_add(output + candidate * 3, center_gx, mask=valid)
            tl.atomic_add(output + candidate * 3 + 1, center_gy, mask=valid)
            tl.atomic_add(output + candidate * 3 + 2, center_gz, mask=valid)
            tl.atomic_add(output + atom_lane * 3, bgx, mask=atom_active)
            tl.atomic_add(output + atom_lane * 3 + 1, bgy, mask=atom_active)
            tl.atomic_add(output + atom_lane * 3 + 2, bgz, mask=atom_active)
            tl.atomic_add(
                output + parent * 3,
                -point_gx - tl.sum(bgx, axis=0),
                mask=point_active,
            )
            tl.atomic_add(
                output + parent * 3 + 1,
                -point_gy - tl.sum(bgy, axis=0),
                mask=point_active,
            )
            tl.atomic_add(
                output + parent * 3 + 2,
                -point_gz - tl.sum(bgz, axis=0),
                mask=point_active,
            )

    @triton.jit
    def _radius_becke_nuclear_force_reduce_kernel(
        buffered,
        candidates,
        candidate_valid,
        output,
        point_count,
        atom_count,
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Reduce buffered point/candidate forces with one atomic per tile."""

        tile = tl.program_id(0)
        atom = tl.program_id(1)
        component = tl.program_id(2)
        point = tile * BLOCK + tl.arange(0, BLOCK)
        lane = tl.arange(0, WIDTH)
        active_point = point < point_count
        offsets = point[:, None] * WIDTH + lane[None, :]
        valid = active_point[:, None] & tl.load(
            candidate_valid + offsets,
            mask=active_point[:, None],
            other=0,
        ).to(tl.int1)
        candidate = tl.load(
            candidates + offsets,
            mask=valid,
            other=0,
        )
        selected = valid & (candidate == atom)
        value = tl.load(
            buffered + offsets * 3 + component,
            mask=selected,
            other=0.0,
        )
        total = tl.sum(tl.sum(value, axis=1), axis=0)
        tl.atomic_add(output + atom * 3 + component, total, mask=atom < atom_count)

    @triton.jit
    def _accumulate_local_blocks_kernel(
        local,
        ao_indices,
        ao_mask,
        output,
        batch_count: tl.constexpr,
        maximum_ao: tl.constexpr,
        nao: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        total = batch_count * maximum_ao * maximum_ao
        valid = offsets < total
        pair = offsets % (maximum_ao * maximum_ao)
        batch = offsets // (maximum_ao * maximum_ao)
        row_local = pair // maximum_ao
        column_local = pair % maximum_ao
        row_valid = tl.load(
            ao_mask + batch * maximum_ao + row_local,
            mask=valid,
            other=0,
        )
        column_valid = tl.load(
            ao_mask + batch * maximum_ao + column_local,
            mask=valid,
            other=0,
        )
        active = valid & row_valid & column_valid
        row = tl.load(
            ao_indices + batch * maximum_ao + row_local,
            mask=active,
            other=0,
        )
        column = tl.load(
            ao_indices + batch * maximum_ao + column_local,
            mask=active,
            other=0,
        )
        value = tl.load(local + offsets, mask=active, other=0.0)
        tl.atomic_add(output + row * nao + column, value, mask=active)

    @triton.jit
    def _fused_local_potential_kernel(
        values,
        gradients,
        points,
        point_mask,
        ao_indices,
        ao_mask,
        weights,
        scalar_field,
        gradient_field,
        tau_field,
        output,
        batch_count: tl.constexpr,
        point_tile: tl.constexpr,
        maximum_ao: tl.constexpr,
        nao: tl.constexpr,
        HAS_GRADIENT: tl.constexpr,
        HAS_TAU: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Contract and scatter a local potential without a ``B*W*W`` tensor."""

        tiles_m = tl.cdiv(maximum_ao, BLOCK_M)
        tiles_n = tl.cdiv(maximum_ao, BLOCK_N)
        tile = tl.program_id(0)
        batch = tile // (tiles_m * tiles_n)
        local_tile = tile % (tiles_m * tiles_n)
        tile_m = local_tile // tiles_n
        tile_n = local_tile % tiles_n
        row_local = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
        column_local = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
        point = tl.arange(0, BLOCK_K)

        row_active = (row_local < maximum_ao) & tl.load(
            ao_mask + batch * maximum_ao + row_local,
            mask=(batch < batch_count) & (row_local < maximum_ao),
            other=0,
        ).to(tl.int1)
        column_active = (column_local < maximum_ao) & tl.load(
            ao_mask + batch * maximum_ao + column_local,
            mask=(batch < batch_count) & (column_local < maximum_ao),
            other=0,
        ).to(tl.int1)
        point_active = (point < point_tile) & tl.load(
            point_mask + batch * point_tile + point,
            mask=(batch < batch_count) & (point < point_tile),
            other=0,
        ).to(tl.int1)
        global_point = tl.load(
            points + batch * point_tile + point,
            mask=(batch < batch_count) & point_active,
            other=0,
        )

        value_left = tl.load(
            values
            + (batch * point_tile + point[None, :]) * maximum_ao
            + row_local[:, None],
            mask=(
                (batch < batch_count)
                & point_active[None, :]
                & row_active[:, None]
            ),
            other=0.0,
        )
        value_right = tl.load(
            values
            + (batch * point_tile + point[:, None]) * maximum_ao
            + column_local[None, :],
            mask=(
                (batch < batch_count)
                & point_active[:, None]
                & column_active[None, :]
            ),
            other=0.0,
        )
        point_weight = tl.load(
            weights + global_point,
            mask=(batch < batch_count) & point_active,
            other=0.0,
        )
        weighted_scalar = point_weight * tl.load(
            scalar_field + global_point,
            mask=(batch < batch_count) & point_active,
            other=0.0,
        )
        right = weighted_scalar[:, None] * value_right
        if HAS_GRADIENT:
            for axis in tl.static_range(3):
                derivative_right = tl.load(
                    gradients
                    + ((batch * point_tile + point[:, None]) * 3 + axis)
                    * maximum_ao
                    + column_local[None, :],
                    mask=(
                        (batch < batch_count)
                        & point_active[:, None]
                        & column_active[None, :]
                    ),
                    other=0.0,
                )
                weighted_gradient = point_weight * tl.load(
                    gradient_field + global_point * 3 + axis,
                    mask=(batch < batch_count) & point_active,
                    other=0.0,
                )
                right += 2.0 * weighted_gradient[:, None] * derivative_right

        local = tl.dot(value_left, right, input_precision="ieee")
        if HAS_TAU:
            weighted_tau = 0.5 * point_weight * tl.load(
                tau_field + global_point,
                mask=(batch < batch_count) & point_active,
                other=0.0,
            )
            for axis in tl.static_range(3):
                derivative_left = tl.load(
                    gradients
                    + ((batch * point_tile + point[None, :]) * 3 + axis)
                    * maximum_ao
                    + row_local[:, None],
                    mask=(
                        (batch < batch_count)
                        & point_active[None, :]
                        & row_active[:, None]
                    ),
                    other=0.0,
                )
                derivative_right = tl.load(
                    gradients
                    + ((batch * point_tile + point[:, None]) * 3 + axis)
                    * maximum_ao
                    + column_local[None, :],
                    mask=(
                        (batch < batch_count)
                        & point_active[:, None]
                        & column_active[None, :]
                    ),
                    other=0.0,
                )
                local += tl.dot(
                    derivative_left,
                    weighted_tau[:, None] * derivative_right,
                    input_precision="ieee",
                )

        row = tl.load(
            ao_indices + batch * maximum_ao + row_local,
            mask=(batch < batch_count) & row_active,
            other=0,
        )
        column = tl.load(
            ao_indices + batch * maximum_ao + column_local,
            mask=(batch < batch_count) & column_active,
            other=0,
        )
        active = row_active[:, None] & column_active[None, :]
        tl.atomic_add(
            output + row[:, None] * nao + column[None, :],
            local,
            mask=(batch < batch_count) & active,
        )

    @triton.jit
    def _fused_local_density_first_jet_kernel(
        densities,
        values,
        gradients,
        points,
        point_mask,
        ao_indices,
        ao_mask,
        rho,
        rho_gradient,
        group_count: tl.constexpr,
        batch_count: tl.constexpr,
        point_tile: tl.constexpr,
        maximum_ao: tl.constexpr,
        point_count: tl.constexpr,
        nao: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_A: tl.constexpr,
    ):
        """Gather, contract and scatter a local density first jet.

        The ordinary eager implementation materializes a
        ``[group,batch,AO,AO]`` gather and then launches separate value and
        gradient contractions.  This kernel keeps the gathered density block
        in one Triton program, reuses it for every point in the spatial tile,
        and writes the physical point ordering directly.  Its work therefore
        follows the compact active-set topology rather than introducing a
        global point-by-AO transport tensor.
        """

        batch = tl.program_id(0)
        group = tl.program_id(1)
        point = tl.arange(0, BLOCK_P)
        row_local = tl.arange(0, BLOCK_A)
        column_local = tl.arange(0, BLOCK_A)

        point_active = (point < point_tile) & tl.load(
            point_mask + batch * point_tile + point,
            mask=(batch < batch_count) & (point < point_tile),
            other=0,
        ).to(tl.int1)
        row_active = (row_local < maximum_ao) & tl.load(
            ao_mask + batch * maximum_ao + row_local,
            mask=(batch < batch_count) & (row_local < maximum_ao),
            other=0,
        ).to(tl.int1)
        column_active = (column_local < maximum_ao) & tl.load(
            ao_mask + batch * maximum_ao + column_local,
            mask=(batch < batch_count) & (column_local < maximum_ao),
            other=0,
        ).to(tl.int1)
        global_point = tl.load(
            points + batch * point_tile + point,
            mask=(batch < batch_count) & point_active,
            other=0,
        )
        row = tl.load(
            ao_indices + batch * maximum_ao + row_local,
            mask=(batch < batch_count) & row_active,
            other=0,
        )
        column = tl.load(
            ao_indices + batch * maximum_ao + column_local,
            mask=(batch < batch_count) & column_active,
            other=0,
        )

        value = tl.load(
            values
            + (batch * point_tile + point[:, None]) * maximum_ao
            + row_local[None, :],
            mask=(
                (batch < batch_count)
                & point_active[:, None]
                & row_active[None, :]
            ),
            other=0.0,
        ).to(tl.float32)
        local_density = tl.load(
            densities
            + group * nao * nao
            + row[:, None] * nao
            + column[None, :],
            mask=(
                (group < group_count)
                & row_active[:, None]
                & column_active[None, :]
            ),
            other=0.0,
        ).to(tl.float32)
        projected = tl.dot(value, local_density, input_precision="ieee")
        density_value = tl.sum(projected * value, axis=1)
        tl.store(
            rho + group * point_count + global_point,
            density_value,
            mask=(group < group_count) & point_active,
        )
        for axis in tl.static_range(3):
            derivative = tl.load(
                gradients
                + ((batch * point_tile + point[:, None]) * 3 + axis)
                * maximum_ao
                + row_local[None, :],
                mask=(
                    (batch < batch_count)
                    & point_active[:, None]
                    & row_active[None, :]
                ),
                other=0.0,
            ).to(tl.float32)
            derivative_value = 2.0 * tl.sum(projected * derivative, axis=1)
            tl.store(
                rho_gradient
                + (group * point_count + global_point) * 3
                + axis,
                derivative_value,
                mask=(group < group_count) & point_active,
            )

    @triton.jit
    def _scatter_pair_entries_kernel(
        values,
        rows,
        columns,
        output,
        count,
        nao: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        active = offsets < count
        value = tl.load(values + offsets, mask=active)
        row = tl.load(rows + offsets, mask=active)
        column = tl.load(columns + offsets, mask=active)
        tl.store(output + row * nao + column, value, mask=active)

    @triton.jit
    def _relative_field_force_kernel(
        cotangent,
        gradients,
        function_atom,
        point_atom,
        output,
        total_entries,
        functions: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        active = offsets < total_entries
        component = offsets % 3
        pair = offsets // 3
        function = pair % functions
        point = pair // functions
        coefficient = tl.load(
            cotangent + point * functions + function,
            mask=active,
            other=0.0,
        )
        gradient = tl.load(
            gradients + (point * 3 + component) * functions + function,
            mask=active,
            other=0.0,
        )
        owner = tl.load(function_atom + function, mask=active, other=0)
        parent = tl.load(point_atom + point, mask=active, other=0)
        value = coefficient * gradient
        tl.atomic_add(output + owner * 3 + component, value, mask=active)
        tl.atomic_add(output + parent * 3 + component, -value, mask=active)

    @triton.jit
    def _relative_field_force_padded_kernel(
        cotangent,
        gradients,
        function_atom,
        point_atom,
        point_mask,
        function_mask,
        output,
        total_entries,
        points: tl.constexpr,
        functions: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Relative-coordinate force for a batch of padded local fields."""

        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        active = offsets < total_entries
        component = offsets % 3
        entry = offsets // 3
        function = entry % functions
        point = (entry // functions) % points
        batch = entry // (functions * points)
        active = active & tl.load(
            point_mask + batch * points + point, mask=active, other=0
        )
        active = active & tl.load(
            function_mask + batch * functions + function,
            mask=active,
            other=0,
        )
        coefficient = tl.load(cotangent + entry, mask=active, other=0.0)
        gradient_offset = (
            (batch * points + point) * 3 * functions
            + component * functions
            + function
        )
        gradient = tl.load(
            gradients + gradient_offset,
            mask=active,
            other=0.0,
        )
        owner = tl.load(
            function_atom + batch * functions + function,
            mask=active,
            other=0,
        )
        parent = tl.load(
            point_atom + batch * points + point,
            mask=active,
            other=0,
        )
        value = coefficient * gradient
        tl.atomic_add(output + owner * 3 + component, value, mask=active)
        tl.atomic_add(output + parent * 3 + component, -value, mask=active)

    @triton.jit
    def _field_source_point_vjp_padded_kernel(
        cotangent,
        gradients,
        function_atom,
        point_mask,
        function_mask,
        source_output,
        point_output,
        total_entries,
        points: tl.constexpr,
        functions: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Padded scalar-field VJP with free grid-point coordinates.

        The basis-center force and point-coordinate *energy gradient* have the
        same sign for a field ``phi(r-R)``: ``F_R = dE/dr``.  Returning the
        point energy gradient (rather than a point force) matches
        :func:`field_source_point_vjp_cuda` and is the minimal cotangent needed
        by a learned-grid controller.
        """

        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        active = offsets < total_entries
        component = offsets % 3
        entry = offsets // 3
        function = entry % functions
        point = (entry // functions) % points
        batch = entry // (functions * points)
        active = active & tl.load(
            point_mask + batch * points + point, mask=active, other=0
        )
        active = active & tl.load(
            function_mask + batch * functions + function,
            mask=active,
            other=0,
        )
        coefficient = tl.load(cotangent + entry, mask=active, other=0.0)
        gradient_offset = (
            (batch * points + point) * 3 * functions
            + component * functions
            + function
        )
        gradient = tl.load(
            gradients + gradient_offset, mask=active, other=0.0
        )
        owner = tl.load(
            function_atom + batch * functions + function,
            mask=active,
            other=0,
        )
        value = coefficient * gradient
        tl.atomic_add(
            source_output + owner * 3 + component, value, mask=active
        )
        point_offset = (batch * points + point) * 3 + component
        tl.atomic_add(point_output + point_offset, value, mask=active)

    @triton.jit
    def _relative_field_force_scratch_kernel(
        cotangent,
        gradients,
        function_atom,
        point_atom,
        scratch,
        pairs,
        functions: tl.constexpr,
        tiles: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        tile = tl.program_id(0)
        atom_component = tl.program_id(1)
        atom = atom_component // 3
        component = atom_component % 3
        pair = tile * BLOCK + tl.arange(0, BLOCK)
        active = pair < pairs
        function = pair % functions
        point = pair // functions
        coefficient = tl.load(cotangent + pair, mask=active, other=0.0)
        gradient = tl.load(
            gradients + (point * 3 + component) * functions + function,
            mask=active,
            other=0.0,
        )
        owner = tl.load(function_atom + function, mask=active, other=-1)
        parent = tl.load(point_atom + point, mask=active, other=-1)
        signed = tl.where(owner == atom, 1.0, 0.0) - tl.where(
            parent == atom, 1.0, 0.0
        )
        contribution = coefficient * gradient * signed
        reduced = tl.sum(contribution, axis=0)
        tl.store(scratch + atom_component * tiles + tile, reduced)

    @triton.jit
    def _relative_value_gradient_force_scratch_kernel(
        value_cotangent,
        gradient_cotangent,
        gradients,
        hessians,
        function_atom,
        point_atom,
        scratch,
        pairs,
        functions: tl.constexpr,
        tiles: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        tile = tl.program_id(0)
        atom_component = tl.program_id(1)
        atom = atom_component // 3
        component = atom_component % 3
        pair = tile * BLOCK + tl.arange(0, BLOCK)
        active = pair < pairs
        function = pair % functions
        point = pair // functions
        response = tl.load(
            value_cotangent + pair, mask=active, other=0.0
        ) * tl.load(
            gradients + (point * 3 + component) * functions + function,
            mask=active,
            other=0.0,
        )
        for derivative in tl.static_range(3):
            response += tl.load(
                gradient_cotangent
                + (point * 3 + derivative) * functions
                + function,
                mask=active,
                other=0.0,
            ) * tl.load(
                hessians
                + ((point * 3 + derivative) * 3 + component) * functions
                + function,
                mask=active,
                other=0.0,
            )
        owner = tl.load(function_atom + function, mask=active, other=-1)
        parent = tl.load(point_atom + point, mask=active, other=-1)
        signed = tl.where(owner == atom, 1.0, 0.0) - tl.where(
            parent == atom, 1.0, 0.0
        )
        tl.store(
            scratch + atom_component * tiles + tile,
            tl.sum(response * signed, axis=0),
        )

    @triton.jit
    def _value_gradient_point_response_kernel(
        value_cotangent,
        gradient_cotangent,
        gradients,
        hessians,
        point_response,
        points,
        functions: tl.constexpr,
        FUNCTION_BLOCK: tl.constexpr,
    ):
        point_component = tl.program_id(0)
        point = point_component // 3
        component = point_component % 3
        function = tl.arange(0, FUNCTION_BLOCK)
        active = (point < points) & (function < functions)
        response = tl.load(
            value_cotangent + point * functions + function,
            mask=active,
            other=0.0,
        ) * tl.load(
            gradients + (point * 3 + component) * functions + function,
            mask=active,
            other=0.0,
        )
        for derivative in tl.static_range(3):
            response += tl.load(
                gradient_cotangent
                + (point * 3 + derivative) * functions
                + function,
                mask=active,
                other=0.0,
            ) * tl.load(
                hessians
                + ((point * 3 + derivative) * 3 + component) * functions
                + function,
                mask=active,
                other=0.0,
            )
        tl.store(
            point_response + point * 3 + component,
            tl.sum(response, axis=0),
            mask=point < points,
        )

    @triton.jit
    def _field_point_response_kernel(
        cotangent,
        gradients,
        point_response,
        points,
        functions: tl.constexpr,
        FUNCTION_BLOCK: tl.constexpr,
    ):
        point_component = tl.program_id(0)
        point = point_component // 3
        component = point_component % 3
        function = tl.arange(0, FUNCTION_BLOCK)
        active = (point < points) & (function < functions)
        response = tl.load(
            cotangent + point * functions + function,
            mask=active,
            other=0.0,
        ) * tl.load(
            gradients + (point * 3 + component) * functions + function,
            mask=active,
            other=0.0,
        )
        tl.store(
            point_response + point * 3 + component,
            tl.sum(response, axis=0),
            mask=point < points,
        )

    @triton.jit
    def _primary_gaussian_value_gradient_vjp_kernel(
        points,
        centers,
        value_cotangent,
        gradient_cotangent,
        atoms,
        ao_starts,
        exponents,
        coefficients,
        cutoffs,
        widths,
        powers,
        transform,
        source_scratch,
        point_response,
        pair_centers,
        point_count,
        point_batch,
        point_row,
        ao_to_local,
        grid_points,
        grid_point_mask,
        tiles: tl.constexpr,
        primitive_channels: tl.constexpr,
        radial_channels: tl.constexpr,
        cartesian_channels: tl.constexpr,
        spherical_channels: tl.constexpr,
        nao: tl.constexpr,
        padded_points: tl.constexpr,
        padded_functions: tl.constexpr,
        PADDED_COTANGENT: tl.constexpr,
        SPARSE_PADDED: tl.constexpr,
        SPARSE_IMAGE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        if SPARSE_PADDED:
            pair = tl.program_id(0)
            component = tl.program_id(1)
            local_batch = tl.load(point_batch + pair)
            shell = tl.load(point_row + pair)
            local_ao_start = tl.load(ao_to_local + pair)
            local_row = tl.arange(0, BLOCK)
            active = tl.load(
                grid_point_mask + local_batch * padded_points + local_row,
                mask=local_row < padded_points,
                other=0,
            ).to(tl.int1)
            point = tl.load(
                grid_points + local_batch * padded_points + local_row,
                mask=active,
                other=0,
            )
        else:
            tile = tl.program_id(0)
            shell_component = tl.program_id(1)
            shell = shell_component // 3
            component = shell_component % 3
            pair = 0
            point = tile * BLOCK + tl.arange(0, BLOCK)
            active = point < point_count
        atom = tl.load(atoms + shell)
        ao_start = tl.load(ao_starts + shell)
        center_offset = tl.where(SPARSE_IMAGE, pair * 3, atom * 3)
        center_source = pair_centers if SPARSE_IMAGE else centers
        dx = tl.load(points + point * 3, mask=active, other=0.0) - tl.load(
            center_source + center_offset
        )
        dy = tl.load(points + point * 3 + 1, mask=active, other=0.0) - tl.load(
            center_source + center_offset + 1
        )
        dz = tl.load(points + point * 3 + 2, mask=active, other=0.0) - tl.load(
            center_source + center_offset + 2
        )
        radius2 = dx * dx + dy * dy + dz * dz
        radius = tl.sqrt(radius2)
        safe_radius = tl.maximum(radius, 1.0e-30)
        unit = tl.where(component == 0, dx, tl.where(component == 1, dy, dz)) / safe_radius
        cutoff = tl.load(cutoffs + shell)
        width = tl.load(widths + shell)
        start = cutoff - width
        coordinate = tl.minimum(tl.maximum((radius - start) / width, 0.0), 1.0)
        coordinate2 = coordinate * coordinate
        coordinate3 = coordinate2 * coordinate
        coordinate4 = coordinate2 * coordinate2
        coordinate5 = coordinate4 * coordinate
        smooth = 6.0 * coordinate5 - 15.0 * coordinate4 + 10.0 * coordinate3
        envelope = tl.where(radius <= start, 1.0, 1.0 - smooth)
        envelope = tl.where(radius >= cutoff, 0.0, envelope)
        interior = (radius > start) & (radius < cutoff)
        envelope_first = tl.where(
            interior,
            -(30.0 * coordinate4 - 60.0 * coordinate3 + 30.0 * coordinate2) / width,
            0.0,
        )
        envelope_second = tl.where(
            interior,
            -(120.0 * coordinate3 - 180.0 * coordinate2 + 60.0 * coordinate) / (width * width),
            0.0,
        )
        response = tl.zeros((BLOCK,), dtype=tl.float64)
        for radial in tl.static_range(radial_channels):
            raw = tl.zeros((BLOCK,), dtype=tl.float64)
            raw_first = tl.zeros((BLOCK,), dtype=tl.float64)
            raw_second = tl.zeros((BLOCK,), dtype=tl.float64)
            for primitive in tl.static_range(primitive_channels):
                exponent = tl.load(exponents + shell * primitive_channels + primitive)
                coefficient = tl.load(
                    coefficients
                    + (shell * primitive_channels + primitive) * radial_channels
                    + radial
                )
                weighted = coefficient * tl.exp(-exponent * radius2)
                raw += weighted
                raw_first += -2.0 * exponent * radius * weighted
                raw_second += (4.0 * exponent * exponent * radius2 - 2.0 * exponent) * weighted
            radial_value = raw * envelope
            radial_first = raw_first * envelope + raw * envelope_first
            radial_second = (
                raw_second * envelope
                + 2.0 * raw_first * envelope_first
                + raw * envelope_second
            )
            first_over_radius = tl.where(
                radius > 1.0e-12, radial_first / safe_radius, radial_second
            )
            radial_hessian_parallel = radial_second - first_over_radius
            for spherical in tl.static_range(spherical_channels):
                polynomial = tl.zeros((BLOCK,), dtype=tl.float64)
                polynomial_first = tl.zeros((BLOCK,), dtype=tl.float64)
                for cartesian in tl.static_range(cartesian_channels):
                    px = tl.load(powers + cartesian * 3)
                    py = tl.load(powers + cartesian * 3 + 1)
                    pz = tl.load(powers + cartesian * 3 + 2)
                    matrix = tl.load(transform + cartesian * spherical_channels + spherical)
                    monomial = _small_integer_power(dx, px) * _small_integer_power(dy, py) * _small_integer_power(dz, pz)
                    polynomial += matrix * monomial
                    exponent_i = tl.where(component == 0, px, tl.where(component == 1, py, pz))
                    base_i = (
                        _small_integer_power(dx, tl.maximum(px - (component == 0), 0))
                        * _small_integer_power(dy, tl.maximum(py - (component == 1), 0))
                        * _small_integer_power(dz, tl.maximum(pz - (component == 2), 0))
                    )
                    polynomial_first += matrix * exponent_i * base_i
                ao = ao_start + radial * spherical_channels + spherical
                gradient_value = radial_first * unit * polynomial + radial_value * polynomial_first
                if SPARSE_PADDED:
                    local_ao = (
                        local_ao_start
                        + radial * spherical_channels
                        + spherical
                    )
                    cotangent_active = active
                    value_offset = (
                        (local_batch * padded_points + local_row)
                        * padded_functions
                        + local_ao
                    )
                elif PADDED_COTANGENT:
                    local_batch = tl.load(
                        point_batch + point, mask=active, other=0
                    )
                    local_row = tl.load(
                        point_row + point, mask=active, other=0
                    )
                    local_ao = tl.load(
                        ao_to_local + local_batch * nao + ao,
                        mask=active,
                        other=-1,
                    )
                    cotangent_active = active & (local_ao >= 0)
                    value_offset = (
                        (local_batch * padded_points + local_row)
                        * padded_functions
                        + local_ao
                    )
                else:
                    cotangent_active = active
                    value_offset = point * nao + ao
                local_response = tl.load(
                    value_cotangent + value_offset,
                    mask=cotangent_active,
                    other=0.0,
                ) * gradient_value
                for derivative in tl.static_range(3):
                    unit_j = tl.where(derivative == 0, dx, tl.where(derivative == 1, dy, dz)) / safe_radius
                    polynomial_j = tl.zeros((BLOCK,), dtype=tl.float64)
                    polynomial_ij = tl.zeros((BLOCK,), dtype=tl.float64)
                    for cartesian in tl.static_range(cartesian_channels):
                        px = tl.load(powers + cartesian * 3)
                        py = tl.load(powers + cartesian * 3 + 1)
                        pz = tl.load(powers + cartesian * 3 + 2)
                        matrix = tl.load(transform + cartesian * spherical_channels + spherical)
                        exponent_i = tl.where(component == 0, px, tl.where(component == 1, py, pz))
                        exponent_j = tl.where(derivative == 0, px, tl.where(derivative == 1, py, pz))
                        polynomial_j += matrix * exponent_j * (
                            _small_integer_power(dx, tl.maximum(px - (derivative == 0), 0))
                            * _small_integer_power(dy, tl.maximum(py - (derivative == 1), 0))
                            * _small_integer_power(dz, tl.maximum(pz - (derivative == 2), 0))
                        )
                        same = component == derivative
                        factor = exponent_i * (exponent_j - same)
                        polynomial_ij += matrix * factor * (
                            _small_integer_power(dx, tl.maximum(px - (component == 0) - (derivative == 0), 0))
                            * _small_integer_power(dy, tl.maximum(py - (component == 1) - (derivative == 1), 0))
                            * _small_integer_power(dz, tl.maximum(pz - (component == 2) - (derivative == 2), 0))
                        )
                    radial_hessian = radial_hessian_parallel * unit * unit_j + first_over_radius * (component == derivative)
                    hessian_value = (
                        radial_hessian * polynomial
                        + radial_first * (unit * polynomial_j + unit_j * polynomial_first)
                        + radial_value * polynomial_ij
                    )
                    if SPARSE_PADDED:
                        gradient_offset = (
                            (local_batch * padded_points + local_row)
                            * 3
                            * padded_functions
                            + derivative * padded_functions
                            + local_ao
                        )
                    elif PADDED_COTANGENT:
                        gradient_offset = (
                            (local_batch * padded_points + local_row)
                            * 3
                            * padded_functions
                            + derivative * padded_functions
                            + local_ao
                        )
                    else:
                        gradient_offset = (
                            (point * 3 + derivative) * nao + ao
                        )
                    local_response += tl.load(
                        gradient_cotangent + gradient_offset,
                        mask=cotangent_active,
                        other=0.0,
                    ) * hessian_value
                response += local_response
        response = tl.where(active & (radius < cutoff), response, 0.0)
        if SPARSE_PADDED:
            tl.store(
                source_scratch + pair * 3 + component,
                tl.sum(response, axis=0),
            )
        else:
            tl.store(
                source_scratch + shell_component * tiles + tile,
                tl.sum(response, axis=0),
            )
        tl.atomic_add(
            point_response + point * 3 + component,
            response,
            mask=active,
        )

    @triton.jit
    def _primary_gaussian_value_gradient_vjp_vector_kernel(
        points,
        value_cotangent,
        gradient_cotangent,
        ao_starts,
        exponents,
        coefficients,
        cutoffs,
        widths,
        powers,
        transform,
        source_scratch,
        point_response,
        pair_centers,
        point_batch,
        point_shell,
        ao_to_local,
        grid_points,
        grid_point_mask,
        primitive_channels: tl.constexpr,
        radial_channels: tl.constexpr,
        cartesian_channels: tl.constexpr,
        spherical_channels: tl.constexpr,
        padded_points: tl.constexpr,
        padded_functions: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Three-component sparse periodic primary-AO VJP.

        The scalar kernel above launches one program for every Cartesian force
        component.  That repeats the Gaussian exponentials, cutoff envelope,
        solid-harmonic value, and most polynomial derivatives three times.
        Persistent periodic inference always has a sparse shell incidence
        plan, so consume one incidence per program and form the complete
        gradient/Hessian contraction together.
        """

        pair = tl.program_id(0)
        local_batch = tl.load(point_batch + pair)
        shell = tl.load(point_shell + pair)
        local_ao_start = tl.load(ao_to_local + pair)
        local_row = tl.arange(0, BLOCK)
        active = tl.load(
            grid_point_mask + local_batch * padded_points + local_row,
            mask=local_row < padded_points,
            other=0,
        ).to(tl.int1)
        point = tl.load(
            grid_points + local_batch * padded_points + local_row,
            mask=active,
            other=0,
        )
        ao_start = tl.load(ao_starts + shell)
        dx = tl.load(points + point * 3, mask=active, other=0.0) - tl.load(
            pair_centers + pair * 3
        )
        dy = tl.load(points + point * 3 + 1, mask=active, other=0.0) - tl.load(
            pair_centers + pair * 3 + 1
        )
        dz = tl.load(points + point * 3 + 2, mask=active, other=0.0) - tl.load(
            pair_centers + pair * 3 + 2
        )
        radius2 = dx * dx + dy * dy + dz * dz
        radius = tl.sqrt(radius2)
        safe_radius = tl.maximum(radius, 1.0e-30)
        ux, uy, uz = dx / safe_radius, dy / safe_radius, dz / safe_radius
        cutoff = tl.load(cutoffs + shell)
        width = tl.load(widths + shell)
        start = cutoff - width
        coordinate = tl.minimum(
            tl.maximum((radius - start) / width, 0.0), 1.0
        )
        coordinate2 = coordinate * coordinate
        coordinate3 = coordinate2 * coordinate
        coordinate4 = coordinate2 * coordinate2
        coordinate5 = coordinate4 * coordinate
        smooth = 6.0 * coordinate5 - 15.0 * coordinate4 + 10.0 * coordinate3
        envelope = tl.where(radius <= start, 1.0, 1.0 - smooth)
        envelope = tl.where(radius >= cutoff, 0.0, envelope)
        interior = (radius > start) & (radius < cutoff)
        envelope_first = tl.where(
            interior,
            -(
                30.0 * coordinate4
                - 60.0 * coordinate3
                + 30.0 * coordinate2
            )
            / width,
            0.0,
        )
        envelope_second = tl.where(
            interior,
            -(
                120.0 * coordinate3
                - 180.0 * coordinate2
                + 60.0 * coordinate
            )
            / (width * width),
            0.0,
        )

        response_x = tl.zeros((BLOCK,), dtype=tl.float64)
        response_y = tl.zeros((BLOCK,), dtype=tl.float64)
        response_z = tl.zeros((BLOCK,), dtype=tl.float64)
        for radial in tl.static_range(radial_channels):
            raw = tl.zeros((BLOCK,), dtype=tl.float64)
            raw_first = tl.zeros((BLOCK,), dtype=tl.float64)
            raw_second = tl.zeros((BLOCK,), dtype=tl.float64)
            for primitive in tl.static_range(primitive_channels):
                exponent = tl.load(
                    exponents + shell * primitive_channels + primitive
                )
                coefficient = tl.load(
                    coefficients
                    + (shell * primitive_channels + primitive) * radial_channels
                    + radial
                )
                weighted = coefficient * tl.exp(-exponent * radius2)
                raw += weighted
                raw_first += -2.0 * exponent * radius * weighted
                raw_second += (
                    4.0 * exponent * exponent * radius2 - 2.0 * exponent
                ) * weighted
            radial_value = raw * envelope
            radial_first = raw_first * envelope + raw * envelope_first
            radial_second = (
                raw_second * envelope
                + 2.0 * raw_first * envelope_first
                + raw * envelope_second
            )
            first_over_radius = tl.where(
                radius > 1.0e-12, radial_first / safe_radius, radial_second
            )
            radial_parallel = radial_second - first_over_radius

            for spherical in tl.static_range(spherical_channels):
                polynomial = tl.zeros((BLOCK,), dtype=tl.float64)
                polynomial_x = tl.zeros((BLOCK,), dtype=tl.float64)
                polynomial_y = tl.zeros((BLOCK,), dtype=tl.float64)
                polynomial_z = tl.zeros((BLOCK,), dtype=tl.float64)
                polynomial_xx = tl.zeros((BLOCK,), dtype=tl.float64)
                polynomial_xy = tl.zeros((BLOCK,), dtype=tl.float64)
                polynomial_xz = tl.zeros((BLOCK,), dtype=tl.float64)
                polynomial_yy = tl.zeros((BLOCK,), dtype=tl.float64)
                polynomial_yz = tl.zeros((BLOCK,), dtype=tl.float64)
                polynomial_zz = tl.zeros((BLOCK,), dtype=tl.float64)
                for cartesian in tl.static_range(cartesian_channels):
                    px = tl.load(powers + cartesian * 3)
                    py = tl.load(powers + cartesian * 3 + 1)
                    pz = tl.load(powers + cartesian * 3 + 2)
                    matrix = tl.load(
                        transform + cartesian * spherical_channels + spherical
                    )
                    x0 = _small_integer_power(dx, px)
                    y0 = _small_integer_power(dy, py)
                    z0 = _small_integer_power(dz, pz)
                    x1 = _small_integer_power(dx, tl.maximum(px - 1, 0))
                    y1 = _small_integer_power(dy, tl.maximum(py - 1, 0))
                    z1 = _small_integer_power(dz, tl.maximum(pz - 1, 0))
                    x2 = _small_integer_power(dx, tl.maximum(px - 2, 0))
                    y2 = _small_integer_power(dy, tl.maximum(py - 2, 0))
                    z2 = _small_integer_power(dz, tl.maximum(pz - 2, 0))
                    polynomial += matrix * x0 * y0 * z0
                    polynomial_x += matrix * px * x1 * y0 * z0
                    polynomial_y += matrix * py * x0 * y1 * z0
                    polynomial_z += matrix * pz * x0 * y0 * z1
                    polynomial_xx += matrix * px * (px - 1) * x2 * y0 * z0
                    polynomial_xy += matrix * px * py * x1 * y1 * z0
                    polynomial_xz += matrix * px * pz * x1 * y0 * z1
                    polynomial_yy += matrix * py * (py - 1) * x0 * y2 * z0
                    polynomial_yz += matrix * py * pz * x0 * y1 * z1
                    polynomial_zz += matrix * pz * (pz - 1) * x0 * y0 * z2

                local_ao = (
                    local_ao_start + radial * spherical_channels + spherical
                )
                value_offset = (
                    (local_batch * padded_points + local_row)
                    * padded_functions
                    + local_ao
                )
                gradient_offset = (
                    (local_batch * padded_points + local_row)
                    * 3
                    * padded_functions
                    + local_ao
                )
                value_bar = tl.load(
                    value_cotangent + value_offset, mask=active, other=0.0
                )
                gradient_bar_x = tl.load(
                    gradient_cotangent + gradient_offset,
                    mask=active,
                    other=0.0,
                )
                gradient_bar_y = tl.load(
                    gradient_cotangent + gradient_offset + padded_functions,
                    mask=active,
                    other=0.0,
                )
                gradient_bar_z = tl.load(
                    gradient_cotangent
                    + gradient_offset
                    + 2 * padded_functions,
                    mask=active,
                    other=0.0,
                )

                gradient_x = (
                    radial_first * ux * polynomial
                    + radial_value * polynomial_x
                )
                gradient_y = (
                    radial_first * uy * polynomial
                    + radial_value * polynomial_y
                )
                gradient_z = (
                    radial_first * uz * polynomial
                    + radial_value * polynomial_z
                )
                hessian_xx = (
                    (radial_parallel * ux * ux + first_over_radius)
                    * polynomial
                    + 2.0 * radial_first * ux * polynomial_x
                    + radial_value * polynomial_xx
                )
                hessian_xy = (
                    radial_parallel * ux * uy * polynomial
                    + radial_first
                    * (ux * polynomial_y + uy * polynomial_x)
                    + radial_value * polynomial_xy
                )
                hessian_xz = (
                    radial_parallel * ux * uz * polynomial
                    + radial_first
                    * (ux * polynomial_z + uz * polynomial_x)
                    + radial_value * polynomial_xz
                )
                hessian_yy = (
                    (radial_parallel * uy * uy + first_over_radius)
                    * polynomial
                    + 2.0 * radial_first * uy * polynomial_y
                    + radial_value * polynomial_yy
                )
                hessian_yz = (
                    radial_parallel * uy * uz * polynomial
                    + radial_first
                    * (uy * polynomial_z + uz * polynomial_y)
                    + radial_value * polynomial_yz
                )
                hessian_zz = (
                    (radial_parallel * uz * uz + first_over_radius)
                    * polynomial
                    + 2.0 * radial_first * uz * polynomial_z
                    + radial_value * polynomial_zz
                )
                response_x += (
                    value_bar * gradient_x
                    + gradient_bar_x * hessian_xx
                    + gradient_bar_y * hessian_xy
                    + gradient_bar_z * hessian_xz
                )
                response_y += (
                    value_bar * gradient_y
                    + gradient_bar_x * hessian_xy
                    + gradient_bar_y * hessian_yy
                    + gradient_bar_z * hessian_yz
                )
                response_z += (
                    value_bar * gradient_z
                    + gradient_bar_x * hessian_xz
                    + gradient_bar_y * hessian_yz
                    + gradient_bar_z * hessian_zz
                )

        resolved = active & (radius < cutoff)
        response_x = tl.where(resolved, response_x, 0.0)
        response_y = tl.where(resolved, response_y, 0.0)
        response_z = tl.where(resolved, response_z, 0.0)
        tl.store(source_scratch + pair * 3, tl.sum(response_x, axis=0))
        tl.store(source_scratch + pair * 3 + 1, tl.sum(response_y, axis=0))
        tl.store(source_scratch + pair * 3 + 2, tl.sum(response_z, axis=0))
        tl.atomic_add(
            point_response + point * 3, response_x, mask=active
        )
        tl.atomic_add(
            point_response + point * 3 + 1, response_y, mask=active
        )
        tl.atomic_add(
            point_response + point * 3 + 2, response_z, mask=active
        )

    @triton.jit
    def _primary_gaussian_fields_kernel(
        points,
        centers,
        atoms,
        ao_starts,
        exponents,
        coefficients,
        cutoffs,
        widths,
        powers,
        transform,
        values,
        gradients,
        point_count,
        primitive_channels: tl.constexpr,
        radial_channels: tl.constexpr,
        cartesian_channels: tl.constexpr,
        spherical_channels: tl.constexpr,
        nao: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Evaluate one fixed-shape shell group directly into dense fields."""

        tile = tl.program_id(0)
        shell = tl.program_id(1)
        point = tile * BLOCK + tl.arange(0, BLOCK)
        active = point < point_count
        atom = tl.load(atoms + shell)
        ao_start = tl.load(ao_starts + shell)
        dx = tl.load(points + point * 3, mask=active, other=0.0) - tl.load(
            centers + atom * 3
        )
        dy = tl.load(points + point * 3 + 1, mask=active, other=0.0) - tl.load(
            centers + atom * 3 + 1
        )
        dz = tl.load(points + point * 3 + 2, mask=active, other=0.0) - tl.load(
            centers + atom * 3 + 2
        )
        radius2 = dx * dx + dy * dy + dz * dz
        radius = tl.sqrt(radius2)
        safe_radius = tl.maximum(radius, 1.0e-30)
        cutoff = tl.load(cutoffs + shell)
        width = tl.load(widths + shell)
        start = cutoff - width
        coordinate = tl.minimum(tl.maximum((radius - start) / width, 0.0), 1.0)
        coordinate2 = coordinate * coordinate
        coordinate3 = coordinate2 * coordinate
        coordinate4 = coordinate2 * coordinate2
        coordinate5 = coordinate4 * coordinate
        smooth = 6.0 * coordinate5 - 15.0 * coordinate4 + 10.0 * coordinate3
        envelope = tl.where(radius <= start, 1.0, 1.0 - smooth)
        envelope = tl.where(radius >= cutoff, 0.0, envelope)
        interior = (radius > start) & (radius < cutoff)
        envelope_first = tl.where(
            interior,
            -(30.0 * coordinate4 - 60.0 * coordinate3 + 30.0 * coordinate2) / width,
            0.0,
        )
        inside = active & (radius < cutoff)
        for radial in tl.static_range(radial_channels):
            raw = tl.zeros((BLOCK,), dtype=tl.float64)
            raw_first = tl.zeros((BLOCK,), dtype=tl.float64)
            for primitive in tl.static_range(primitive_channels):
                exponent = tl.load(exponents + shell * primitive_channels + primitive)
                coefficient = tl.load(
                    coefficients
                    + (shell * primitive_channels + primitive) * radial_channels
                    + radial
                )
                weighted = coefficient * tl.exp(-exponent * radius2)
                raw += weighted
                raw_first += -2.0 * exponent * radius * weighted
            radial_value = raw * envelope
            radial_first = raw_first * envelope + raw * envelope_first
            for spherical in tl.static_range(spherical_channels):
                polynomial = tl.zeros((BLOCK,), dtype=tl.float64)
                polynomial_x = tl.zeros((BLOCK,), dtype=tl.float64)
                polynomial_y = tl.zeros((BLOCK,), dtype=tl.float64)
                polynomial_z = tl.zeros((BLOCK,), dtype=tl.float64)
                for cartesian in tl.static_range(cartesian_channels):
                    px = tl.load(powers + cartesian * 3)
                    py = tl.load(powers + cartesian * 3 + 1)
                    pz = tl.load(powers + cartesian * 3 + 2)
                    matrix = tl.load(transform + cartesian * spherical_channels + spherical)
                    polynomial += matrix * _small_integer_power(dx, px) * _small_integer_power(dy, py) * _small_integer_power(dz, pz)
                    polynomial_x += matrix * px * _small_integer_power(dx, tl.maximum(px - 1, 0)) * _small_integer_power(dy, py) * _small_integer_power(dz, pz)
                    polynomial_y += matrix * py * _small_integer_power(dx, px) * _small_integer_power(dy, tl.maximum(py - 1, 0)) * _small_integer_power(dz, pz)
                    polynomial_z += matrix * pz * _small_integer_power(dx, px) * _small_integer_power(dy, py) * _small_integer_power(dz, tl.maximum(pz - 1, 0))
                ao = ao_start + radial * spherical_channels + spherical
                value = tl.where(inside, radial_value * polynomial, 0.0)
                common = radial_first * polynomial / safe_radius
                gx = tl.where(inside, common * dx + radial_value * polynomial_x, 0.0)
                gy = tl.where(inside, common * dy + radial_value * polynomial_y, 0.0)
                gz = tl.where(inside, common * dz + radial_value * polynomial_z, 0.0)
                tl.store(values + point * nao + ao, value, mask=active)
                tl.store(gradients + (point * 3) * nao + ao, gx, mask=active)
                tl.store(gradients + (point * 3 + 1) * nao + ao, gy, mask=active)
                tl.store(gradients + (point * 3 + 2) * nao + ao, gz, mask=active)

    @triton.jit
    def _direct_support_collocation_kernel(
        source_values,
        source_gradients,
        coefficients,
        pair_index,
        point_term,
        parent_ao,
        support_ao,
        coefficient_mask,
        value_destination,
        gradient_destination,
        output_values,
        output_gradients,
        point_rows,
        coefficient_rank,
        source_row_stride,
        source_gradient_row_stride,
        parent_width: tl.constexpr,
        support_width: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fuse one shape-compatible direct support-collocation group."""

        linear = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        active = linear < point_rows * support_width
        point = linear // support_width
        support = linear - point * support_width
        pair = tl.load(pair_index + point, mask=active, other=0)
        term = tl.load(point_term + point, mask=active, other=0)
        support_global = tl.load(
            support_ao + term * support_width + support,
            mask=active,
            other=0,
        )
        value = tl.zeros((BLOCK,), dtype=tl.float32)
        gx = tl.zeros((BLOCK,), dtype=tl.float32)
        gy = tl.zeros((BLOCK,), dtype=tl.float32)
        gz = tl.zeros((BLOCK,), dtype=tl.float32)
        for parent in tl.static_range(parent_width):
            parent_global = tl.load(
                parent_ao + term * parent_width + parent,
                mask=active,
                other=0,
            )
            mask = tl.load(
                coefficient_mask
                + (term * parent_width + parent) * support_width
                + support,
                mask=active,
                other=0,
            )
            coefficient = tl.load(
                coefficients
                + parent_global * coefficient_rank
                + support_global,
                mask=active & mask,
                other=0.0,
            )
            source = tl.load(
                source_values + pair * source_row_stride + parent,
                mask=active,
                other=0.0,
            )
            value += source * coefficient
            gradient_base = pair * source_gradient_row_stride + parent
            gx += tl.load(
                source_gradients + gradient_base,
                mask=active,
                other=0.0,
            ) * coefficient
            gy += tl.load(
                source_gradients + gradient_base + parent_width,
                mask=active,
                other=0.0,
            ) * coefficient
            gz += tl.load(
                source_gradients + gradient_base + 2 * parent_width,
                mask=active,
                other=0.0,
            ) * coefficient
        value_target = tl.load(
            value_destination + linear, mask=active, other=0
        )
        tl.atomic_add(output_values + value_target, value, mask=active)
        gradient_base = point * 3 * support_width + support
        gx_target = tl.load(
            gradient_destination + gradient_base, mask=active, other=0
        )
        gy_target = tl.load(
            gradient_destination + gradient_base + support_width,
            mask=active,
            other=0,
        )
        gz_target = tl.load(
            gradient_destination + gradient_base + 2 * support_width,
            mask=active,
            other=0,
        )
        tl.atomic_add(output_gradients + gx_target, gx, mask=active)
        tl.atomic_add(output_gradients + gy_target, gy, mask=active)
        tl.atomic_add(output_gradients + gz_target, gz, mask=active)

    @triton.jit
    def _direct_gaussian_support_collocation_kernel(
        points,
        centers,
        frame_index,
        point_index,
        local_shell_index,
        global_shell_index,
        shell_atoms,
        exponents,
        radial_coefficients,
        cutoffs,
        widths,
        powers,
        transform,
        support_coefficients,
        pair_index,
        point_term,
        parent_ao,
        support_ao,
        coefficient_mask,
        value_destination,
        gradient_destination,
        output_values,
        output_gradients,
        point_rows,
        pair_offset,
        point_stride,
        atom_stride,
        support_rank,
        primitive_channels: tl.constexpr,
        radial_channels: tl.constexpr,
        cartesian_channels: tl.constexpr,
        spherical_channels: tl.constexpr,
        parent_width: tl.constexpr,
        support_width: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_SUPPORT: tl.constexpr,
    ):
        """Evaluate Gaussian shells directly into sparse support fields.

        A program owns a tile of point--shell rows and support functions.
        Parent AO values never reach memory.  Accumulating all parent-shell
        contributions in registers before the final atomic scatter avoids the
        much more expensive former parent-AO-by-support atomic loop.
        """

        row = (
            tl.program_id(0) * BLOCK_ROWS
            + tl.arange(0, BLOCK_ROWS)
        )[:, None]
        support = (
            tl.program_id(1) * BLOCK_SUPPORT
            + tl.arange(0, BLOCK_SUPPORT)
        )[None, :]
        row_active = row < point_rows
        support_active = support < support_width
        active = row_active & support_active
        local_pair = tl.load(pair_index + row, mask=row_active, other=0)
        pair = local_pair + pair_offset
        term = tl.load(point_term + row, mask=row_active, other=0)
        frame = tl.load(frame_index + pair, mask=row_active, other=0)
        point = tl.load(point_index + pair, mask=row_active, other=0)
        shell = tl.load(local_shell_index + pair, mask=row_active, other=0)
        global_shell = tl.load(
            global_shell_index + pair, mask=row_active, other=0
        )
        atom = tl.load(shell_atoms + shell, mask=row_active, other=0)

        point_base = frame * point_stride + point * 3
        center_base = frame * atom_stride + atom * 3
        dx = tl.load(points + point_base, mask=row_active, other=0.0).to(tl.float32)
        dy = tl.load(points + point_base + 1, mask=row_active, other=0.0).to(tl.float32)
        dz = tl.load(points + point_base + 2, mask=row_active, other=0.0).to(tl.float32)
        dx -= tl.load(centers + center_base, mask=row_active, other=0.0).to(tl.float32)
        dy -= tl.load(centers + center_base + 1, mask=row_active, other=0.0).to(tl.float32)
        dz -= tl.load(centers + center_base + 2, mask=row_active, other=0.0).to(tl.float32)
        radius2 = dx * dx + dy * dy + dz * dz
        radius = tl.sqrt(radius2)
        safe_radius = tl.maximum(radius, 1.0e-20)
        cutoff = tl.load(
            cutoffs + global_shell, mask=row_active, other=0.0
        ).to(tl.float32)
        width = tl.load(
            widths + global_shell, mask=row_active, other=1.0
        ).to(tl.float32)
        start = cutoff - width
        coordinate = tl.minimum(tl.maximum((radius - start) / width, 0.0), 1.0)
        coordinate2 = coordinate * coordinate
        coordinate3 = coordinate2 * coordinate
        coordinate4 = coordinate2 * coordinate2
        coordinate5 = coordinate4 * coordinate
        smooth = 6.0 * coordinate5 - 15.0 * coordinate4 + 10.0 * coordinate3
        envelope = tl.where(radius <= start, 1.0, 1.0 - smooth)
        envelope = tl.where(radius >= cutoff, 0.0, envelope)
        interior = (radius > start) & (radius < cutoff)
        envelope_first = tl.where(
            interior,
            -(30.0 * coordinate4 - 60.0 * coordinate3 + 30.0 * coordinate2) / width,
            0.0,
        )
        inside = row_active & (radius < cutoff)

        support_global = tl.load(
            support_ao + term * support_width + support,
            mask=active,
            other=0,
        )
        accumulated_value = tl.zeros(
            (BLOCK_ROWS, BLOCK_SUPPORT), dtype=tl.float32
        )
        accumulated_gx = tl.zeros(
            (BLOCK_ROWS, BLOCK_SUPPORT), dtype=tl.float32
        )
        accumulated_gy = tl.zeros(
            (BLOCK_ROWS, BLOCK_SUPPORT), dtype=tl.float32
        )
        accumulated_gz = tl.zeros(
            (BLOCK_ROWS, BLOCK_SUPPORT), dtype=tl.float32
        )

        for radial in tl.static_range(radial_channels):
            raw = tl.zeros((BLOCK_ROWS, 1), dtype=tl.float32)
            raw_first = tl.zeros((BLOCK_ROWS, 1), dtype=tl.float32)
            for primitive in tl.static_range(primitive_channels):
                exponent = tl.load(
                    exponents
                    + shell * primitive_channels
                    + primitive,
                    mask=row_active,
                    other=0.0,
                ).to(tl.float32)
                coefficient = tl.load(
                    radial_coefficients
                    + (shell * primitive_channels + primitive) * radial_channels
                    + radial,
                    mask=row_active,
                    other=0.0,
                ).to(tl.float32)
                weighted = coefficient * tl.exp(-exponent * radius2)
                raw += weighted
                raw_first += -2.0 * exponent * radius * weighted
            radial_value = raw * envelope
            radial_first = raw_first * envelope + raw * envelope_first

            for spherical in tl.static_range(spherical_channels):
                polynomial = tl.zeros((BLOCK_ROWS, 1), dtype=tl.float32)
                polynomial_x = tl.zeros((BLOCK_ROWS, 1), dtype=tl.float32)
                polynomial_y = tl.zeros((BLOCK_ROWS, 1), dtype=tl.float32)
                polynomial_z = tl.zeros((BLOCK_ROWS, 1), dtype=tl.float32)
                for cartesian in tl.static_range(cartesian_channels):
                    px = tl.load(powers + cartesian * 3)
                    py = tl.load(powers + cartesian * 3 + 1)
                    pz = tl.load(powers + cartesian * 3 + 2)
                    matrix = tl.load(
                        transform + cartesian * spherical_channels + spherical
                    ).to(tl.float32)
                    polynomial += matrix * _small_integer_power(dx, px) * _small_integer_power(dy, py) * _small_integer_power(dz, pz)
                    polynomial_x += matrix * px * _small_integer_power(dx, tl.maximum(px - 1, 0)) * _small_integer_power(dy, py) * _small_integer_power(dz, pz)
                    polynomial_y += matrix * py * _small_integer_power(dx, px) * _small_integer_power(dy, tl.maximum(py - 1, 0)) * _small_integer_power(dz, pz)
                    polynomial_z += matrix * pz * _small_integer_power(dx, px) * _small_integer_power(dy, py) * _small_integer_power(dz, tl.maximum(pz - 1, 0))
                value = tl.where(inside, radial_value * polynomial, 0.0)
                common = radial_first * polynomial / safe_radius
                gx = tl.where(inside, common * dx + radial_value * polynomial_x, 0.0)
                gy = tl.where(inside, common * dy + radial_value * polynomial_y, 0.0)
                gz = tl.where(inside, common * dz + radial_value * polynomial_z, 0.0)
                parent = radial * spherical_channels + spherical
                parent_global = tl.load(
                    parent_ao + term * parent_width + parent,
                    mask=row_active,
                    other=0,
                )
                supported = tl.load(
                    coefficient_mask
                    + (term * parent_width + parent) * support_width
                    + support,
                    mask=active,
                    other=0,
                )
                coefficient = tl.load(
                    support_coefficients
                    + parent_global * support_rank
                    + support_global,
                    mask=active & supported,
                    other=0.0,
                ).to(tl.float32)
                accumulated_value += value * coefficient
                accumulated_gx += gx * coefficient
                accumulated_gy += gy * coefficient
                accumulated_gz += gz * coefficient

        value_target = tl.load(
            value_destination + row * support_width + support,
            mask=active,
            other=0,
        )
        gradient_base = row * 3 * support_width + support
        gx_target = tl.load(
            gradient_destination + gradient_base, mask=active, other=0
        )
        gy_target = tl.load(
            gradient_destination + gradient_base + support_width,
            mask=active,
            other=0,
        )
        gz_target = tl.load(
            gradient_destination + gradient_base + 2 * support_width,
            mask=active,
            other=0,
        )
        tl.atomic_add(
            output_values + value_target, accumulated_value, mask=active
        )
        tl.atomic_add(
            output_gradients + gx_target, accumulated_gx, mask=active
        )
        tl.atomic_add(
            output_gradients + gy_target, accumulated_gy, mask=active
        )
        tl.atomic_add(
            output_gradients + gz_target, accumulated_gz, mask=active
        )


def direct_support_collocation_group_cuda(
    source_values: torch.Tensor,
    source_gradients: torch.Tensor,
    coefficients: torch.Tensor,
    group,
    output_values: torch.Tensor,
    output_gradients: torch.Tensor,
) -> None:
    """Accumulate one compiled direct-support group without expanded BMMs."""

    tensors = (
        source_values,
        source_gradients,
        coefficients,
        group.pair_index,
        group.point_term,
        group.parent_ao,
        group.support_ao,
        group.coefficient_mask,
        group.value_destination,
        group.gradient_destination,
        output_values,
        output_gradients,
    )
    if triton is None or any(value.device.type != "cuda" for value in tensors):
        raise RuntimeError("direct support Triton collocation is unavailable")
    if source_values.requires_grad or source_gradients.requires_grad:
        raise ValueError("fused direct support collocation is inference-only")
    if coefficients.requires_grad:
        raise ValueError("fused direct support coefficients must be detached")
    if not source_values.is_contiguous() or not source_gradients.is_contiguous():
        raise ValueError("direct support source blocks must be contiguous")
    if source_values.dtype != torch.float32:
        raise ValueError("fused direct support collocation currently requires FP32")
    coefficients = coefficients.to(source_values).contiguous()
    point_rows = int(group.pair_index.numel())
    parent_width = int(group.parent_ao.shape[1])
    support_width = int(group.support_ao.shape[1])
    if point_rows == 0:
        return
    total = point_rows * support_width
    block = 256
    _direct_support_collocation_kernel[(triton.cdiv(total, block),)](
        source_values,
        source_gradients,
        coefficients,
        group.pair_index,
        group.point_term,
        group.parent_ao,
        group.support_ao,
        group.coefficient_mask,
        group.value_destination,
        group.gradient_destination,
        output_values,
        output_gradients,
        point_rows,
        int(coefficients.shape[1]),
        int(source_values.stride(0)),
        int(source_gradients.stride(0)),
        parent_width=parent_width,
        support_width=support_width,
        BLOCK=block,
    )


def direct_gaussian_support_collocation_group_cuda(
    grid_coords: torch.Tensor,
    atom_coords: torch.Tensor,
    gaussian_group,
    cutoffs: torch.Tensor,
    widths: torch.Tensor,
    coefficients: torch.Tensor,
    group,
    output_values: torch.Tensor,
    output_gradients: torch.Tensor,
    *,
    pair_offset: int = 0,
) -> None:
    """Evaluate one Gaussian shape group straight into support fields."""

    tensors = (
        grid_coords,
        atom_coords,
        gaussian_group.frame,
        gaussian_group.point,
        gaussian_group.local_shell,
        gaussian_group.global_shell,
        gaussian_group.atoms,
        gaussian_group.exponents,
        gaussian_group.coefficients,
        gaussian_group.powers,
        gaussian_group.transform,
        cutoffs,
        widths,
        coefficients,
        group.pair_index,
        group.point_term,
        group.parent_ao,
        group.support_ao,
        group.coefficient_mask,
        group.value_destination,
        group.gradient_destination,
        output_values,
        output_gradients,
    )
    if triton is None or any(value.device.type != "cuda" for value in tensors):
        raise RuntimeError("direct Gaussian support collocation is unavailable")
    if coefficients.requires_grad:
        raise ValueError("direct Gaussian support coefficients must be detached")
    if output_values.dtype != torch.float32 or output_gradients.dtype != torch.float32:
        raise ValueError("direct Gaussian support outputs must be FP32")
    if grid_coords.ndim != 3 or atom_coords.ndim != 3:
        raise ValueError("direct Gaussian support coordinates must be batched")
    point_rows = int(group.pair_index.numel())
    if point_rows == 0:
        return
    parent_width = int(group.parent_ao.shape[1])
    support_width = int(group.support_ao.shape[1])
    radial_channels = int(gaussian_group.coefficients.shape[2])
    spherical_channels = int(gaussian_group.transform.shape[1])
    if parent_width != radial_channels * spherical_channels:
        raise ValueError("Gaussian and support parent-shell widths disagree")
    # Keep one common water support block (O:10, H:5) inside a single program
    # while holding the total lane tile near 128.  The same rule remains
    # general for other inventories and only splits genuinely wider support
    # sets.
    block_support = min(32, triton.next_power_of_2(support_width))
    block_rows = max(4, 128 // block_support)
    _direct_gaussian_support_collocation_kernel[
        (
            triton.cdiv(point_rows, block_rows),
            triton.cdiv(support_width, block_support),
        )
    ](
        grid_coords.contiguous(),
        atom_coords.contiguous(),
        gaussian_group.frame,
        gaussian_group.point,
        gaussian_group.local_shell,
        gaussian_group.global_shell,
        gaussian_group.atoms,
        gaussian_group.exponents,
        gaussian_group.coefficients,
        cutoffs,
        widths,
        gaussian_group.powers,
        gaussian_group.transform,
        coefficients.contiguous(),
        group.pair_index,
        group.point_term,
        group.parent_ao,
        group.support_ao,
        group.coefficient_mask,
        group.value_destination,
        group.gradient_destination,
        output_values,
        output_gradients,
        point_rows,
        int(pair_offset),
        int(grid_coords.stride(0)),
        int(atom_coords.stride(0)),
        int(coefficients.shape[1]),
        primitive_channels=int(gaussian_group.exponents.shape[1]),
        radial_channels=radial_channels,
        cartesian_channels=int(gaussian_group.transform.shape[0]),
        spherical_channels=spherical_channels,
        parent_width=parent_width,
        support_width=support_width,
        BLOCK_ROWS=block_rows,
        BLOCK_SUPPORT=block_support,
        num_warps=4,
    )


def accumulate_local_blocks_cuda(
    local: torch.Tensor,
    ao_indices: torch.Tensor,
    ao_mask: torch.Tensor,
    nao: int,
    *,
    output: torch.Tensor | None = None,
    symmetrize: bool = True,
) -> torch.Tensor:
    """Atomic accumulation of overlapping local blocks into a dense matrix."""

    if triton is None or local.device.type != "cuda":
        raise RuntimeError("Triton CUDA accumulation is unavailable")
    if local.ndim != 3 or local.shape[1] != local.shape[2]:
        raise ValueError("local blocks must have shape [batch,ao,ao]")
    local = local.contiguous()
    ao_indices = ao_indices.contiguous()
    ao_mask = ao_mask.contiguous()
    if output is None:
        output = local.new_zeros(int(nao), int(nao))
    elif (
        output.shape != (int(nao), int(nao))
        or output.dtype != local.dtype
        or output.device != local.device
    ):
        raise ValueError("local-block accumulation output is incompatible")
    total = local.numel()
    block = 256
    _accumulate_local_blocks_kernel[(triton.cdiv(total, block),)](
        local,
        ao_indices,
        ao_mask,
        output,
        batch_count=local.shape[0],
        maximum_ao=local.shape[1],
        nao=int(nao),
        BLOCK=block,
    )
    return 0.5 * (output + output.T) if symmetrize else output


def assemble_local_potential_cuda(
    values: torch.Tensor,
    gradients: torch.Tensor,
    points: torch.Tensor,
    point_mask: torch.Tensor,
    ao_indices: torch.Tensor,
    ao_mask: torch.Tensor,
    weights: torch.Tensor,
    scalar_field: torch.Tensor,
    nao: int,
    *,
    gradient_field: torch.Tensor | None = None,
    tau_field: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    symmetrize: bool = True,
) -> torch.Tensor:
    """Fused inference-only local-potential contraction and accumulation."""

    if triton is None or values.device.type != "cuda":
        raise RuntimeError("Triton CUDA local-potential assembly is unavailable")
    if values.ndim != 3 or gradients.shape != (
        *values.shape[:2], 3, values.shape[2]
    ):
        raise ValueError("local AO values/gradients have incompatible shapes")
    batch_count, point_tile, maximum_ao = map(int, values.shape)
    if points.shape != (batch_count, point_tile):
        raise ValueError("local point indices have incompatible shape")
    if point_mask.shape != points.shape:
        raise ValueError("local point mask has incompatible shape")
    if (
        ao_indices.shape != (batch_count, maximum_ao)
        or ao_mask.shape != ao_indices.shape
    ):
        raise ValueError("local AO indices/mask have incompatible shape")
    compute_dtype = (
        torch.float32
        if values.dtype in {torch.float16, torch.bfloat16}
        else values.dtype
    )
    if compute_dtype != torch.float32:
        raise ValueError("fused local-potential assembly currently requires FP32 compute")
    values = values.to(dtype=compute_dtype).contiguous()
    gradients = gradients.to(dtype=compute_dtype).contiguous()
    points = points.contiguous()
    point_mask = point_mask.contiguous()
    ao_indices = ao_indices.contiguous()
    ao_mask = ao_mask.contiguous()
    weights = weights.to(dtype=compute_dtype).contiguous()
    scalar_field = scalar_field.to(dtype=compute_dtype).contiguous()
    if gradient_field is None:
        gradient_payload = scalar_field
    else:
        if gradient_field.shape != (weights.numel(), 3):
            raise ValueError("gradient field must have shape [point,3]")
        gradient_payload = gradient_field.to(dtype=compute_dtype).contiguous()
    if tau_field is None:
        tau_payload = scalar_field
    else:
        if tau_field.shape != weights.shape:
            raise ValueError("tau field must have shape [point]")
        tau_payload = tau_field.to(dtype=compute_dtype).contiguous()
    if output is None:
        output = values.new_zeros(int(nao), int(nao))
    elif (
        output.shape != (int(nao), int(nao))
        or output.dtype != compute_dtype
        or output.device != values.device
    ):
        raise ValueError("local-potential output is incompatible")
    block_m = block_n = 16
    block_k = triton.next_power_of_2(max(16, point_tile))
    tiles = (
        batch_count
        * triton.cdiv(maximum_ao, block_m)
        * triton.cdiv(maximum_ao, block_n)
    )
    _fused_local_potential_kernel[(tiles,)](
        values,
        gradients,
        points,
        point_mask,
        ao_indices,
        ao_mask,
        weights,
        scalar_field,
        gradient_payload,
        tau_payload,
        output,
        batch_count=batch_count,
        point_tile=point_tile,
        maximum_ao=maximum_ao,
        nao=int(nao),
        HAS_GRADIENT=gradient_field is not None,
        HAS_TAU=tau_field is not None,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return 0.5 * (output + output.mT) if symmetrize else output


def contract_local_density_first_jet_cuda(
    densities: torch.Tensor,
    values: torch.Tensor,
    gradients: torch.Tensor,
    points: torch.Tensor,
    point_mask: torch.Tensor,
    ao_indices: torch.Tensor,
    ao_mask: torch.Tensor,
    point_count: int,
    *,
    rho: torch.Tensor | None = None,
    rho_gradient: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused inference-only local density and gradient contraction.

    ``densities`` has one leading state/group dimension.  Callers may pass
    persistent output tensors while traversing several disjoint width
    buckets; every valid physical point is written exactly once.
    """

    if triton is None or values.device.type != "cuda":
        raise RuntimeError("Triton CUDA local-density contraction is unavailable")
    if densities.ndim != 3 or densities.shape[-1] != densities.shape[-2]:
        raise ValueError("densities must have shape [group,AO,AO]")
    if values.ndim != 3 or gradients.shape != (
        *values.shape[:2],
        3,
        values.shape[2],
    ):
        raise ValueError("local AO values/gradients have incompatible shapes")
    group_count, nao, _ = map(int, densities.shape)
    batch_count, point_tile, maximum_ao = map(int, values.shape)
    if points.shape != (batch_count, point_tile):
        raise ValueError("local point indices have incompatible shape")
    if point_mask.shape != points.shape:
        raise ValueError("local point mask has incompatible shape")
    if (
        ao_indices.shape != (batch_count, maximum_ao)
        or ao_mask.shape != ao_indices.shape
    ):
        raise ValueError("local AO indices/mask have incompatible shape")
    if densities.dtype != torch.float32:
        raise ValueError("fused local-density contraction requires FP32 density")
    if values.dtype not in {torch.float16, torch.bfloat16, torch.float32}:
        raise ValueError("fused local-density contraction requires FP16/BF16/FP32 AO fields")
    tensors = (
        densities,
        values,
        gradients,
        points,
        point_mask,
        ao_indices,
        ao_mask,
    )
    if any(value.device != values.device for value in tensors):
        raise ValueError("local-density inputs must share one CUDA device")
    densities = densities.contiguous()
    values = values.contiguous()
    gradients = gradients.contiguous()
    points = points.contiguous()
    point_mask = point_mask.contiguous()
    ao_indices = ao_indices.contiguous()
    ao_mask = ao_mask.contiguous()
    if rho is None:
        rho = densities.new_empty(group_count, int(point_count))
    elif rho.shape != (group_count, int(point_count)) or rho.dtype != torch.float32:
        raise ValueError("rho output has an incompatible shape or dtype")
    if rho_gradient is None:
        rho_gradient = densities.new_empty(group_count, int(point_count), 3)
    elif (
        rho_gradient.shape != (group_count, int(point_count), 3)
        or rho_gradient.dtype != torch.float32
    ):
        raise ValueError("rho-gradient output has an incompatible shape or dtype")
    if rho.device != values.device or rho_gradient.device != values.device:
        raise ValueError("local-density outputs must share the input CUDA device")

    block_p = triton.next_power_of_2(max(16, point_tile))
    block_a = triton.next_power_of_2(max(16, maximum_ao))
    _fused_local_density_first_jet_kernel[(batch_count, group_count)](
        densities,
        values,
        gradients,
        points,
        point_mask,
        ao_indices,
        ao_mask,
        rho,
        rho_gradient,
        group_count=group_count,
        batch_count=batch_count,
        point_tile=point_tile,
        maximum_ao=maximum_ao,
        point_count=int(point_count),
        nao=nao,
        BLOCK_P=block_p,
        BLOCK_A=block_a,
        num_warps=4,
    )
    return rho, rho_gradient


def scatter_pair_entries_cuda(
    values: torch.Tensor,
    rows: torch.Tensor,
    columns: torch.Tensor,
    nao: int,
) -> torch.Tensor:
    """Scatter unique pair-table entries into a dense symmetric matrix."""

    if triton is None or values.device.type != "cuda":
        raise RuntimeError("Triton CUDA pair scatter is unavailable")
    values = values.contiguous()
    rows = rows.contiguous()
    columns = columns.contiguous()
    output = values.new_zeros(int(nao), int(nao))
    block = 256
    _scatter_pair_entries_kernel[
        (triton.cdiv(values.numel(), block),)
    ](
        values,
        rows,
        columns,
        output,
        values.numel(),
        nao=int(nao),
        BLOCK=block,
    )
    return 0.5 * (output + output.T)


def scatter_pair_block_groups_cuda(
    blocks,
    off_diagonal,
    rows: torch.Tensor,
    columns: torch.Tensor,
    nao: int,
) -> torch.Tensor:
    """Scatter existing variable-size block tensors without concatenation."""

    if triton is None or blocks[0].device.type != "cuda":
        raise RuntimeError("Triton CUDA pair scatter is unavailable")
    output = blocks[0].new_zeros(int(nao), int(nao))
    cursor = 0
    block_size = 256

    def launch(values):
        nonlocal cursor
        values = values.contiguous().reshape(-1)
        count = values.numel()
        local_rows = rows[cursor : cursor + count]
        local_columns = columns[cursor : cursor + count]
        _scatter_pair_entries_kernel[
            (triton.cdiv(count, block_size),)
        ](
            values,
            local_rows,
            local_columns,
            output,
            count,
            nao=int(nao),
            BLOCK=block_size,
        )
        cursor += count

    for block, indices in zip(blocks, off_diagonal, strict=True):
        launch(block)
        if indices.numel():
            launch(block[indices].transpose(-1, -2))
    return 0.5 * (output + output.T)


def relative_field_force_cuda(
    cotangent: torch.Tensor,
    gradients: torch.Tensor,
    function_atom: torch.Tensor,
    point_atom: torch.Tensor,
    atom_count: int,
) -> torch.Tensor:
    """Contract cached relative field gradients directly into atom forces."""

    if triton is None or cotangent.device.type != "cuda":
        raise RuntimeError("Triton CUDA relative-field force is unavailable")
    if cotangent.ndim != 2:
        raise ValueError("field cotangent must have shape [point,function]")
    points, functions = cotangent.shape
    if gradients.shape != (points, 3, functions):
        raise ValueError("field gradients must have shape [point,3,function]")
    if function_atom.shape != (functions,) or point_atom.shape != (points,):
        raise ValueError("field ownership metadata has the wrong shape")
    if atom_count <= 0:
        raise ValueError("atom_count must be positive")
    cotangent = cotangent.contiguous()
    gradients = gradients.contiguous()
    function_atom = function_atom.to(dtype=torch.long).contiguous()
    point_atom = point_atom.to(dtype=torch.long).contiguous()
    pairs = points * functions
    block = 256
    # Small systems suffer extreme contention when millions of contributions
    # atomically target only 3*N force values.  Reduce point/function tiles to
    # a persistent scratch first; the final reduction is tiny and deterministic.
    if atom_count <= 32:
        tiles = triton.cdiv(pairs, block)
        scratch = cotangent.new_empty(int(atom_count) * 3, tiles)
        _relative_field_force_scratch_kernel[(tiles, int(atom_count) * 3)](
            cotangent,
            gradients,
            function_atom,
            point_atom,
            scratch,
            pairs,
            functions=functions,
            tiles=tiles,
            BLOCK=block,
        )
        return scratch.sum(dim=-1).reshape(int(atom_count), 3)
    output = cotangent.new_zeros(int(atom_count), 3)
    total = pairs * 3
    _relative_field_force_kernel[(triton.cdiv(total, block),)](
        cotangent, gradients, function_atom, point_atom, output, total,
        functions=functions, BLOCK=block,
    )
    return output


def relative_field_force_padded_cuda(
    cotangent: torch.Tensor,
    gradients: torch.Tensor,
    function_atom: torch.Tensor,
    point_atom: torch.Tensor,
    point_mask: torch.Tensor,
    function_mask: torch.Tensor,
    atom_count: int,
) -> torch.Tensor:
    """Contract padded local field gradients without dense materialization.

    The padded dimensions are execution metadata rather than physical zeros.
    Masking happens in the kernel, and only the final ``[atom, 3]`` force is
    materialized.  This is the tiled-medium counterpart of
    :func:`relative_field_force_cuda`.
    """

    if triton is None or cotangent.device.type != "cuda":
        raise RuntimeError("Triton CUDA padded relative-field force is unavailable")
    if cotangent.ndim != 3:
        raise ValueError("field cotangent must have shape [batch,point,function]")
    batches, points, functions = cotangent.shape
    if gradients.shape != (batches, points, 3, functions):
        raise ValueError(
            "field gradients must have shape [batch,point,3,function]"
        )
    if function_atom.shape != (batches, functions):
        raise ValueError("function ownership must have shape [batch,function]")
    if point_atom.shape != (batches, points):
        raise ValueError("point ownership must have shape [batch,point]")
    if point_mask.shape != (batches, points):
        raise ValueError("point mask has the wrong shape")
    if function_mask.shape != (batches, functions):
        raise ValueError("function mask has the wrong shape")
    if atom_count <= 0:
        raise ValueError("atom_count must be positive")
    cotangent = cotangent.contiguous()
    # The grid plan stores gradients as [batch,point,xyz,function], which is
    # already the layout consumed by the kernel after flattening.
    gradients = gradients.contiguous()
    function_atom = function_atom.to(dtype=torch.long).contiguous()
    point_atom = point_atom.to(dtype=torch.long).contiguous()
    point_mask = point_mask.contiguous()
    function_mask = function_mask.contiguous()
    output = cotangent.new_zeros(int(atom_count), 3)
    total = batches * points * functions * 3
    block = 256
    _relative_field_force_padded_kernel[(triton.cdiv(total, block),)](
        cotangent,
        gradients,
        function_atom,
        point_atom,
        point_mask,
        function_mask,
        output,
        total,
        points=points,
        functions=functions,
        BLOCK=block,
    )
    return output


def field_source_point_vjp_padded_cuda(
    cotangent: torch.Tensor,
    gradients: torch.Tensor,
    function_atom: torch.Tensor,
    point_mask: torch.Tensor,
    function_mask: torch.Tensor,
    atom_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return center force and free-point cotangent for padded local fields.

    Invalid padded points/functions contribute exactly zero.  The second
    result has shape ``[batch, point, 3]`` and is the energy derivative with
    respect to the corresponding point coordinate.
    """

    if triton is None or cotangent.device.type != "cuda":
        raise RuntimeError("Triton CUDA padded source/point VJP is unavailable")
    if cotangent.ndim != 3:
        raise ValueError("field cotangent must have shape [batch,point,function]")
    batches, points, functions = cotangent.shape
    if gradients.shape != (batches, points, 3, functions):
        raise ValueError("field gradients must have shape [batch,point,3,function]")
    if function_atom.shape != (batches, functions):
        raise ValueError("function ownership must have shape [batch,function]")
    if point_mask.shape != (batches, points):
        raise ValueError("point mask has the wrong shape")
    if function_mask.shape != (batches, functions):
        raise ValueError("function mask has the wrong shape")
    if atom_count <= 0:
        raise ValueError("atom_count must be positive")
    cotangent = cotangent.contiguous()
    gradients = gradients.contiguous()
    function_atom = function_atom.to(dtype=torch.long).contiguous()
    point_mask = point_mask.contiguous()
    function_mask = function_mask.contiguous()
    source_output = cotangent.new_zeros(int(atom_count), 3)
    point_output = cotangent.new_zeros(batches, points, 3)
    total = batches * points * functions * 3
    block = 256
    _field_source_point_vjp_padded_kernel[(triton.cdiv(total, block),)](
        cotangent,
        gradients,
        function_atom,
        point_mask,
        function_mask,
        source_output,
        point_output,
        total,
        points=points,
        functions=functions,
        BLOCK=block,
    )
    return source_output, point_output


def field_source_point_vjp_cuda(
    cotangent: torch.Tensor,
    gradients: torch.Tensor,
    function_atom: torch.Tensor,
    atom_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return basis-center force and point cotangent for scalar AO fields."""

    points, functions = cotangent.shape
    no_parent = torch.full(
        (points,), -1, dtype=torch.long, device=cotangent.device
    )
    source_force = relative_field_force_cuda(
        cotangent, gradients, function_atom, no_parent, atom_count
    )
    function_block = triton.next_power_of_2(functions)
    point_response = cotangent.new_empty(points, 3)
    _field_point_response_kernel[(points * 3,)](
        cotangent.contiguous(),
        gradients.contiguous(),
        point_response,
        points,
        functions=functions,
        FUNCTION_BLOCK=function_block,
    )
    return source_force, point_response


def relative_value_gradient_force_cuda(
    value_cotangent: torch.Tensor,
    gradient_cotangent: torch.Tensor,
    gradients: torch.Tensor,
    hessians: torch.Tensor,
    function_atom: torch.Tensor,
    point_atom: torch.Tensor,
    atom_count: int,
) -> torch.Tensor:
    """Contract AO value/gradient cotangents without geometry Jacobians."""

    if triton is None or value_cotangent.device.type != "cuda":
        raise RuntimeError("Triton CUDA value/gradient force is unavailable")
    points, functions = value_cotangent.shape
    expected_gradient = (points, 3, functions)
    expected_hessian = (points, 3, 3, functions)
    if gradient_cotangent.shape != expected_gradient:
        raise ValueError("gradient cotangent has the wrong shape")
    if gradients.shape != expected_gradient or hessians.shape != expected_hessian:
        raise ValueError("AO derivative fields have the wrong shape")
    value_cotangent = value_cotangent.contiguous()
    gradient_cotangent = gradient_cotangent.contiguous()
    gradients = gradients.contiguous()
    hessians = hessians.contiguous()
    function_atom = function_atom.to(dtype=torch.long).contiguous()
    point_atom = point_atom.to(dtype=torch.long).contiguous()
    pairs = points * functions
    block = 256
    tiles = triton.cdiv(pairs, block)
    scratch = value_cotangent.new_empty(int(atom_count) * 3, tiles)
    _relative_value_gradient_force_scratch_kernel[
        (tiles, int(atom_count) * 3)
    ](
        value_cotangent,
        gradient_cotangent,
        gradients,
        hessians,
        function_atom,
        point_atom,
        scratch,
        pairs,
        functions=functions,
        tiles=tiles,
        BLOCK=block,
    )
    return scratch.sum(dim=-1).reshape(int(atom_count), 3)


def value_gradient_source_point_vjp_cuda(
    value_cotangent: torch.Tensor,
    gradient_cotangent: torch.Tensor,
    gradients: torch.Tensor,
    hessians: torch.Tensor,
    function_atom: torch.Tensor,
    atom_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return basis-center force and grid-point energy cotangent separately."""

    points, functions = value_cotangent.shape
    no_parent = torch.full(
        (points,), -1, dtype=torch.long, device=value_cotangent.device
    )
    source_force = relative_value_gradient_force_cuda(
        value_cotangent,
        gradient_cotangent,
        gradients,
        hessians,
        function_atom,
        no_parent,
        atom_count,
    )
    function_block = triton.next_power_of_2(functions)
    point_response = value_cotangent.new_empty(points, 3)
    _value_gradient_point_response_kernel[(points * 3,)](
        value_cotangent.contiguous(),
        gradient_cotangent.contiguous(),
        gradients.contiguous(),
        hessians.contiguous(),
        point_response,
        points,
        functions=functions,
        FUNCTION_BLOCK=function_block,
    )
    return source_force, point_response


def _packed_primary_gaussian_groups(basis, plan, points: torch.Tensor):
    """Return immutable device metadata shared by forward and reverse kernels."""

    from model.grids.ao import _shell_shape_groups
    cache_key = (id(basis), points.device, points.dtype)
    packed_groups = _PRIMARY_GAUSSIAN_GROUP_CACHE.get(cache_key)
    if packed_groups is None:
        offsets = []
        cursor = 0
        for shell in basis.shells:
            offsets.append(cursor)
            cursor += int(shell.coeffs.shape[1]) * int(
                shell.cart_to_spherical.shape[1]
            )
        packed_groups = []
        for group in _shell_shape_groups(basis):
            indices = [int(index) for index, _shell in group]
            shells = [shell for _index, shell in group]
            starts = torch.as_tensor(
                [offsets[index] for index in indices],
                dtype=torch.long,
                device=points.device,
            ).contiguous()
            start_to_shell = torch.full(
                (int(basis.nao),),
                -1,
                dtype=torch.long,
                device=points.device,
            )
            start_to_shell[starts] = torch.arange(
                len(starts), device=points.device
            )
            packed_groups.append({
                "atoms": torch.as_tensor(
                    [shell.ia for shell in shells],
                    dtype=torch.long,
                    device=points.device,
                ).contiguous(),
                "starts": starts,
                "start_to_shell": start_to_shell,
                "exponents": torch.stack(
                    [shell.exps for shell in shells]
                ).to(device=points.device, dtype=points.dtype).contiguous(),
                "coefficients": torch.stack(
                    [shell.coeffs for shell in shells]
                ).to(device=points.device, dtype=points.dtype).contiguous(),
                "cutoffs": plan.cutoffs[indices].to(
                    device=points.device, dtype=points.dtype
                ).contiguous(),
                "widths": plan.switch_widths[indices].to(
                    device=points.device, dtype=points.dtype
                ).contiguous(),
                "powers": torch.as_tensor(
                    shells[0].cartesian_powers,
                    dtype=torch.int32,
                    device=points.device,
                ).contiguous(),
                "transform": shells[0].cart_to_spherical.to(
                    device=points.device, dtype=points.dtype
                ).contiguous(),
            })
        _PRIMARY_GAUSSIAN_GROUP_CACHE[cache_key] = packed_groups
    return packed_groups


def compact_gaussian_fields_cuda(
    basis,
    plan,
    points: torch.Tensor,
    centers: torch.Tensor,
    *,
    values_out: torch.Tensor | None = None,
    gradients_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate compact primary values and gradients into dense CUDA buffers."""

    if triton is None or points.device.type != "cuda":
        raise RuntimeError("Triton compact-Gaussian fields are unavailable")
    points = points.contiguous()
    centers = centers.contiguous()
    shape = (len(points), int(basis.nao))
    values = points.new_empty(shape) if values_out is None else values_out
    gradients = (
        points.new_empty(len(points), 3, int(basis.nao))
        if gradients_out is None
        else gradients_out
    )
    if values.shape != shape or gradients.shape != (len(points), 3, int(basis.nao)):
        raise ValueError("persistent compact-Gaussian field buffers have wrong shape")
    block = 64
    tiles = triton.cdiv(len(points), block)
    for group in _packed_primary_gaussian_groups(basis, plan, points):
        _primary_gaussian_fields_kernel[(tiles, len(group["atoms"]))](
            points,
            centers,
            group["atoms"],
            group["starts"],
            group["exponents"],
            group["coefficients"],
            group["cutoffs"],
            group["widths"],
            group["powers"],
            group["transform"],
            values,
            gradients,
            len(points),
            primitive_channels=int(group["exponents"].shape[1]),
            radial_channels=int(group["coefficients"].shape[2]),
            cartesian_channels=int(group["transform"].shape[0]),
            spherical_channels=int(group["transform"].shape[1]),
            nao=int(basis.nao),
            BLOCK=block,
        )
    return values, gradients


def compact_gaussian_value_gradient_vjp_cuda(
    basis,
    plan,
    points: torch.Tensor,
    centers: torch.Tensor,
    value_cotangent: torch.Tensor,
    gradient_cotangent: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused procedural compact-Gaussian AO geometry VJP.

    This evaluates only the radial/angular derivatives contracted by the final
    XC cotangents.  It does not materialize AO Hessians.
    """

    if triton is None or points.device.type != "cuda":
        raise RuntimeError("Triton compact-Gaussian VJP is unavailable")
    if value_cotangent.shape != (len(points), int(basis.nao)):
        raise ValueError("value cotangent has the wrong shape")
    if gradient_cotangent.shape != (len(points), 3, int(basis.nao)):
        raise ValueError("gradient cotangent has the wrong shape")
    packed_groups = _packed_primary_gaussian_groups(basis, plan, points)
    points = points.contiguous()
    centers = centers.contiguous()
    value_cotangent = value_cotangent.contiguous()
    gradient_cotangent = gradient_cotangent.contiguous()
    source_force = points.new_zeros(len(centers), 3)
    point_response = points.new_zeros(len(points), 3)
    block = 64
    tiles = triton.cdiv(len(points), block)
    for group in packed_groups:
        shell_count = len(group["atoms"])
        radial_channels = int(group["coefficients"].shape[2])
        spherical_channels = int(group["transform"].shape[1])
        scratch = points.new_empty(shell_count * 3, tiles)
        _primary_gaussian_value_gradient_vjp_kernel[
            (tiles, shell_count * 3)
        ](
            points,
            centers,
            value_cotangent,
            gradient_cotangent,
            group["atoms"],
            group["starts"],
            group["exponents"],
            group["coefficients"],
            group["cutoffs"],
            group["widths"],
            group["powers"],
            group["transform"],
            scratch,
            point_response,
            points,
            len(points),
            points,
            points,
            points,
            points,
            points,
            tiles=tiles,
            primitive_channels=int(group["exponents"].shape[1]),
            radial_channels=radial_channels,
            cartesian_channels=int(group["transform"].shape[0]),
            spherical_channels=spherical_channels,
            nao=int(basis.nao),
            padded_points=1,
            padded_functions=1,
            PADDED_COTANGENT=False,
            SPARSE_PADDED=False,
            SPARSE_IMAGE=False,
            BLOCK=block,
        )
        shell_force = scratch.sum(dim=-1).reshape(shell_count, 3)
        source_force.index_add_(0, group["atoms"], shell_force)
    return source_force, point_response


def compact_gaussian_value_gradient_vjp_padded_cuda(
    basis,
    shell_plan,
    grid_plan,
    points: torch.Tensor,
    centers: torch.Tensor,
    value_cotangent: torch.Tensor,
    gradient_cotangent: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Procedural compact-Gaussian VJP from packed local AO cotangents.

    The radial/angular Hessian is evaluated and consumed inside Triton while
    the cotangents remain in the spatial-batch layout.  No
    ``[global-point,global-AO]`` field or cotangent is materialized.
    """

    if triton is None or points.device.type != "cuda":
        raise RuntimeError("Triton compact-Gaussian VJP is unavailable")
    batches, padded_points, padded_functions = grid_plan.values.shape
    if value_cotangent.shape != grid_plan.values.shape:
        raise ValueError("packed value cotangent has the wrong shape")
    if gradient_cotangent.shape != grid_plan.gradients.shape:
        raise ValueError("packed gradient cotangent has the wrong shape")
    if grid_plan.point_count != len(points) or grid_plan.nao != int(basis.nao):
        raise ValueError("grid and shell plans describe different fields")

    sparse_launch = os.environ.get("NAO_SPARSE_PADDED_AO_VJP", "1") == "1"
    point_batch = point_row = ao_to_local = None
    if not sparse_launch:
        point_batch = torch.empty(
            len(points), dtype=torch.long, device=points.device
        )
        point_row = torch.empty_like(point_batch)
        batch_ids = torch.arange(batches, device=points.device)[:, None].expand(
            -1, padded_points
        )
        row_ids = torch.arange(padded_points, device=points.device)[None].expand(
            batches, -1
        )
        point_batch[grid_plan.points[grid_plan.point_mask]] = batch_ids[
            grid_plan.point_mask
        ]
        point_row[grid_plan.points[grid_plan.point_mask]] = row_ids[
            grid_plan.point_mask
        ]
        ao_to_local = torch.full(
            (batches, int(basis.nao)),
            -1,
            dtype=torch.long,
            device=points.device,
        )
        local_columns = torch.arange(
            padded_functions, device=points.device
        )[None].expand(batches, -1)
        batch_columns = torch.arange(
            batches, device=points.device
        )[:, None].expand(-1, padded_functions)
        ao_to_local[
            batch_columns[grid_plan.ao_mask],
            grid_plan.ao_indices[grid_plan.ao_mask],
        ] = local_columns[grid_plan.ao_mask]

    packed_groups = _packed_primary_gaussian_groups(basis, shell_plan, points)
    points = points.contiguous()
    centers = centers.contiguous()
    value_cotangent = value_cotangent.contiguous()
    gradient_cotangent = gradient_cotangent.contiguous()
    source_force = points.new_zeros(len(centers), 3)
    point_response = points.new_zeros(len(points), 3)
    block = max(64, triton.next_power_of_2(padded_points))
    tiles = triton.cdiv(len(points), block)
    for group in packed_groups:
        shell_count = len(group["atoms"])
        if sparse_launch:
            mapped_shell = group["start_to_shell"][grid_plan.ao_indices]
            active_shell = grid_plan.ao_mask & (mapped_shell >= 0)
            pair_position = torch.nonzero(active_shell, as_tuple=False)
            if not len(pair_position):
                continue
            pair_batch = pair_position[:, 0].contiguous()
            pair_local_start = pair_position[:, 1].contiguous()
            pair_shell = mapped_shell[active_shell].contiguous()
            pair_count = int(pair_shell.numel())
            scratch = points.new_empty(pair_count, 3)
            launch = (pair_count, 3)
            kernel_point_batch = pair_batch
            kernel_point_row = pair_shell
            kernel_ao_to_local = pair_local_start
        else:
            scratch = points.new_empty(shell_count * 3, tiles)
            launch = (tiles, shell_count * 3)
            kernel_point_batch = point_batch
            kernel_point_row = point_row
            kernel_ao_to_local = ao_to_local
        _primary_gaussian_value_gradient_vjp_kernel[launch](
            points,
            centers,
            value_cotangent,
            gradient_cotangent,
            group["atoms"],
            group["starts"],
            group["exponents"],
            group["coefficients"],
            group["cutoffs"],
            group["widths"],
            group["powers"],
            group["transform"],
            scratch,
            point_response,
            points,
            len(points),
            kernel_point_batch,
            kernel_point_row,
            kernel_ao_to_local,
            grid_plan.points,
            grid_plan.point_mask,
            tiles=tiles,
            primitive_channels=int(group["exponents"].shape[1]),
            radial_channels=int(group["coefficients"].shape[2]),
            cartesian_channels=int(group["transform"].shape[0]),
            spherical_channels=int(group["transform"].shape[1]),
            nao=int(basis.nao),
            padded_points=padded_points,
            padded_functions=padded_functions,
            PADDED_COTANGENT=True,
            SPARSE_PADDED=sparse_launch,
            SPARSE_IMAGE=False,
            BLOCK=block,
        )
        if sparse_launch:
            source_force.index_add_(
                0, group["atoms"][pair_shell], scratch
            )
        else:
            shell_force = scratch.sum(dim=-1).reshape(shell_count, 3)
            source_force.index_add_(0, group["atoms"], shell_force)
    return source_force, point_response


def compact_gaussian_value_gradient_vjp_periodic_padded_cuda(
    basis,
    shell_plan,
    grid_plan,
    image_plans,
    points: torch.Tensor,
    centers: torch.Tensor,
    value_cotangent: torch.Tensor,
    gradient_cotangent: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused periodic-image compact-Gaussian AO geometry VJP.

    Gamma AO columns are sums over lattice images, so every image receives
    the same AO cotangent.  ``image_plans`` records which spatial-batch/shell
    incidences contributed to the forward sum.  This routine concatenates
    those incidences and launches once per immutable shell-shape group rather
    than once per image.  It is algebraically identical to summing
    :func:`compact_gaussian_value_gradient_vjp_padded_cuda` over images.
    """

    if triton is None or points.device.type != "cuda":
        raise RuntimeError("Triton compact-Gaussian VJP is unavailable")
    batches, padded_points, padded_functions = grid_plan.values.shape
    if value_cotangent.shape != grid_plan.values.shape:
        raise ValueError("packed value cotangent has the wrong shape")
    if gradient_cotangent.shape != grid_plan.gradients.shape:
        raise ValueError("packed gradient cotangent has the wrong shape")
    if grid_plan.point_count != len(points) or grid_plan.nao != int(basis.nao):
        raise ValueError("grid and shell plans describe different fields")
    if not image_plans:
        raise ValueError("periodic AO VJP requires at least one image plan")

    packed_groups = _packed_primary_gaussian_groups(basis, shell_plan, points)
    points = points.contiguous()
    centers = centers.contiguous()
    value_cotangent = value_cotangent.contiguous()
    gradient_cotangent = gradient_cotangent.contiguous()
    source_force = points.new_zeros(len(centers), 3)
    point_response = points.new_zeros(len(points), 3)
    block = max(64, triton.next_power_of_2(padded_points))
    tiles = triton.cdiv(len(points), block)

    for group in packed_groups:
        incidence = _periodic_primary_vjp_incidence_plan(
            group, grid_plan, image_plans
        )
        if incidence is None:
            continue
        (
            pair_batch,
            pair_local_start,
            pair_shell,
            pair_atom,
            pair_translation,
        ) = incidence
        pair_centers = centers.index_select(0, pair_atom) + pair_translation.to(
            centers
        )
        pair_count = int(pair_shell.numel())
        scratch = points.new_empty(pair_count, 3)
        if os.environ.get("NAO_VECTOR_PERIODIC_AO_VJP", "1") == "1":
            _primary_gaussian_value_gradient_vjp_vector_kernel[(pair_count,)](
                points,
                value_cotangent,
                gradient_cotangent,
                group["starts"],
                group["exponents"],
                group["coefficients"],
                group["cutoffs"],
                group["widths"],
                group["powers"],
                group["transform"],
                scratch,
                point_response,
                pair_centers,
                pair_batch,
                pair_shell,
                pair_local_start,
                grid_plan.points,
                grid_plan.point_mask,
                primitive_channels=int(group["exponents"].shape[1]),
                radial_channels=int(group["coefficients"].shape[2]),
                cartesian_channels=int(group["transform"].shape[0]),
                spherical_channels=int(group["transform"].shape[1]),
                padded_points=padded_points,
                padded_functions=padded_functions,
                BLOCK=block,
            )
        else:
            _primary_gaussian_value_gradient_vjp_kernel[(pair_count, 3)](
                points,
                centers,
                value_cotangent,
                gradient_cotangent,
                group["atoms"],
                group["starts"],
                group["exponents"],
                group["coefficients"],
                group["cutoffs"],
                group["widths"],
                group["powers"],
                group["transform"],
                scratch,
                point_response,
                pair_centers,
                len(points),
                pair_batch,
                pair_shell,
                pair_local_start,
                grid_plan.points,
                grid_plan.point_mask,
                tiles=tiles,
                primitive_channels=int(group["exponents"].shape[1]),
                radial_channels=int(group["coefficients"].shape[2]),
                cartesian_channels=int(group["transform"].shape[0]),
                spherical_channels=int(group["transform"].shape[1]),
                nao=int(basis.nao),
                padded_points=padded_points,
                padded_functions=padded_functions,
                PADDED_COTANGENT=True,
                SPARSE_PADDED=True,
                SPARSE_IMAGE=True,
                BLOCK=block,
            )
        source_force.index_add_(0, pair_atom, scratch)
    return source_force, point_response


def auxiliary_complete_fields_cuda(
    operator,
    centers: torch.Tensor,
    points: torch.Tensor,
    *,
    fields_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Materialize complete local+Gaussian auxiliary potentials on CUDA."""

    if triton is None or points.device.type != "cuda":
        raise RuntimeError("Triton auxiliary field evaluator is unavailable")
    local = operator.local_correction
    backend = operator.global_backend
    if local is None or not hasattr(local, "groups") or not hasattr(backend, "model"):
        raise NotImplementedError("compiled fields require Gaussian compensation")
    from model.nao.solid_harmonics import _torch_reference_polynomial_data

    points = points.contiguous()
    centers = centers.contiguous()
    shape = (len(points), int(operator.basis.naux))
    fields = points.new_empty(shape) if fields_out is None else fields_out
    if fields.shape != shape:
        raise ValueError("persistent auxiliary field buffer has wrong shape")
    block = 128
    tiles = triton.cdiv(len(points), block)
    moments = operator.moment_map.auxiliary_moment.to(
        device=points.device, dtype=points.dtype
    ).contiguous()
    for group in local.groups:
        angular = int(group.angular)
        channel = backend.model.channel(angular)
        _sample, powers, transform, _inverse = _torch_reference_polynomial_data(
            angular, points.dtype, points.device
        )
        power_key = (angular, points.device)
        powers_tensor = _AUXILIARY_POWER_CACHE.get(power_key)
        if powers_tensor is None:
            powers_tensor = torch.tensor(
                powers, dtype=torch.int32, device=points.device
            ).contiguous()
            _AUXILIARY_POWER_CACHE[power_key] = powers_tensor
        atoms = group.atoms.to(device=points.device, dtype=torch.long).contiguous()
        starts = group.auxiliary_starts.to(
            device=points.device, dtype=torch.long
        ).contiguous()
        local_table = group.coefficients.to(
            device=points.device, dtype=points.dtype
        ).contiguous()
        global_table = channel.potential_coefficients.to(
            device=points.device, dtype=points.dtype
        ).contiguous()
        _auxiliary_complete_fields_kernel[(tiles, len(atoms))](
            points,
            centers,
            atoms,
            starts,
            local_table,
            float(group.spacing),
            float(group.cutoff),
            int(group.coefficients.shape[0]),
            global_table,
            float(channel.spacing),
            float(channel.cutoff),
            int(channel.potential_coefficients.shape[0]),
            moments,
            powers_tensor,
            transform.contiguous(),
            fields,
            len(points),
            naux=int(operator.basis.naux),
            radial_channels=int(group.radial_channels),
            angular_channels=int(group.angular_channels),
            cartesian_channels=len(powers),
            exterior_angular=angular,
            BLOCK=block,
        )
    return fields


def _launch_auxiliary_complete_contraction(
    operator,
    centers: torch.Tensor,
    points: torch.Tensor,
    *,
    coefficients: torch.Tensor | None = None,
    weighted: torch.Tensor | None = None,
) -> torch.Tensor:
    """Shared descriptor launch for derivative-free Q or QT contraction."""

    if triton is None or points.device.type != "cuda":
        raise RuntimeError("Triton auxiliary contraction is unavailable")
    if (coefficients is None) == (weighted is None):
        raise ValueError("select exactly one of Q coefficients or QT weights")
    local = operator.local_correction
    backend = operator.global_backend
    if local is None or not hasattr(local, "groups") or not hasattr(backend, "model"):
        raise NotImplementedError("compiled contraction requires Gaussian compensation")
    from model.nao.solid_harmonics import _torch_reference_polynomial_data

    points = points.contiguous()
    centers = centers.contiguous()
    block = 128
    tiles = triton.cdiv(len(points), block)
    moments = operator.moment_map.auxiliary_moment.contiguous()
    if coefficients is not None:
        result = points.new_zeros(len(points))
        coefficients = coefficients.contiguous()
    else:
        scratch = points.new_empty(int(operator.basis.naux), tiles)
        weighted = weighted.contiguous()
    for group in local.groups:
        angular = int(group.angular)
        channel = backend.model.channel(angular)
        _sample, powers, transform, _inverse = _torch_reference_polynomial_data(
            angular, points.dtype, points.device
        )
        power_key = (angular, points.device)
        powers_tensor = _AUXILIARY_POWER_CACHE.get(power_key)
        if powers_tensor is None:
            powers_tensor = torch.tensor(
                powers, dtype=torch.int32, device=points.device
            ).contiguous()
            _AUXILIARY_POWER_CACHE[power_key] = powers_tensor
        atoms = group.atoms.to(device=points.device, dtype=torch.long).contiguous()
        starts = group.auxiliary_starts.to(
            device=points.device, dtype=torch.long
        ).contiguous()
        common = (
            points,
            centers,
            atoms,
            starts,
        )
        tail = (
            group.coefficients.to(points.device).contiguous(),
            float(group.spacing),
            float(group.cutoff),
            int(group.coefficients.shape[0]),
            channel.potential_coefficients.to(points.device).contiguous(),
            float(channel.spacing),
            float(channel.cutoff),
            int(channel.potential_coefficients.shape[0]),
            moments,
            powers_tensor,
            transform.contiguous(),
        )
        constants = dict(
            radial_channels=int(group.radial_channels),
            angular_channels=int(group.angular_channels),
            cartesian_channels=len(powers),
            exterior_angular=angular,
            BLOCK=block,
        )
        if coefficients is not None:
            _auxiliary_complete_apply_kernel[(tiles, len(atoms))](
                *common,
                coefficients,
                *tail,
                result,
                len(points),
                **constants,
            )
        else:
            _auxiliary_complete_transpose_kernel[(tiles, len(atoms))](
                points,
                centers,
                weighted,
                atoms,
                starts,
                *tail,
                scratch,
                len(points),
                tiles=tiles,
                **constants,
            )
    return result if coefficients is not None else scratch.sum(dim=1)


def auxiliary_complete_apply_cuda(operator, coefficients, centers, points):
    """Apply complete Q without materializing point-by-auxiliary fields."""

    return _launch_auxiliary_complete_contraction(
        operator, centers, points, coefficients=coefficients
    )


def auxiliary_complete_apply_transpose_cuda(operator, weighted, centers, points):
    """Apply complete QT without materializing point-by-auxiliary fields."""

    return _launch_auxiliary_complete_contraction(
        operator, centers, points, weighted=weighted
    )


def _launch_gaussian_multipole_contraction(
    backend,
    multipoles: torch.Tensor | None,
    weighted: torch.Tensor | None,
    layout,
    centers: torch.Tensor,
    points: torch.Tensor,
) -> torch.Tensor:
    """Apply only the compressed Gaussian far field on CUDA.

    The complete auxiliary kernel above deliberately fuses the compact local
    correction and the smooth compensation field.  That is a good dense-small
    kernel, but it repeats the same far-field radial function once for every
    radial auxiliary channel.  Medium and large systems instead use the
    native factorization

    ``Q = Q_local + Q_far R``.

    Here ``multipoles`` already contains the compressed atom/(l,m) channels.
    Each atom/angular multiplet is therefore evaluated exactly once.  The
    existing generated contraction kernels are reused with a zero local table
    and one synthetic radial channel; this changes only execution, not the
    Gaussian compensation operator or its transpose.
    """

    if triton is None or points.device.type != "cuda":
        raise RuntimeError("Triton Gaussian multipole contraction is unavailable")
    if (multipoles is None) == (weighted is None):
        raise ValueError("select exactly one of multipoles or weighted points")
    from model.nao.solid_harmonics import (
        _torch_reference_polynomial_data,
    )

    points = points.contiguous()
    centers = centers.contiguous()
    block = 128
    tiles = triton.cdiv(len(points), block)
    result = (
        points.new_zeros(len(points))
        if multipoles is not None
        else points.new_zeros(layout.rank)
    )
    if multipoles is not None:
        multipoles = multipoles.contiguous()
    else:
        weighted = weighted.contiguous()

    for angular, channel in enumerate(backend.model.channels):
        selection = torch.nonzero(layout.angular == angular).flatten()
        if not selection.numel():
            continue
        atoms = torch.unique(layout.atom[selection], sorted=True)
        angular_channels = 2 * angular + 1
        atom_lookup = torch.full(
            (len(centers),), -1, dtype=torch.long, device=centers.device
        )
        atom_lookup[atoms] = torch.arange(len(atoms), device=centers.device)
        starts = (
            torch.arange(len(atoms), device=centers.device, dtype=torch.long)
            * angular_channels
        ).contiguous()
        _sample, powers, transform, _inverse = (
            _torch_reference_polynomial_data(
                angular, points.dtype, points.device
            )
        )
        power_key = (angular, points.device)
        powers_tensor = _AUXILIARY_POWER_CACHE.get(power_key)
        if powers_tensor is None:
            powers_tensor = torch.tensor(
                powers, dtype=torch.int32, device=points.device
            ).contiguous()
            _AUXILIARY_POWER_CACHE[power_key] = powers_tensor

        # A one-interval zero table disables the compact-local contribution.
        # The moment factors are one because the input is already compressed.
        local_table = points.new_zeros(1, 1, 4)
        unit_moments = points.new_ones(len(atoms) * angular_channels)
        global_table = channel.potential_coefficients.to(
            device=points.device, dtype=points.dtype
        ).contiguous()
        constants = dict(
            radial_channels=1,
            angular_channels=angular_channels,
            cartesian_channels=len(powers),
            exterior_angular=angular,
            BLOCK=block,
        )
        if multipoles is not None:
            packed = multipoles.new_zeros(len(atoms), angular_channels)
            packed[
                atom_lookup[layout.atom[selection]],
                layout.component[selection],
            ] = multipoles[selection]
            _auxiliary_complete_apply_kernel[(tiles, len(atoms))](
                points,
                centers,
                atoms.contiguous(),
                starts,
                packed.reshape(-1).contiguous(),
                local_table,
                1.0,
                0.0,
                1,
                global_table,
                float(channel.spacing),
                float(channel.cutoff),
                int(channel.potential_coefficients.shape[0]),
                unit_moments,
                powers_tensor,
                transform.contiguous(),
                result,
                len(points),
                **constants,
            )
        else:
            scratch = points.new_empty(len(atoms) * angular_channels, tiles)
            _auxiliary_complete_transpose_kernel[(tiles, len(atoms))](
                points,
                centers,
                weighted,
                atoms.contiguous(),
                starts,
                local_table,
                1.0,
                0.0,
                1,
                global_table,
                float(channel.spacing),
                float(channel.cutoff),
                int(channel.potential_coefficients.shape[0]),
                unit_moments,
                powers_tensor,
                transform.contiguous(),
                scratch,
                len(points),
                tiles=tiles,
                **constants,
            )
            packed = scratch.sum(dim=1).reshape(len(atoms), angular_channels)
            result[selection] = packed[
                atom_lookup[layout.atom[selection]],
                layout.component[selection],
            ]
    return result


def gaussian_multipole_apply_cuda(
    backend, multipoles, layout, centers, points
):
    """Apply the compressed Gaussian compensation potential on CUDA."""

    return _launch_gaussian_multipole_contraction(
        backend, multipoles, None, layout, centers, points
    )


def gaussian_multipole_apply_transpose_cuda(
    backend, weighted, layout, centers, points
):
    """Apply the exact transpose of :func:`gaussian_multipole_apply_cuda`."""

    return _launch_gaussian_multipole_contraction(
        backend, None, weighted, layout, centers, points
    )


def _launch_component_local_contraction(
    plan,
    coefficients: torch.Tensor | None,
    weighted: torch.Tensor | None,
    points: torch.Tensor,
    centers: torch.Tensor,
) -> torch.Tensor:
    """Contract exact compact local corrections one component at a time."""

    if triton is None or points.device.type != "cuda":
        raise RuntimeError("Triton component-local contraction is unavailable")
    if (coefficients is None) == (weighted is None):
        raise ValueError("select exactly one of coefficients or weighted")
    from model.nao.solid_harmonics import (
        _torch_reference_polynomial_data,
    )

    result = (
        points.new_zeros(plan.point_count)
        if coefficients is not None
        else points.new_zeros(plan.auxiliary_count)
    )
    centers = centers.contiguous()
    block = 128
    for point_index, auxiliary_index, groups in zip(
        plan.point_indices, plan.auxiliary_indices, plan.groups, strict=True
    ):
        if not point_index.numel():
            continue
        local_points = points.index_select(0, point_index).contiguous()
        tiles = triton.cdiv(len(local_points), block)
        local_auxiliary_count = len(auxiliary_index)
        zero_moments = points.new_zeros(local_auxiliary_count)
        zero_global = points.new_zeros(1, 4)
        if coefficients is not None:
            local_coefficients = coefficients.index_select(
                0, auxiliary_index
            ).contiguous()
            local_result = points.new_zeros(len(local_points))
        else:
            local_weighted = weighted.index_select(0, point_index).contiguous()
            scratch = points.new_empty(local_auxiliary_count, tiles)
        for group in groups:
            angular = int(group.angular)
            _sample, powers, transform, _inverse = (
                _torch_reference_polynomial_data(
                    angular, points.dtype, points.device
                )
            )
            power_key = (angular, points.device)
            powers_tensor = _AUXILIARY_POWER_CACHE.get(power_key)
            if powers_tensor is None:
                powers_tensor = torch.tensor(
                    powers, dtype=torch.int32, device=points.device
                ).contiguous()
                _AUXILIARY_POWER_CACHE[power_key] = powers_tensor
            constants = dict(
                radial_channels=int(group.radial_channels),
                angular_channels=int(group.angular_channels),
                cartesian_channels=len(powers),
                exterior_angular=angular,
                BLOCK=block,
            )
            common = (
                local_points,
                centers,
                group.atoms.contiguous(),
                group.auxiliary_starts.contiguous(),
            )
            tail = (
                group.coefficients.to(points.device).contiguous(),
                float(group.spacing),
                float(group.cutoff),
                int(group.coefficients.shape[0]),
                zero_global,
                1.0,
                0.0,
                1,
                zero_moments,
                powers_tensor,
                transform.contiguous(),
            )
            if coefficients is not None:
                _auxiliary_complete_apply_kernel[(tiles, len(group.atoms))](
                    *common,
                    local_coefficients,
                    *tail,
                    local_result,
                    len(local_points),
                    **constants,
                )
            else:
                _auxiliary_complete_transpose_kernel[
                    (tiles, len(group.atoms))
                ](
                    local_points,
                    centers,
                    local_weighted,
                    group.atoms.contiguous(),
                    group.auxiliary_starts.contiguous(),
                    *tail,
                    scratch,
                    len(local_points),
                    tiles=tiles,
                    **constants,
                )
        if coefficients is not None:
            # Finite-support source domains may have overlapping target halos.
            # Their potentials add; source auxiliary rows remain disjoint.
            result.index_add_(0, point_index, local_result)
        else:
            result.index_copy_(0, auxiliary_index, scratch.sum(dim=1))
    return result


def auxiliary_component_local_apply_cuda(
    plan, coefficients, points, centers
):
    """Apply procedural component-local compact correction."""

    return _launch_component_local_contraction(
        plan, coefficients, None, points, centers
    )


def auxiliary_component_local_apply_transpose_cuda(
    plan, weighted, points, centers
):
    """Apply the exact transpose of procedural component-local correction."""

    return _launch_component_local_contraction(
        plan, None, weighted, points, centers
    )


def auxiliary_complete_force_cuda(
    operator,
    coefficients: torch.Tensor,
    weighted_points: torch.Tensor,
    centers: torch.Tensor,
    points: torch.Tensor,
    *,
    point_atoms: torch.Tensor | None = None,
    return_point_force: bool = False,
):
    """Contract the complete local+compensation auxiliary field derivative."""

    if triton is None or points.device.type != "cuda":
        raise RuntimeError("Triton auxiliary force evaluator is unavailable")
    local = operator.local_correction
    backend = operator.global_backend
    if local is None or not hasattr(local, "groups") or not hasattr(backend, "model"):
        raise NotImplementedError("compiled force requires Gaussian compensation")
    from model.nao.solid_harmonics import _torch_reference_polynomial_data

    points = points.contiguous()
    centers = centers.contiguous()
    coefficients = coefficients.contiguous()
    weighted_points = weighted_points.contiguous()
    moments = operator.moment_map.auxiliary_moment.contiguous()
    block = 128
    tiles = triton.cdiv(len(points), block)
    source_force = centers.new_zeros(centers.shape)
    point_force = points.new_zeros(len(points), 3)
    groups = tuple(local.groups)
    use_packed = os.environ.get(
        "NAO_PACKED_AUXILIARY_COMPLETE_FORCE", "1"
    ) != "0"
    if use_packed:
        cache_key = (
            tuple(id(group) for group in groups),
            points.device,
            points.dtype,
        )
        packed_groups = _AUXILIARY_COMPLETE_GROUP_PACK_CACHE.get(cache_key)
        if packed_groups is None:
            packed_groups = []
            for angular in sorted({int(group.angular) for group in groups}):
                selected = [
                    group for group in groups
                    if int(group.angular) == angular
                ]
                if any(int(group.radial_channels) != 1 for group in selected):
                    packed_groups.extend(selected)
                    continue
                tables = []
                atoms = []
                starts = []
                offsets = []
                spacings = []
                cutoffs = []
                interval_counts = []
                cursor = 0
                for group in selected:
                    group_atoms = group.atoms.to(
                        device=points.device, dtype=torch.long
                    )
                    count = len(group_atoms)
                    table = group.coefficients.to(
                        device=points.device, dtype=points.dtype
                    ).reshape(-1)
                    tables.append(table)
                    atoms.append(group_atoms)
                    starts.append(group.auxiliary_starts.to(
                        device=points.device, dtype=torch.long
                    ))
                    offsets.append(torch.full(
                        (count,), cursor, device=points.device,
                        dtype=torch.long,
                    ))
                    spacings.append(points.new_full(
                        (count,), float(group.spacing)
                    ))
                    cutoffs.append(points.new_full(
                        (count,), float(group.cutoff)
                    ))
                    interval_counts.append(torch.full(
                        (count,), int(group.coefficients.shape[0]),
                        device=points.device, dtype=torch.long,
                    ))
                    cursor += table.numel()
                packed_groups.append(SimpleNamespace(
                    angular=angular,
                    radial_channels=1,
                    angular_channels=2 * angular + 1,
                    atoms=torch.cat(atoms).contiguous(),
                    auxiliary_starts=torch.cat(starts).contiguous(),
                    coefficients=torch.cat(tables).contiguous(),
                    table_offsets=torch.cat(offsets).contiguous(),
                    spacings=torch.cat(spacings).contiguous(),
                    cutoffs=torch.cat(cutoffs).contiguous(),
                    interval_counts=torch.cat(interval_counts).contiguous(),
                ))
            packed_groups = tuple(packed_groups)
            _AUXILIARY_COMPLETE_GROUP_PACK_CACHE[cache_key] = packed_groups
        groups = packed_groups
    for group in groups:
        angular = int(group.angular)
        channel = backend.model.channel(angular)
        _sample, powers, transform, _inverse = _torch_reference_polynomial_data(
            angular, points.dtype, points.device
        )
        power_key = (angular, points.device)
        powers_tensor = _AUXILIARY_POWER_CACHE.get(power_key)
        if powers_tensor is None:
            powers_tensor = torch.tensor(
                powers, dtype=torch.int32, device=points.device
            ).contiguous()
            _AUXILIARY_POWER_CACHE[power_key] = powers_tensor
        atoms = group.atoms.to(device=points.device, dtype=torch.long).contiguous()
        starts = group.auxiliary_starts.to(
            device=points.device, dtype=torch.long
        ).contiguous()
        common = (
            points,
            centers,
            weighted_points,
            atoms,
            starts,
            coefficients,
            group.coefficients.to(points.device).contiguous(),
        )
        tail = (
            channel.potential_coefficients.to(points.device).contiguous(),
            float(channel.spacing),
            float(channel.cutoff),
            int(channel.potential_coefficients.shape[0]),
            moments,
            powers_tensor,
            transform.contiguous(),
            source_force,
            point_force,
            len(points),
        )
        constants = dict(
            radial_channels=int(group.radial_channels),
            angular_channels=int(group.angular_channels),
            cartesian_channels=len(powers),
            exterior_angular=angular,
            BLOCK=block,
        )
        if hasattr(group, "table_offsets"):
            _auxiliary_complete_force_packed_vector_kernel[
                (tiles, len(atoms))
            ](
                *common,
                group.table_offsets,
                group.spacings,
                group.cutoffs,
                group.interval_counts,
                *tail,
                **constants,
            )
        else:
            _auxiliary_complete_force_vector_kernel[(tiles, len(atoms))](
                *common,
                float(group.spacing),
                float(group.cutoff),
                int(group.coefficients.shape[0]),
                *tail,
                **constants,
            )
    if return_point_force:
        return source_force, point_force
    if point_atoms is None:
        raise ValueError("point_atoms is required when reducing point forces")
    source_force.index_add_(0, point_atoms, point_force)
    return source_force


def radius_becke_first_jet_cuda(
    points: torch.Tensor,
    centers: torch.Tensor,
    point_direction: torch.Tensor,
    center_direction: torch.Tensor,
    candidates: torch.Tensor,
    candidate_valid: torch.Tensor,
    a_matrix: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate a packed local-Becke primal and one directional tangent.

    Candidate index zero must be the parent atom.  The operation is independent
    of the controller chart and point-count rule; topology construction and
    periodic image handling belong to the caller.
    """

    if triton is None or points.device.type != "cuda":
        raise RuntimeError("Triton radius-Becke first jet is unavailable")
    if points.shape != point_direction.shape or centers.shape != center_direction.shape:
        raise ValueError("Becke primal and tangent coordinate shapes must match")
    if candidates.shape != candidate_valid.shape or candidates.ndim != 2:
        raise ValueError("packed Becke candidate tensors must have equal rank-2 shapes")
    width = int(candidates.shape[1])
    if width < 1 or width > 32:
        raise ValueError("compiled Becke first jet supports 1--32 candidates")
    compiled_width = triton.next_power_of_2(width)
    if compiled_width != width:
        padding = compiled_width - width
        candidates = torch.nn.functional.pad(candidates, (0, padding))
        candidate_valid = torch.nn.functional.pad(
            candidate_valid, (0, padding), value=False
        )
    values = points.new_empty(len(points))
    tangents = points.new_empty(len(points))
    _radius_becke_first_jet_kernel[(len(points),)](
        points.contiguous(),
        centers.contiguous(),
        point_direction.contiguous(),
        center_direction.contiguous(),
        candidates.to(device=points.device, dtype=torch.long).contiguous(),
        candidate_valid.to(device=points.device).contiguous(),
        a_matrix.contiguous(),
        values,
        tangents,
        len(points),
        len(centers),
        WIDTH=compiled_width,
        num_warps=1,
    )
    return values, tangents


def periodic_becke_values_and_weights_cuda(
    points: torch.Tensor,
    local_centers: torch.Tensor,
    local_atoms: torch.Tensor,
    a_matrix: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate owner and all normalized packed periodic Becke weights.

    ``local_centers[point,0]`` is the parent center.  The remaining rows are
    detached-topology periodic image candidates; ``local_atoms`` maps each
    image back to its primary-cell species/Becke-adjustment row.
    """

    if triton is None or points.device.type != "cuda":
        raise RuntimeError("Triton periodic-Becke values are unavailable")
    if (
        points.ndim != 2
        or points.shape[-1] != 3
        or local_centers.ndim != 3
        or local_centers.shape[0] != points.shape[0]
        or local_centers.shape[-1] != 3
        or local_atoms.shape != local_centers.shape[:2]
        or a_matrix.ndim != 2
        or a_matrix.shape[0] != a_matrix.shape[1]
    ):
        raise ValueError("packed periodic-Becke inputs have inconsistent shapes")
    active_width = int(local_centers.shape[1])
    if active_width < 1 or active_width > 128:
        raise ValueError("compiled periodic-Becke supports 1--128 candidates")
    width = triton.next_power_of_2(active_width)
    values = points.new_empty(len(points))
    normalized_values = points.new_empty(len(points), active_width)
    _periodic_becke_value_kernel[(len(points),)](
        points.contiguous(),
        local_centers.contiguous(),
        local_atoms.to(device=points.device, dtype=torch.long).contiguous(),
        a_matrix.contiguous(),
        values,
        normalized_values,
        len(points),
        len(a_matrix),
        ACTIVE_WIDTH=active_width,
        WIDTH=width,
        num_warps=4 if width >= 64 else 1,
    )
    return values, normalized_values


def periodic_becke_values_cuda(
    points: torch.Tensor,
    local_centers: torch.Tensor,
    local_atoms: torch.Tensor,
    a_matrix: torch.Tensor,
) -> torch.Tensor:
    """Evaluate exact Becke owner weights for packed periodic image centers."""

    return periodic_becke_values_and_weights_cuda(
        points, local_centers, local_atoms, a_matrix
    )[0]


def periodic_becke_vjp_cuda(
    points: torch.Tensor,
    local_centers: torch.Tensor,
    local_atoms: torch.Tensor,
    a_matrix: torch.Tensor,
    output_bar: torch.Tensor,
    normalized_values: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """First reverse of :func:`periodic_becke_values_cuda`."""

    if triton is None or points.device.type != "cuda":
        raise RuntimeError("Triton periodic-Becke VJP is unavailable")
    if output_bar.shape != (len(points),):
        raise ValueError("periodic-Becke output cotangent must be a point vector")
    if (
        local_centers.ndim != 3
        or local_centers.shape[0] != points.shape[0]
        or local_centers.shape[-1] != 3
        or local_atoms.shape != local_centers.shape[:2]
        or a_matrix.ndim != 2
        or a_matrix.shape[0] != a_matrix.shape[1]
    ):
        raise ValueError("packed periodic-Becke inputs have inconsistent shapes")
    active_width = int(local_centers.shape[1])
    if active_width < 1 or active_width > 128:
        raise ValueError("compiled periodic-Becke supports 1--128 candidates")
    width = triton.next_power_of_2(active_width)
    if normalized_values is None:
        _values, normalized_values = periodic_becke_values_and_weights_cuda(
            points, local_centers, local_atoms, a_matrix
        )
    if normalized_values.shape != (len(points), active_width):
        raise ValueError("periodic-Becke normalized weights have the wrong shape")
    point_bar = torch.empty_like(points)
    center_bar = torch.empty_like(local_centers)
    _periodic_becke_vjp_kernel[(len(points),)](
        points.contiguous(),
        local_centers.contiguous(),
        local_atoms.to(device=points.device, dtype=torch.long).contiguous(),
        a_matrix.contiguous(),
        output_bar.contiguous(),
        normalized_values.contiguous(),
        point_bar,
        center_bar,
        len(points),
        len(a_matrix),
        ACTIVE_WIDTH=active_width,
        WIDTH=width,
        num_warps=4 if width >= 64 else 1,
    )
    return point_bar, center_bar


def radius_becke_first_jet_transpose_cuda(
    points: torch.Tensor,
    centers: torch.Tensor,
    point_direction: torch.Tensor,
    center_direction: torch.Tensor,
    candidates: torch.Tensor,
    candidate_valid: torch.Tensor,
    a_matrix: torch.Tensor,
    value_bar: torch.Tensor,
    tangent_bar: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact mixed transpose of :func:`radius_becke_first_jet_cuda`.

    The operation is derivative-tensor-free and returns only cotangents for
    point coordinates and point directional tangents. Nuclear coordinates are
    external constants at the learned-grid controller boundary.
    """

    if triton is None or points.device.type != "cuda":
        raise RuntimeError("Triton radius-Becke first-jet transpose is unavailable")
    if points.shape != point_direction.shape or centers.shape != center_direction.shape:
        raise ValueError("Becke primal and tangent coordinate shapes must match")
    if candidates.shape != candidate_valid.shape or candidates.ndim != 2:
        raise ValueError("packed Becke candidate tensors must have equal rank-2 shapes")
    if value_bar.shape != (len(points),) or tangent_bar.shape != (len(points),):
        raise ValueError("Becke first-jet cotangents must be point vectors")
    width = int(candidates.shape[1])
    if width < 1 or width > 64:
        raise ValueError("compiled Becke mixed transpose supports 1--64 candidates")
    compiled_width = triton.next_power_of_2(width)
    if compiled_width != width:
        padding = compiled_width - width
        candidates = torch.nn.functional.pad(candidates, (0, padding), value=0)
        candidate_valid = torch.nn.functional.pad(
            candidate_valid, (0, padding), value=False
        )
    point_bar = torch.empty_like(points)
    point_direction_bar = torch.empty_like(point_direction)
    point_input = points.contiguous()
    center_input = centers.contiguous()
    point_direction_input = point_direction.contiguous()
    center_direction_input = center_direction.contiguous()
    candidate_input = candidates.to(
        device=points.device, dtype=torch.long
    ).contiguous()
    candidate_valid_input = candidate_valid.to(device=points.device).contiguous()
    a_input = a_matrix.contiguous()
    value_bar_input = value_bar.contiguous()
    tangent_bar_input = tangent_bar.contiguous()
    for dimension in range(3):
        _radius_becke_first_jet_transpose_kernel[(len(points),)](
            point_input,
            center_input,
            point_direction_input,
            center_direction_input,
            candidate_input,
            candidate_valid_input,
            a_input,
            value_bar_input,
            tangent_bar_input,
            point_bar,
            point_direction_bar,
            len(points),
            len(centers),
            WIDTH=compiled_width,
            DIM=dimension,
            num_warps=1,
        )
    return point_bar, point_direction_bar


def radius_becke_nuclear_force_cuda(
    points: torch.Tensor,
    centers: torch.Tensor,
    parents: torch.Tensor,
    candidates: torch.Tensor,
    candidate_valid: torch.Tensor,
    a_matrix: torch.Tensor,
    raw_weights: torch.Tensor,
    density: torch.Tensor,
    hartree_potential: torch.Tensor,
    charges: torch.Tensor,
) -> torch.Tensor:
    """Compiled VJP for distance-local moving Becke and bare nuclei."""

    if triton is None or points.device.type != "cuda":
        raise RuntimeError("Triton radius-Becke force evaluator is unavailable")
    width = 32
    if candidates.shape[1] > width:
        raise ValueError("compiled radius-Becke domain exceeds 32 atoms")
    active_width = int(candidates.shape[1])
    # The qualified production mode keeps the partition product, scalar
    # contractions, bare nuclear field, and output reduction in FP64 while
    # evaluating only the repeated pair-derivative geometry in FP32.  On the
    # aspirin authority this changes the complete force by 0.141 meV/Angstrom
    # RMS and removes roughly 21 ms from the warmed force.  Set the variable
    # to ``0`` for the bitwise-close FP64 authority path.
    precision = os.environ.get(
        "NAO_FP32_GLOBAL_BECKE_FORCE", "derivative"
    ).lower()
    if precision not in {"0", "cell", "derivative", "all", "1"}:
        raise ValueError(
            "NAO_FP32_GLOBAL_BECKE_FORCE must be 0, cell, derivative, or all"
        )
    fp32_cell = precision in {"cell", "all", "1"}
    fp32_derivative = precision in {"derivative", "all", "1"}
    buffered = (
        os.environ.get("NAO_BUFFERED_GLOBAL_BECKE_FORCE", "0") != "0"
        and candidates.shape[1] == len(centers)
        and bool(torch.all(candidate_valid))
    )
    if candidates.shape[1] < width:
        padding = width - candidates.shape[1]
        candidates = torch.nn.functional.pad(candidates, (0, padding))
        candidate_valid = torch.nn.functional.pad(
            candidate_valid, (0, padding), value=False
        )
    output = centers.new_zeros(centers.shape)
    buffered_output = (
        points.new_empty(len(points), width, 3)
        if buffered
        else output
    )
    atom_width = 1 << max(0, (len(centers) - 1).bit_length())
    _radius_becke_nuclear_force_kernel[(len(points),)](
        points.contiguous(),
        centers.contiguous(),
        parents.to(device=points.device, dtype=torch.long).contiguous(),
        candidates.to(device=points.device, dtype=torch.long).contiguous(),
        candidate_valid.to(device=points.device).contiguous(),
        a_matrix.contiguous(),
        raw_weights.contiguous(),
        density.contiguous(),
        hartree_potential.contiguous(),
        charges.contiguous(),
        output,
        buffered_output,
        len(points),
        len(centers),
        WIDTH=width,
        ACTIVE_WIDTH=active_width,
        ATOM_WIDTH=atom_width,
        BUFFERED=buffered,
        FP32_CELL=fp32_cell,
        FP32_DERIVATIVE=fp32_derivative,
        num_warps=1,
    )
    if buffered:
        block = 32
        tiles = triton.cdiv(len(points), block)
        _radius_becke_nuclear_force_reduce_kernel[
            (tiles, len(centers), 3)
        ](
            buffered_output,
            candidates.contiguous(),
            candidate_valid.contiguous(),
            output,
            len(points),
            len(centers),
            WIDTH=width,
            BLOCK=block,
            num_warps=4,
        )
    return output


def auxiliary_local_force_group_cuda(
    group,
    coefficients: torch.Tensor,
    weighted_points: torch.Tensor,
    points: torch.Tensor,
    centers: torch.Tensor,
    point_atoms: torch.Tensor,
    *,
    exterior_angular: int = -1,
    point_gradient_buffer: torch.Tensor | None = None,
    include_point_force: bool = True,
) -> torch.Tensor:
    """Specialized local auxiliary force for one fixed-angular group."""

    if triton is None or points.device.type != "cuda":
        raise RuntimeError("Triton CUDA auxiliary force is unavailable")
    from model.nao.solid_harmonics import (
        _torch_reference_polynomial_data,
    )

    _sample, powers, transform, _inverse = _torch_reference_polynomial_data(
        int(group.angular), points.dtype, points.device
    )
    power_key = (int(group.angular), points.device)
    powers_tensor = _AUXILIARY_POWER_CACHE.get(power_key)
    if powers_tensor is None:
        powers_tensor = torch.tensor(
            powers, dtype=torch.int32, device=points.device
        ).contiguous()
        _AUXILIARY_POWER_CACHE[power_key] = powers_tensor
    transform = transform.contiguous()
    atoms = group.atoms.to(device=points.device, dtype=torch.long).contiguous()
    starts = group.auxiliary_starts.to(
        device=points.device, dtype=torch.long
    ).contiguous()
    table = group.coefficients.to(device=points.device).contiguous()
    table_offsets = getattr(group, "table_offsets", None)
    spacings = getattr(group, "spacings", None)
    cutoffs = getattr(group, "cutoffs", None)
    interval_counts = getattr(group, "interval_counts", None)
    if table_offsets is None:
        table_offsets = torch.zeros_like(atoms)
        spacings = points.new_full((len(atoms),), float(group.spacing))
        cutoffs = points.new_full((len(atoms),), float(group.cutoff))
        interval_counts = torch.full_like(atoms, table.shape[0])
    else:
        table_offsets = table_offsets.to(points.device).contiguous()
        spacings = spacings.to(points.device).contiguous()
        cutoffs = cutoffs.to(points.device).contiguous()
        interval_counts = interval_counts.to(points.device).contiguous()
    points = points.contiguous()
    centers = centers.contiguous()
    weighted_points = weighted_points.contiguous()
    coefficients = coefficients.contiguous()
    point_atoms = point_atoms.to(device=points.device, dtype=torch.long).contiguous()
    block = 128
    tiles = triton.cdiv(len(points), block)
    scratch = points.new_empty(len(atoms) * 3, tiles)
    point_gradient = (
        points.new_zeros(len(points), 3)
        if point_gradient_buffer is None
        else point_gradient_buffer
    )
    _auxiliary_local_force_kernel[(tiles, len(atoms) * 3)](
        points,
        centers,
        weighted_points,
        atoms,
        starts,
        coefficients,
        table,
        table_offsets,
        spacings,
        cutoffs,
        interval_counts,
        powers_tensor,
        transform,
        scratch,
        point_gradient,
        len(points),
        radial_channels=int(group.radial_channels),
        angular_channels=int(group.angular_channels),
        cartesian_channels=len(powers),
        exterior_angular=int(exterior_angular),
        tiles=tiles,
        BLOCK=block,
    )
    force = centers.new_zeros(centers.shape)
    force.index_add_(0, atoms, scratch.sum(dim=-1).reshape(len(atoms), 3))
    if include_point_force:
        force.index_add_(0, point_atoms, point_gradient)
    return force


def auxiliary_local_force_groups_cuda(
    groups,
    coefficients,
    weighted_points,
    points,
    centers,
    point_atoms,
    *,
    return_point_force: bool = False,
):
    """Pack arbitrary radial tables into five angular descriptor launches."""

    force = centers.new_zeros(centers.shape)
    point_gradient = points.new_zeros(len(points), 3)
    cache_key = (tuple(id(group) for group in groups), points.device)
    packed = _AUXILIARY_GROUP_PACK_CACHE.get(cache_key)
    if packed is None:
        packed = []
        angular_values = sorted({int(group.angular) for group in groups})
        for angular in angular_values:
            selected = [group for group in groups if int(group.angular) == angular]
            if any(int(group.radial_channels) != 1 for group in selected):
                packed.extend(selected)
                continue
            tables = []
            atoms = []
            starts = []
            offsets = []
            spacings = []
            cutoffs = []
            intervals = []
            cursor = 0
            for group in selected:
                table = group.coefficients.reshape(-1)
                tables.append(table)
                count = len(group.atoms)
                atoms.append(group.atoms)
                starts.append(group.auxiliary_starts)
                offsets.append(torch.full_like(group.atoms, cursor, dtype=torch.long))
                spacings.append(points.new_full((count,), float(group.spacing)))
                cutoffs.append(points.new_full((count,), float(group.cutoff)))
                intervals.append(torch.full_like(group.atoms, group.coefficients.shape[0]))
                cursor += table.numel()
            packed.append(SimpleNamespace(
                angular=angular, radial_channels=1,
                angular_channels=2 * angular + 1,
                atoms=torch.cat(atoms), auxiliary_starts=torch.cat(starts),
                coefficients=torch.cat(tables), table_offsets=torch.cat(offsets),
                spacings=torch.cat(spacings), cutoffs=torch.cat(cutoffs),
                interval_counts=torch.cat(intervals),
            ))
        _AUXILIARY_GROUP_PACK_CACHE[cache_key] = tuple(packed)
    for proxy in packed:
        if not hasattr(proxy, "table_offsets"):
            force += auxiliary_local_force_group_cuda(
                proxy, coefficients, weighted_points, points, centers,
                point_atoms, point_gradient_buffer=point_gradient,
                include_point_force=False,
            )
            continue
        force += auxiliary_local_force_group_cuda(
            proxy, coefficients, weighted_points, points, centers, point_atoms,
            point_gradient_buffer=point_gradient, include_point_force=False,
        )
    if return_point_force:
        return force, point_gradient
    force.index_add_(0, point_atoms, point_gradient)
    return force
