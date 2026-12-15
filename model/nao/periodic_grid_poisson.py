"""Auxiliary-free periodic Poisson electrostatics for compact Gaussian AOs.

The physical density is collocated on one uniform fractional mesh, the
``G=0`` mode is removed, and the Coulomb potential is applied by a reciprocal
FFT.  AO values are evaluated in bounded coordinate tiles and explicitly
summed over lattice images, as required for a Gamma-point periodic basis.

The discrete contract is variational::

    rho = A(P)
    v   = G rho
    E_J = 1/2 * dV * <rho, v>
    J   = dV * A^T(v)

Consequently ``d E_J / d P = J`` exactly for the selected mesh and compact
support.  The stationary fixed-density nuclear force is the analytic reverse
of the same tile-local density map; no SCF differentiation or finite
difference is involved.

The reciprocal kernel supports the full periodic Coulomb operator and the
long/short pieces of the Ewald split.  The full operator is the initial
periodic authority.  A separately qualified analytic/local short-range AO
operator can be paired with ``coulomb_part="long"`` without changing the AO
map or its adjoint.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
import os
from typing import Iterator

import torch

from model.nao.compact import (
    build_compact_shell_plan,
    eval_compact_gaussian,
)
from model.nao.grid_batches import (
    PaddedLocalGridBatches,
    _gather_local_density,
    assemble_local_potential_padded,
    contract_density_first_jet_groups_padded,
    compact_blocks_to_coo,
    contract_density_padded,
)

__all__ = [
    "PeriodicPoissonMesh",
    "PeriodicFFTPoisson",
    "PeriodicCompactAODensityMap",
    "PeriodicGridPoissonResult",
    "NoAuxPeriodicGridElectrostatics",
    "build_periodic_poisson_mesh",
    "periodic_image_translations",
]


def _matrix_inner(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if left.shape != right.shape:
        raise ValueError("matrix inner product operands disagree")
    return torch.sum(left * right)


def _as_shape(shape) -> tuple[int, int, int]:
    result = tuple(int(value) for value in shape)
    if len(result) != 3 or any(value < 2 for value in result):
        raise ValueError("periodic mesh shape must contain three counts >= 2")
    return result


@dataclass(frozen=True)
class PeriodicPoissonMesh:
    """One cell-centred uniform periodic mesh and reciprocal kernel."""

    cell: torch.Tensor
    shape: tuple[int, int, int]
    coordinates: torch.Tensor
    fractional_coordinates: torch.Tensor
    reciprocal_squared: torch.Tensor
    kernel_spectrum: torch.Tensor
    volume: float
    volume_element: float
    coulomb_part: str
    omega: float | None

    @property
    def point_count(self) -> int:
        return int(math.prod(self.shape))

    @property
    def spacing_equivalent(self) -> float:
        return float(self.volume_element ** (1.0 / 3.0))


def build_periodic_poisson_mesh(
    cell: torch.Tensor,
    shape: tuple[int, int, int],
    *,
    coulomb_part: str = "full",
    omega: float | None = None,
) -> PeriodicPoissonMesh:
    """Construct a periodic mesh with the neutral ``G=0`` convention.

    Cell vectors are rows, so a fractional row vector maps to Cartesian
    coordinates as ``f @ cell``.  ``omega`` is in inverse bohr.
    """

    if cell.shape != (3, 3) or not cell.is_floating_point():
        raise ValueError("periodic cell must be a floating [3,3] tensor")
    shape = _as_shape(shape)
    volume_tensor = torch.linalg.det(cell).abs()
    volume = float(volume_tensor.detach())
    if not math.isfinite(volume) or volume <= 0.0:
        raise ValueError("periodic cell must have positive finite volume")
    axes = [
        (torch.arange(count, dtype=cell.dtype, device=cell.device) + 0.5)
        / count
        for count in shape
    ]
    fx, fy, fz = torch.meshgrid(*axes, indexing="ij")
    fractional = torch.stack((fx, fy, fz), dim=-1).reshape(-1, 3)
    coordinates = fractional @ cell

    integers = [
        torch.fft.fftfreq(
            count,
            d=1.0 / count,
            dtype=cell.dtype,
            device=cell.device,
        )
        for count in shape
    ]
    ix, iy, iz = torch.meshgrid(*integers, indexing="ij")
    integer_wave = torch.stack((ix, iy, iz), dim=-1)
    # r = f A and exp(i G.r) = exp(2 pi i m.f), hence
    # G = 2 pi m A^{-T} for row-vector conventions.
    reciprocal = 2.0 * math.pi * integer_wave @ torch.linalg.inv(cell).T
    reciprocal_squared = reciprocal.square().sum(-1)
    nonzero = reciprocal_squared > 0.0
    kernel = torch.zeros_like(reciprocal_squared)
    base = torch.zeros_like(reciprocal_squared)
    base[nonzero] = 4.0 * math.pi / reciprocal_squared[nonzero]
    if coulomb_part == "full":
        if omega is not None:
            raise ValueError("full periodic Coulomb does not take omega")
        kernel = base
    elif coulomb_part in ("long", "short"):
        if omega is None or float(omega) <= 0.0:
            raise ValueError("range-separated periodic Coulomb needs omega > 0")
        damping = torch.zeros_like(base)
        damping[nonzero] = torch.exp(
            -reciprocal_squared[nonzero] / (4.0 * float(omega) ** 2)
        )
        kernel = base * (damping if coulomb_part == "long" else 1.0 - damping)
    else:
        raise ValueError("coulomb_part must be 'full', 'long', or 'short'")
    kernel[(0, 0, 0)] = 0.0
    return PeriodicPoissonMesh(
        cell=cell,
        shape=shape,
        coordinates=coordinates,
        fractional_coordinates=fractional,
        reciprocal_squared=reciprocal_squared,
        kernel_spectrum=kernel,
        volume=volume,
        volume_element=volume / math.prod(shape),
        coulomb_part=coulomb_part,
        omega=None if omega is None else float(omega),
    )


class PeriodicFFTPoisson:
    """Self-adjoint periodic reciprocal Poisson application."""

    def __init__(self, mesh: PeriodicPoissonMesh):
        self.mesh = mesh

    def potential(self, density: torch.Tensor) -> torch.Tensor:
        if density.shape == (self.mesh.point_count,):
            output_shape = density.shape
            density = density.reshape(self.mesh.shape)
        elif density.shape == self.mesh.shape:
            output_shape = density.shape
        else:
            raise ValueError("periodic density has the wrong mesh shape")
        spectrum = torch.fft.fftn(density)
        potential = torch.fft.ifftn(
            spectrum * self.mesh.kernel_spectrum.to(spectrum)
        ).real
        return potential.reshape(output_shape)

    def energy(self, density: torch.Tensor) -> torch.Tensor:
        flat = density.reshape(-1)
        potential = self.potential(flat)
        return 0.5 * self.mesh.volume_element * torch.dot(flat, potential)


def periodic_image_translations(
    cell: torch.Tensor,
    maximum_cutoff: float,
) -> torch.Tensor:
    """Conservative lattice translations needed by a compact Gamma basis.

    The singular-value bound is valid for a general triclinic cell.  The
    extra fractional-cell diameter accounts for a point and a center lying
    at opposite sides of the selected primary cell.  Candidate images are
    subsequently screened exactly by the compact shell planner.
    """

    if maximum_cutoff <= 0.0:
        raise ValueError("periodic AO cutoff must be positive")
    singular_minimum = float(torch.linalg.svdvals(cell).min().detach())
    if singular_minimum <= 0.0:
        raise ValueError("periodic cell is singular")
    extent = int(math.ceil(maximum_cutoff / singular_minimum)) + 1
    integer = torch.tensor(
        list(itertools.product(range(-extent, extent + 1), repeat=3)),
        dtype=torch.long,
        device=cell.device,
    )
    # For primary-cell fractional point/centre coordinates, each component of
    # their difference lies in [-1,1].  This gives a rigorous singular-value
    # lower bound on the distance to an image cell.  Filtering here avoids
    # paying for the intentionally conservative cubic enumeration (27 images
    # for the ordinary W16 support rather than 125).
    integer_float = integer.to(dtype=cell.dtype)
    fractional_separation = (integer_float.abs() - 1.0).clamp_min(0.0)
    lower_bound = singular_minimum * torch.linalg.vector_norm(
        fractional_separation, dim=1
    )
    selected = lower_bound < float(maximum_cutoff)
    return integer_float[selected] @ cell


@dataclass(frozen=True)
class _PeriodicAOTile:
    start: int
    stop: int
    global_points: torch.Tensor
    plan: PaddedLocalGridBatches
    active_image_shell_pairs: int


def _padded_periodic_plan_from_coo(
    *,
    point: torch.Tensor,
    ao: torch.Tensor,
    value: torch.Tensor,
    gradient: torch.Tensor | None,
    point_count: int,
    nao: int,
    batch_size: int,
    point_order: torch.Tensor | None = None,
) -> PaddedLocalGridBatches:
    """Coalesce image-periodic COO AO values into local dense contractions."""

    if point_count <= 0 or batch_size <= 0 or point.numel() == 0:
        raise ValueError("periodic COO plan requires nonempty positive dimensions")
    batch_count = (point_count + batch_size - 1) // batch_size
    padded_count = batch_count * batch_size
    if point_order is None:
        point_order = torch.arange(
            point_count, dtype=torch.long, device=point.device
        )
    if point_order.shape != (point_count,):
        raise ValueError("periodic point order has the wrong shape")
    point_rank = torch.empty_like(point_order)
    point_rank[point_order] = torch.arange(
        point_count, dtype=torch.long, device=point.device
    )
    entry_rank = point_rank[point]
    entry_batch = torch.div(entry_rank, batch_size, rounding_mode="floor")
    entry_row = entry_rank.remainder(batch_size)
    key = entry_batch * nao + ao
    unique_key, inverse = torch.unique(key, sorted=True, return_inverse=True)
    unique_batch = torch.div(unique_key, nao, rounding_mode="floor")
    counts = torch.bincount(unique_batch, minlength=batch_count)
    maximum_ao = ((int(counts.max()) + 31) // 32) * 32
    starts = counts.cumsum(0) - counts
    unique_column = torch.arange(
        len(unique_key), dtype=torch.long, device=point.device
    ) - starts[unique_batch]
    entry_column = unique_column[inverse]
    ao_indices = torch.zeros(
        batch_count, maximum_ao, dtype=torch.long, device=point.device
    )
    ao_mask = torch.zeros(
        batch_count, maximum_ao, dtype=torch.bool, device=point.device
    )
    ao_indices[unique_batch, unique_column] = unique_key.remainder(nao)
    ao_mask[unique_batch, unique_column] = True
    values = value.new_zeros(batch_count, batch_size, maximum_ao)
    flat_destination = (
        (entry_batch * batch_size + entry_row) * maximum_ao + entry_column
    )
    values.reshape(-1).index_add_(0, flat_destination, value)
    gradient_components = 0 if gradient is None else 3
    gradients = value.new_zeros(
        batch_count, batch_size, gradient_components, maximum_ao
    )
    if gradient is not None:
        for axis in range(3):
            # Axis is not the final contiguous dimension in [B,P,3,A], so
            # accumulate through an axis-major view and transpose afterward.
            axis_values = value.new_zeros(batch_count, batch_size, maximum_ao)
            axis_values.reshape(-1).index_add_(
                0, flat_destination, gradient[:, axis]
            )
            gradients[:, :, axis, :] = axis_values
    padded_points = torch.zeros(
        padded_count, dtype=torch.long, device=point.device
    )
    padded_points[:point_count] = point_order
    point_mask = torch.arange(padded_count, device=point.device) < point_count
    points = padded_points.reshape(batch_count, batch_size)
    point_mask = point_mask.reshape(batch_count, batch_size)
    valid_flat = torch.nonzero(point_mask.reshape(-1), as_tuple=False).flatten()
    plan = PaddedLocalGridBatches(
        points=points,
        point_mask=point_mask,
        ao_indices=ao_indices,
        ao_mask=ao_mask,
        values=values,
        gradients=gradients,
        point_count=point_count,
        nao=nao,
        batch_size=batch_size,
        valid_flat_indices=valid_flat,
        valid_points=points.reshape(-1).index_select(0, valid_flat),
    )
    # Repeated SCF contractions gather a local density block of shape
    # [group,batch,ao,ao].  Bucket point batches by their *active AO width*
    # before applying the scratch cap.  The former consecutive splitter let a
    # single wide neighborhood pad seven unrelated local batches; at W32 that
    # inflated 18.4 billion active AO-pair operations to 78.3 billion padded
    # operations.  Width bucketing changes only execution order and padding.
    # Point/AO membership and every contraction are identical.
    target_scratch_mib = float(
        os.environ.get("NAO_LOCAL_DENSITY_BUCKET_SCRATCH_MIB", "128")
    )
    if target_scratch_mib <= 0.0:
        raise ValueError("local density scratch budget must be positive")
    target_scratch_bytes = int(target_scratch_mib * 1024 * 1024)
    # A half payload is expanded to FP32 inside each contraction bucket.  Size
    # the transient budget from the arithmetic representation, not the
    # persistent storage representation.
    compute_element_size = 4 if value.dtype in {torch.float16, torch.bfloat16} else int(value.element_size())
    width_quantum = int(os.environ.get("NAO_LOCAL_AO_WIDTH_QUANTUM", "64"))
    if width_quantum <= 0:
        raise ValueError("local AO width quantum must be positive")
    active_width = plan.ao_mask.sum(1)
    padded_width = torch.div(
        active_width + width_quantum - 1,
        width_quantum,
        rounding_mode="floor",
    ) * width_quantum
    padded_width = padded_width.clamp(max=maximum_ao)

    def runtime_batch_limit(width: int) -> int:
        bytes_per_batch = max(
            1, 2 * width * width * compute_element_size
        )
        scratch_batches = target_scratch_bytes // bytes_per_batch
        if scratch_batches >= 64:
            return 64
        if scratch_batches >= 32:
            return 32
        if scratch_batches >= 16:
            return 16
        if scratch_batches >= 8:
            return 8
        if scratch_batches >= 4:
            return 4
        if scratch_batches >= 2:
            return 2
        return 1

    buckets = []
    for category in torch.unique(padded_width, sorted=True):
        width = int(category)
        selected = torch.nonzero(padded_width == category, as_tuple=False).flatten()
        maximum_runtime_batches = runtime_batch_limit(width)
        for start in range(0, len(selected), maximum_runtime_batches):
            chosen = selected[start : start + maximum_runtime_batches]
            bucket_points = plan.points.index_select(0, chosen)
            bucket_mask = plan.point_mask.index_select(0, chosen)
            bucket_valid_flat = torch.nonzero(
                bucket_mask.reshape(-1), as_tuple=False
            ).flatten()
            buckets.append(
                PaddedLocalGridBatches(
                    points=bucket_points,
                    point_mask=bucket_mask,
                    ao_indices=plan.ao_indices.index_select(0, chosen)[:, :width],
                    ao_mask=plan.ao_mask.index_select(0, chosen)[:, :width],
                    # Truncate before copying.  ``index_select(...)[..., :w]``
                    # leaves a narrow view backed by a maximum-width copy and
                    # therefore retains the very payload this bucketization is
                    # intended to remove.
                    values=plan.values[:, :, :width].index_select(0, chosen),
                    gradients=plan.gradients[:, :, :, :width].index_select(
                        0, chosen
                    ),
                    point_count=plan.point_count,
                    nao=plan.nao,
                    batch_size=plan.batch_size,
                    valid_flat_indices=bucket_valid_flat,
                    valid_points=bucket_points.reshape(-1).index_select(
                        0, bucket_valid_flat
                    ),
                    root_rows=chosen,
                )
            )
    if len(buckets) == 1 and int(buckets[0].values.shape[0]) == batch_count:
        # A single runtime shape needs no width-bucket indirection.  Preserve
        # the ordinary root payload contract (used by the simple tile API)
        # without retaining a duplicate child allocation.
        return plan
    # Runtime leaves own the width-trimmed payload.  Keep the spatial root as
    # a shape/topology descriptor only; otherwise arbitrary width selection
    # would retain both the maximum-width root and every compact leaf.  A
    # zero-stride one-element view preserves the topology shape needed by the
    # MD materializer without retaining the full floating storage.
    def shape_only(payload: torch.Tensor) -> torch.Tensor:
        return payload.new_empty(1).expand(payload.shape)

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
        density_buckets=tuple(buckets),
    )


def _spatial_order(coordinates: torch.Tensor) -> torch.Tensor:
    """Morton order used to keep each local AO union spatially compact."""

    minimum = coordinates.amin(0)
    span = (coordinates.amax(0) - minimum).clamp_min(1.0e-12)
    quantized = (((coordinates - minimum) / span) * 1023.0).long().clamp(0, 1023)

    def spread(value: torch.Tensor) -> torch.Tensor:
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


class PeriodicCompactAODensityMap:
    """Tile-local Gamma-point AO density map with explicit image sums.

    ``basis`` is one primary-cell Gaussian basis.  For each mesh tile, every
    compactly overlapping lattice image is evaluated and contributions with
    the same primary-cell AO index are coalesced.  Only the active AO union of
    the current tile is contracted, keeping useful work bounded as a cell is
    replicated at fixed density.
    """

    def __init__(
        self,
        basis,
        centers: torch.Tensor,
        mesh: PeriodicPoissonMesh,
        cutoffs: torch.Tensor,
        switch_widths: torch.Tensor,
        *,
        coordinate_tile_points: int = 4096,
        contraction_tile_points: int = 64,
        image_translations: torch.Tensor | None = None,
    ):
        if centers.ndim != 2 or centers.shape[-1] != 3:
            raise ValueError("periodic AO centers must have shape [atom,3]")
        if coordinate_tile_points <= 0 or contraction_tile_points <= 0:
            raise ValueError("periodic coordinate/contraction tiles must be positive")
        if len(cutoffs) != len(basis.shells) or len(switch_widths) != len(
            basis.shells
        ):
            raise ValueError("periodic AO shell controls have the wrong length")
        self.basis = basis
        self.centers = centers
        self.mesh = mesh
        self.cutoffs = cutoffs
        self.switch_widths = switch_widths
        self.coordinate_tile_points = int(coordinate_tile_points)
        self.contraction_tile_points = int(contraction_tile_points)
        self.image_translations = (
            periodic_image_translations(
                mesh.cell, float(cutoffs.max().detach())
            )
            if image_translations is None
            else image_translations.to(dtype=centers.dtype, device=centers.device)
        )
        if self.image_translations.ndim != 2 or self.image_translations.shape[1] != 3:
            raise ValueError("periodic image translations must have shape [image,3]")
        self.coordinate_order = _spatial_order(mesh.coordinates)
        self.last_work_counts: dict[str, int | float] = {}

    @property
    def point_count(self) -> int:
        return self.mesh.point_count

    @property
    def nao(self) -> int:
        return int(self.basis.nao)

    def _ranges(self) -> Iterator[tuple[int, int]]:
        for start in range(0, self.point_count, self.coordinate_tile_points):
            yield start, min(self.point_count, start + self.coordinate_tile_points)

    def _tile(self, start: int, stop: int, *, want_gradient: bool) -> _PeriodicAOTile:
        global_points = self.coordinate_order[start:stop]
        coordinates = self.mesh.coordinates.index_select(0, global_points)
        point_parts = []
        ao_parts = []
        value_parts = []
        gradient_parts = []
        active_pairs = 0
        for translation in self.image_translations:
            shifted = coordinates - translation
            plan = build_compact_shell_plan(
                self.basis,
                self.centers,
                shifted,
                self.cutoffs,
                self.switch_widths,
            )
            if plan.active_point_shell_pairs == 0:
                continue
            blocks = eval_compact_gaussian(
                self.basis,
                self.centers,
                shifted,
                plan,
                want_gradient=want_gradient,
            )
            point, ao, value, gradient = compact_blocks_to_coo(
                self.basis, blocks
            )
            if point.numel() == 0:
                continue
            point_parts.append(point)
            ao_parts.append(ao)
            value_parts.append(value)
            if want_gradient:
                gradient_parts.append(gradient)
            active_pairs += plan.active_point_shell_pairs
        if not point_parts:
            raise RuntimeError("periodic AO tile has no active compact functions")
        point = torch.cat(point_parts)
        ao = torch.cat(ao_parts)
        value = torch.cat(value_parts)
        gradient = torch.cat(gradient_parts) if want_gradient else None
        padded = _padded_periodic_plan_from_coo(
            point=point,
            ao=ao,
            value=value,
            gradient=gradient,
            point_count=stop - start,
            nao=self.nao,
            batch_size=min(self.contraction_tile_points, stop - start),
        )
        return _PeriodicAOTile(
            start=start,
            stop=stop,
            global_points=global_points,
            plan=padded,
            active_image_shell_pairs=active_pairs,
        )

    @staticmethod
    def _local_density(density: torch.Tensor, tile: _PeriodicAOTile) -> torch.Tensor:
        return contract_density_padded(density, tile.plan)

    def density(self, density: torch.Tensor) -> torch.Tensor:
        if density.shape != (self.nao, self.nao):
            raise ValueError("periodic density matrix has the wrong shape")
        result = density.new_empty(self.point_count)
        pair_work = 0
        active_width_sum = 0
        maximum_width = 0
        active_image_shell_pairs = 0
        for start, stop in self._ranges():
            tile = self._tile(start, stop, want_gradient=False)
            local_density = self._local_density(density, tile)
            result.index_copy_(0, tile.global_points, local_density)
            active_points = tile.plan.point_mask.sum(1)
            active_width = tile.plan.ao_mask.sum(1)
            pair_work += int((active_points * active_width.square()).sum())
            active_width_sum += int((active_points * active_width).sum())
            maximum_width = max(maximum_width, int(active_width.max()))
            active_image_shell_pairs += tile.active_image_shell_pairs
        self.last_work_counts = {
            "mesh_points": self.point_count,
            "nao": self.nao,
            "image_count": int(len(self.image_translations)),
            "active_image_shell_pairs": active_image_shell_pairs,
            "local_pair_work": pair_work,
            "mean_active_ao": active_width_sum / self.point_count,
            "maximum_active_ao": maximum_width,
        }
        return result

    def density_and_gradient(
        self, density: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Periodic compact-AO density and Cartesian spatial gradient."""

        if density.shape != (self.nao, self.nao):
            raise ValueError("periodic density matrix has the wrong shape")
        rho_result = density.new_empty(self.point_count)
        gradient_result = density.new_empty(self.point_count, 3)
        for start, stop in self._ranges():
            tile = self._tile(start, stop, want_gradient=True)
            # The root plan intentionally carries no payload once its local
            # density buckets have been materialized.  Contract through the
            # bucket-aware grouped primitive even for one density rather than
            # reading the root's shape-only storage.
            local_rho, local_gradient = (
                contract_density_first_jet_groups_padded(
                    density.unsqueeze(0), tile.plan
                )
            )
            local_rho = local_rho.squeeze(0)
            local_gradient = local_gradient.squeeze(0)
            rho_result.index_copy_(0, tile.global_points, local_rho)
            gradient_result.index_copy_(0, tile.global_points, local_gradient)
        return rho_result, gradient_result

    def density_and_gradient_groups(
        self, densities: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate several density matrices through one AO-tile traversal.

        The compact AO values and gradients depend only on the geometry.  A
        teacher-density control variate therefore should not rebuild them for
        the projected and reference densities separately.  This grouped path
        shares exactly those geometry intermediates while retaining an
        independent differentiable density contraction for every leading
        row.
        """

        if densities.ndim != 3 or densities.shape[1:] != (self.nao, self.nao):
            raise ValueError("grouped periodic density matrices have the wrong shape")
        group_count = int(densities.shape[0])
        rho_result = densities.new_empty(group_count, self.point_count)
        gradient_result = densities.new_empty(group_count, self.point_count, 3)
        for start, stop in self._ranges():
            tile = self._tile(start, stop, want_gradient=True)
            rho, gradient = contract_density_first_jet_groups_padded(
                densities, tile.plan
            )
            rho_result.index_copy_(1, tile.global_points, rho)
            gradient_result.index_copy_(1, tile.global_points, gradient)
        return rho_result, gradient_result

    def density_and_gradient_tiles(self, density: torch.Tensor):
        """Yield spatially ordered density/gradient tiles with live AO graphs.

        The iterator is the bounded-memory authority path for fixed-density
        GGA target generation.  Consumers must finish each tile's reverse
        before requesting the next tile; no full-mesh graph is retained.
        """

        if density.shape != (self.nao, self.nao):
            raise ValueError("periodic density matrix has the wrong shape")
        for start, stop in self._ranges():
            tile = self._tile(start, stop, want_gradient=True)
            local_rho, local_gradient = (
                contract_density_first_jet_groups_padded(
                    density.unsqueeze(0), tile.plan
                )
            )
            yield (
                tile.global_points,
                local_rho.squeeze(0),
                local_gradient.squeeze(0),
            )

    def adjoint(self, point_coefficients: torch.Tensor) -> torch.Tensor:
        if point_coefficients.shape != (self.point_count,):
            raise ValueError("periodic point coefficients have the wrong shape")
        result = point_coefficients.new_zeros(self.nao, self.nao)
        for start, stop in self._ranges():
            tile = self._tile(start, stop, want_gradient=False)
            plan = tile.plan
            coefficient = point_coefficients.index_select(0, tile.global_points)
            if plan.density_buckets:
                # Width-bucketed roots deliberately retain only shape-only
                # views of their floating AO payload.  Contracting those
                # views directly produced uninitialized Hartree operators
                # after the bounded-locality memory rewrite.  Reuse the
                # bucket-aware local-potential transpose, which traverses the
                # real leaf payloads and is exactly the adjoint of the grouped
                # density contraction above.
                result.add_(
                    assemble_local_potential_padded(
                        plan,
                        torch.ones_like(coefficient),
                        coefficient,
                        accumulation_backend="torch",
                    )
                )
                continue
            padded_coefficient = coefficient[plan.points] * plan.point_mask
            local = torch.einsum(
                "bpa,bp,bpc->bac",
                plan.values,
                padded_coefficient,
                plan.values,
            )
            for batch in range(local.shape[0]):
                selected = plan.ao_mask[batch]
                index = plan.ao_indices[batch, selected]
                result[index[:, None], index[None, :]] += local[
                    batch, selected, :
                ][:, selected]
        return result

    def stationary_force_from_potential(
        self,
        density: torch.Tensor,
        point_potential: torch.Tensor,
        *,
        volume_element: float,
        create_graph: bool = False,
    ) -> torch.Tensor:
        """Analytic fixed-density force ``-d <rho,V> / dR``.

        The potential is held stationary.  Each tile is differentiated and
        released independently, so no graph spans the periodic mesh.
        """

        if not self.centers.requires_grad:
            raise ValueError("periodic force centers must require gradients")
        if point_potential.shape != (self.point_count,):
            raise ValueError("periodic force potential has the wrong shape")
        force = torch.zeros_like(self.centers)
        for start, stop in self._ranges():
            tile = self._tile(start, stop, want_gradient=False)
            rho = self._local_density(density, tile)
            scalar = float(volume_element) * torch.dot(
                rho, point_potential.index_select(0, tile.global_points)
            )
            (gradient,) = torch.autograd.grad(
                scalar,
                self.centers,
                create_graph=create_graph,
                retain_graph=False,
            )
            force = force - gradient
        return force


@dataclass(frozen=True)
class PeriodicGridPoissonResult:
    energy: torch.Tensor
    fock: torch.Tensor
    density: torch.Tensor
    potential: torch.Tensor
    integrated_electrons: torch.Tensor
    removed_mean_density: torch.Tensor


class NoAuxPeriodicGridElectrostatics:
    """Variational periodic Hartree functional on a streamed compact AO map."""

    def __init__(
        self,
        density_map: PeriodicCompactAODensityMap,
        mesh: PeriodicPoissonMesh,
        *,
        remove_density_mean: bool = False,
    ):
        if density_map.point_count != mesh.point_count:
            raise ValueError("periodic AO and Poisson meshes disagree")
        self.density_map = density_map
        self.mesh = mesh
        self.poisson = PeriodicFFTPoisson(mesh)
        self.remove_density_mean = bool(remove_density_mean)
        self.last_result: PeriodicGridPoissonResult | None = None

    def energy_fock(self, density: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rho = self.density_map.density(density)
        mean = rho.mean() if self.remove_density_mean else rho.new_zeros(())
        source = rho - mean
        potential = self.poisson.potential(source)
        dvol = self.mesh.volume_element
        energy = 0.5 * dvol * torch.dot(source, potential)
        # The adjoint of mean removal is immaterial because G sets the
        # constant potential mode to exactly zero.
        fock = self.density_map.adjoint(dvol * potential)
        self.last_result = PeriodicGridPoissonResult(
            energy=energy,
            fock=fock,
            density=rho,
            potential=potential,
            integrated_electrons=dvol * rho.sum(),
            removed_mean_density=mean,
        )
        return energy, fock

    def stationary_force(
        self,
        density: torch.Tensor,
        *,
        create_graph: bool = False,
    ) -> torch.Tensor:
        with torch.no_grad():
            rho = self.density_map.density(density)
            if self.remove_density_mean:
                rho = rho - rho.mean()
            potential = self.poisson.potential(rho)
        return self.density_map.stationary_force_from_potential(
            density,
            potential,
            volume_element=self.mesh.volume_element,
            create_graph=create_graph,
        )
