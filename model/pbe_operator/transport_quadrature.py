"""Measure-consistent transport quadrature for atom-centred XC grids.

The reference atom grids already contain the radial and angular
measure.  A transport therefore multiplies those weights by the *ratio* of
the transported measure to the reference measure and then recomputes the
molecular Becke partition at the transported nodes.

This module deliberately keeps the transport geometry separate from the XC
model.  It supplies three provenance controls:

``sampling``
    Move nodes, keep the reference atomic measure, and recompute Becke.
``pushforward``
    Move nodes, apply the transport Jacobian, but retain the parent-node Becke
    partition.  This isolates the pushforward measure.
``complete``
    Move nodes, apply the transport Jacobian, and recompute Becke at the moved
    nodes.  This is the production measure-consistent quadrature.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Literal, Sequence

import torch
from torch.nn import functional as F

from model.pbe_operator.electronic_precision import (
    require_physical_dtype,
)
from model.grids.becke import (
    becke_partition_weights_components,
    becke_partition_weights,
    becke_partition_weights_local,
    becke_partition_weights_radius,
)

__all__ = [
    "BeckeVJP",
    "MergedTransportGrid",
    "TransportGrid",
    "TransportMeasureMode",
    "TransportPatch",
    "assemble_transport_grid",
    "assemble_transport_patch",
    "becke_value_and_vjp",
    "merge_transport_grids",
    "normalize_transport_block_multipliers",
    "point_coordinate_partials",
    "point_energy_partials",
    "real_spherical_harmonics",
    "spherical_exponential_map",
    "spherical_harmonic_projection",
    "spherical_tangent_modes",
    "spherical_transport_area_jacobian",
    "transport_jacobian_vjp",
    "transport_stability_loss",
    "trajectory_transport_loss",
]


TransportMeasureMode = Literal["sampling", "pushforward", "complete"]


@dataclass(frozen=True)
class TransportGrid:
    """A transported molecular quadrature and its separated measure factors."""

    coordinates: torch.Tensor
    reference_coordinates: torch.Tensor
    reference_atomic_weights: torch.Tensor
    pushed_atomic_weights: torch.Tensor
    radial_jacobian: torch.Tensor
    angular_jacobian: torch.Tensor
    transport_jacobian: torch.Tensor
    partition: torch.Tensor
    grid_weights: torch.Tensor
    measure_mode: TransportMeasureMode


@dataclass(frozen=True)
class TransportPatch:
    """One fixed-reference transported micro-grid used by a T3 patch."""

    coordinates: torch.Tensor
    reference_coordinates: torch.Tensor
    reference_weights: torch.Tensor
    transport_jacobian: torch.Tensor
    parent_atoms: torch.Tensor
    partition: torch.Tensor
    grid_weights: torch.Tensor


@dataclass(frozen=True)
class MergedTransportGrid:
    """Atom-contiguous base and patch points for XC feature construction."""

    coordinates: torch.Tensor
    grid_weights: torch.Tensor
    parent_atoms: torch.Tensor
    atomic_grid_sizes: torch.Tensor
    source_kind: torch.Tensor


@dataclass(frozen=True)
class BeckeVJP:
    """Becke values and partial VJPs with nodes and nuclei independent."""

    values: torch.Tensor
    coordinate_gradient: torch.Tensor
    nuclear_gradient: torch.Tensor


def _point_factor(
    value: torch.Tensor | None,
    *,
    points: int,
    point_blocks: torch.Tensor,
    reference: torch.Tensor,
) -> torch.Tensor:
    if value is None:
        return torch.ones(points, dtype=reference.dtype, device=reference.device)
    value = torch.as_tensor(value, dtype=reference.dtype, device=reference.device)
    if value.shape == (points,):
        return value
    if value.ndim == 1 and int(point_blocks.max()) < len(value):
        return value[point_blocks]
    raise ValueError(
        f"transport Jacobian must be point- or block-resolved; received {tuple(value.shape)}"
    )


def normalize_transport_block_multipliers(
    point_weights: torch.Tensor,
    raw_multipliers: torch.Tensor,
    point_blocks: torch.Tensor,
    block_atoms: torch.Tensor,
    atoms: int,
) -> torch.Tensor:
    """Normalize fixed positive shell multipliers to preserve atomic mass.

    The same raw shared coefficients are used at every geometry, while the
    normalization is recomputed from the live pushforward/Becke weights.
    This is the runtime counterpart of
    :func:`fit_bounded_shared_block_multipliers`.
    """

    blocks = len(block_atoms)
    if raw_multipliers.shape != (blocks,):
        raise ValueError("raw transport multipliers do not match blocks")
    if bool(torch.any(raw_multipliers < 0)):
        raise ValueError("raw transport multipliers must be nonnegative")
    block_mass = point_weights.new_zeros(blocks)
    block_mass.index_add_(0, point_blocks, point_weights)
    atom_mass = point_weights.new_zeros(atoms)
    atom_mass.index_add_(0, block_atoms, block_mass)
    changed_atom_mass = point_weights.new_zeros(atoms)
    changed_atom_mass.index_add_(0, block_atoms, block_mass * raw_multipliers)
    if bool(torch.any(changed_atom_mass <= 0)):
        raise ValueError("every atom must retain positive quadrature mass")
    return raw_multipliers * (atom_mass[block_atoms] / changed_atom_mass[block_atoms])


def assemble_transport_grid(
    template: Any,
    positions: torch.Tensor,
    transported_coordinates: torch.Tensor,
    *,
    radial_jacobian: torch.Tensor | None = None,
    angular_jacobian: torch.Tensor | None = None,
    atomic_weights: torch.Tensor | None = None,
    measure_mode: TransportMeasureMode = "complete",
) -> TransportGrid:
    """Assemble nodes, pushforward measure, and the exact Becke partition.

    ``template.raw_weights`` already contains the reference radial ``r^2 dr``
    and angular weights.  Consequently only the dimensionless Jacobian ratio
    supplied by the transport is applied here.
    """

    if measure_mode not in {"sampling", "pushforward", "complete"}:
        raise ValueError(f"unknown transport measure mode {measure_mode!r}")
    reference_coordinates = positions[template.parent_atoms] + template.offsets
    if transported_coordinates.shape != reference_coordinates.shape:
        raise ValueError("transported coordinates do not match the template")
    points = len(reference_coordinates)
    angular = _point_factor(
        angular_jacobian,
        points=points,
        point_blocks=template.point_blocks,
        reference=positions,
    )
    if atomic_weights is None:
        radial = _point_factor(
            radial_jacobian,
            points=points,
            point_blocks=template.point_blocks,
            reference=positions,
        )
        direct_atomic_weights = None
    else:
        direct_atomic_weights = torch.as_tensor(
            atomic_weights,
            dtype=positions.dtype,
            device=positions.device,
        )
        if direct_atomic_weights.shape != (points,):
            raise ValueError(
                "native atomic quadrature weights must be point-resolved"
            )
        if not bool(torch.isfinite(direct_atomic_weights).all()):
            raise ValueError(
                "native atomic quadrature weights must be finite"
            )
        # Retain a dimensionless ratio in the diagnostic TransportGrid
        # contract, but do not reconstruct the native measure through a
        # parent-grid multiplication.  Some valid Lebedev rules (including
        # 74 points) have signed angular weights.  The learned/native radial
        # measure must therefore preserve the sign of the fixed parent rule,
        # rather than making every total atomic weight positive.
        # Native atomic weights already carry any angular transport Jacobian
        # (spherical_density_transport multiplies the weights by 1/rho);
        # divide it out so the radial ratio is compared with the declared one
        # and the angular factor is applied exactly once below.
        radial = direct_atomic_weights / (template.raw_weights * angular)
        if bool(torch.any(radial <= 0)):
            raise ValueError(
                "native atomic weights must preserve the parent angular "
                "weight signs through a positive radial measure ratio"
            )
        if radial_jacobian is not None:
            declared = _point_factor(
                radial_jacobian,
                points=points,
                point_blocks=template.point_blocks,
                reference=positions,
            )
            if not torch.allclose(
                declared,
                radial,
                rtol=2.0e-6,
                atol=2.0e-8,
            ):
                raise ValueError(
                    "native atomic weights and declared measure ratio differ"
                )
    jacobian = radial * angular
    if bool(torch.any(jacobian <= 0)):
        raise ValueError("transport Jacobian must be strictly positive")

    partition_coordinates = (
        transported_coordinates
        if measure_mode in {"sampling", "complete"}
        else reference_coordinates
    )
    # Becke owns its point tiling and places a checkpoint around each tile.
    # An outer checkpoint would replay all tiles before consuming any of their
    # gradients, recreating the O(Ngrid*Natom^2) activation peak at W30.
    local_becke_cutoff_angstrom = float(
        os.environ.get("NAO_LOCAL_BECKE_CUTOFF_ANGSTROM", "0")
    )
    local_becke_neighbors = int(
        os.environ.get("NAO_LOCAL_BECKE_NEIGHBORS", "0")
    )
    component_becke_cutoff_angstrom = float(
        os.environ.get("NAO_BECKE_COMPONENT_LINK_CUTOFF_ANGSTROM", "0")
    )
    # Exact force training differentiates the partition twice.  Its peak is
    # set by the checkpoint replay tile, not by the final O(Ngrid) weights.
    # Keep the production default, while allowing the batched-training plan
    # to trade a few additional launches for a bounded second-order peak.
    becke_maximum_work_entries = int(
        os.environ.get("NAO_BECKE_MAXIMUM_WORK_ENTRIES", "750000")
    )
    if becke_maximum_work_entries < 1:
        raise ValueError("NAO_BECKE_MAXIMUM_WORK_ENTRIES must be positive")
    if component_becke_cutoff_angstrom > 0.0:
        partition = becke_partition_weights_components(
            partition_coordinates,
            positions,
            template.parent_atoms,
            template.a_matrix,
            link_cutoff_bohr=(
                component_becke_cutoff_angstrom / 0.529177210903
            ),
        )
    elif local_becke_cutoff_angstrom > 0.0:
        partition = becke_partition_weights_radius(
            partition_coordinates,
            positions,
            template.parent_atoms,
            template.a_matrix,
            cutoff_bohr=local_becke_cutoff_angstrom / 0.529177210903,
            maximum_work_entries=becke_maximum_work_entries,
        )
    elif 0 < local_becke_neighbors < int(positions.shape[0]):
        partition = becke_partition_weights_local(
            partition_coordinates,
            positions,
            template.parent_atoms,
            template.a_matrix,
            maximum_neighbors=local_becke_neighbors,
            maximum_work_entries=becke_maximum_work_entries,
        )
    else:
        partition = becke_partition_weights(
            partition_coordinates,
            positions,
            template.parent_atoms,
            template.a_matrix,
        )
    applied_jacobian = torch.ones_like(jacobian) if measure_mode == "sampling" else jacobian
    pushed_atomic_weights = (
        template.raw_weights * applied_jacobian
        if direct_atomic_weights is None or measure_mode == "sampling"
        else direct_atomic_weights * angular
    )
    weights = pushed_atomic_weights * partition
    return TransportGrid(
        coordinates=transported_coordinates,
        reference_coordinates=reference_coordinates,
        reference_atomic_weights=template.raw_weights,
        pushed_atomic_weights=pushed_atomic_weights,
        radial_jacobian=radial,
        angular_jacobian=angular,
        transport_jacobian=jacobian,
        partition=partition,
        grid_weights=weights,
        measure_mode=measure_mode,
    )


def assemble_transport_patch(
    reference_offsets: torch.Tensor,
    reference_weights: torch.Tensor,
    parent_atoms: torch.Tensor,
    positions: torch.Tensor,
    transported_offsets: torch.Tensor,
    transport_jacobian: torch.Tensor,
    a_matrix: torch.Tensor,
) -> TransportPatch:
    """Assemble one complete-measure T3 micro-grid.

    Patch nodes never inherit the parent-grid weights. They carry their own
    fixed reference measure and a declared transport Jacobian, followed by an
    exact Becke repartition at the moved coordinates.
    """

    points = len(reference_offsets)
    if reference_offsets.shape != (points, 3):
        raise ValueError("patch reference offsets must be Cartesian")
    if transported_offsets.shape != reference_offsets.shape:
        raise ValueError("patch transported offsets must match the reference")
    if reference_weights.shape != (points,):
        raise ValueError("patch reference weights must be point resolved")
    if parent_atoms.shape != (points,):
        raise ValueError("patch parent atoms must be point resolved")
    if transport_jacobian.shape != (points,):
        raise ValueError("patch Jacobian must be point resolved")
    if bool(torch.any(reference_weights <= 0)):
        raise ValueError("patch reference weights must be positive")
    if bool(torch.any(transport_jacobian <= 0)):
        raise ValueError("patch Jacobian must be positive")
    reference_coordinates = positions[parent_atoms] + reference_offsets
    coordinates = positions[parent_atoms] + transported_offsets
    partition = becke_partition_weights(coordinates, positions, parent_atoms, a_matrix)
    weights = reference_weights * transport_jacobian * partition
    return TransportPatch(
        coordinates=coordinates,
        reference_coordinates=reference_coordinates,
        reference_weights=reference_weights,
        transport_jacobian=transport_jacobian,
        parent_atoms=parent_atoms,
        partition=partition,
        grid_weights=weights,
    )


def merge_transport_grids(
    base: TransportGrid,
    base_parent_atoms: torch.Tensor,
    patches: Sequence[TransportPatch],
    *,
    atoms: int,
) -> MergedTransportGrid:
    """Merge a base transport and T3 patches in atom-contiguous order."""

    if base_parent_atoms.shape != (len(base.coordinates),):
        raise ValueError("base parent atoms do not match base points")
    coordinates = [base.coordinates]
    weights = [base.grid_weights]
    parents = [base_parent_atoms]
    kinds = [
        torch.zeros(
            len(base.coordinates),
            dtype=torch.long,
            device=base.coordinates.device,
        )
    ]
    for index, patch in enumerate(patches, start=1):
        coordinates.append(patch.coordinates)
        weights.append(patch.grid_weights)
        parents.append(patch.parent_atoms)
        kinds.append(
            torch.full(
                (len(patch.coordinates),),
                index,
                dtype=torch.long,
                device=base.coordinates.device,
            )
        )
    coordinate = torch.cat(coordinates)
    weight = torch.cat(weights)
    parent = torch.cat(parents)
    kind = torch.cat(kinds)
    if bool(torch.any((parent < 0) | (parent >= atoms))):
        raise ValueError("transport parent atom is out of range")
    # Sorting only by parent retains the deterministic order within each
    # base/patch source on supported stable Torch versions.
    order = torch.argsort(parent, stable=True)
    parent = parent[order]
    sizes = torch.bincount(parent, minlength=atoms)
    return MergedTransportGrid(
        coordinates=coordinate[order],
        grid_weights=weight[order],
        parent_atoms=parent,
        atomic_grid_sizes=sizes,
        source_kind=kind[order],
    )


def becke_value_and_vjp(
    grid_coordinates: torch.Tensor,
    atom_coordinates: torch.Tensor,
    parent_atoms: torch.Tensor,
    a_matrix: torch.Tensor,
    cotangent: torch.Tensor,
    *,
    create_graph: bool = False,
) -> BeckeVJP:
    """Return exact Becke values and independent node/nuclear VJPs.

    Treating nodes and nuclei as independent here makes the dependency
    explicit.  A transport model composes these partials with its node VJP.
    """

    coordinates = grid_coordinates
    atoms = atom_coordinates
    if not coordinates.requires_grad:
        coordinates = coordinates.detach().clone().requires_grad_(True)
    if not atoms.requires_grad:
        atoms = atoms.detach().clone().requires_grad_(True)
    values = becke_partition_weights(coordinates, atoms, parent_atoms, a_matrix)
    probe = torch.as_tensor(cotangent, dtype=values.dtype, device=values.device)
    if probe.shape != values.shape:
        raise ValueError("Becke cotangent must match the point weights")
    coordinate_gradient, nuclear_gradient = torch.autograd.grad(
        torch.sum(values * probe),
        (coordinates, atoms),
        create_graph=create_graph,
        # ``values`` are part of the public result and callers may contract
        # them again for an independent reference or downstream force term.
        retain_graph=True,
    )
    return BeckeVJP(
        values=values,
        coordinate_gradient=coordinate_gradient,
        nuclear_gradient=nuclear_gradient,
    )


def point_energy_partials(
    point_energy_density: torch.Tensor,
    grid_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return total energy, point contributions, and ``dE/d epsilon_q``."""

    physical_dtype = require_physical_dtype("quadrature weights", grid_weights)
    density = point_energy_density.to(dtype=physical_dtype)
    if density.shape != grid_weights.shape:
        raise ValueError("point energy density and weights must match")
    contribution = density * grid_weights
    return (
        contribution.sum(dtype=physical_dtype),
        contribution,
        grid_weights,
    )


def point_coordinate_partials(
    energy: torch.Tensor,
    grid_coordinates: torch.Tensor,
    *,
    create_graph: bool = False,
) -> torch.Tensor:
    """Return the partial ``dE/dx_q`` for independently represented nodes."""

    if not grid_coordinates.requires_grad:
        raise ValueError("grid_coordinates must require gradients for point partials")
    (gradient,) = torch.autograd.grad(
        energy,
        grid_coordinates,
        create_graph=create_graph,
        retain_graph=create_graph,
    )
    return gradient


def real_spherical_harmonics(
    directions: torch.Tensor,
    maximum_degree: int,
) -> torch.Tensor:
    """Low-order real solid-harmonic modes restricted to the unit sphere.

    The normalization is intentionally uniform rather than spectroscopic:
    learned coefficients absorb fixed mode scales, while the degree/order and
    parity are exact.  Modes are ordered by degree, with 3, 5, and 7 channels
    for ``l=1,2,3``.
    """

    if maximum_degree not in {1, 2, 3}:
        raise ValueError("angular transport currently supports L=1,2,3")
    u = directions / torch.linalg.vector_norm(directions, dim=-1, keepdim=True).clamp_min(1e-15)
    x, y, z = u.unbind(dim=-1)
    modes = [x, y, z]
    if maximum_degree >= 2:
        modes.extend(
            (
                x * y,
                y * z,
                z * x,
                0.5 * (x.square() - y.square()),
                0.5 * (3.0 * z.square() - 1.0),
            )
        )
    if maximum_degree >= 3:
        modes.extend(
            (
                y * (3.0 * x.square() - y.square()),
                x * y * z,
                y * (5.0 * z.square() - 1.0),
                z * (5.0 * z.square() - 3.0),
                x * (5.0 * z.square() - 1.0),
                z * (x.square() - y.square()),
                x * (x.square() - 3.0 * y.square()),
            )
        )
    return torch.stack(modes, dim=-1)


def spherical_harmonic_projection(
    values: torch.Tensor,
    directions: torch.Tensor,
    weights: torch.Tensor,
    *,
    maximum_degree: int = 3,
    ridge: float = 1e-12,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Weighted least-squares projection and power by angular degree.

    ``values`` may have trailing response channels.  The returned coefficient
    matrix has harmonic mode first; power sums over order ``m`` and all
    trailing value channels.
    """

    if values.shape[0] != directions.shape[0]:
        raise ValueError("spherical samples and values do not align")
    weight = torch.as_tensor(weights, dtype=directions.dtype, device=directions.device)
    if weight.shape != (len(directions),):
        raise ValueError("spherical weights must be point-resolved")
    harmonics = real_spherical_harmonics(directions, maximum_degree)
    design = torch.cat(
        (
            torch.ones(
                len(directions),
                1,
                dtype=directions.dtype,
                device=directions.device,
            ),
            harmonics,
        ),
        dim=-1,
    )
    square_root = weight.clamp_min(0).sqrt().unsqueeze(-1)
    weighted_design = design * square_root
    flat_values = values.reshape(len(values), -1)
    weighted_values = flat_values * square_root
    gram = weighted_design.mT @ weighted_design
    gram = gram + float(ridge) * torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    coefficients = torch.linalg.solve(gram, weighted_design.mT @ weighted_values)
    power: dict[int, torch.Tensor] = {0: coefficients[0].square().sum()}
    offset = 1
    for degree in range(1, maximum_degree + 1):
        width = 2 * degree + 1
        power[degree] = coefficients[offset : offset + width].square().sum()
        offset += width
    return coefficients.reshape((coefficients.shape[0],) + values.shape[1:]), power


def spherical_tangent_modes(
    directions: torch.Tensor,
    maximum_degree: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return gradient- and curl-type tangent modes on ``S^2``."""

    u = directions / torch.linalg.vector_norm(directions, dim=-1, keepdim=True).clamp_min(1e-15)

    def values(vector: torch.Tensor) -> torch.Tensor:
        return real_spherical_harmonics(vector.unsqueeze(0), maximum_degree).squeeze(0)

    jacobian = torch.func.vmap(torch.func.jacrev(values))(u)
    radial = torch.einsum("pmx,px->pm", jacobian, u)
    gradient = jacobian - radial.unsqueeze(-1) * u.unsqueeze(1)
    curl = torch.cross(u.unsqueeze(1).expand_as(gradient), gradient, dim=-1)
    return gradient, curl


def spherical_exponential_map(
    directions: torch.Tensor,
    tangent: torch.Tensor,
    *,
    maximum_displacement: float | None = None,
) -> torch.Tensor:
    """Map tangent vectors to ``S^2`` with the spherical exponential."""

    u = directions / torch.linalg.vector_norm(directions, dim=-1, keepdim=True).clamp_min(1e-15)
    tangent = tangent - (tangent * u).sum(dim=-1, keepdim=True) * u
    norm_squared = tangent.square().sum(dim=-1, keepdim=True)
    if maximum_displacement is not None:
        maximum = max(float(maximum_displacement), 1e-15)
        safe_norm = torch.sqrt(norm_squared.clamp_min(1e-16))
        ratio = maximum * torch.tanh(safe_norm / maximum) / safe_norm
        series = (
            1.0
            - norm_squared / (3.0 * maximum**2)
            + 2.0 * norm_squared.square() / (15.0 * maximum**4)
        )
        tangent = tangent * torch.where(norm_squared < 1e-8, series, ratio)
        norm_squared = tangent.square().sum(dim=-1, keepdim=True)
    safe_norm = torch.sqrt(norm_squared.clamp_min(1e-16))
    cosine = torch.where(
        norm_squared < 1e-8,
        1.0 - 0.5 * norm_squared + norm_squared.square() / 24.0,
        torch.cos(safe_norm),
    )
    sinc = torch.where(
        norm_squared < 1e-8,
        1.0 - norm_squared / 6.0 + norm_squared.square() / 120.0,
        torch.sin(safe_norm) / safe_norm,
    )
    mapped = cosine * u + sinc * tangent
    return mapped / torch.linalg.vector_norm(mapped, dim=-1, keepdim=True).clamp_min(1e-15)


def _stable_tangent_frame(direction: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    axes = torch.eye(3, dtype=direction.dtype, device=direction.device)
    axis = axes[torch.argmin(direction.abs())]
    first = torch.cross(direction, axis, dim=-1)
    first = first / torch.linalg.vector_norm(first).clamp_min(1e-15)
    second = torch.cross(direction, first, dim=-1)
    return first, second


def spherical_transport_area_jacobian(
    directions: torch.Tensor,
    gradient_coefficients: torch.Tensor,
    curl_coefficients: torch.Tensor,
    *,
    maximum_degree: int,
    maximum_displacement: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply a tangent harmonic warp and return its exact area Jacobian.

    The Jacobian is the area of two transported orthonormal tangent vectors.
    ``torch.func`` keeps the result differentiable with respect to the
    coefficients, so Fock-loss and force-loss training see the measure term.
    """

    expected_modes = sum(2 * degree + 1 for degree in range(1, maximum_degree + 1))
    if gradient_coefficients.shape != directions.shape[:-1] + (expected_modes,):
        raise ValueError("gradient harmonic coefficients have the wrong shape")
    if curl_coefficients.shape != gradient_coefficients.shape:
        raise ValueError("curl harmonic coefficients have the wrong shape")

    def map_one(
        direction: torch.Tensor,
        gradient_coefficient: torch.Tensor,
        curl_coefficient: torch.Tensor,
    ) -> torch.Tensor:
        gradient, curl = spherical_tangent_modes(direction.unsqueeze(0), maximum_degree)
        tangent = torch.einsum("m,mx->x", gradient_coefficient, gradient.squeeze(0)) + torch.einsum(
            "m,mx->x", curl_coefficient, curl.squeeze(0)
        )
        return spherical_exponential_map(
            direction.unsqueeze(0),
            tangent.unsqueeze(0),
            maximum_displacement=maximum_displacement,
        ).squeeze(0)

    mapped = torch.func.vmap(map_one)(directions, gradient_coefficients, curl_coefficients)
    derivative = torch.func.vmap(torch.func.jacrev(map_one, argnums=0))(
        directions, gradient_coefficients, curl_coefficients
    )
    frames = [_stable_tangent_frame(direction) for direction in directions.unbind(0)]
    first = torch.stack([frame[0] for frame in frames])
    second = torch.stack([frame[1] for frame in frames])
    transported_first = torch.einsum("pij,pj->pi", derivative, first)
    transported_second = torch.einsum("pij,pj->pi", derivative, second)
    area = torch.linalg.vector_norm(
        torch.cross(transported_first, transported_second, dim=-1),
        dim=-1,
    )
    return mapped, area


def transport_jacobian_vjp(
    transport_jacobian: torch.Tensor,
    inputs: Sequence[torch.Tensor],
    cotangent: torch.Tensor,
    *,
    create_graph: bool = False,
) -> tuple[torch.Tensor | None, ...]:
    """Apply the VJP of a pointwise transport Jacobian to declared inputs."""

    probe = torch.as_tensor(
        cotangent,
        dtype=transport_jacobian.dtype,
        device=transport_jacobian.device,
    )
    if probe.shape != transport_jacobian.shape:
        raise ValueError("transport-Jacobian cotangent has the wrong shape")
    return torch.autograd.grad(
        torch.sum(transport_jacobian * probe),
        tuple(inputs),
        create_graph=create_graph,
        retain_graph=create_graph,
        allow_unused=True,
    )


def transport_stability_loss(
    coordinates: torch.Tensor,
    reference_coordinates: torch.Tensor,
    transport_jacobian: torch.Tensor,
    *,
    identity_weight: float = 1.0,
    log_jacobian_weight: float = 1.0,
    lower_jacobian: float = 0.7,
    upper_jacobian: float = 1.4,
    bound_weight: float = 10.0,
) -> torch.Tensor:
    """Identity, log-Jacobian, and explicit Jacobian-bound penalties."""

    if not 0 < lower_jacobian < upper_jacobian:
        raise ValueError("invalid transport Jacobian bounds")
    if bool(torch.any(transport_jacobian <= 0)):
        return transport_jacobian.new_tensor(float("inf"))
    displacement = (coordinates - reference_coordinates).square().mean()
    log_jacobian = transport_jacobian.log().square().mean()
    below = F.relu(lower_jacobian - transport_jacobian).square().mean()
    above = F.relu(transport_jacobian - upper_jacobian).square().mean()
    return (
        identity_weight * displacement
        + log_jacobian_weight * log_jacobian
        + bound_weight * (below + above)
    )


def trajectory_transport_loss(
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    scale: float = 1.0,
) -> torch.Tensor:
    """Smoothness penalty for aligned neighboring-frame coefficients."""

    if first.shape != second.shape:
        raise ValueError("trajectory transport coefficients must align")
    return float(scale) * (first - second).square().mean()
