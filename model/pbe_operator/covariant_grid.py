"""Rotational diagnostics and canonical frames for sparse molecular grids."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

__all__ = [
    "CanonicalFrame",
    "RigidForceDecomposition",
    "ao_matrix_to_body",
    "ao_matrix_to_lab",
    "ao_rotation_matrix",
    "canonical_force_vjp",
    "canonical_force_vjp_batch",
    "canonicalize_molecule",
    "canonicalize_positions",
    "canonicalize_positions_batch",
    "cartesian_rank2_to_body",
    "cartesian_rank2_to_lab",
    "principal_axis_force_vjp",
    "principal_axis_force_vjp_batch",
    "principal_axis_positions",
    "principal_axis_positions_batch",
    "topology_anchor_force_vjp",
    "topology_anchor_force_vjp_batch",
    "topology_anchor_positions",
    "topology_anchor_positions_batch",
    "topology_spectral_force_vjp",
    "topology_spectral_force_vjp_batch",
    "topology_spectral_positions",
    "topology_spectral_positions_batch",
    "proper_kabsch_rotation",
    "proper_principal_axis_rotation",
    "rigid_force_decomposition",
]


@dataclass(frozen=True)
class RigidForceDecomposition:
    """Translation and rigid-rotation projection of an atomic force field."""

    translation: torch.Tensor
    rotational: torch.Tensor
    residual: torch.Tensor
    torque: torch.Tensor
    angular_vector: torch.Tensor
    inertia: torch.Tensor
    rotational_fraction: torch.Tensor


@dataclass(frozen=True)
class CanonicalFrame:
    """Result and conditioning diagnostics of a molecular canonicalization."""

    positions: torch.Tensor
    rotation: torch.Tensor
    center: torch.Tensor
    reference_center: torch.Tensor
    singular_values: torch.Tensor
    determinant: torch.Tensor
    minimum_relative_gap: torch.Tensor


def _normalized_weights(
    positions: torch.Tensor, weights: torch.Tensor | None
) -> torch.Tensor:
    if weights is None:
        value = torch.ones(
            positions.shape[0],
            dtype=positions.dtype,
            device=positions.device,
        )
    else:
        value = torch.as_tensor(
            weights, dtype=positions.dtype, device=positions.device
        )
    if value.shape != (positions.shape[0],):
        raise ValueError(
            f"weights must have shape {(positions.shape[0],)}, "
            f"received {tuple(value.shape)}"
        )
    if bool(torch.any(value <= 0)):
        raise ValueError("canonical-frame weights must be strictly positive")
    return value / value.sum()


def rigid_force_decomposition(
    positions: torch.Tensor,
    forces: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    rcond: float = 1e-12,
) -> RigidForceDecomposition:
    """Project forces onto translation and rigid-rotation tangent modes.

    ``weights`` controls only the center used for the rotational projection.
    The translational force is the ordinary per-atom mean, matching the
    residual diagnostic specified in the covariant-grid campaign.
    """

    positions = torch.as_tensor(positions)
    forces = torch.as_tensor(
        forces, dtype=positions.dtype, device=positions.device
    )
    if positions.ndim != 2 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape [atoms, 3]")
    if forces.shape != positions.shape:
        raise ValueError("forces must have the same shape as positions")
    normalized = _normalized_weights(positions, weights)
    center = torch.einsum("i,ij->j", normalized, positions)
    centered = positions - center
    translation_vector = forces.mean(dim=0)
    translation = translation_vector.expand_as(forces)
    nontranslational = forces - translation
    torque = torch.cross(centered, nontranslational, dim=-1).sum(dim=0)
    identity = torch.eye(
        3, dtype=positions.dtype, device=positions.device
    )
    radius_squared = centered.square().sum(dim=-1)
    inertia = (
        radius_squared[:, None, None] * identity
        - centered[:, :, None] * centered[:, None, :]
    ).sum(dim=0)
    angular = torch.linalg.pinv(inertia, rcond=rcond) @ torque
    rotational = torch.cross(
        angular.expand_as(centered), centered, dim=-1
    )
    residual = nontranslational - rotational
    denominator = torch.linalg.vector_norm(nontranslational)
    rotational_fraction = torch.where(
        denominator > 0,
        torch.linalg.vector_norm(rotational) / denominator,
        denominator.new_zeros(()),
    )
    return RigidForceDecomposition(
        translation=translation,
        rotational=rotational,
        residual=residual,
        torque=torque,
        angular_vector=angular,
        inertia=inertia,
        rotational_fraction=rotational_fraction,
    )


def proper_kabsch_rotation(
    positions: torch.Tensor,
    reference: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the proper rotation mapping centered positions to reference.

    Coordinates are stored as row vectors.  If a laboratory rotation acts as
    ``positions @ S.T``, this routine satisfies ``Q(SR) = Q(R) @ S.T`` away
    from singular-value degeneracies.
    """

    positions = torch.as_tensor(positions)
    reference = torch.as_tensor(
        reference, dtype=positions.dtype, device=positions.device
    )
    if positions.shape != reference.shape:
        raise ValueError("positions and reference must have the same shape")
    if positions.ndim != 2 or positions.shape[-1] != 3:
        raise ValueError("positions and reference must have shape [atoms, 3]")
    normalized = _normalized_weights(positions, weights)
    center = torch.einsum("i,ij->j", normalized, positions)
    reference_center = torch.einsum("i,ij->j", normalized, reference)
    centered = positions - center
    reference_centered = reference - reference_center
    covariance = torch.einsum(
        "i,ij,ik->jk", normalized, reference_centered, centered
    )
    left, singular_values, right_h = torch.linalg.svd(covariance)
    raw = left @ right_h
    sign = torch.where(
        torch.linalg.det(raw) < 0,
        raw.new_tensor(-1.0),
        raw.new_tensor(1.0),
    )
    correction = torch.diag(
        torch.stack(
            (sign.new_tensor(1.0), sign.new_tensor(1.0), sign)
        )
    )
    rotation = left @ correction @ right_h
    return rotation, center, reference_center, singular_values


def canonicalize_positions(
    positions: torch.Tensor,
    reference: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
) -> CanonicalFrame:
    """Center and align positions to a fixed labeled reference geometry."""

    rotation, center, reference_center, singular = proper_kabsch_rotation(
        positions, reference, weights=weights
    )
    canonical = (positions - center) @ rotation.mT + reference_center
    scale = singular.max().clamp_min(
        torch.finfo(singular.dtype).eps
    )
    gaps = torch.abs(singular[:-1] - singular[1:]) / scale
    minimum_gap = (
        gaps.min() if gaps.numel() else singular.new_tensor(float("inf"))
    )
    return CanonicalFrame(
        positions=canonical,
        rotation=rotation,
        center=center,
        reference_center=reference_center,
        singular_values=singular,
        determinant=torch.linalg.det(rotation),
        minimum_relative_gap=minimum_gap,
    )


def canonicalize_positions_batch(
    positions: torch.Tensor,
    reference: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
) -> CanonicalFrame:
    """Vectorized labelled Kabsch alignment for a homogeneous batch."""

    positions = torch.as_tensor(positions)
    reference = torch.as_tensor(
        reference, dtype=positions.dtype, device=positions.device
    )
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape [batch, atoms, 3]")
    if reference.shape != positions.shape[1:]:
        raise ValueError("reference must have shape [atoms, 3]")
    normalized = _normalized_weights(positions[0], weights)
    center = torch.einsum("n,bnj->bj", normalized, positions)
    reference_center = torch.einsum("n,nj->j", normalized, reference)
    centered = positions - center[:, None, :]
    reference_centered = reference - reference_center
    covariance = torch.einsum(
        "n,nj,bnk->bjk",
        normalized,
        reference_centered,
        centered,
    )
    left, singular_values, right_h = torch.linalg.svd(covariance)
    raw = left @ right_h
    sign = torch.where(
        torch.linalg.det(raw) < 0,
        raw.new_tensor(-1.0),
        raw.new_tensor(1.0),
    )
    correction = torch.diag_embed(
        torch.stack(
            (torch.ones_like(sign), torch.ones_like(sign), sign),
            dim=-1,
        )
    )
    rotation = left @ correction @ right_h
    canonical = centered @ rotation.transpose(-1, -2) + reference_center
    scale = singular_values.max(dim=-1).values.clamp_min(
        torch.finfo(singular_values.dtype).eps
    )
    gaps = (
        torch.abs(singular_values[..., :-1] - singular_values[..., 1:])
        / scale[..., None]
    )
    return CanonicalFrame(
        positions=canonical,
        rotation=rotation,
        center=center,
        reference_center=reference_center.expand_as(center),
        singular_values=singular_values,
        determinant=torch.linalg.det(rotation),
        minimum_relative_gap=gaps.min(dim=-1).values,
    )


def canonical_force_vjp(
    lab_positions: torch.Tensor,
    reference: torch.Tensor,
    canonical_forces: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    create_graph: bool = False,
) -> tuple[torch.Tensor, CanonicalFrame]:
    """Map canonical-frame analytic forces back to laboratory coordinates."""

    if not lab_positions.requires_grad:
        lab_positions = lab_positions.detach().clone().requires_grad_(True)
    frame = canonicalize_positions(
        lab_positions, reference, weights=weights
    )
    canonical_forces = torch.as_tensor(
        canonical_forces,
        dtype=lab_positions.dtype,
        device=lab_positions.device,
    )
    if canonical_forces.shape != lab_positions.shape:
        raise ValueError("canonical_forces must match lab_positions")
    (physical_forces,) = torch.autograd.grad(
        frame.positions,
        lab_positions,
        grad_outputs=canonical_forces,
        create_graph=create_graph,
        retain_graph=create_graph,
    )
    return physical_forces, frame


def canonical_force_vjp_batch(
    lab_positions: torch.Tensor,
    reference: torch.Tensor,
    canonical_forces: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    create_graph: bool = False,
) -> tuple[torch.Tensor, CanonicalFrame]:
    """Vectorized canonical-to-laboratory force pullback."""

    if not lab_positions.requires_grad:
        lab_positions = lab_positions.detach().clone().requires_grad_(True)
    frame = canonicalize_positions_batch(
        lab_positions, reference, weights=weights
    )
    canonical_forces = torch.as_tensor(
        canonical_forces,
        dtype=lab_positions.dtype,
        device=lab_positions.device,
    )
    if canonical_forces.shape != lab_positions.shape:
        raise ValueError("canonical_forces must match lab_positions")
    (physical_forces,) = torch.autograd.grad(
        frame.positions,
        lab_positions,
        grad_outputs=canonical_forces,
        create_graph=create_graph,
        retain_graph=create_graph,
    )
    return physical_forces, frame


def proper_principal_axis_rotation(
    positions: torch.Tensor,
    nuclear_charges: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the proper SG-1 rotation from instantaneous nuclear geometry.

    The positive-charge second moment defines a molecular body frame without a
    stored reference geometry or atom matching.  The returned matrix acts on
    column vectors from laboratory to body coordinates.  Permutation-invariant
    odd molecular moments orient the two long axes, removing the arbitrary
    eigenvector-sign gauge for body-coordinate-aware controller readouts.
    """

    positions = torch.as_tensor(positions)
    if positions.ndim != 2 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape [atoms, 3]")
    charges = torch.as_tensor(
        nuclear_charges,
        dtype=positions.dtype,
        device=positions.device,
    )
    normalized = _normalized_weights(positions, charges)
    center = torch.einsum("i,ij->j", normalized, positions)
    centered = positions - center
    moment = torch.einsum("i,ij,ik->jk", normalized, centered, centered)
    eigenvalues, eigenvectors = torch.linalg.eigh(moment)

    # ``eigh`` leaves every eigenvector sign undetermined.  That gauge is
    # harmless for a bare Lebedev point set, but it destroys the labelled
    # body-coordinate semantics used by a canonical controller: otherwise
    # identical geometries can arrive with arbitrary signed-axis choices.
    # Orient the two best-conditioned ethanol/organic-molecule axes with
    # smooth, permutation-invariant odd molecular moments.  These moments
    # rotate covariantly and therefore remove the numerical sign gauge
    # without introducing a laboratory direction or a stored reference.
    radius = torch.linalg.vector_norm(centered, dim=-1)
    long_axis_moment = torch.einsum(
        "i,i,ij->j", charges.sqrt(), radius, centered
    )
    middle_axis_moment = torch.einsum(
        "i,i,ij->j", charges.pow(1.5), radius.square(), centered
    )
    middle_sign = torch.where(
        torch.dot(middle_axis_moment, eigenvectors[:, 1]) < 0,
        eigenvalues.new_tensor(-1.0),
        eigenvalues.new_tensor(1.0),
    )
    long_sign = torch.where(
        torch.dot(long_axis_moment, eigenvectors[:, 2]) < 0,
        eigenvalues.new_tensor(-1.0),
        eigenvalues.new_tensor(1.0),
    )
    middle_axis = middle_sign * eigenvectors[:, 1]
    long_axis = long_sign * eigenvectors[:, 2]
    short_axis = torch.cross(middle_axis, long_axis, dim=-1)
    proper_axes = torch.stack((short_axis, middle_axis, long_axis), dim=-1)
    rotation = proper_axes.mT
    return rotation, center, eigenvalues


def principal_axis_positions(
    positions: torch.Tensor,
    nuclear_charges: torch.Tensor,
) -> CanonicalFrame:
    """Center coordinates in their reference-free global SG-1 body frame."""

    rotation, center, eigenvalues = proper_principal_axis_rotation(
        positions, nuclear_charges
    )
    canonical = (positions - center) @ rotation.mT
    scale = eigenvalues.abs().max().clamp_min(torch.finfo(eigenvalues.dtype).eps)
    gaps = torch.abs(eigenvalues[:-1] - eigenvalues[1:]) / scale
    minimum_gap = gaps.min() if gaps.numel() else scale.new_tensor(float("inf"))
    return CanonicalFrame(
        positions=canonical,
        rotation=rotation,
        center=center,
        reference_center=torch.zeros_like(center),
        singular_values=eigenvalues,
        determinant=torch.linalg.det(rotation),
        minimum_relative_gap=minimum_gap,
    )


def principal_axis_positions_batch(
    positions: torch.Tensor,
    nuclear_charges: torch.Tensor,
) -> CanonicalFrame:
    """Vectorized global SG-1 canonicalization for a homogeneous batch."""

    positions = torch.as_tensor(positions)
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape [batch, atoms, 3]")
    charges = torch.as_tensor(
        nuclear_charges,
        dtype=positions.dtype,
        device=positions.device,
    )
    if charges.ndim == 1:
        normalized = _normalized_weights(positions[0], charges).expand(
            positions.shape[0], -1
        )
        batched_charges = charges.expand(positions.shape[0], -1)
    elif charges.shape == positions.shape[:2]:
        if bool(torch.any(charges <= 0)):
            raise ValueError("nuclear charges must be strictly positive")
        normalized = charges / charges.sum(dim=-1, keepdim=True)
        batched_charges = charges
    else:
        raise ValueError(
            "nuclear_charges must have shape [atoms] or [batch, atoms]"
        )
    center = torch.einsum("bn,bnj->bj", normalized, positions)
    centered = positions - center[:, None, :]
    moment = torch.einsum("bn,bnj,bnk->bjk", normalized, centered, centered)
    eigenvalues, eigenvectors = torch.linalg.eigh(moment)
    radius = torch.linalg.vector_norm(centered, dim=-1)
    long_axis_moment = torch.einsum(
        "bn,bn,bnj->bj", batched_charges.sqrt(), radius, centered
    )
    middle_axis_moment = torch.einsum(
        "bn,bn,bnj->bj", batched_charges.pow(1.5), radius.square(), centered
    )
    middle_projection = torch.einsum(
        "bi,bi->b", middle_axis_moment, eigenvectors[:, :, 1]
    )
    long_projection = torch.einsum(
        "bi,bi->b", long_axis_moment, eigenvectors[:, :, 2]
    )
    middle_sign = torch.where(
        middle_projection < 0,
        eigenvalues.new_tensor(-1.0),
        eigenvalues.new_tensor(1.0),
    )
    long_sign = torch.where(
        long_projection < 0,
        eigenvalues.new_tensor(-1.0),
        eigenvalues.new_tensor(1.0),
    )
    middle_axis = middle_sign[:, None] * eigenvectors[:, :, 1]
    long_axis = long_sign[:, None] * eigenvectors[:, :, 2]
    short_axis = torch.cross(middle_axis, long_axis, dim=-1)
    proper_axes = torch.stack((short_axis, middle_axis, long_axis), dim=-1)
    rotation = proper_axes.transpose(-1, -2)
    canonical = centered @ rotation.transpose(-1, -2)
    scale = eigenvalues.abs().max(dim=-1).values.clamp_min(
        torch.finfo(eigenvalues.dtype).eps
    )
    gaps = torch.abs(eigenvalues[..., :-1] - eigenvalues[..., 1:]) / scale[..., None]
    return CanonicalFrame(
        positions=canonical,
        rotation=rotation,
        center=center,
        reference_center=torch.zeros_like(center),
        singular_values=eigenvalues,
        determinant=torch.linalg.det(rotation),
        minimum_relative_gap=gaps.min(dim=-1).values,
    )


def _topology_anchor_indices(
    positions: torch.Tensor,
    nuclear_charges: torch.Tensor,
) -> tuple[int, int, int]:
    """Select three permutation-stable scaffold anchors from fixed topology.

    Connectivity and Weisfeiler--Lehman ranks are discrete metadata.  They are
    intentionally evaluated on detached coordinates: within a molecular MD
    data set the covalent graph is fixed, while the selected anchor vectors
    retain their complete analytic coordinate derivative.  Asymmetric
    molecules normally have three uniquely ranked heavy atoms.  Geometry-
    invariant distance keys resolve residual rank ties; atom index is only a
    final convention for an exactly symmetric graph.
    """

    from pyscf.data import radii

    coordinates = positions.detach().cpu().numpy()
    charges = nuclear_charges.detach().cpu().numpy().astype(np.int64, copy=False)
    covalent = np.asarray(radii.COVALENT, dtype=np.float64)[charges]
    distance = np.linalg.norm(
        coordinates[:, None, :] - coordinates[None, :, :], axis=-1
    )
    adjacency = distance < 1.25 * (covalent[:, None] + covalent[None, :])
    np.fill_diagonal(adjacency, False)
    labels: list[Any] = [
        (int(charges[index]), int(adjacency[index].sum()))
        for index in range(len(charges))
    ]
    for _ in range(len(charges)):
        signatures = [
            (
                labels[index],
                tuple(sorted(labels[neighbor] for neighbor in np.flatnonzero(adjacency[index]))),
            )
            for index in range(len(charges))
        ]
        dictionary = {value: rank for rank, value in enumerate(sorted(set(signatures)))}
        updated = [dictionary[value] for value in signatures]
        if updated == labels:
            break
        labels = updated

    normalized_charge = charges / charges.sum()
    center = np.einsum("i,ij->j", normalized_charge, coordinates)
    radius = np.linalg.norm(coordinates - center, axis=-1)
    distance_signature = [
        tuple(np.round(sorted(distance[index].tolist()), 10))
        for index in range(len(charges))
    ]
    order = sorted(
        range(len(charges)),
        key=lambda index: (
            labels[index],
            int(charges[index]),
            int(adjacency[index].sum()),
            float(radius[index]),
            distance_signature[index],
            -index,
        ),
        reverse=True,
    )
    if len(order) < 3:
        raise ValueError("a topology-anchor frame requires at least three atoms")
    first, pivot = order[:2]
    first_vector = coordinates[first] - coordinates[pivot]
    first_norm = np.linalg.norm(first_vector)
    if first_norm < 1.0e-8:
        raise ValueError("topology-anchor primary atoms are coincident")
    first_unit = first_vector / first_norm
    third = None
    for candidate in order[2:]:
        trial = coordinates[candidate] - coordinates[pivot]
        transverse = trial - first_unit * np.dot(first_unit, trial)
        if np.linalg.norm(transverse) > 1.0e-6:
            third = candidate
            break
    if third is None:
        raise ValueError("topology-anchor atoms are collinear")
    return int(first), int(pivot), int(third)


def _topology_anchor_rotation_from_indices(
    positions: torch.Tensor,
    anchors: tuple[int, int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    first, pivot, third = anchors
    primary = positions[first] - positions[pivot]
    secondary = positions[third] - positions[pivot]
    first_norm = torch.linalg.vector_norm(primary)
    e1 = primary / first_norm.clamp_min(1.0e-12)
    transverse = secondary - torch.dot(e1, secondary) * e1
    second_norm = torch.linalg.vector_norm(transverse)
    e2 = transverse / second_norm.clamp_min(1.0e-12)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    e2 = torch.linalg.cross(e3, e1, dim=-1)
    axes = torch.stack((e1, e2, e3), dim=-1)
    return axes.mT, torch.stack((first_norm, second_norm, first_norm * second_norm))


def topology_anchor_positions(
    positions: torch.Tensor,
    nuclear_charges: torch.Tensor,
) -> CanonicalFrame:
    """Center coordinates in a reference-free topology-ranked body frame."""

    positions = torch.as_tensor(positions)
    charges = torch.as_tensor(
        nuclear_charges, dtype=positions.dtype, device=positions.device
    )
    anchors = _topology_anchor_indices(positions, charges)
    rotation, conditioning = _topology_anchor_rotation_from_indices(positions, anchors)
    normalized = _normalized_weights(positions, charges)
    center = torch.einsum("i,ij->j", normalized, positions)
    canonical = (positions - center) @ rotation.mT
    scale = conditioning.abs().max().clamp_min(torch.finfo(positions.dtype).eps)
    minimum = conditioning[:2].abs().min() / scale
    return CanonicalFrame(
        positions=canonical,
        rotation=rotation,
        center=center,
        reference_center=torch.zeros_like(center),
        singular_values=conditioning,
        determinant=torch.linalg.det(rotation),
        minimum_relative_gap=minimum,
    )


def topology_anchor_positions_batch(
    positions: torch.Tensor,
    nuclear_charges: torch.Tensor,
) -> CanonicalFrame:
    """Vectorized topology-anchor canonicalization for one composition."""

    positions = torch.as_tensor(positions)
    if positions.ndim != 3:
        raise ValueError("positions must have shape [batch,atoms,3]")
    charges = torch.as_tensor(
        nuclear_charges, dtype=positions.dtype, device=positions.device
    )
    representative_charges = charges[0] if charges.ndim == 2 else charges
    anchors = _topology_anchor_indices(positions[0], representative_charges)
    rows = [
        _topology_anchor_rotation_from_indices(row, anchors)
        for row in positions
    ]
    rotation = torch.stack([row[0] for row in rows])
    conditioning = torch.stack([row[1] for row in rows])
    if charges.ndim == 1:
        normalized = charges / charges.sum()
        center = torch.einsum("n,bnj->bj", normalized, positions)
    else:
        normalized = charges / charges.sum(dim=-1, keepdim=True)
        center = torch.einsum("bn,bnj->bj", normalized, positions)
    canonical = torch.einsum("bnj,bkj->bnk", positions - center[:, None], rotation)
    scale = conditioning.abs().amax(dim=-1).clamp_min(torch.finfo(positions.dtype).eps)
    minimum = conditioning[:, :2].abs().amin(dim=-1) / scale
    return CanonicalFrame(
        positions=canonical,
        rotation=rotation,
        center=center,
        reference_center=torch.zeros_like(center),
        singular_values=conditioning,
        determinant=torch.linalg.det(rotation),
        minimum_relative_gap=minimum,
    )


def topology_anchor_force_vjp(
    lab_positions: torch.Tensor,
    nuclear_charges: torch.Tensor,
    canonical_forces: torch.Tensor,
    *,
    create_graph: bool = False,
) -> tuple[torch.Tensor, CanonicalFrame]:
    if not lab_positions.requires_grad:
        lab_positions = lab_positions.detach().clone().requires_grad_(True)
    frame = topology_anchor_positions(lab_positions, nuclear_charges)
    (physical_forces,) = torch.autograd.grad(
        frame.positions,
        lab_positions,
        grad_outputs=canonical_forces.to(frame.positions),
        create_graph=create_graph,
        retain_graph=create_graph,
    )
    return physical_forces, frame


def topology_anchor_force_vjp_batch(
    lab_positions: torch.Tensor,
    nuclear_charges: torch.Tensor,
    canonical_forces: torch.Tensor,
    *,
    create_graph: bool = False,
) -> tuple[torch.Tensor, CanonicalFrame]:
    if not lab_positions.requires_grad:
        lab_positions = lab_positions.detach().clone().requires_grad_(True)
    frame = topology_anchor_positions_batch(lab_positions, nuclear_charges)
    (physical_forces,) = torch.autograd.grad(
        frame.positions,
        lab_positions,
        grad_outputs=canonical_forces.to(frame.positions),
        create_graph=create_graph,
        retain_graph=create_graph,
    )
    return physical_forces, frame


def _topology_spectral_weights(
    positions: torch.Tensor,
    nuclear_charges: torch.Tensor,
) -> torch.Tensor:
    """Return the first two nonconstant graph-Laplacian modes.

    The modes are fixed topology metadata: coordinates are detached before
    connectivity is inferred, while the moment vectors constructed from the
    returned weights retain their complete coordinate derivative.  For a
    connected asymmetric graph the two lowest nonzero modes provide broad,
    smooth scaffold coordinates without a stored reference geometry.
    """

    from pyscf.data import radii

    coordinates = positions.detach().cpu().numpy()
    charges = nuclear_charges.detach().cpu().numpy().astype(np.int64, copy=False)
    covalent = np.asarray(radii.COVALENT, dtype=np.float64)[charges]
    distance = np.linalg.norm(
        coordinates[:, None, :] - coordinates[None, :, :], axis=-1
    )
    # A slightly wider skin than the hard-anchor selector is intentional:
    # graph spectral weights must remain identical throughout a vibrational
    # trajectory.  The 1.25 factor can drop a stretched C--H bond in MD17;
    # 1.30 preserves the declared ethanol topology over all 2,000 frames.
    adjacency = distance < 1.30 * (covalent[:, None] + covalent[None, :])
    np.fill_diagonal(adjacency, False)
    laplacian = np.diag(adjacency.sum(axis=1).astype(np.float64)) - adjacency
    eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
    scale = max(float(np.max(np.abs(eigenvalues))), 1.0)
    nonconstant = np.flatnonzero(eigenvalues > 1.0e-10 * scale)
    if len(nonconstant) < 2:
        raise ValueError(
            "a topology-spectral frame requires two nonconstant graph modes"
        )
    selected = nonconstant[:2]
    weights = eigenvectors[:, selected]
    return torch.as_tensor(
        weights, dtype=positions.dtype, device=positions.device
    )


def _topology_spectral_rotation(
    positions: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    primary = torch.einsum("ni,n->i", positions, weights[:, 0])
    secondary = torch.einsum("ni,n->i", positions, weights[:, 1])
    first_norm = torch.linalg.vector_norm(primary)
    e1 = primary / first_norm.clamp_min(1.0e-12)
    transverse = secondary - torch.dot(e1, secondary) * e1
    second_norm = torch.linalg.vector_norm(transverse)
    e2 = transverse / second_norm.clamp_min(1.0e-12)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    e2 = torch.linalg.cross(e3, e1, dim=-1)
    axes = torch.stack((e1, e2, e3), dim=-1)
    return axes.mT, torch.stack((first_norm, second_norm, first_norm * second_norm))


def topology_spectral_positions(
    positions: torch.Tensor,
    nuclear_charges: torch.Tensor,
    *,
    topology_weights: torch.Tensor | None = None,
) -> CanonicalFrame:
    """Center coordinates in a reference-free graph-spectral body frame."""

    positions = torch.as_tensor(positions)
    charges = torch.as_tensor(
        nuclear_charges, dtype=positions.dtype, device=positions.device
    )
    weights = (
        _topology_spectral_weights(positions, charges)
        if topology_weights is None
        else torch.as_tensor(
            topology_weights,
            dtype=positions.dtype,
            device=positions.device,
        )
    )
    if weights.shape != (positions.shape[0], 2):
        raise ValueError("topology_weights must have shape [atoms,2]")
    rotation, conditioning = _topology_spectral_rotation(positions, weights)
    normalized = _normalized_weights(positions, charges)
    center = torch.einsum("i,ij->j", normalized, positions)
    canonical = (positions - center) @ rotation.mT
    scale = conditioning.abs().max().clamp_min(torch.finfo(positions.dtype).eps)
    minimum = conditioning[:2].abs().min() / scale
    return CanonicalFrame(
        positions=canonical,
        rotation=rotation,
        center=center,
        reference_center=torch.zeros_like(center),
        singular_values=conditioning,
        determinant=torch.linalg.det(rotation),
        minimum_relative_gap=minimum,
    )


def topology_spectral_positions_batch(
    positions: torch.Tensor,
    nuclear_charges: torch.Tensor,
    *,
    topology_weights: torch.Tensor | None = None,
) -> CanonicalFrame:
    """Vectorized graph-spectral canonicalization for one topology."""

    positions = torch.as_tensor(positions)
    if positions.ndim != 3:
        raise ValueError("positions must have shape [batch,atoms,3]")
    charges = torch.as_tensor(
        nuclear_charges, dtype=positions.dtype, device=positions.device
    )
    representative_charges = charges[0] if charges.ndim == 2 else charges
    weights = (
        _topology_spectral_weights(positions[0], representative_charges)
        if topology_weights is None
        else torch.as_tensor(
            topology_weights,
            dtype=positions.dtype,
            device=positions.device,
        )
    )
    if weights.shape != (positions.shape[1], 2):
        raise ValueError("topology_weights must have shape [atoms,2]")
    rows = [_topology_spectral_rotation(row, weights) for row in positions]
    rotation = torch.stack([row[0] for row in rows])
    conditioning = torch.stack([row[1] for row in rows])
    if charges.ndim == 1:
        normalized = charges / charges.sum()
        center = torch.einsum("n,bnj->bj", normalized, positions)
    else:
        normalized = charges / charges.sum(dim=-1, keepdim=True)
        center = torch.einsum("bn,bnj->bj", normalized, positions)
    canonical = torch.einsum("bnj,bkj->bnk", positions - center[:, None], rotation)
    scale = conditioning.abs().amax(dim=-1).clamp_min(torch.finfo(positions.dtype).eps)
    minimum = conditioning[:, :2].abs().amin(dim=-1) / scale
    return CanonicalFrame(
        positions=canonical,
        rotation=rotation,
        center=center,
        reference_center=torch.zeros_like(center),
        singular_values=conditioning,
        determinant=torch.linalg.det(rotation),
        minimum_relative_gap=minimum,
    )


def topology_spectral_force_vjp(
    lab_positions: torch.Tensor,
    nuclear_charges: torch.Tensor,
    canonical_forces: torch.Tensor,
    *,
    create_graph: bool = False,
) -> tuple[torch.Tensor, CanonicalFrame]:
    if not lab_positions.requires_grad:
        lab_positions = lab_positions.detach().clone().requires_grad_(True)
    frame = topology_spectral_positions(lab_positions, nuclear_charges)
    (physical_forces,) = torch.autograd.grad(
        frame.positions,
        lab_positions,
        grad_outputs=canonical_forces.to(frame.positions),
        create_graph=create_graph,
        retain_graph=create_graph,
    )
    return physical_forces, frame


def topology_spectral_force_vjp_batch(
    lab_positions: torch.Tensor,
    nuclear_charges: torch.Tensor,
    canonical_forces: torch.Tensor,
    *,
    create_graph: bool = False,
) -> tuple[torch.Tensor, CanonicalFrame]:
    if not lab_positions.requires_grad:
        lab_positions = lab_positions.detach().clone().requires_grad_(True)
    frame = topology_spectral_positions_batch(lab_positions, nuclear_charges)
    (physical_forces,) = torch.autograd.grad(
        frame.positions,
        lab_positions,
        grad_outputs=canonical_forces.to(frame.positions),
        create_graph=create_graph,
        retain_graph=create_graph,
    )
    return physical_forces, frame


def principal_axis_force_vjp(
    lab_positions: torch.Tensor,
    nuclear_charges: torch.Tensor,
    canonical_forces: torch.Tensor,
    *,
    create_graph: bool = False,
) -> tuple[torch.Tensor, CanonicalFrame]:
    """Pull body-frame forces through instantaneous SG-1 canonicalization."""

    if not lab_positions.requires_grad:
        lab_positions = lab_positions.detach().clone().requires_grad_(True)
    frame = principal_axis_positions(lab_positions, nuclear_charges)
    canonical_forces = torch.as_tensor(
        canonical_forces,
        dtype=lab_positions.dtype,
        device=lab_positions.device,
    )
    if canonical_forces.shape != lab_positions.shape:
        raise ValueError("canonical_forces must match lab_positions")
    (physical_forces,) = torch.autograd.grad(
        frame.positions,
        lab_positions,
        grad_outputs=canonical_forces,
        create_graph=create_graph,
        retain_graph=create_graph,
    )
    return physical_forces, frame


def principal_axis_force_vjp_batch(
    lab_positions: torch.Tensor,
    nuclear_charges: torch.Tensor,
    canonical_forces: torch.Tensor,
    *,
    create_graph: bool = False,
) -> tuple[torch.Tensor, CanonicalFrame]:
    """Vectorized SG-1 body-to-laboratory force pullback."""

    if not lab_positions.requires_grad:
        lab_positions = lab_positions.detach().clone().requires_grad_(True)
    frame = principal_axis_positions_batch(lab_positions, nuclear_charges)
    canonical_forces = torch.as_tensor(
        canonical_forces,
        dtype=lab_positions.dtype,
        device=lab_positions.device,
    )
    if canonical_forces.shape != lab_positions.shape:
        raise ValueError("canonical_forces must match lab_positions")
    (physical_forces,) = torch.autograd.grad(
        frame.positions,
        lab_positions,
        grad_outputs=canonical_forces,
        create_graph=create_graph,
        retain_graph=create_graph,
    )
    return physical_forces, frame


def canonicalize_molecule(
    molecule: Any,
    reference_positions_bohr: torch.Tensor | np.ndarray,
    *,
    weights: torch.Tensor | np.ndarray | None = None,
) -> tuple[Any, CanonicalFrame]:
    """Return a PySCF molecule copied into the differentiable canonical frame."""

    positions = torch.as_tensor(
        np.asarray(molecule.atom_coords()),
        dtype=torch.float64,
    )
    reference = torch.as_tensor(
        reference_positions_bohr, dtype=positions.dtype
    )
    frame = canonicalize_positions(positions, reference, weights=weights)
    canonical = molecule.copy()
    canonical.set_geom_(
        frame.positions.detach().cpu().numpy(), unit="Bohr"
    )
    canonical.build(False, False)
    return canonical, frame


def ao_rotation_matrix(molecule: Any, rotation: np.ndarray) -> np.ndarray:
    """Return the real-spherical AO representation of a proper rotation.

    ``rotation`` acts on row-vector Cartesian coordinates as ``R @ rotation.T``.
    The returned orthogonal matrix ``U`` obeys

    ``ao_rotated(r @ rotation.T) = ao_original(r) @ U``.

    PySCF's real-spherical ordering is used, including its ``(x,y,z)`` order
    for p shells.  All contractions of each shell receive the same Wigner
    block.
    """

    if bool(getattr(molecule, "cart", False)):
        raise ValueError("AO rotations currently require spherical AOs")
    from pyscf.symm import Dmatrix

    spatial = np.asarray(rotation, dtype=np.float64)
    if spatial.shape != (3, 3):
        raise ValueError("rotation must have shape [3, 3]")
    if not np.allclose(spatial.T @ spatial, np.eye(3), atol=1e-10):
        raise ValueError("rotation must be orthogonal")
    if np.linalg.det(spatial) <= 0:
        raise ValueError("rotation must be proper (determinant +1)")
    alpha, beta, gamma = Dmatrix.get_euler_angles(
        np.eye(3), spatial
    )
    locations = np.asarray(molecule.ao_loc_nr(), dtype=np.int64)
    result = np.zeros((int(locations[-1]), int(locations[-1])))
    for shell in range(int(molecule.nbas)):
        angular = int(molecule.bas_angular(shell))
        contractions = int(molecule.bas_nctr(shell))
        degeneracy = 2 * angular + 1
        block = np.asarray(
            Dmatrix.Dmatrix(
                angular,
                alpha,
                beta,
                gamma,
                reorder_p=True,
            ),
            dtype=np.float64,
        )
        start = int(locations[shell])
        stop = int(locations[shell + 1])
        if stop - start != contractions * degeneracy:
            raise RuntimeError("unexpected PySCF spherical-AO shell layout")
        for contraction in range(contractions):
            lower = start + contraction * degeneracy
            upper = lower + degeneracy
            result[lower:upper, lower:upper] = block
    return result


def _ao_congruence(
    matrix: torch.Tensor | np.ndarray,
    left: torch.Tensor | np.ndarray,
) -> torch.Tensor | np.ndarray:
    if isinstance(matrix, torch.Tensor):
        transform = torch.as_tensor(
            left, dtype=matrix.dtype, device=matrix.device
        )
        return transform @ matrix @ transform.mT
    array = np.asarray(matrix)
    transform = np.asarray(left, dtype=array.dtype)
    return transform @ array @ transform.T


def ao_matrix_to_body(
    matrix_lab: torch.Tensor | np.ndarray,
    ao_rotation: torch.Tensor | np.ndarray,
) -> torch.Tensor | np.ndarray:
    """Transform a laboratory AO density/operator to body-frame AOs.

    :func:`ao_rotation_matrix` returns ``U`` satisfying

    ``ao_body(r_body) = ao_lab(r_lab) @ U``.

    Consequently AO matrices, density matrices, and MO coefficients transform
    as ``A_body = U.T @ A_lab @ U`` and ``C_body = U.T @ C_lab``.  The
    transpose is load-bearing: using ``U @ A @ U.T`` preserves a round trip
    but does not preserve overlap, one-electron integrals, or the real-space
    density.
    """

    if isinstance(ao_rotation, torch.Tensor):
        inverse = ao_rotation.mT
    else:
        inverse = np.asarray(ao_rotation).T
    return _ao_congruence(matrix_lab, inverse)


def ao_matrix_to_lab(
    matrix_body: torch.Tensor | np.ndarray,
    ao_rotation: torch.Tensor | np.ndarray,
) -> torch.Tensor | np.ndarray:
    """Transform a body-frame AO density/operator to laboratory AOs."""

    return _ao_congruence(matrix_body, ao_rotation)


def cartesian_rank2_to_lab(
    tensor_body: torch.Tensor | np.ndarray,
    canonical_rotation: torch.Tensor | np.ndarray,
) -> torch.Tensor | np.ndarray:
    """Rotate body-frame polarizability/Born-like tensors to the lab frame."""

    if isinstance(tensor_body, torch.Tensor):
        rotation = torch.as_tensor(
            canonical_rotation,
            dtype=tensor_body.dtype,
            device=tensor_body.device,
        )
        return rotation.mT @ tensor_body @ rotation
    tensor = np.asarray(tensor_body)
    rotation = np.asarray(canonical_rotation, dtype=tensor.dtype)
    return rotation.T @ tensor @ rotation


def cartesian_rank2_to_body(
    tensor_lab: torch.Tensor | np.ndarray,
    canonical_rotation: torch.Tensor | np.ndarray,
) -> torch.Tensor | np.ndarray:
    """Rotate laboratory polarizability/Born-like tensors to the body frame."""

    if isinstance(tensor_lab, torch.Tensor):
        rotation = torch.as_tensor(
            canonical_rotation,
            dtype=tensor_lab.dtype,
            device=tensor_lab.device,
        )
        return rotation @ tensor_lab @ rotation.mT
    tensor = np.asarray(tensor_lab)
    rotation = np.asarray(canonical_rotation, dtype=tensor.dtype)
    return rotation @ tensor @ rotation.T
