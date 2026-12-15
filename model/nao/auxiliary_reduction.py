"""Positive-authority Coulomb-rank reduction for compact auxiliaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(frozen=True)
class NeutralPreconditionerDiagnostics:
    symmetry_error: torch.Tensor
    minimum_eigenvalue: torch.Tensor
    inverse_identity_error: torch.Tensor


def neutral_subspace_basis(charge: torch.Tensor) -> torch.Tensor:
    """Return an orthonormal basis for the tangent space ``charge.T x = 0``."""

    if charge.ndim != 1 or not bool(torch.linalg.vector_norm(charge) > 0.0):
        raise ValueError("charge constraint must be a nonzero vector")
    normalized = charge / torch.linalg.vector_norm(charge)
    complete, _ = torch.linalg.qr(normalized[:, None], mode="complete")
    return complete[:, 1:]


@dataclass(frozen=True)
class CoulombRankReduction:
    """Fixed full-to-reduced auxiliary transformation."""

    transform: torch.Tensor
    charge_reduced: torch.Tensor
    neutral_eigenvalues: torch.Tensor
    retained_neutral: torch.Tensor
    relative_threshold: float

    @property
    def full_rank(self) -> int:
        return self.transform.shape[0]

    @property
    def reduced_rank(self) -> int:
        return self.transform.shape[1]

    def lift(self, reduced: torch.Tensor) -> torch.Tensor:
        return self.transform @ reduced

    def project(self, full: torch.Tensor) -> torch.Tensor:
        return self.transform.mT @ full

    def reduce_metric(self, metric: torch.Tensor) -> torch.Tensor:
        reduced = self.transform.mT @ metric @ self.transform
        return 0.5 * (reduced + reduced.mT)


@dataclass(frozen=True)
class AtomwiseCoulombRankBlock:
    """One atom-local full-to-reduced Coulomb transformation."""

    atom: int
    atom_type: int
    full_indices: torch.Tensor
    reduced_start: int
    reduced_stop: int
    transform: torch.Tensor
    neutral_eigenvalues: torch.Tensor
    retained_neutral: torch.Tensor

    @property
    def full_rank(self) -> int:
        return int(self.transform.shape[0])

    @property
    def reduced_rank(self) -> int:
        return int(self.transform.shape[1])


@dataclass(frozen=True)
class AtomwiseCoulombRankReduction:
    """Block-local auxiliary reduction with linear storage and application.

    Every atom retains its normalized charge direction exactly.  Weak modes
    are removed only from that atom's local neutral Coulomb space.  The
    resulting transformation is block diagonal but is deliberately not
    materialized as a global dense matrix.
    """

    blocks: tuple[AtomwiseCoulombRankBlock, ...]
    charge_reduced: torch.Tensor
    full_rank: int
    reduced_rank: int
    relative_threshold: float

    @property
    def removed_modes(self) -> int:
        return self.full_rank - self.reduced_rank

    def lift(self, reduced: torch.Tensor) -> torch.Tensor:
        if reduced.shape[-1] != self.reduced_rank:
            raise ValueError("reduced auxiliary vector has the wrong shape")
        full = reduced.new_zeros(*reduced.shape[:-1], self.full_rank)
        for block in self.blocks:
            local = reduced[..., block.reduced_start : block.reduced_stop]
            lifted = local @ block.transform.mT
            full[..., block.full_indices] = lifted
        return full

    def project(self, full: torch.Tensor) -> torch.Tensor:
        if full.shape[-1] != self.full_rank:
            raise ValueError("full auxiliary vector has the wrong shape")
        reduced = full.new_empty(*full.shape[:-1], self.reduced_rank)
        for block in self.blocks:
            projected = full[..., block.full_indices] @ block.transform
            reduced[..., block.reduced_start : block.reduced_stop] = projected
        return reduced


def compile_atomwise_coulomb_rank_reduction(
    full_apply_batch: Callable[[torch.Tensor], torch.Tensor],
    charge: torch.Tensor,
    auxiliary_atom: torch.Tensor,
    atom_types: torch.Tensor,
    *,
    relative_threshold: float,
) -> AtomwiseCoulombRankReduction:
    """Compile transferable atom-local Coulomb rank reduction.

    Only one on-site authority block is evaluated per atom type.  Equivalent
    atoms reuse the same fixed local transformation, making setup independent
    of system size for a fixed element vocabulary.  The full operator is used
    to obtain the on-site block, so the reduction is consistent with the
    selected range-separated metric rather than a surrogate overlap metric.
    """

    if charge.ndim != 1 or auxiliary_atom.shape != charge.shape:
        raise ValueError("auxiliary charge/ownership dimensions disagree")
    if atom_types.ndim != 1:
        raise ValueError("atom types must be one-dimensional")
    atom_count = int(atom_types.numel())
    present_atoms = sorted({int(value) for value in auxiliary_atom.tolist()})
    if present_atoms != list(range(atom_count)):
        raise ValueError("every atom must own a contiguous auxiliary block")
    if not 0.0 <= relative_threshold < 1.0:
        raise ValueError("relative rank threshold must lie in [0, 1)")

    indices_by_atom = tuple(
        torch.nonzero(auxiliary_atom == atom).flatten()
        for atom in range(atom_count)
    )
    type_reductions: dict[int, CoulombRankReduction] = {}
    type_sizes: dict[int, int] = {}
    for atom_type in sorted({int(value) for value in atom_types.tolist()}):
        representative = int(torch.nonzero(atom_types == atom_type)[0])
        indices = indices_by_atom[representative]
        size = int(indices.numel())
        type_sizes[atom_type] = size
        probes = charge.new_zeros(size, charge.numel())
        probes[
            torch.arange(size, device=charge.device),
            indices,
        ] = 1.0
        # The on-site Coulomb block is an element/basis authority, not a
        # geometry-conditioned model output.  Detaching it is essential both
        # for transfer across an MD trajectory and to avoid retaining a full
        # Ewald setup tape in the fixed reduction.
        with torch.no_grad():
            applied = full_apply_batch(probes)
        if applied.shape != probes.shape:
            raise ValueError("batched Coulomb authority returned the wrong shape")
        onsite = applied[:, indices]
        onsite = 0.5 * (onsite + onsite.mT)
        type_reductions[atom_type] = compile_coulomb_rank_reduction(
            onsite,
            charge[indices],
            relative_threshold=relative_threshold,
        )

    blocks = []
    reduced_charge_parts = []
    reduced_start = 0
    for atom, indices in enumerate(indices_by_atom):
        atom_type = int(atom_types[atom])
        if int(indices.numel()) != type_sizes[atom_type]:
            raise ValueError("equivalent atoms have inconsistent auxiliary ranks")
        local = type_reductions[atom_type]
        reduced_stop = reduced_start + local.reduced_rank
        blocks.append(
            AtomwiseCoulombRankBlock(
                atom=atom,
                atom_type=atom_type,
                full_indices=indices,
                reduced_start=reduced_start,
                reduced_stop=reduced_stop,
                transform=local.transform,
                neutral_eigenvalues=local.neutral_eigenvalues,
                retained_neutral=local.retained_neutral,
            )
        )
        reduced_charge_parts.append(local.charge_reduced)
        reduced_start = reduced_stop
    return AtomwiseCoulombRankReduction(
        blocks=tuple(blocks),
        charge_reduced=torch.cat(reduced_charge_parts),
        full_rank=int(charge.numel()),
        reduced_rank=reduced_start,
        relative_threshold=float(relative_threshold),
    )


def compile_coulomb_rank_reduction(
    positive_metric: torch.Tensor,
    charge: torch.Tensor,
    *,
    relative_threshold: float,
) -> CoulombRankReduction:
    """Prune weak neutral modes of a positive Coulomb authority.

    The normalized charge direction is retained unconditionally because the
    periodic RI fit constrains it affinely.  Only eigenmodes of the explicit
    neutral quadratic form are thresholded.
    """

    if positive_metric.ndim != 2 or positive_metric.shape[0] != positive_metric.shape[1]:
        raise ValueError("positive compact metric must be square")
    if charge.shape != (positive_metric.shape[0],):
        raise ValueError("charge and metric dimensions disagree")
    if not 0.0 <= relative_threshold < 1.0:
        raise ValueError("relative rank threshold must lie in [0, 1)")
    metric = 0.5 * (positive_metric + positive_metric.mT)
    neutral = neutral_subspace_basis(charge)
    neutral_metric = neutral.mT @ metric @ neutral
    eigenvalues, eigenvectors = torch.linalg.eigh(
        0.5 * (neutral_metric + neutral_metric.mT)
    )
    maximum = eigenvalues.max().clamp_min(torch.finfo(metric.dtype).tiny)
    retained = eigenvalues > relative_threshold * maximum
    if bool((eigenvalues < -1e-10 * maximum).any()):
        raise RuntimeError("rank reduction requires a positive metric authority")
    normalized_charge = charge / torch.linalg.vector_norm(charge)
    neutral_transform = neutral @ eigenvectors[:, retained]
    transform = torch.cat((normalized_charge[:, None], neutral_transform), dim=1)
    return CoulombRankReduction(
        transform=transform,
        charge_reduced=transform.mT @ charge,
        neutral_eigenvalues=eigenvalues,
        retained_neutral=retained,
        relative_threshold=float(relative_threshold),
    )


class ReducedAuxiliaryCoulombOperator:
    """Apply a full auxiliary Q/QT pair in a fixed reduced basis."""

    def __init__(self, full_operator, reduction: CoulombRankReduction) -> None:
        self.full_operator = full_operator
        self.reduction = reduction

    def __getattr__(self, name: str):
        return getattr(self.full_operator, name)

    @property
    def basis(self):
        return self.full_operator.basis

    @property
    def naux(self) -> int:
        return self.reduction.reduced_rank

    @property
    def local_correction(self):
        return self.full_operator.local_correction

    def apply_Q(self, coefficients, centers, points):
        return self.full_operator.apply_Q(
            self.reduction.lift(coefficients), centers, points
        )

    def apply_QT(self, weighted_density, centers, points):
        full = self.full_operator.apply_QT(
            weighted_density, centers, points
        )
        return self.reduction.project(full)

    def materialize_Q(self, *args, **kwargs):
        full = self.full_operator.materialize_Q(*args, **kwargs)
        return self.reduction.project(full.mT).mT

    def materialize_Q_cuda(self, *args, **kwargs):
        full = self.full_operator.materialize_Q_cuda(*args, **kwargs)
        return self.reduction.project(full.mT).mT

    def contracted_Q_force_cuda(
        self, coefficients, weighted_points, centers, points, point_atoms
    ):
        return self.full_operator.contracted_Q_force_cuda(
            self.reduction.lift(coefficients),
            weighted_points,
            centers,
            points,
            point_atoms,
        )

    def contracted_Q_force(
        self, coefficients, weighted_points, centers, points, point_atoms
    ):
        return self.full_operator.contracted_Q_force(
            self.reduction.lift(coefficients),
            weighted_points,
            centers,
            points,
            point_atoms,
        )

    def contracted_Q_source_point_cuda(
        self, coefficients, weighted_points, centers, points
    ):
        return self.full_operator.contracted_Q_source_point_cuda(
            self.reduction.lift(coefficients),
            weighted_points,
            centers,
            points,
        )


def reduced_metric_apply(
    full_apply: Callable[[torch.Tensor], torch.Tensor],
    reduction: CoulombRankReduction,
) -> Callable[[torch.Tensor], torch.Tensor]:
    def apply(vector: torch.Tensor) -> torch.Tensor:
        return reduction.project(full_apply(reduction.lift(vector)))

    return apply


def exact_neutral_inverse_preconditioner(
    metric: torch.Tensor,
    charge: torch.Tensor,
    *,
    relative_threshold: float = 1e-14,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Exact inverse on the explicit neutral subspace.

    This is the decisive one-domain invariant: with the full one-water metric,
    constrained PCG must converge in one iteration.
    """

    neutral = neutral_subspace_basis(charge)
    reduced = neutral.mT @ metric @ neutral
    eigenvalues, eigenvectors = torch.linalg.eigh(0.5 * (reduced + reduced.mT))
    threshold = relative_threshold * eigenvalues.max().clamp_min(1e-30)
    retained = eigenvalues > threshold
    inverse = (
        eigenvectors[:, retained] / eigenvalues[retained]
    ) @ eigenvectors[:, retained].mT

    def apply(vector: torch.Tensor) -> torch.Tensor:
        return neutral @ (inverse @ (neutral.mT @ vector))

    return apply


def exact_neutral_coordinate_preconditioner(
    metric: torch.Tensor,
    charge: torch.Tensor,
    *,
    neutral_basis: torch.Tensor | None = None,
) -> tuple[Callable[[torch.Tensor], torch.Tensor], NeutralPreconditionerDiagnostics]:
    """Exact reduced inverse and permanent one-domain solver invariants."""

    neutral = (
        neutral_subspace_basis(charge)
        if neutral_basis is None
        else neutral_basis
    )
    reduced = neutral.mT @ metric @ neutral
    reduced = 0.5 * (reduced + reduced.mT)
    cholesky = torch.linalg.cholesky(reduced)

    def apply(vector: torch.Tensor) -> torch.Tensor:
        return torch.cholesky_solve(vector[:, None], cholesky)[:, 0]

    identity = torch.eye(
        len(reduced), dtype=reduced.dtype, device=reduced.device
    )
    inverse = torch.cholesky_inverse(cholesky)
    diagnostics = NeutralPreconditionerDiagnostics(
        symmetry_error=torch.linalg.matrix_norm(
            inverse - inverse.mT, ord=2
        ),
        minimum_eigenvalue=torch.linalg.eigvalsh(inverse).min(),
        inverse_identity_error=torch.linalg.matrix_norm(
            inverse @ reduced - identity, ord=2
        ),
    )
    return apply, diagnostics


@dataclass(frozen=True)
class PhysicalModeRelevance:
    eigenvalues: torch.Tensor
    absolute_coupling: torch.Tensor
    inverse_metric_weight: torch.Tensor
    energy_fraction: torch.Tensor
    neutral_eigenvectors: torch.Tensor


def physical_mode_relevance(
    positive_metric: torch.Tensor,
    charge: torch.Tensor,
    rhs_bank: torch.Tensor,
) -> PhysicalModeRelevance:
    """Measure physical auxiliary importance as ``b_i^2 / lambda_i``."""

    if rhs_bank.ndim == 1:
        rhs_bank = rhs_bank[None]
    if rhs_bank.ndim != 2 or rhs_bank.shape[1] != len(charge):
        raise ValueError("physical RHS bank and auxiliary metric disagree")
    neutral = neutral_subspace_basis(charge)
    reduced = neutral.mT @ positive_metric @ neutral
    eigenvalues, eigenvectors_reduced = torch.linalg.eigh(
        0.5 * (reduced + reduced.mT)
    )
    if bool((eigenvalues <= 0.0).any()):
        raise RuntimeError("physical relevance requires a positive authority")
    eigenvectors = neutral @ eigenvectors_reduced
    coupling = rhs_bank @ eigenvectors
    weight = coupling.square() / eigenvalues[None]
    total = weight.sum(dim=1, keepdim=True).clamp_min(1e-30)
    return PhysicalModeRelevance(
        eigenvalues=eigenvalues,
        absolute_coupling=coupling.abs(),
        inverse_metric_weight=weight,
        energy_fraction=weight / total,
        neutral_eigenvectors=eigenvectors,
    )
