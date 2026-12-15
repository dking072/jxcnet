"""Matrix-free near-table plus multipole auxiliary Coulomb metric."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import torch

from model.nao.multipole_auxiliary import CompactMultipoleBasis


@dataclass(frozen=True)
class CompactMetricSolveResult:
    coefficients: torch.Tensor
    iterations: int
    residual_norm: torch.Tensor
    relative_residual: torch.Tensor
    charge_error: torch.Tensor


@dataclass(frozen=True)
class MatrixFreeAuxiliaryMetric:
    """Compact near-field plus compressed far-field metric operator.

    The wrapper intentionally exposes no dense conversion.  It is the
    production boundary used by SCF and stationary-force code paths that must
    not accidentally materialize an ``naux x naux`` tensor.
    """

    apply_operator: Callable[[torch.Tensor], torch.Tensor]
    naux: int
    diagonal_shift: float = 0.0
    preconditioner: Callable[[torch.Tensor], torch.Tensor] | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return self.naux, self.naux

    def apply(self, coefficients: torch.Tensor) -> torch.Tensor:
        if coefficients.shape != (self.naux,):
            raise ValueError("matrix-free metric input has the wrong shape")
        result = self.apply_operator(coefficients)
        if self.diagonal_shift:
            result = result + self.diagonal_shift * coefficients
        return result


class ConstrainedCompactMetricSolver:
    """Warm-started fixed-charge PCG for a positive compact metric.

    The supplied operator must be the qualified compact Coulomb metric (or
    its positive Fourier-Gram authority), never a shifted or clipped shadow
    metric.  State is retained only as an initial guess and therefore does
    not change the converged variational solution.
    """

    def __init__(
        self,
        apply: Callable[[torch.Tensor], torch.Tensor],
        charge_vector: torch.Tensor,
        fitted_charge: float | torch.Tensor,
        *,
        preconditioner: Callable[[torch.Tensor], torch.Tensor] | None = None,
        tolerance: float = 1e-8,
        maximum_iterations: int = 500,
        fail_on_nonconvergence: bool = True,
    ) -> None:
        if charge_vector.ndim != 1:
            raise ValueError("auxiliary charge vector must be one-dimensional")
        if tolerance <= 0.0 or maximum_iterations <= 0:
            raise ValueError("invalid compact metric solver controls")
        self.apply = apply
        self.charge_vector = charge_vector
        self.fitted_charge = torch.as_tensor(
            fitted_charge,
            dtype=charge_vector.dtype,
            device=charge_vector.device,
        )
        self.preconditioner = preconditioner
        self.tolerance = float(tolerance)
        self.maximum_iterations = int(maximum_iterations)
        self.fail_on_nonconvergence = bool(fail_on_nonconvergence)
        self.initial: torch.Tensor | None = None
        self.last_result: CompactMetricSolveResult | None = None

    def reset(self) -> None:
        self.initial = None
        self.last_result = None

    def __call__(self, rhs: torch.Tensor) -> torch.Tensor:
        if rhs.shape != self.charge_vector.shape:
            raise ValueError("compact metric RHS has the wrong shape")
        coefficients, iterations, residual_norm = (
            affine_constrained_conjugate_gradient_operator(
                self.apply,
                rhs,
                self.charge_vector,
                self.fitted_charge,
                preconditioner=self.preconditioner,
                tolerance=self.tolerance,
                maximum_iterations=self.maximum_iterations,
                initial=self.initial,
            )
        )
        projected_rhs_norm = torch.linalg.vector_norm(
            rhs
            - self.charge_vector
            * (
                torch.dot(self.charge_vector, rhs)
                / torch.dot(self.charge_vector, self.charge_vector)
            )
        ).clamp_min(1e-30)
        charge_error = (
            torch.dot(self.charge_vector, coefficients)
            - self.fitted_charge
        )
        result = CompactMetricSolveResult(
            coefficients=coefficients,
            iterations=iterations,
            residual_norm=residual_norm,
            relative_residual=residual_norm / projected_rhs_norm,
            charge_error=charge_error,
        )
        if (
            self.fail_on_nonconvergence
            and float(result.relative_residual.detach()) > self.tolerance
        ):
            raise RuntimeError(
                "compact metric solve did not converge: "
                f"relative residual={float(result.relative_residual):.6e}, "
                f"iterations={iterations}"
            )
        self.initial = coefficients.detach()
        self.last_result = result
        return coefficients


class MultiConstraintCompactMetricSolver:
    """Warm-started PCG with several independent affine moment constraints.

    Disconnected compact components have independently conserved electron
    counts.  Constraining only their global sum permits the auxiliary fit to
    move small monopoles between distant fragments, which is harmless for a
    one-fragment energy but is amplified by the cancellation of the remote
    nuclear and Hartree potentials.  This solver keeps every supplied moment
    exact while retaining a matrix-free metric application.
    """

    def __init__(
        self,
        apply: Callable[[torch.Tensor], torch.Tensor],
        constraints: torch.Tensor,
        targets: torch.Tensor,
        *,
        preconditioner: Callable[[torch.Tensor], torch.Tensor] | None = None,
        tolerance: float = 1e-8,
        maximum_iterations: int = 500,
        fail_on_nonconvergence: bool = True,
    ) -> None:
        if constraints.ndim != 2:
            raise ValueError("auxiliary constraints must have shape [naux,count]")
        if targets.shape != (constraints.shape[1],):
            raise ValueError("auxiliary constraint targets have the wrong shape")
        gram = constraints.mT @ constraints
        if bool(torch.linalg.matrix_rank(gram) != len(targets)):
            raise ValueError("auxiliary constraints must be linearly independent")
        if tolerance <= 0.0 or maximum_iterations <= 0:
            raise ValueError("invalid compact metric solver controls")
        self.apply = apply
        self.constraints = constraints
        self.targets = targets.to(constraints)
        self.inverse_gram = torch.linalg.inv(gram)
        self.preconditioner = preconditioner
        self.tolerance = float(tolerance)
        self.maximum_iterations = int(maximum_iterations)
        self.fail_on_nonconvergence = bool(fail_on_nonconvergence)
        self.initial: torch.Tensor | None = None
        self.last_result: CompactMetricSolveResult | None = None

    def reset(self) -> None:
        self.initial = None
        self.last_result = None

    def __call__(self, rhs: torch.Tensor) -> torch.Tensor:
        if rhs.shape != (self.constraints.shape[0],):
            raise ValueError("compact metric RHS has the wrong shape")
        coefficients, iterations, residual_norm = (
            affine_multi_constrained_conjugate_gradient_operator(
                self.apply,
                rhs,
                self.constraints,
                self.targets,
                preconditioner=self.preconditioner,
                tolerance=self.tolerance,
                maximum_iterations=self.maximum_iterations,
                initial=self.initial,
            )
        )
        projector = orthogonal_constraint_projector(self.constraints)
        projected_rhs_norm = torch.linalg.vector_norm(
            projector.apply(rhs)
        ).clamp_min(1e-30)
        errors = self.constraints.mT @ coefficients - self.targets
        result = CompactMetricSolveResult(
            coefficients=coefficients,
            iterations=iterations,
            residual_norm=residual_norm,
            relative_residual=residual_norm / projected_rhs_norm,
            charge_error=errors.abs().max(),
        )
        if (
            self.fail_on_nonconvergence
            and float(result.relative_residual.detach()) > self.tolerance
        ):
            raise RuntimeError(
                "compact metric solve did not converge: "
                f"relative residual={float(result.relative_residual):.6e}, "
                f"iterations={iterations}"
            )
        self.initial = coefficients.detach()
        self.last_result = result
        return coefficients


class FixedChargeAuxiliaryMetricSolver:
    """Affine fixed-charge PCG with corrections in neutral coordinates."""

    def __init__(
        self,
        apply: Callable[[torch.Tensor], torch.Tensor],
        charge_vector: torch.Tensor,
        fitted_charge: float | torch.Tensor,
        *,
        neutral_basis: torch.Tensor | None = None,
        reduced_preconditioner: Callable[[torch.Tensor], torch.Tensor] | None = None,
        affine_inverse_weight: torch.Tensor | None = None,
        tolerance: float = 1e-8,
        maximum_iterations: int = 500,
        fail_on_nonconvergence: bool = True,
    ) -> None:
        from model.nao.auxiliary_reduction import (
            neutral_subspace_basis,
        )

        if charge_vector.ndim != 1:
            raise ValueError("auxiliary charge vector must be one-dimensional")
        neutral = (
            neutral_subspace_basis(charge_vector)
            if neutral_basis is None
            else neutral_basis
        )
        if neutral.shape != (len(charge_vector), len(charge_vector) - 1):
            raise ValueError("neutral basis has the wrong dimensions")
        tangent_error = torch.linalg.vector_norm(
            charge_vector @ neutral
        )
        if float(tangent_error) > 1e-10 * float(
            torch.linalg.vector_norm(charge_vector)
        ):
            raise ValueError("neutral basis violates the charge constraint")
        self.apply = apply
        self.charge_vector = charge_vector
        self.fitted_charge = torch.as_tensor(
            fitted_charge,
            dtype=charge_vector.dtype,
            device=charge_vector.device,
        )
        self.neutral_basis = neutral
        self.reduced_preconditioner = reduced_preconditioner
        if affine_inverse_weight is not None and affine_inverse_weight.shape not in {
            charge_vector.shape,
            (len(charge_vector), len(charge_vector)),
        }:
            raise ValueError("affine inverse weight has the wrong dimensions")
        self.affine_inverse_weight = affine_inverse_weight
        self.tolerance = float(tolerance)
        self.maximum_iterations = int(maximum_iterations)
        self.fail_on_nonconvergence = bool(fail_on_nonconvergence)
        self.initial_reduced: torch.Tensor | None = None
        self.last_result: CompactMetricSolveResult | None = None

    def reset(self) -> None:
        self.initial_reduced = None
        self.last_result = None

    def reduced_apply(self, vector: torch.Tensor) -> torch.Tensor:
        neutral = self.neutral_basis
        return neutral.mT @ self.apply(neutral @ vector)

    def __call__(self, rhs: torch.Tensor) -> torch.Tensor:
        if rhs.shape != self.charge_vector.shape:
            raise ValueError("compact metric RHS has the wrong shape")
        charge = self.charge_vector
        if self.affine_inverse_weight is None:
            weighted_charge = charge
        elif self.affine_inverse_weight.ndim == 1:
            weighted_charge = self.affine_inverse_weight * charge
        else:
            weighted_charge = self.affine_inverse_weight @ charge
        denominator = torch.dot(charge, weighted_charge)
        if bool(denominator <= 0.0):
            raise RuntimeError("affine charge weight is not positive")
        particular = weighted_charge * (self.fitted_charge / denominator)
        reduced_rhs = self.neutral_basis.mT @ (
            rhs - self.apply(particular)
        )
        reduced, iterations, residual_norm = conjugate_gradient_operator(
            self.reduced_apply,
            reduced_rhs,
            preconditioner=self.reduced_preconditioner,
            tolerance=self.tolerance,
            maximum_iterations=self.maximum_iterations,
            initial=self.initial_reduced,
        )
        coefficients = particular + self.neutral_basis @ reduced
        relative = residual_norm / torch.linalg.vector_norm(
            reduced_rhs
        ).clamp_min(1e-30)
        result = CompactMetricSolveResult(
            coefficients=coefficients,
            iterations=iterations,
            residual_norm=residual_norm,
            relative_residual=relative,
            charge_error=(
                torch.dot(charge, coefficients) - self.fitted_charge
            ),
        )
        if self.fail_on_nonconvergence and float(relative.detach()) > self.tolerance:
            raise RuntimeError(
                "neutral-coordinate compact metric solve did not converge: "
                f"relative residual={float(relative):.6e}, "
                f"iterations={iterations}"
            )
        self.initial_reduced = reduced.detach()
        self.last_result = result
        return coefficients


class DenseFixedChargeMetricSolver:
    """Factored dense fixed-charge solve for the small-system plan."""

    def __init__(
        self,
        metric: torch.Tensor,
        charge_vector: torch.Tensor,
        fitted_charge: float | torch.Tensor,
    ) -> None:
        if metric.shape != (len(charge_vector), len(charge_vector)):
            raise ValueError("dense metric and charge vector disagree")
        self.metric = 0.5 * (metric + metric.mT)
        self.apply = lambda vector: self.metric @ vector
        self.charge_vector = charge_vector
        self.fitted_charge = torch.as_tensor(
            fitted_charge, dtype=metric.dtype, device=metric.device
        )
        self.factor = torch.linalg.cholesky(self.metric)
        self.metric_inverse_charge = torch.cholesky_solve(
            charge_vector[:, None], self.factor
        )[:, 0]
        self.charge_denominator = torch.dot(
            charge_vector, self.metric_inverse_charge
        )
        self.last_result: CompactMetricSolveResult | None = None

    def __call__(self, rhs: torch.Tensor) -> torch.Tensor:
        unconstrained = torch.cholesky_solve(rhs[:, None], self.factor)[:, 0]
        multiplier = (
            torch.dot(self.charge_vector, unconstrained) - self.fitted_charge
        ) / self.charge_denominator
        coefficients = unconstrained - multiplier * self.metric_inverse_charge
        residual = rhs - self.metric @ coefficients
        # Only the tangent residual controls stationarity under fixed charge.
        residual = residual - self.charge_vector * (
            torch.dot(self.charge_vector, residual)
            / torch.dot(self.charge_vector, self.charge_vector)
        )
        residual_norm = torch.linalg.vector_norm(residual)
        rhs_norm = torch.linalg.vector_norm(rhs).clamp_min(1e-30)
        self.last_result = CompactMetricSolveResult(
            coefficients=coefficients,
            iterations=0,
            residual_norm=residual_norm,
            relative_residual=residual_norm / rhs_norm,
            charge_error=(
                torch.dot(self.charge_vector, coefficients) - self.fitted_charge
            ),
        )
        return coefficients


# Backward-compatible implementation name.  "Neutral" describes only the
# tangent coordinates, not the physical system or fitted auxiliary density.
NeutralCoordinateMetricSolver = FixedChargeAuxiliaryMetricSolver


@dataclass(frozen=True)
class AuxiliaryMomentMap:
    auxiliary_to_far: torch.Tensor
    auxiliary_moment: torch.Tensor
    far_rank: int


@dataclass(frozen=True)
class OrthogonalConstraintProjector:
    orthonormal_constraints: torch.Tensor

    def apply(self, vector: torch.Tensor) -> torch.Tensor:
        constraints = self.orthonormal_constraints
        return vector - constraints @ (constraints.mT @ vector)


def orthogonal_constraint_projector(
    constraints: torch.Tensor,
    *,
    tolerance: float = 1e-12,
) -> OrthogonalConstraintProjector:
    if constraints.ndim == 1:
        constraints = constraints[:, None]
    left, singular, _right = torch.linalg.svd(constraints, full_matrices=False)
    retained = singular > tolerance * singular.max().clamp_min(1e-30)
    return OrthogonalConstraintProjector(left[:, retained])


def auxiliary_charge_vector(
    basis: CompactMultipoleBasis,
) -> torch.Tensor:
    result = basis.shells[0].moments.new_zeros(basis.naux)
    for shell in basis.shells:
        if shell.angular == 0:
            selection = slice(shell.auxiliary_start, shell.auxiliary_stop)
            result[selection] = shell.moments / math.sqrt(4.0 * math.pi)
    return result


@dataclass(frozen=True)
class NearFarCoulombMetric:
    near_row: torch.Tensor
    near_column: torch.Tensor
    near_value: torch.Tensor
    moment_map: AuxiliaryMomentMap
    far_interaction: torch.Tensor
    diagonal_shift: float = 0.0

    @property
    def naux(self) -> int:
        return int(self.moment_map.auxiliary_to_far.numel())

    def apply(self, coefficients: torch.Tensor) -> torch.Tensor:
        if coefficients.shape != (self.naux,):
            raise ValueError("auxiliary coefficient dimensions disagree")
        result = coefficients.new_zeros(self.naux)
        result.index_add_(
            0,
            self.near_row,
            self.near_value * coefficients[self.near_column],
        )
        far_charge = coefficients.new_zeros(self.moment_map.far_rank)
        far_charge.index_add_(
            0,
            self.moment_map.auxiliary_to_far,
            self.moment_map.auxiliary_moment * coefficients,
        )
        far_potential = self.far_interaction @ far_charge
        result = (
            result
            + self.moment_map.auxiliary_moment * far_potential[self.moment_map.auxiliary_to_far]
        )
        if self.diagonal_shift:
            result = result + self.diagonal_shift * coefficients
        return result

    def dense(self) -> torch.Tensor:
        identity = torch.eye(
            self.naux,
            dtype=self.near_value.dtype,
            device=self.near_value.device,
        )
        return torch.stack([self.apply(column) for column in identity.mT], dim=1)


def compile_auxiliary_moment_map(
    basis: CompactMultipoleBasis,
) -> AuxiliaryMomentMap:
    """Map every radial auxiliary AO onto its atom/(l,m) far channel."""

    device = basis.shells[0].moments.device
    dtype = basis.shells[0].moments.dtype
    keys = sorted({(shell.atom, shell.angular) for shell in basis.shells})
    offsets = {}
    far_rank = 0
    for key in keys:
        offsets[key] = far_rank
        far_rank += 2 * key[1] + 1
    auxiliary_to_far = torch.empty(basis.naux, dtype=torch.long, device=device)
    auxiliary_moment = torch.empty(basis.naux, dtype=dtype, device=device)
    for shell in basis.shells:
        angular_channels = shell.angular_channels
        local_m = torch.arange(angular_channels, dtype=torch.long, device=device)
        mapping = (offsets[(shell.atom, shell.angular)] + local_m)[None].expand(
            shell.radial_channels, -1
        )
        moments = shell.moments[:, None].expand(-1, angular_channels)
        selection = slice(shell.auxiliary_start, shell.auxiliary_stop)
        auxiliary_to_far[selection] = mapping.reshape(-1)
        auxiliary_moment[selection] = moments.reshape(-1)
    return AuxiliaryMomentMap(
        auxiliary_to_far=auxiliary_to_far,
        auxiliary_moment=auxiliary_moment,
        far_rank=far_rank,
    )


def conjugate_gradient_metric(
    metric: NearFarCoulombMetric,
    rhs: torch.Tensor,
    *,
    diagonal_preconditioner: torch.Tensor | None = None,
    tolerance: float = 1e-8,
    maximum_iterations: int = 500,
    initial: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int, torch.Tensor]:
    """Warm-startable preconditioned CG for the matrix-free metric."""

    return conjugate_gradient_operator(
        metric.apply,
        rhs,
        diagonal_preconditioner=diagonal_preconditioner,
        tolerance=tolerance,
        maximum_iterations=maximum_iterations,
        initial=initial,
    )


def conjugate_gradient_operator(
    apply: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    *,
    diagonal_preconditioner: torch.Tensor | None = None,
    preconditioner: Callable[[torch.Tensor], torch.Tensor] | None = None,
    projector: Callable[[torch.Tensor], torch.Tensor] | None = None,
    tolerance: float = 1e-8,
    maximum_iterations: int = 500,
    initial: torch.Tensor | None = None,
    search_directions: list[torch.Tensor] | None = None,
    residual_replacement_interval: int = 25,
) -> tuple[torch.Tensor, int, torch.Tensor]:
    """Warm-startable PCG for any symmetric positive operator."""

    if diagonal_preconditioner is not None and preconditioner is not None:
        raise ValueError("provide only one PCG preconditioner")
    if residual_replacement_interval < 0:
        raise ValueError("residual replacement interval cannot be negative")

    def apply_preconditioner(vector):
        if preconditioner is not None:
            value = preconditioner(vector)
        elif diagonal_preconditioner is not None:
            value = vector / diagonal_preconditioner
        else:
            value = vector
        return projector(value) if projector is not None else value

    solution = torch.zeros_like(rhs) if initial is None else initial.clone()
    if projector is not None:
        rhs = projector(rhs)
        solution = projector(solution)
    residual = rhs - apply(solution)
    if projector is not None:
        residual = projector(residual)
    preconditioned = apply_preconditioner(residual)
    direction = preconditioned.clone()
    rz = torch.dot(residual, preconditioned)
    threshold = tolerance * torch.linalg.vector_norm(rhs).clamp_min(1e-30)
    residual_norm = torch.linalg.vector_norm(residual)
    iteration = 0
    while iteration < maximum_iterations and bool(residual_norm > threshold):
        if search_directions is not None:
            search_directions.append(direction.detach().clone())
        applied = apply(direction)
        denominator = torch.dot(direction, applied)
        if not bool(torch.isfinite(denominator)) or bool(denominator <= 0.0):
            raise RuntimeError("PCG operator is not positive definite on the search space")
        alpha = rz / denominator
        solution = solution + alpha * direction
        if projector is not None:
            solution = projector(solution)
        residual = residual - alpha * applied
        if projector is not None:
            residual = projector(residual)
        residual_norm = torch.linalg.vector_norm(residual)
        preconditioned = apply_preconditioner(residual)
        next_rz = torch.dot(residual, preconditioned)
        if not bool(torch.isfinite(next_rz)):
            raise RuntimeError("PCG residual became non-finite")
        replacement = (
            residual_replacement_interval > 0
            and (iteration + 1) % residual_replacement_interval == 0
        )
        if replacement:
            # Recursive CG residuals lose the small components first for the
            # compact RI metric's very broad spectrum.  Recompute the true
            # residual and restart the Krylov recurrence before that roundoff
            # becomes an artificial 1e-5 convergence floor.
            residual = rhs - apply(solution)
            if projector is not None:
                residual = projector(residual)
            residual_norm = torch.linalg.vector_norm(residual)
            preconditioned = apply_preconditioner(residual)
            next_rz = torch.dot(residual, preconditioned)
            direction = preconditioned.clone()
        else:
            direction = preconditioned + (next_rz / rz) * direction
        rz = next_rz
        iteration += 1
    return solution, iteration, residual_norm


def affine_constrained_conjugate_gradient_operator(
    apply: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    constraint: torch.Tensor,
    target: torch.Tensor | float,
    *,
    preconditioner: Callable[[torch.Tensor], torch.Tensor] | None = None,
    tolerance: float = 1e-8,
    maximum_iterations: int = 500,
    initial: torch.Tensor | None = None,
    search_directions: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, int, torch.Tensor]:
    """PCG on ``constraint.T @ solution = target``.

    The particular solution carries the conserved total auxiliary charge.
    Every Krylov update lies in the orthogonal neutral tangent space.  This is
    the appropriate periodic solve when the removed G=0 mode makes the
    unconstrained charged quadratic form singular or weakly indefinite.
    """

    if constraint.shape != rhs.shape:
        raise ValueError("constraint and rhs dimensions disagree")
    norm_squared = torch.dot(constraint, constraint)
    if bool(norm_squared <= 0.0):
        raise ValueError("affine constraint must be nonzero")
    target_tensor = torch.as_tensor(
        target, dtype=rhs.dtype, device=rhs.device
    )
    particular = constraint * (target_tensor / norm_squared)

    def project(vector):
        return vector - constraint * (
            torch.dot(constraint, vector) / norm_squared
        )

    reduced_rhs = project(rhs - apply(particular))

    def reduced_apply(vector):
        return project(apply(project(vector)))

    reduced_initial = (
        None if initial is None else project(initial - particular)
    )
    correction, iterations, residual_norm = conjugate_gradient_operator(
        reduced_apply,
        reduced_rhs,
        preconditioner=preconditioner,
        projector=project,
        tolerance=tolerance,
        maximum_iterations=maximum_iterations,
        initial=reduced_initial,
        search_directions=search_directions,
    )
    solution = particular + correction
    # Return the residual relevant to the constrained Euler equation.
    constrained_residual = project(rhs - apply(solution))
    return solution, iterations, torch.linalg.vector_norm(constrained_residual)


def affine_multi_constrained_conjugate_gradient_operator(
    apply: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    constraints: torch.Tensor,
    targets: torch.Tensor,
    *,
    preconditioner: Callable[[torch.Tensor], torch.Tensor] | None = None,
    tolerance: float = 1e-8,
    maximum_iterations: int = 500,
    initial: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int, torch.Tensor]:
    """PCG on ``constraints.T @ solution = targets`` without a dense metric."""

    if constraints.ndim != 2 or constraints.shape[0] != rhs.numel():
        raise ValueError("constraints must have shape [dimension,count]")
    if targets.shape != (constraints.shape[1],):
        raise ValueError("constraint targets have the wrong shape")
    gram = constraints.mT @ constraints
    inverse_gram = torch.linalg.inv(gram)

    def project(vector: torch.Tensor) -> torch.Tensor:
        return vector - constraints @ (
            inverse_gram @ (constraints.mT @ vector)
        )

    particular = constraints @ (inverse_gram @ targets.to(rhs))
    reduced_rhs = project(rhs - apply(particular))

    def reduced_apply(vector: torch.Tensor) -> torch.Tensor:
        return project(apply(project(vector)))

    reduced_initial = (
        None if initial is None else project(initial - particular)
    )
    correction, iterations, _residual_norm = conjugate_gradient_operator(
        reduced_apply,
        reduced_rhs,
        preconditioner=preconditioner,
        projector=project,
        tolerance=tolerance,
        maximum_iterations=maximum_iterations,
        initial=reduced_initial,
    )
    solution = particular + correction
    constrained_residual = project(rhs - apply(solution))
    return solution, iterations, torch.linalg.vector_norm(constrained_residual)
