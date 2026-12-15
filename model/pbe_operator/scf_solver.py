"""One solver state machine shared by differentiated training and deployment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import inspect
import json
from typing import Callable, Literal

import torch

from model.pbe_operator.differentiable_diis import (
    DifferentiableDIISConfig,
    cdiis_error_vector,
    differentiable_cdiis,
)
from model.pbe_operator.scf_residual import (
    commutator_residual,
)
from model.ks.generalized_eigh import solve_density_matrix

__all__ = [
    "SCFSolver",
    "SCFSolverConfig",
    "SCFBootstrapTarget",
    "SCFStep",
    "SCFTrajectory",
    "scf_solver_implementation_hash",
]


FockBuilder = Callable[..., torch.Tensor]
FallbackMode = Literal["newest-fock"]


@dataclass(frozen=True)
class SCFSolverConfig:
    """Frozen training/deployment solver contract.

    Iterations are zero based.  With ``diis_start_iteration=2``, iterations
    zero and one use density damping; CDIIS begins on the third Fock build.
    The first CDIIS history contains one vector and is therefore an identity
    extrapolation, matching the corresponding PySCF state machine.
    """

    nocc: int = 13
    damping: float = 0.5
    post_diis_damping: float = 0.0
    diis_start_iteration: int = 2
    diis_history: int = 8
    diis_regularization: float = 1.0e-12
    diis_coefficient_clip: float | None = None
    diis_fallback: FallbackMode = "newest-fock"
    residual_tolerance_ha: float = 1.0e-4
    maximum_iterations: int = 50
    eigensolver_gap_floor_ha: float = 1.0e-7
    include_t0: bool = True

    def __post_init__(self) -> None:
        if self.nocc <= 0:
            raise ValueError("nocc must be positive")
        if not 0.0 <= self.damping < 1.0:
            raise ValueError("pre-DIIS damping must lie in [0,1)")
        if not 0.0 <= self.post_diis_damping < 1.0:
            raise ValueError("post-DIIS damping must lie in [0,1)")
        if self.diis_start_iteration < 0:
            raise ValueError("DIIS start cannot be negative")
        if self.diis_history < 1:
            raise ValueError("DIIS history must be positive")
        if self.diis_regularization < 0.0:
            raise ValueError("DIIS regularization cannot be negative")
        if self.residual_tolerance_ha <= 0.0:
            raise ValueError("residual tolerance must be positive")
        if self.maximum_iterations < 1:
            raise ValueError("maximum iterations must be positive")
        if self.eigensolver_gap_floor_ha <= 0.0:
            raise ValueError("eigensolver gap floor must be positive")

    @property
    def diis(self) -> DifferentiableDIISConfig:
        return DifferentiableDIISConfig(
            history=self.diis_history,
            regularization=self.diis_regularization,
            coefficient_clip=self.diis_coefficient_clip,
        )


@dataclass(frozen=True)
class SCFStep:
    iteration: int
    density: torch.Tensor
    fock: torch.Tensor
    effective_fock: torch.Tensor
    residual_rms: torch.Tensor
    residual_matrix: torch.Tensor
    rebuilt_density: torch.Tensor | None
    orbital_energies: torch.Tensor | None
    diis_coefficients: torch.Tensor | None
    diis_condition_number: torch.Tensor | None
    diis_fallback: torch.Tensor | None
    damping: float


@dataclass(frozen=True)
class SCFBootstrapTarget:
    """Detached-target solver updates without an unused terminal Fock."""

    initial_density: torch.Tensor
    density: torch.Tensor
    residuals: torch.Tensor
    fock_builds: int
    orbital_coefficients: torch.Tensor


@dataclass(frozen=True)
class SCFTrajectory:
    initial_density: torch.Tensor
    steps: tuple[SCFStep, ...]
    final_density: torch.Tensor
    converged: torch.Tensor
    stop_iteration: torch.Tensor
    fock_builds: int
    fixed_unroll: bool

    @property
    def residuals(self) -> torch.Tensor:
        return torch.stack([step.residual_rms for step in self.steps])

    @property
    def final_step(self) -> SCFStep:
        return self.steps[-1]


def scf_solver_implementation_hash() -> str:
    """Hash only deployment-critical source used by a checkpoint.

    Auxiliary methods (for example a detached R-c target generator) must not
    invalidate a deployment checkpoint when the actual damped/CDIIS state
    machine is byte-for-byte unchanged.  Conversely, include the residual,
    CDIIS, and generalized density rebuild dependencies so a numerical change
    outside this class still fails closed.
    """

    components = (
        SCFSolver._advance,
        SCFSolver.fixed_unroll,
        SCFSolver.run_to_threshold,
        cdiis_error_vector,
        differentiable_cdiis,
        commutator_residual,
        solve_density_matrix,
    )
    source = "\n".join(inspect.getsource(value) for value in components)
    return hashlib.sha256(source.encode()).hexdigest()


class SCFSolver:
    """Differentiable damped/CDIIS restricted SCF state machine."""

    def __init__(self, config: SCFSolverConfig | None = None) -> None:
        self.config = config or SCFSolverConfig()

    def provenance(self) -> dict:
        return {
            "schema": "scf-solver.v1",
            "implementation_sha256": scf_solver_implementation_hash(),
            "config": asdict(self.config),
        }

    def assert_provenance(self, value: dict) -> None:
        expected = self.provenance()
        if json.dumps(value, sort_keys=True) != json.dumps(
            expected, sort_keys=True
        ):
            raise RuntimeError(
                "checkpoint solver provenance differs from deployment"
            )

    def _advance(
        self,
        *,
        iteration: int,
        density: torch.Tensor,
        fock: torch.Tensor,
        overlap: torch.Tensor,
        fock_history: list[torch.Tensor],
        error_history: list[torch.Tensor],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        float,
    ]:
        coefficients = None
        condition = None
        fallback = None
        effective_fock = fock
        if iteration >= self.config.diis_start_iteration:
            fock_history.append(fock)
            error_history.append(
                cdiis_error_vector(overlap, density, fock)
            )
            if len(fock_history) > self.config.diis_history:
                del fock_history[0]
                del error_history[0]
            result = differentiable_cdiis(
                fock_history, error_history, self.config.diis
            )
            effective_fock = result.value
            coefficients = result.coefficients
            condition = result.condition_number
            fallback = result.fallback
            damping = self.config.post_diis_damping
        else:
            damping = self.config.damping

        rebuilt, energies, orbital_coefficients = solve_density_matrix(
            effective_fock,
            overlap,
            self.config.nocc,
            gap_floor=self.config.eigensolver_gap_floor_ha,
        )
        next_density = (
            float(damping) * density
            + (1.0 - float(damping)) * rebuilt
        )
        next_density = 0.5 * (
            next_density + next_density.transpose(-1, -2).conj()
        )
        return (
            next_density,
            rebuilt,
            energies,
            effective_fock,
            coefficients,
            condition,
            fallback,
            orbital_coefficients,
            float(damping),
        )

    def fixed_unroll(
        self,
        initial_density: torch.Tensor,
        overlap: torch.Tensor,
        fock_builder: FockBuilder,
        *,
        steps: int = 2,
        create_graph: bool = True,
        stop_threshold_ha: float | None = None,
    ) -> SCFTrajectory:
        """Run at most ``steps`` updates and retain the visited residuals.

        ``stop_threshold_ha`` is a graph-efficiency option for threshold-aware
        training.  When every batch member already satisfies the declared
        threshold, the terminal certificate is returned immediately instead
        of constructing solver states that the loss would subsequently mask.
        Omitting it preserves the historical exact fixed-unroll contract.
        """

        if steps < 0:
            raise ValueError("fixed unroll length cannot be negative")
        if (
            stop_threshold_ha is not None
            and stop_threshold_ha <= 0.0
        ):
            raise ValueError("stop threshold must be positive")
        density = initial_density
        fock_history: list[torch.Tensor] = []
        error_history: list[torch.Tensor] = []
        trajectory: list[SCFStep] = []
        for iteration in range(steps + 1):
            fock = fock_builder(density, create_graph=create_graph)
            residual = commutator_residual(
                fock,
                density,
                overlap,
                nocc=self.config.nocc,
            )
            reached_threshold = (
                stop_threshold_ha is not None
                and bool(
                    (
                        residual.rms.detach()
                        < float(stop_threshold_ha)
                    ).all()
                )
            )
            if iteration == steps or reached_threshold:
                trajectory.append(
                    SCFStep(
                        iteration=iteration,
                        density=density,
                        fock=fock,
                        effective_fock=fock,
                        residual_rms=residual.rms,
                        residual_matrix=residual.matrix,
                        rebuilt_density=None,
                        orbital_energies=None,
                        diis_coefficients=None,
                        diis_condition_number=None,
                        diis_fallback=None,
                        damping=0.0,
                    )
                )
                break
            (
                next_density,
                rebuilt,
                energies,
                effective_fock,
                coefficients,
                condition,
                fallback,
                _orbital_coefficients,
                damping,
            ) = self._advance(
                iteration=iteration,
                density=density,
                fock=fock,
                overlap=overlap,
                fock_history=fock_history,
                error_history=error_history,
            )
            trajectory.append(
                SCFStep(
                    iteration=iteration,
                    density=density,
                    fock=fock,
                    effective_fock=effective_fock,
                    residual_rms=residual.rms,
                    residual_matrix=residual.matrix,
                    rebuilt_density=rebuilt,
                    orbital_energies=energies,
                    diis_coefficients=coefficients,
                    diis_condition_number=condition,
                    diis_fallback=fallback,
                    damping=damping,
                )
            )
            density = next_density
        batch_shape = initial_density.shape[:-2]
        if stop_threshold_ha is None:
            converged = torch.zeros(
                batch_shape or (),
                dtype=torch.bool,
                device=initial_density.device,
            )
        else:
            converged = (
                trajectory[-1].residual_rms.detach()
                < float(stop_threshold_ha)
            )
        stop = torch.full(
            batch_shape or (),
            trajectory[-1].iteration,
            dtype=torch.long,
            device=initial_density.device,
        )
        return SCFTrajectory(
            initial_density=initial_density,
            steps=tuple(trajectory),
            final_density=density,
            converged=converged,
            stop_iteration=stop,
            fock_builds=len(trajectory),
            fixed_unroll=True,
        )

    def bootstrap_target(
        self,
        initial_density: torch.Tensor,
        overlap: torch.Tensor,
        fock_builder: FockBuilder,
        *,
        updates: int = 1,
    ) -> SCFBootstrapTarget:
        """Apply exact solver updates without building a terminal certificate.

        R-c treats the resulting density as a detached regression target.  A
        normal fixed unroll has T+1 Fock builds because its loss includes the
        residual at the terminal state.  That final build is mathematically
        irrelevant to R-c and is omitted here.
        """

        if updates < 1:
            raise ValueError("bootstrap target needs at least one update")
        density = initial_density.detach()
        fock_history: list[torch.Tensor] = []
        error_history: list[torch.Tensor] = []
        residuals = []
        orbital_coefficients = None
        for iteration in range(updates):
            fock = fock_builder(density, create_graph=False)
            residuals.append(
                commutator_residual(
                    fock,
                    density,
                    overlap,
                    nocc=self.config.nocc,
                ).rms
            )
            (
                density,
                _rebuilt,
                _energies,
                _effective_fock,
                _coefficients,
                _condition,
                _fallback,
                orbital_coefficients,
                _damping,
            ) = self._advance(
                iteration=iteration,
                density=density,
                fock=fock,
                overlap=overlap,
                fock_history=fock_history,
                error_history=error_history,
            )
        return SCFBootstrapTarget(
            initial_density=initial_density,
            density=density.detach(),
            residuals=torch.stack(residuals),
            fock_builds=updates,
            orbital_coefficients=orbital_coefficients.detach(),
        )

    def run_to_threshold(
        self,
        initial_density: torch.Tensor,
        overlap: torch.Tensor,
        fock_builder: FockBuilder,
        *,
        create_graph: bool = False,
    ) -> SCFTrajectory:
        """Run the deployment state machine to the declared loose threshold.

        Batched deployment retains a common loop and freezes each converged
        member in place.  Fock-build accounting is therefore exposed per
        member through ``stop_iteration + 1``; ``fock_builds`` is the number
        of grouped launches.
        """

        density = initial_density
        batch_shape = density.shape[:-2]
        converged = torch.zeros(
            batch_shape or (),
            dtype=torch.bool,
            device=density.device,
        )
        stop = torch.full(
            batch_shape or (),
            -1,
            dtype=torch.long,
            device=density.device,
        )
        fock_history: list[torch.Tensor] = []
        error_history: list[torch.Tensor] = []
        trajectory: list[SCFStep] = []
        for iteration in range(self.config.maximum_iterations):
            fock = fock_builder(density, create_graph=create_graph)
            residual = commutator_residual(
                fock,
                density,
                overlap,
                nocc=self.config.nocc,
            )
            newly = (~converged) & (
                residual.rms < self.config.residual_tolerance_ha
            )
            stop = torch.where(
                newly, torch.full_like(stop, iteration), stop
            )
            converged = converged | newly
            if bool(converged.all()):
                trajectory.append(
                    SCFStep(
                        iteration=iteration,
                        density=density,
                        fock=fock,
                        effective_fock=fock,
                        residual_rms=residual.rms,
                        residual_matrix=residual.matrix,
                        rebuilt_density=None,
                        orbital_energies=None,
                        diis_coefficients=None,
                        diis_condition_number=None,
                        diis_fallback=None,
                        damping=0.0,
                    )
                )
                break
            (
                proposed_density,
                rebuilt,
                energies,
                effective_fock,
                coefficients,
                condition,
                fallback,
                _orbital_coefficients,
                damping,
            ) = self._advance(
                iteration=iteration,
                density=density,
                fock=fock,
                overlap=overlap,
                fock_history=fock_history,
                error_history=error_history,
            )
            active = ~converged
            while active.ndim < density.ndim:
                active = active.unsqueeze(-1)
            next_density = torch.where(active, proposed_density, density)
            trajectory.append(
                SCFStep(
                    iteration=iteration,
                    density=density,
                    fock=fock,
                    effective_fock=effective_fock,
                    residual_rms=residual.rms,
                    residual_matrix=residual.matrix,
                    rebuilt_density=rebuilt,
                    orbital_energies=energies,
                    diis_coefficients=coefficients,
                    diis_condition_number=condition,
                    diis_fallback=fallback,
                    damping=damping,
                )
            )
            density = next_density
        else:
            # The last state still needs a Fock/residual certificate.
            fock = fock_builder(density, create_graph=create_graph)
            residual = commutator_residual(
                fock,
                density,
                overlap,
                nocc=self.config.nocc,
            )
            trajectory.append(
                SCFStep(
                    iteration=self.config.maximum_iterations,
                    density=density,
                    fock=fock,
                    effective_fock=fock,
                    residual_rms=residual.rms,
                    residual_matrix=residual.matrix,
                    rebuilt_density=None,
                    orbital_energies=None,
                    diis_coefficients=None,
                    diis_condition_number=None,
                    diis_fallback=None,
                    damping=0.0,
                )
            )
        return SCFTrajectory(
            initial_density=initial_density,
            steps=tuple(trajectory),
            final_density=density,
            converged=converged,
            stop_iteration=stop,
            fock_builds=len(trajectory),
            fixed_unroll=False,
        )
