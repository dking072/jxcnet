"""Matrix-free closed-shell TDA and adiabatic TDDFT utilities.

The response operator is deliberately expressed in canonical occupied--
virtual coordinates.  Chemistry-specific code supplies a batched action of
the spin-adapted density kernel ``K``; this module supplies the diagonal gap,
block-Davidson eigensolver, Casida transformation, transition observables,
and natural transition orbitals.

The internal excitation layout is ``[..., occupied, virtual]``.  This agrees
with PySCF's restricted TDA convention and makes a PySCF ``gen_vind`` result a
direct normalization authority for a supplied action.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
import os
import time

import torch


Tensor = torch.Tensor
KernelAction = Callable[[Tensor], Tensor]
LinearAction = Callable[[Tensor], Tensor]


@dataclass(frozen=True)
class DavidsonResult:
    """Lowest roots of a real symmetric matrix-free operator."""

    eigenvalues: Tensor
    eigenvectors: Tensor
    residual_norms: Tensor
    converged: Tensor
    iterations: int
    action_calls: int
    subspace_dimension: int
    diagnostics: dict[str, object] | None = None


@dataclass(frozen=True)
class NTOResult:
    """Natural transition orbitals for one canonical excitation amplitude."""

    singular_values: Tensor
    hole_coefficients: Tensor
    particle_coefficients: Tensor


@dataclass(frozen=True)
class TDDFTResult:
    """Canonical excitation roots and optional one-electron observables."""

    method: str
    channel: str
    excitation_energies_ha: Tensor
    amplitudes: Tensor
    residual_norms: Tensor
    converged: Tensor
    iterations: int
    action_calls: int
    transition_dipoles_au: Tensor | None = None
    oscillator_strengths: Tensor | None = None
    ntos: tuple[NTOResult, ...] = ()
    squared_eigenvalues_ha2: Tensor | None = None
    solver_diagnostics: dict[str, object] | None = None


@dataclass(frozen=True)
class CanonicalPointFeatureProjector:
    r"""Cached exact OV-to-point-descriptor map for a fixed MO reference.

    Each row block stores the derivative of one per-spin grid descriptor with
    respect to canonical transition amplitudes, in the order

    ``rho, grad_x, grad_y, grad_z, tau``.

    The map is shared by singlet and triplet response.  Spin adaptation is
    applied only after the GEMM, and its transpose is used to return the
    point-functional response to OV space.  Thus this is a change of
    contraction order, not an auxiliary-basis approximation.
    """

    matrix: Tensor
    points: int
    occupied: int
    virtual: int

    @property
    def ov_dimension(self) -> int:
        return self.occupied * self.virtual

    @property
    def storage_bytes(self) -> int:
        return self.matrix.numel() * self.matrix.element_size()

    def expand(self, amplitudes: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``rho``, ``grad``, and ``tau`` transition descriptors."""

        single = amplitudes.ndim == 2
        block = amplitudes[None] if single else amplitudes
        if block.ndim != 3 or tuple(block.shape[1:]) != (
            self.occupied,
            self.virtual,
        ):
            raise ValueError("canonical amplitudes do not match point projector")
        flat = block.reshape(block.shape[0], -1).to(self.matrix)
        features = flat @ self.matrix.mT
        density = features[:, : self.points]
        gradient = features[:, self.points : 4 * self.points].reshape(
            block.shape[0], 3, self.points
        )
        kinetic = features[:, 4 * self.points :]
        if single:
            return density[0], gradient[0], kinetic[0]
        return density, gradient, kinetic

    def transpose(
        self,
        density: Tensor,
        gradient: Tensor,
        kinetic: Tensor,
    ) -> Tensor:
        """Apply the exact descriptor-to-OV transpose in one block GEMM."""

        single = density.ndim == 1
        density_block = density[None] if single else density
        gradient_block = gradient[None] if single else gradient
        kinetic_block = kinetic[None] if single else kinetic
        block = density_block.shape[0]
        if density_block.shape != (block, self.points):
            raise ValueError("point-density response has the wrong shape")
        if gradient_block.shape != (block, 3, self.points):
            raise ValueError("point-gradient response has the wrong shape")
        if kinetic_block.shape != (block, self.points):
            raise ValueError("point-kinetic response has the wrong shape")
        features = torch.cat(
            (density_block, gradient_block.reshape(block, -1), kinetic_block),
            dim=1,
        ).to(self.matrix)
        result = (features @ self.matrix).reshape(block, self.occupied, self.virtual)
        return result[0] if single else result


def canonical_point_feature_projector(
    ao: Tensor,
    ao_gradient: Tensor,
    occupied_coefficients: Tensor,
    virtual_coefficients: Tensor,
    *,
    dtype: torch.dtype = torch.float32,
    point_chunk: int = 256,
) -> CanonicalPointFeatureProjector:
    r"""Build the exact ``X_ia -> (rho, grad rho, tau)`` point map.

    ``ao`` has shape ``[point,AO]`` and ``ao_gradient`` has shape
    ``[3,point,AO]``.  Construction is point-blocked so the only persistent
    large object is the final five-descriptor projector.
    """

    if ao.ndim != 2 or ao_gradient.shape != (3, *ao.shape):
        raise ValueError("AO values/gradients have incompatible point shapes")
    if occupied_coefficients.ndim != 2 or virtual_coefficients.ndim != 2:
        raise ValueError("canonical MO coefficients must be matrices")
    if (
        occupied_coefficients.shape[0] != ao.shape[1]
        or virtual_coefficients.shape[0] != ao.shape[1]
    ):
        raise ValueError("AO and canonical MO ranks disagree")
    if point_chunk < 1:
        raise ValueError("point projector chunk must be positive")

    points = int(ao.shape[0])
    occupied = int(occupied_coefficients.shape[1])
    virtual = int(virtual_coefficients.shape[1])
    ov = occupied * virtual
    matrix = torch.empty(
        (5 * points, ov),
        dtype=dtype,
        device=ao.device,
    )
    co = occupied_coefficients.to(device=ao.device, dtype=dtype)
    cv = virtual_coefficients.to(device=ao.device, dtype=dtype)
    for start in range(0, points, int(point_chunk)):
        stop = min(start + int(point_chunk), points)
        values = ao[start:stop].to(dtype)
        derivatives = ao_gradient[:, start:stop].to(dtype)
        occupied_values = values @ co
        virtual_values = values @ cv
        occupied_gradients = torch.einsum("xgm,mi->xgi", derivatives, co)
        virtual_gradients = torch.einsum("xgm,ma->xga", derivatives, cv)
        density = torch.einsum("gi,ga->gia", occupied_values, virtual_values).reshape(
            stop - start, ov
        )
        gradient = (
            torch.einsum("xgi,ga->xgia", occupied_gradients, virtual_values)
            + torch.einsum("gi,xga->xgia", occupied_values, virtual_gradients)
        ).reshape(3, stop - start, ov)
        kinetic = 0.5 * torch.einsum("xgi,xga->gia", occupied_gradients, virtual_gradients).reshape(
            stop - start, ov
        )
        matrix[start:stop] = density
        for component in range(3):
            row_start = (component + 1) * points + start
            matrix[row_start : row_start + (stop - start)] = gradient[component]
        matrix[4 * points + start : 4 * points + stop] = kinetic
    return CanonicalPointFeatureProjector(
        matrix=matrix,
        points=points,
        occupied=occupied,
        virtual=virtual,
    )


def canonical_transition_density(
    amplitudes: Tensor,
    occupied_coefficients: Tensor,
    virtual_coefficients: Tensor,
) -> Tensor:
    r"""Map canonical ``X_ia`` amplitudes to symmetric per-spin AO DMs.

    The returned perturbation is

    .. math::

       \delta P^\sigma = \tfrac12(A + A^T),\qquad
       A=C_v X^T C_o^T.

    Consequently a restricted singlet direction uses
    ``(delta P alpha, delta P beta) = (T, T)`` and its total charge
    perturbation is ``2 T = A + A.T``.  A triplet direction instead uses
    ``(T, -T)``.  This convention exactly matches PySCF's restricted TDA
    ``gen_vind`` normalization while exposing physical charge/spin density
    coordinates to differentiable functionals.
    """

    if amplitudes.ndim == 2:
        amplitudes = amplitudes[None]
        squeeze = True
    elif amplitudes.ndim == 3:
        squeeze = False
    else:
        raise ValueError(
            "amplitudes must have shape [occupied, virtual] or [block, occupied, virtual]"
        )
    if occupied_coefficients.ndim != 2 or virtual_coefficients.ndim != 2:
        raise ValueError("canonical MO coefficient arrays must be matrices")
    expected = (occupied_coefficients.shape[1], virtual_coefficients.shape[1])
    if tuple(amplitudes.shape[1:]) != expected:
        raise ValueError(
            f"amplitude shape {tuple(amplitudes.shape[1:])} does not match occupied/virtual dimensions {expected}"
        )
    if occupied_coefficients.shape[0] != virtual_coefficients.shape[0]:
        raise ValueError("occupied and virtual coefficients use different AO ranks")
    nonsymmetric = torch.einsum(
        "pa,bia,qi->bpq",
        virtual_coefficients,
        amplitudes,
        occupied_coefficients,
    )
    result = 0.5 * (nonsymmetric + nonsymmetric.mT)
    return result[0] if squeeze else result


def canonical_tda_exchange_density(
    amplitudes: Tensor,
    occupied_coefficients: Tensor,
    virtual_coefficients: Tensor,
) -> Tensor:
    r"""Map restricted-TDA amplitudes to the one-sided exchange AO density.

    GPU4PySCF constructs ``A = C_v X.T C_o.T`` and stores the transpose of
    its final virtual--occupied projection.  For a transpose-covariant
    exchange map this is equivalently obtained from

    .. math::

       A^T = C_o X C_v^T

    followed by the ordinary ``C_o.T @ V @ C_v`` projection.  Unlike
    :func:`canonical_transition_density`, this helper deliberately does not
    symmetrize the AO direction: doing so mixes the TDA ``A`` and ``B``
    exchange blocks.
    """

    if amplitudes.ndim == 2:
        amplitudes = amplitudes[None]
        squeeze = True
    elif amplitudes.ndim == 3:
        squeeze = False
    else:
        raise ValueError(
            "amplitudes must have shape [occupied, virtual] or [block, occupied, virtual]"
        )
    if occupied_coefficients.ndim != 2 or virtual_coefficients.ndim != 2:
        raise ValueError("canonical MO coefficient arrays must be matrices")
    expected = (occupied_coefficients.shape[1], virtual_coefficients.shape[1])
    if tuple(amplitudes.shape[1:]) != expected:
        raise ValueError(
            f"amplitude shape {tuple(amplitudes.shape[1:])} does not match occupied/virtual dimensions {expected}"
        )
    if occupied_coefficients.shape[0] != virtual_coefficients.shape[0]:
        raise ValueError("occupied and virtual coefficients use different AO ranks")
    result = torch.einsum(
        "pi,bia,qa->bpq",
        occupied_coefficients,
        amplitudes,
        virtual_coefficients,
    )
    return result[0] if squeeze else result


def project_ao_response(
    ao_potential: Tensor,
    occupied_coefficients: Tensor,
    virtual_coefficients: Tensor,
) -> Tensor:
    """Project one or more AO response potentials into canonical OV space."""

    if ao_potential.ndim == 2:
        ao_potential = ao_potential[None]
        squeeze = True
    elif ao_potential.ndim == 3:
        squeeze = False
    else:
        raise ValueError("AO response must have shape [ao, ao] or [block, ao, ao]")
    rank = occupied_coefficients.shape[0]
    if (
        occupied_coefficients.ndim != 2
        or virtual_coefficients.ndim != 2
        or virtual_coefficients.shape[0] != rank
        or tuple(ao_potential.shape[1:]) != (rank, rank)
    ):
        raise ValueError("AO response and canonical coefficients have incompatible shapes")
    result = torch.einsum(
        "pi,bpq,qa->bia",
        occupied_coefficients,
        ao_potential,
        virtual_coefficients,
    )
    return result[0] if squeeze else result


def transport_canonical_amplitudes(
    amplitudes: Tensor,
    previous_occupied_coefficients: Tensor,
    previous_virtual_coefficients: Tensor,
    current_occupied_coefficients: Tensor,
    current_virtual_coefficients: Tensor,
    current_previous_ao_overlap: Tensor,
) -> Tensor:
    r"""Transport OV amplitudes between nearby molecular geometries.

    ``current_previous_ao_overlap`` is the rectangular cross-geometry matrix
    ``<phi_current|phi_previous>``.  The occupied and virtual subspace maps
    are applied on both sides, preserving the AO transition operator when
    the two orbital subspaces differ only by rotations.
    """

    single = amplitudes.ndim == 2
    block = amplitudes[None] if single else amplitudes
    if block.ndim != 3:
        raise ValueError("amplitudes must have shape [occupied, virtual] or a root block")
    current_rank, previous_rank = current_previous_ao_overlap.shape
    if (
        previous_occupied_coefficients.shape[0] != previous_rank
        or previous_virtual_coefficients.shape[0] != previous_rank
        or current_occupied_coefficients.shape[0] != current_rank
        or current_virtual_coefficients.shape[0] != current_rank
        or block.shape[1] != previous_occupied_coefficients.shape[1]
        or block.shape[2] != previous_virtual_coefficients.shape[1]
    ):
        raise ValueError("cross-overlap, orbitals, and amplitudes have incompatible shapes")
    occupied_map = (
        current_occupied_coefficients.mT
        @ current_previous_ao_overlap
        @ previous_occupied_coefficients
    )
    virtual_map = (
        current_virtual_coefficients.mT
        @ current_previous_ao_overlap
        @ previous_virtual_coefficients
    )
    transported = torch.einsum(
        "ij,rjb,ab->ria",
        occupied_map,
        block,
        virtual_map,
    )
    return transported[0] if single else transported


def spin_adapted_energy_kernel(
    energy: Callable[[Tensor, Tensor], Tensor],
    p_alpha: Tensor,
    p_beta: Tensor,
    occupied_coefficients: Tensor,
    virtual_coefficients: Tensor,
    *,
    channel: str,
    batch_hvps: bool = True,
    vectorized_hvps: bool = False,
    cache_linearization: bool = False,
    profile_timing: bool = False,
) -> KernelAction:
    """Construct a canonical spin-adapted Hxc action from a scalar energy.

    ``energy(P_alpha, P_beta)`` must return a scalar and may contain any
    differentiable Hartree/XC implementation.  The accepted ground-state
    density matrices are treated as fixed Hessian expansion points.  A
    singlet action differentiates along ``(T,T)``; a triplet action uses
    ``(T,-T)``.  Only the alpha-spin Fock response is projected because the
    beta response is symmetry-related at a closed-shell reference.

    By default all directions in a Davidson block share one retained
    first-derivative graph.  With ``cache_linearization=True`` the same graph
    is retained for the complete eigensolve instead of rebuilding the energy
    and first derivative for every Davidson block.  Their second VJPs are
    evaluated sequentially
    because production sparse-grid custom autograd operators do not provide
    the batching rules required by ``is_grads_batched=True``.  This still
    avoids rebuilding the energy and first derivative for every Davidson
    vector.  Set ``vectorized_hvps=True`` to request one vmap-backed VJP for
    the complete block, or ``batch_hvps=False`` for the deliberately
    low-memory one-direction authority path.
    """

    if channel not in {"singlet", "triplet"}:
        raise ValueError("response channel must be 'singlet' or 'triplet'")
    if p_alpha.ndim != 2 or p_beta.shape != p_alpha.shape:
        raise ValueError("reference spin densities must be equal-rank AO matrices")
    if p_alpha.shape != (occupied_coefficients.shape[0],) * 2:
        raise ValueError("reference density and canonical coefficients disagree")
    alpha_reference = p_alpha.detach()
    beta_reference = p_beta.detach()
    spin_sign = 1.0 if channel == "singlet" else -1.0
    cached_linearization: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
    stage_seconds = {
        "linearization_setup": 0.0,
        "ov_to_ao": 0.0,
        "hvp": 0.0,
        "ao_to_ov": 0.0,
    }
    stage_calls = {name: 0 for name in stage_seconds}

    def _stage(name: str, function):
        if not profile_timing:
            return function()
        if alpha_reference.device.type == "cuda":
            torch.cuda.synchronize(alpha_reference.device)
        started = time.perf_counter()
        result = function()
        if alpha_reference.device.type == "cuda":
            torch.cuda.synchronize(alpha_reference.device)
        stage_seconds[name] += time.perf_counter() - started
        stage_calls[name] += 1
        return result

    def _build_linearization() -> tuple[Tensor, Tensor, Tensor, Tensor]:
        def build():
            with torch.enable_grad():
                alpha = alpha_reference.detach().requires_grad_(True)
                beta = beta_reference.detach().requires_grad_(True)
                scalar = energy(alpha, beta)
                gradient_alpha, gradient_beta = torch.autograd.grad(
                    scalar,
                    (alpha, beta),
                    create_graph=True,
                )
            return alpha, beta, gradient_alpha, gradient_beta

        return _stage("linearization_setup", build)

    if cache_linearization:
        cached_linearization.append(_build_linearization())

    def apply(amplitudes: Tensor) -> Tensor:
        single = amplitudes.ndim == 2
        block = amplitudes[None] if single else amplitudes
        if block.ndim != 3:
            raise ValueError(
                "response amplitudes must have shape [occupied, virtual] or "
                "[block, occupied, virtual]"
            )
        directions = _stage(
            "ov_to_ao",
            lambda: canonical_transition_density(
                block,
                occupied_coefficients,
                virtual_coefficients,
            ),
        )
        linearization = cached_linearization[0] if cached_linearization else _build_linearization()
        alpha, beta, gradient_alpha, gradient_beta = linearization
        if vectorized_hvps:

            def vectorized_hvp():
                hessian_vector = torch.autograd.grad(
                    (gradient_alpha, gradient_beta),
                    (alpha, beta),
                    grad_outputs=(directions, spin_sign * directions),
                    is_grads_batched=True,
                    retain_graph=cache_linearization,
                )
                return hessian_vector

            hessian_vector = _stage("hvp", vectorized_hvp)
            alpha_response = 0.5 * (hessian_vector[0] + hessian_vector[0].mT)
            result = _stage(
                "ao_to_ov",
                lambda: project_ao_response(
                    alpha_response,
                    occupied_coefficients,
                    virtual_coefficients,
                ),
            )
        elif batch_hvps:

            def sequential_hvps():
                projected = []
                for index, direction in enumerate(directions):
                    hessian_vector = torch.autograd.grad(
                        (gradient_alpha, gradient_beta),
                        (alpha, beta),
                        grad_outputs=(direction, spin_sign * direction),
                        retain_graph=(cache_linearization or index + 1 < directions.shape[0]),
                    )
                    alpha_response = 0.5 * (hessian_vector[0] + hessian_vector[0].mT)
                    projected.append(
                        project_ao_response(
                            alpha_response,
                            occupied_coefficients,
                            virtual_coefficients,
                        )
                    )
                return torch.stack(projected)

            result = _stage("hvp", sequential_hvps)
        else:
            if cache_linearization:
                raise ValueError(
                    "cached linearization requires batched or vectorized HVP execution"
                )
            projected = []
            for direction in directions:
                _, hessian_vector = torch.autograd.functional.hvp(
                    energy,
                    (alpha_reference, beta_reference),
                    (direction, spin_sign * direction),
                    create_graph=False,
                    strict=False,
                )
                alpha_response = 0.5 * (hessian_vector[0] + hessian_vector[0].mT)
                projected.append(
                    project_ao_response(
                        alpha_response,
                        occupied_coefficients,
                        virtual_coefficients,
                    )
                )
            result = torch.stack(projected)
        return result[0] if single else result

    def timing_report() -> dict[str, object]:
        return {
            "cache_linearization": bool(cache_linearization),
            "profile_timing": bool(profile_timing),
            "stage_seconds": dict(stage_seconds),
            "stage_calls": dict(stage_calls),
        }

    def release_linearization() -> None:
        cached_linearization.clear()

    apply.timing_report = timing_report  # type: ignore[attr-defined]
    apply.release_linearization = release_linearization  # type: ignore[attr-defined]

    return apply


def spin_adapted_provider_kernel(
    provider,
    p_alpha: Tensor,
    p_beta: Tensor,
    occupied_coefficients: Tensor,
    virtual_coefficients: Tensor,
    *,
    channel: str,
) -> KernelAction:
    """Bind a native spin-resolved Hessian provider to canonical OV space.

    The provider must expose ``response_action`` and may expose the more
    efficient ``projected_response_action``.  Both receive physical per-spin
    AO density directions.  A restricted singlet uses ``(T,T)`` and a
    triplet uses ``(T,-T)``; only the alpha-spin response is returned, exactly
    matching :func:`spin_adapted_energy_kernel` and PySCF's restricted TDA
    normalization.

    Davidson blocks are evaluated one vector at a time because fixed-geometry
    production providers may own a batch-one grid context.  They nevertheless
    reuse every geometry-dependent factorization and response metric.
    """

    if channel not in {"singlet", "triplet"}:
        raise ValueError("response channel must be 'singlet' or 'triplet'")
    if p_alpha.ndim != 2 or p_beta.shape != p_alpha.shape:
        raise ValueError("reference spin densities must be equal-rank AO matrices")
    if (
        occupied_coefficients.ndim != 2
        or virtual_coefficients.ndim != 2
        or p_alpha.shape != (occupied_coefficients.shape[0],) * 2
        or virtual_coefficients.shape[0] != occupied_coefficients.shape[0]
    ):
        raise ValueError("reference density and canonical coefficients disagree")
    projected = getattr(provider, "projected_response_action", None)
    spin_sign = 1.0 if channel == "singlet" else -1.0
    action_calls = 0

    def apply(amplitudes: Tensor) -> Tensor:
        nonlocal action_calls
        single = amplitudes.ndim == 2
        block = amplitudes[None] if single else amplitudes
        if block.ndim != 3 or tuple(block.shape[1:]) != (
            occupied_coefficients.shape[1],
            virtual_coefficients.shape[1],
        ):
            raise ValueError(
                "response amplitudes must have shape [occupied, virtual] or "
                "[block, occupied, virtual]"
            )
        output_dtype = block.dtype
        directions = canonical_transition_density(
            block.to(occupied_coefficients),
            occupied_coefficients,
            virtual_coefficients,
        )
        rows = []
        for direction in directions:
            if projected is None:
                alpha, _beta = provider.response_action(
                    p_alpha,
                    p_beta,
                    direction,
                    spin_sign * direction,
                )
                alpha = project_ao_response(
                    alpha,
                    occupied_coefficients,
                    virtual_coefficients,
                )
            else:
                alpha, _beta = projected(
                    p_alpha,
                    p_beta,
                    direction,
                    spin_sign * direction,
                    left_orbitals=occupied_coefficients,
                    right_orbitals=virtual_coefficients,
                )
            # A Davidson action is a numerical linear-operator evaluation,
            # never a training graph.  Some variational providers implement
            # their HVP with internal first derivatives and consequently
            # return a tensor carrying a transient autograd history.  Letting
            # that history escape retains every provider graph across the
            # eigensolve and also makes the result impossible to share with
            # CuPy through DLPack.  The Hessian value is unchanged by this
            # inference boundary.
            rows.append(alpha.to(dtype=output_dtype).detach())
        action_calls += len(rows)
        result = torch.stack(rows)
        return result[0] if single else result

    def timing_report() -> dict[str, object]:
        return {
            "provider_action_vectors": action_calls,
            "channel": channel,
            "projected_provider_action": projected is not None,
        }

    apply.timing_report = timing_report  # type: ignore[attr-defined]
    return apply


def spin_adapted_exchange_provider_kernel(
    provider,
    p_alpha: Tensor,
    p_beta: Tensor,
    occupied_coefficients: Tensor,
    virtual_coefficients: Tensor,
    *,
    channel: str,
) -> KernelAction:
    r"""Bind a native nonlocal-exchange provider to restricted TDA space.

    The provider must expose ``one_sided_response_action`` and may expose
    ``projected_one_sided_response_action``.  In contrast to
    :func:`spin_adapted_provider_kernel`, this adapter supplies the
    nonsymmetric ``C_o X C_v^T`` AO direction required by restricted TDA.
    Symmetrizing that direction would add the de-excitation (``B``-block)
    exchange action and is therefore incorrect even for a scalar variational
    exchange functional.
    """

    if channel not in {"singlet", "triplet"}:
        raise ValueError("response channel must be 'singlet' or 'triplet'")
    if p_alpha.ndim != 2 or p_beta.shape != p_alpha.shape:
        raise ValueError("reference spin densities must be equal-rank AO matrices")
    if (
        occupied_coefficients.ndim != 2
        or virtual_coefficients.ndim != 2
        or p_alpha.shape != (occupied_coefficients.shape[0],) * 2
        or virtual_coefficients.shape[0] != occupied_coefficients.shape[0]
    ):
        raise ValueError("reference density and canonical coefficients disagree")
    action = getattr(provider, "one_sided_response_action", None)
    if action is None:
        raise TypeError("exchange provider lacks one_sided_response_action")
    projected = getattr(provider, "projected_one_sided_response_action", None)
    spin_sign = 1.0 if channel == "singlet" else -1.0
    action_calls = 0

    def apply(amplitudes: Tensor) -> Tensor:
        nonlocal action_calls
        single = amplitudes.ndim == 2
        block = amplitudes[None] if single else amplitudes
        if block.ndim != 3 or tuple(block.shape[1:]) != (
            occupied_coefficients.shape[1],
            virtual_coefficients.shape[1],
        ):
            raise ValueError(
                "response amplitudes must have shape [occupied, virtual] or "
                "[block, occupied, virtual]"
            )
        output_dtype = block.dtype
        directions = canonical_tda_exchange_density(
            block.to(occupied_coefficients),
            occupied_coefficients,
            virtual_coefficients,
        )
        rows = []
        for direction in directions:
            if projected is None:
                alpha, _beta = action(
                    p_alpha,
                    p_beta,
                    direction,
                    spin_sign * direction,
                )
                alpha = project_ao_response(
                    alpha,
                    occupied_coefficients,
                    virtual_coefficients,
                )
            else:
                alpha, _beta = projected(
                    p_alpha,
                    p_beta,
                    direction,
                    spin_sign * direction,
                    left_orbitals=occupied_coefficients,
                    right_orbitals=virtual_coefficients,
                )
            rows.append(alpha.to(dtype=output_dtype).detach())
        action_calls += len(rows)
        result = torch.stack(rows)
        return result[0] if single else result

    def timing_report() -> dict[str, object]:
        return {
            "provider_action_vectors": action_calls,
            "channel": channel,
            "projected_provider_action": projected is not None,
            "one_sided_exchange": True,
        }

    apply.timing_report = timing_report  # type: ignore[attr-defined]
    return apply


def separable_exchange_tda_kernel(
    chart: Tensor,
    coupling: Tensor,
    occupied_coefficients: Tensor,
    virtual_coefficients: Tensor,
) -> KernelAction:
    r"""Bind a separable nonlocal exchange map to restricted TDA OV space.

    For ``B_r = C.T @ diag(F[:,r]) @ C`` and
    ``coupling = F @ F.T``, GPU4PySCF restricted TDA constructs

    .. math::

       A=C_vX^TC_o^T

    and stores ``(C_v.T @ (-K[A]) @ C_o).T`` in OV order.  Since every
    ``B_r`` is symmetric, this equals ``C_o.T @ (-K[A.T]) @ C_v``.  It is
    not the response to the symmetric static density ``(A+A.T)/2``; that
    latter action mixes the TDA A and B blocks for nonlocal exchange.

    The contraction remains entirely in the point chart and never forms an
    AO transition density or AO exchange matrix.
    """

    if chart.ndim != 2:
        raise ValueError("exchange chart must have shape [point,AO]")
    if coupling.shape != (chart.shape[0], chart.shape[0]):
        raise ValueError("exchange coupling and chart dimensions disagree")
    if (
        occupied_coefficients.ndim != 2
        or virtual_coefficients.ndim != 2
        or occupied_coefficients.shape[0] != chart.shape[1]
        or virtual_coefficients.shape[0] != chart.shape[1]
    ):
        raise ValueError("exchange chart and orbital coefficients disagree")
    if not (
        chart.device
        == coupling.device
        == occupied_coefficients.device
        == virtual_coefficients.device
        and chart.dtype
        == coupling.dtype
        == occupied_coefficients.dtype
        == virtual_coefficients.dtype
    ):
        raise ValueError("exchange chart, coupling, and orbitals must match")

    chart_occupied = chart @ occupied_coefficients
    chart_virtual = chart @ virtual_coefficients

    def apply(amplitudes: Tensor) -> Tensor:
        single = amplitudes.ndim == 2
        block = amplitudes[None] if single else amplitudes
        if block.ndim != 3 or tuple(block.shape[1:]) != (
            occupied_coefficients.shape[1],
            virtual_coefficients.shape[1],
        ):
            raise ValueError("exchange amplitudes have the wrong OV dimensions")
        output_dtype = block.dtype
        working = block.to(chart)
        gamma = torch.einsum(
            "pi,bia,qa->bpq",
            chart_occupied,
            working,
            chart_virtual,
        )
        right = (gamma * coupling) @ chart_virtual
        result = -(chart_occupied.mT.unsqueeze(0) @ right)
        result = result.to(dtype=output_dtype).detach()
        return result[0] if single else result

    return apply


def spin_adapted_point_feature_kernel(
    xc_energy: Callable[[Tensor, Tensor, Tensor], Tensor],
    density_features: Tensor,
    gradient_features: Tensor,
    kinetic_features: Tensor,
    projector: CanonicalPointFeatureProjector,
    *,
    channel: str,
    density_active_mask: Tensor | None = None,
    j_energy: Callable[[Tensor], Tensor] | None = None,
    j_point_density: Tensor | None = None,
    xc_hvp_mode: str = "reverse",
    xc_local_hessian: Tensor | None = None,
    profile_timing: bool = False,
) -> KernelAction:
    r"""Build an exact cached point-descriptor TDA kernel.

    The ground-state functional is linearized once with respect to its
    per-spin ``rho``, ``grad rho``, and ``tau`` inputs.  Davidson vectors are
    mapped through :class:`CanonicalPointFeatureProjector`, the descriptor
    Hessian is applied in one batched VJP, and the result is returned through
    the exact transpose.  Optional learned-J response is evaluated in the
    same point-density coordinates.  No AO density matrix or AO Hessian VJP
    is constructed inside the iterative solve.
    """

    if channel not in {"singlet", "triplet"}:
        raise ValueError("response channel must be 'singlet' or 'triplet'")
    if xc_hvp_mode not in {"reverse", "forward-linearized", "explicit-local"}:
        raise ValueError(
            "XC point-feature HVP mode must be reverse, forward-linearized, or explicit-local"
        )
    points = projector.points
    if density_features.shape != (2, points):
        raise ValueError("XC density features have the wrong shape")
    if gradient_features.shape != (2, 3, points):
        raise ValueError("XC gradient features have the wrong shape")
    if kinetic_features.shape != (2, points):
        raise ValueError("XC kinetic features have the wrong shape")
    if (j_energy is None) != (j_point_density is None):
        raise ValueError("learned-J energy and point density must be supplied together")
    if j_point_density is not None and j_point_density.shape != (1, points):
        raise ValueError("learned-J point density has the wrong shape")
    if xc_hvp_mode == "explicit-local":
        if xc_local_hessian is None or xc_local_hessian.shape != (points, 10, 10):
            raise ValueError("explicit-local XC mode requires a [point,10,10] descriptor Hessian")
    elif xc_local_hessian is not None:
        raise ValueError("an explicit XC Hessian is valid only in explicit-local mode")

    spin_sign = 1.0 if channel == "singlet" else -1.0
    if density_active_mask is None:
        active = torch.ones(
            (2, points),
            dtype=density_features.dtype,
            device=density_features.device,
        )
    else:
        if density_active_mask.shape != (2, points):
            raise ValueError("XC density clamp mask has the wrong shape")
        active = density_active_mask.to(density_features)

    stage_seconds = {
        "ov_to_features": 0.0,
        "xc_hvp": 0.0,
        "j_hvp": 0.0,
        "features_to_ov": 0.0,
    }
    stage_calls = {name: 0 for name in stage_seconds}
    device = density_features.device

    def _stage(name: str, function):
        if not profile_timing:
            return function()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        result = function()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        stage_seconds[name] += time.perf_counter() - started
        stage_calls[name] += 1
        return result

    with torch.enable_grad():
        rho = density_features.detach().requires_grad_(True)
        grad = gradient_features.detach().requires_grad_(True)
        tau = kinetic_features.detach().requires_grad_(True)
        if xc_hvp_mode == "explicit-local":
            xc_gradient = ()
            xc_linear_action = None
        elif xc_hvp_mode == "forward-linearized":
            xc_gradient_function = torch.func.grad(xc_energy, argnums=(0, 1, 2))
            xc_gradient, xc_linear_action = torch.func.linearize(
                xc_gradient_function,
                rho.detach(),
                grad.detach(),
                tau.detach(),
            )
        else:
            xc_scalar = xc_energy(rho, grad, tau)
            xc_gradient = torch.autograd.grad(
                xc_scalar,
                (rho, grad, tau),
                create_graph=True,
            )
            xc_linear_action = None
        if j_energy is not None:
            assert j_point_density is not None
            j_rho = j_point_density.detach().requires_grad_(True)
            j_scalar = j_energy(j_rho)
            (j_gradient,) = torch.autograd.grad(
                j_scalar,
                j_rho,
                create_graph=True,
            )
        else:
            j_rho = j_gradient = None

    def apply(amplitudes: Tensor) -> Tensor:
        single = amplitudes.ndim == 2
        block = amplitudes[None] if single else amplitudes
        density_direction, gradient_direction, kinetic_direction = _stage(
            "ov_to_features", lambda: projector.expand(block)
        )
        density_direction_xc = density_direction[:, None] * active[None]
        gradient_direction_xc = torch.stack(
            (gradient_direction, spin_sign * gradient_direction), dim=1
        )
        kinetic_direction_xc = torch.stack(
            (kinetic_direction, spin_sign * kinetic_direction), dim=1
        )
        # The two spin densities use the same raw transition field, but a
        # clamped ground-state density contributes no rho tangent on the
        # inactive side of the clamp.
        density_direction_xc = torch.stack(
            (
                density_direction_xc[:, 0],
                spin_sign * density_direction_xc[:, 1],
            ),
            dim=1,
        )

        def xc_hvp():
            if xc_local_hessian is not None:
                descriptor_direction = torch.cat(
                    (
                        density_direction_xc.movedim(1, 2),
                        gradient_direction_xc.permute(0, 3, 1, 2).reshape(
                            block.shape[0], points, 6
                        ),
                        kinetic_direction_xc.movedim(1, 2),
                    ),
                    dim=2,
                ).to(xc_local_hessian)
                descriptor_response = torch.einsum(
                    "poi,bpi->bpo", xc_local_hessian, descriptor_direction
                )
                return (
                    descriptor_response[:, :, :2].movedim(2, 1),
                    descriptor_response[:, :, 2:8]
                    .reshape(block.shape[0], points, 2, 3)
                    .permute(0, 2, 3, 1),
                    descriptor_response[:, :, 8:].movedim(2, 1),
                )
            if xc_linear_action is not None:
                return torch.vmap(xc_linear_action)(
                    density_direction_xc,
                    gradient_direction_xc,
                    kinetic_direction_xc,
                )
            return torch.autograd.grad(
                xc_gradient,
                (rho, grad, tau),
                grad_outputs=(
                    density_direction_xc,
                    gradient_direction_xc,
                    kinetic_direction_xc,
                ),
                is_grads_batched=True,
                retain_graph=True,
            )

        rho_response, gradient_response, kinetic_response = _stage("xc_hvp", xc_hvp)
        alpha_density_response = rho_response[:, 0] * active[0]
        alpha_gradient_response = gradient_response[:, 0]
        alpha_kinetic_response = kinetic_response[:, 0]

        if channel == "singlet" and j_gradient is not None:
            assert j_rho is not None

            def j_hvp():
                (response,) = torch.autograd.grad(
                    j_gradient,
                    j_rho,
                    grad_outputs=2.0 * density_direction[:, None].to(j_gradient),
                    is_grads_batched=True,
                    retain_graph=True,
                )
                return response

            j_response = _stage("j_hvp", j_hvp)
            alpha_density_response = alpha_density_response + j_response[:, 0].to(
                alpha_density_response
            )

        result = _stage(
            "features_to_ov",
            lambda: projector.transpose(
                alpha_density_response,
                alpha_gradient_response,
                alpha_kinetic_response,
            ),
        )
        result = result.to(amplitudes)
        return result[0] if single else result

    def timing_report() -> dict[str, object]:
        return {
            "profile_timing": bool(profile_timing),
            "xc_hvp_mode": xc_hvp_mode,
            "projector_storage_bytes": int(projector.storage_bytes),
            "projector_dtype": str(projector.matrix.dtype),
            "stage_seconds": dict(stage_seconds),
            "stage_calls": dict(stage_calls),
        }

    def release_linearization() -> None:
        nonlocal xc_gradient, j_gradient
        xc_gradient = ()  # type: ignore[assignment]
        j_gradient = None

    apply.timing_report = timing_report  # type: ignore[attr-defined]
    apply.release_linearization = release_linearization  # type: ignore[attr-defined]
    return apply


def pointwise_xc_descriptor_hessian(
    xc_energy: Callable[[Tensor, Tensor, Tensor], Tensor],
    density_features: Tensor,
    gradient_features: Tensor,
    kinetic_features: Tensor,
) -> Tensor:
    r"""Materialize the exact local XC descriptor Hessian once.

    The descriptor order is ``rho_a, rho_b, grad_a_xyz, grad_b_xyz,
    tau_a, tau_b``.  ``xc_energy`` must be semilocal in its dynamic density
    descriptors: static geometry features and quadrature weights are allowed,
    but different grid points must not couple.  Ten simultaneous reverse
    directions recover every local Hessian column without constructing the
    enormous global point-to-point Hessian.
    """

    if density_features.ndim != 2 or density_features.shape[0] != 2:
        raise ValueError("XC density features must have shape [2,point]")
    points = int(density_features.shape[1])
    if gradient_features.shape != (2, 3, points):
        raise ValueError("XC gradient features must have shape [2,3,point]")
    if kinetic_features.shape != (2, points):
        raise ValueError("XC kinetic features must have shape [2,point]")

    with torch.enable_grad():
        rho = density_features.detach().requires_grad_(True)
        grad = gradient_features.detach().requires_grad_(True)
        tau = kinetic_features.detach().requires_grad_(True)
        scalar = xc_energy(rho, grad, tau)
        gradient = torch.autograd.grad(scalar, (rho, grad, tau), create_graph=True)

        rho_basis = torch.zeros((10, 2, points), dtype=rho.dtype, device=rho.device)
        grad_basis = torch.zeros((10, 2, 3, points), dtype=grad.dtype, device=grad.device)
        tau_basis = torch.zeros((10, 2, points), dtype=tau.dtype, device=tau.device)
        rho_basis[0, 0] = 1
        rho_basis[1, 1] = 1
        for spin in range(2):
            for component in range(3):
                grad_basis[2 + 3 * spin + component, spin, component] = 1
        tau_basis[8, 0] = 1
        tau_basis[9, 1] = 1
        response = torch.autograd.grad(
            gradient,
            (rho, grad, tau),
            grad_outputs=(rho_basis, grad_basis, tau_basis),
            is_grads_batched=True,
        )

    # response is indexed [input_descriptor, output_descriptor, point].
    packed = torch.cat(
        (
            response[0],
            response[1].reshape(10, 6, points),
            response[2],
        ),
        dim=1,
    )
    return packed.permute(2, 1, 0).contiguous().detach()


def orbital_gaps(
    occupied_energies: Tensor,
    virtual_energies: Tensor,
) -> Tensor:
    """Return ``epsilon_a - epsilon_i`` with shape ``[occupied, virtual]``."""

    if occupied_energies.ndim != 1 or virtual_energies.ndim != 1:
        raise ValueError("occupied and virtual energies must be one-dimensional")
    gaps = virtual_energies[None, :] - occupied_energies[:, None]
    if not bool(torch.all(torch.isfinite(gaps))):
        raise ValueError("orbital gaps contain nonfinite values")
    if bool(torch.any(gaps <= 0.0)):
        raise ValueError(
            "canonical response requires positive occupied--virtual gaps; "
            f"minimum={float(gaps.min())}"
        )
    return gaps


def _as_block(value: Tensor, dimension: int) -> tuple[Tensor, tuple[int, ...]]:
    if value.ndim < 1:
        raise ValueError("response vectors must have at least one dimension")
    shape = tuple(value.shape[1:])
    if math.prod(shape) != dimension:
        raise ValueError(
            f"response-vector trailing dimension is {math.prod(shape)}, expected {dimension}"
        )
    return value.reshape(value.shape[0], dimension), shape


def tda_action(gaps: Tensor, kernel_action: KernelAction) -> LinearAction:
    """Build ``A X = D X + K X`` for a spin-adapted TDA kernel."""

    if gaps.ndim != 2:
        raise ValueError("TDA gaps must have shape [occupied, virtual]")

    def apply(vectors: Tensor) -> Tensor:
        if vectors.ndim != 3 or tuple(vectors.shape[1:]) != tuple(gaps.shape):
            raise ValueError("TDA vectors must have shape [block, occupied, virtual]")
        response = kernel_action(vectors)
        if response.shape != vectors.shape:
            raise ValueError("kernel action changed the excitation-vector shape")
        return gaps[None] * vectors + response

    return apply


def casida_squared_action(gaps: Tensor, kernel_action: KernelAction) -> LinearAction:
    r"""Build the Hermitian squared adiabatic TDDFT operator.

    For a real density functional in the spin-adapted channel,

    .. math::

       \Omega = D^{1/2}(D + 2K)D^{1/2}.
    """

    if gaps.ndim != 2:
        raise ValueError("Casida gaps must have shape [occupied, virtual]")
    square_root = gaps.sqrt()

    def apply(vectors: Tensor) -> Tensor:
        if vectors.ndim != 3 or tuple(vectors.shape[1:]) != tuple(gaps.shape):
            raise ValueError("Casida vectors must have shape [block, occupied, virtual]")
        weighted = square_root[None] * vectors
        response = kernel_action(weighted)
        if response.shape != vectors.shape:
            raise ValueError("kernel action changed the excitation-vector shape")
        return square_root[None] * (gaps[None] * weighted + 2.0 * response)

    return apply


def _orthonormalize(
    candidates: Tensor,
    basis: Tensor | None = None,
    *,
    threshold: float,
) -> Tensor:
    """Modified Gram--Schmidt for row-major block vectors."""

    if candidates.ndim != 2:
        raise ValueError("Davidson candidate block must be a matrix")
    import os

    if candidates.is_cuda and os.environ.get("MLES_DAVIDSON_BLOCK_ORTHO", "1") == "1":
        return _orthonormalize_block(candidates, basis, threshold=threshold)
    accepted: list[Tensor] = []
    for row in candidates:
        vector = row.clone()
        # Reorthogonalize twice.  Low roots can be tightly clustered and a
        # single pass was observably insufficient in float32 response tests.
        for _ in range(2):
            if basis is not None and basis.numel():
                vector = vector - (basis @ vector) @ basis
            if accepted:
                local = torch.stack(accepted)
                vector = vector - (local @ vector) @ local
        norm = torch.linalg.vector_norm(vector)
        if bool(torch.isfinite(norm)) and float(norm) > threshold:
            accepted.append(vector / norm)
    if not accepted:
        return candidates.new_empty((0, candidates.shape[1]))
    return torch.stack(accepted)


def _orthonormalize_block(candidates: Tensor, basis: Tensor | None, *, threshold: float) -> Tensor:
    """_orthonormalize with one host synchronization (MLES_DAVIDSON_BLOCK_ORTHO=1, default on CUDA): the same two
    passes per candidate against the basis (as block GEMMs over all candidates: the basis pass of a row does not
    depend on the other rows) and against the earlier accepted candidates in order, with a rejected candidate entering
    the later passes as zero (as if it were absent); the norms and acceptance stay on the device until the end.  The
    per-row form tested each norm on the host (two syncs per candidate)."""
    vectors = candidates.clone()
    if basis is not None and basis.numel():
        vectors = vectors - (vectors @ basis.mT) @ basis
    rows = []
    norms = []
    for i in range(vectors.shape[0]):
        vector = vectors[i]
        for sweep in range(2):
            if sweep == 1 and basis is not None and basis.numel():
                vector = vector - (basis @ vector) @ basis
            if rows:
                local = torch.stack(rows)
                vector = vector - (local @ vector) @ local
        norm = torch.linalg.vector_norm(vector)
        keep = torch.isfinite(norm) & (norm > threshold)
        rows.append(torch.where(keep, vector / torch.where(keep, norm, torch.ones_like(norm)),
                                torch.zeros_like(vector)))
        norms.append(keep)
    keep = torch.stack(norms).cpu()
    if not bool(keep.any()):
        return candidates.new_empty((0, candidates.shape[1]))
    return torch.stack([row for row, k in zip(rows, keep.tolist()) if k])


def _projected_eigh(projected: Tensor) -> tuple[Tensor, Tensor]:
    """eigh of the Davidson projected matrix: on the host (LAPACK) up to MLES_DAVIDSON_HOST_EIGH rows (default 128;
    0: always the device solver).  A device eigh of a 30-130 row matrix is 34-300 kernel launches and 0.5-3 ms
    (cuSOLVER), the host one 0.1-2 ms after one copy; the Ritz step synchronizes on the residual norms anyway.  The
    same symmetric eigenproblem: values and vectors to rounding (vector signs may differ: immaterial here)."""
    import os

    limit = int(os.environ.get("MLES_DAVIDSON_HOST_EIGH", "128"))
    if projected.device.type != "cuda" or projected.shape[-1] > limit:
        return torch.linalg.eigh(projected)
    import numpy as np

    values, vectors = np.linalg.eigh(projected.detach().cpu().numpy())
    return (torch.as_tensor(values, dtype=projected.dtype, device=projected.device),
            torch.as_tensor(vectors, dtype=projected.dtype, device=projected.device))


def _stored_gram(a: Tensor, b: Tensor, chunk: int) -> Tensor:
    """a [m, n] @ b [k, n]^T accumulated in FP64 over column chunks (either side may be stored in FP32)."""
    out = torch.zeros(a.shape[0], b.shape[0], dtype=torch.float64, device=a.device)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return out
    for c in range(0, a.shape[1], chunk):
        out += a[:, c:c + chunk].double() @ b[:, c:c + chunk].double().mT
    return out


def _stored_combine(w: Tensor, v: Tensor, chunk: int) -> Tensor:
    """w [k, m] (FP64) @ v [m, n] (stored, FP32 or FP64) -> [k, n] FP64, over column chunks."""
    out = torch.empty(w.shape[0], v.shape[1], dtype=torch.float64, device=v.device)
    for c in range(0, v.shape[1], chunk):
        out[:, c:c + chunk] = w @ v[:, c:c + chunk].double()
    return out


def _canonical_rows(block: Tensor, applied: Tensor | None, chunk: int, threshold: float, absolute: bool = False):
    """Orthonormal rows spanning ``block`` [q, n] (FP64) by canonical (Loewdin) orthonormalization of its Gram matrix
    (directions with Gram eigenvalues below ``threshold``, relative to the largest or ``absolute``, dropped), and the
    same combination of ``applied`` (the A images: no new actions)."""
    gram = _stored_gram(block, block, chunk)
    gram = 0.5 * (gram + gram.mT)
    values, vectors = torch.linalg.eigh(gram)
    keep = values > (threshold if absolute else threshold * values.max().clamp_min(1e-300))
    transform = (vectors[:, keep] / values[keep].sqrt()).mT                    # [q', q]
    return transform @ block, (None if applied is None else transform @ applied)


def _davidson_denominator(diagonal: Tensor, theta, floor: float, shift: float) -> Tensor:
    """Diagonal preconditioner d = D - theta of a Davidson correction r / d.  ``shift`` <= 0 (default): d keeps its sign,
    |d| floored at ``floor``.  ``shift`` > 0 (MLES_DAVIDSON_PRECOND_SHIFT, in Ha here): d = max(D - theta, shift), positive
    definite, for spectra whose approximate diagonal lies below the roots on many entries (the K-only TDA diagonal of a
    near-degenerate molecular lattice: aspirin k4 has > 64 pair entries 0.0-0.4 eV below its lowest roots, where the
    signed d changes sign and its floored poles dominate the corrections)."""
    denominator = diagonal - theta
    if shift > 0.0:
        return denominator.clamp_min(shift)
    return torch.where(denominator >= 0, 1.0, -1.0) * denominator.abs().clamp_min(floor)


def _davidson_precond_shift(default_ev: float) -> float:
    """MLES_DAVIDSON_PRECOND_SHIFT: positive-definite preconditioner floor in eV; "auto" (default) = ``default_ev``
    (davidson_lowmem 1.0 eV, block_davidson 0: the signed floor); "0" = the signed floor in both.  Aspirin k3 (567
    atoms, RTX 5090, 100 iterations of the low-memory Davidson): roots 5.0960 / 5.0967 eV with 1.0 / 0.2 eV against
    5.1701 eV signed (residuals 5e-4 against 0.02 Ha); aspirin k4 (H200, 200 iterations): 5.0894 eV (residuals
    4e-5-2e-4) with 1.0 eV, 5.0925 eV with 0.2 eV, 5.0958 eV signed with the presolve in 3.7x the time; c480
    (diagonal >= 3.4 eV above its roots) is unchanged."""
    text = os.environ.get("MLES_DAVIDSON_PRECOND_SHIFT", "auto").strip().lower()
    value = float(default_ev) if text in ("", "auto") else float(text)
    return value / 27.211386245988 if value > 0.0 else 0.0


def davidson_lowmem(
    action: LinearAction,
    diagonal: Tensor,
    *,
    roots: int,
    maximum_subspace: int,
    initial_vectors: Tensor | None = None,
    initial_dimension: int | None = None,
    maximum_iterations: int = 80,
    residual_tolerance: float = 1.0e-7,
    denominator_floor: float = 1.0e-4,
    orthogonalization_threshold: float = 1.0e-10,
    guard_roots: int = 0,
    olsen: bool = False,
    restart_keep: int = 0,
    previous: bool = True,
    checkpoint: tuple | None = None,
    storage: torch.dtype = torch.float32,
    return_ritz_block: int = 0,
) -> DavidsonResult:
    """Block Davidson for subspaces limited by memory (the TDA of 1000+ atom frames, where the FP64 basis and its A
    images hold only a few dozen vectors).  The same Rayleigh-Ritz iteration as block_davidson, with:

    * the basis V and its images A V stored in ``storage`` (FP32: twice the vectors of the FP64 store), every inner
      product, Ritz combination and the projected matrix in FP64 (column chunks upcast; the projected matrix is
      extended by the new rows only);
    * ``guard_roots`` Ritz pairs above the requested roots tracked and expanded until the requested roots converge;
    * thick restarts that keep the lowest ``restart_keep`` (default 2 tracked) Ritz vectors and, with ``previous``,
      the previous iteration's Ritz vectors (GD+k: the restarted space keeps the search direction), orthonormalized
      canonically; their A images are the same combinations of the stored images (no new actions);
    * the diagonal (or Olsen) correction of every unconverged tracked root.
    * ``checkpoint`` = (iteration, residual): stop there when a requested root's residual is still above ``residual``
      (diagnostics["stopped_at_checkpoint"]), for a caller that then restarts from a better start space.
    Converged roots are eigenpairs to the residual tolerance as in block_davidson."""
    shape = tuple(diagonal.shape)
    precond_shift = _davidson_precond_shift(1.0)
    flat = diagonal.reshape(-1)
    n = flat.numel()
    tracked = min(n, roots + max(0, int(guard_roots)))
    # a restart keeps 2 tracked Ritz vectors (+ tracked previous ones) and adds up to tracked corrections
    tracked = max(roots, min(tracked, maximum_subspace // (4 if previous else 3)))
    keep_count = restart_keep if restart_keep > 0 else 2 * tracked
    chunk = max(1 << 16, int((1 << 27) // max(1, maximum_subspace)))
    device = diagonal.device
    one_sync = os.environ.get("MLES_DAVIDSON_ONE_SYNC", "1") != "0"
    tolerance_cast = float(torch.tensor(residual_tolerance, dtype=torch.float64))

    def apply(block64):
        return action(block64.to(flat.dtype).reshape(block64.shape[0], *shape)).reshape(block64.shape[0], n).double()

    start = min(n, max(tracked, initial_dimension or max(2 * roots, roots + 4)))
    if initial_vectors is None:
        idx = torch.argsort(flat)[:start]
        block = torch.zeros(start, n, dtype=torch.float64, device=device)
        block[torch.arange(start, device=device), idx] = 1.0
    else:
        block = _orthonormalize(initial_vectors.reshape(initial_vectors.shape[0], n).double(),
                                threshold=orthogonalization_threshold)
        if block.shape[0] < start:
            idx = torch.argsort(flat)[:start + roots]
            extra = torch.zeros(len(idx), n, dtype=torch.float64, device=device)
            extra[torch.arange(len(idx), device=device), idx] = 1.0
            extra = _orthonormalize(extra, block, threshold=orthogonalization_threshold)
            block = torch.cat((block, extra[:start - block.shape[0]]))
    images = apply(block)
    vectors, applied = block.to(storage), images.to(storage)
    projected = _stored_gram(block, images, chunk)
    projected = 0.5 * (projected + projected.mT)
    del block, images
    action_sizes = [int(vectors.shape[0])]
    history, restarts, previous_rows = [], 0, None
    values = residual = x = ax = None
    stalled = stopped = False
    for iteration in range(1, maximum_iterations + 1):
        evals, evecs = torch.linalg.eigh(projected)
        order = torch.argsort(evals)
        theta = evals[order[:tracked]]
        weights = evecs[:, order[:tracked]].mT                                  # [t, m]
        x = _stored_combine(weights, vectors, chunk)
        ax = _stored_combine(weights, applied, chunk)
        current = (x.to(storage), ax.to(storage)) if previous else None
        residual = ax.sub_(theta[:, None] * x)                                  # (in place: ax is not read again)
        del ax
        norms = torch.linalg.vector_norm(residual, dim=1)
        if one_sync:
            host = torch.cat((norms, theta)).tolist()
            host_norms, host_values = host[:tracked], host[tracked:]
        else:
            host_norms, host_values = norms.tolist(), theta.tolist()
        converged = [v <= tolerance_cast for v in host_norms]
        history.append(dict(iteration=iteration, subspace_dimension=int(vectors.shape[0]),
                            converged_roots=int(sum(converged)), residual_norms=host_norms,
                            eigenvalues=host_values, restart=False))
        values = theta
        if all(converged[:roots]) or iteration == maximum_iterations or stalled:
            break
        if checkpoint is not None and iteration == int(checkpoint[0]) and max(host_norms[:roots]) > float(checkpoint[1]):
            stopped = True                       # slow convergence: the caller restarts from a better start space
            break
        unconverged = [k for k, done in enumerate(converged) if not done]
        corrections = []
        for k in unconverged:
            denominator = _davidson_denominator(flat.double(), theta[k], denominator_floor, precond_shift)
            correction = residual[k] / denominator
            if olsen:
                shifted = x[k] / denominator
                scale = x[k] @ shifted
                eps = torch.where(scale.abs() > 1e-300,
                                  (x[k] @ correction) / torch.where(scale.abs() > 1e-300, scale, torch.ones_like(scale)),
                                  torch.zeros_like(scale))
                correction = correction - eps * shifted
            corrections.append(correction)
        new = torch.stack(corrections)
        del corrections, residual, x
        if vectors.shape[0] + new.shape[0] > maximum_subspace:
            # thick restart (GD+k): the lowest Ritz vectors and the previous iteration's, canonically orthonormal;
            # their images by the same combinations of the stored ones
            keep = min(keep_count, int(evals.numel()),
                       maximum_subspace - new.shape[0] - (tracked if previous and previous_rows is not None else 0))
            keep = max(tracked, keep)
            w_keep = evecs[:, order[:keep]].mT
            block = _stored_combine(w_keep, vectors, chunk)                     # orthonormal Ritz rows
            images = _stored_combine(w_keep, applied, chunk)
            if previous and previous_rows is not None:
                # the previous Ritz vectors' components outside the kept block, where they still hold a direction
                # (norm >= MLES_DAVIDSON_PREVIOUS_MIN, default 0.1: the images' FP32 rounding is amplified by at most
                # its inverse); their images by the same combination
                prev, prev_images = previous_rows[0].double(), previous_rows[1].double()
                overlap = _stored_gram(prev, block, chunk)                      # [t, keep]
                prev = prev - overlap @ block
                prev_images = prev_images - overlap @ images
                prev, prev_images = _canonical_rows(prev, prev_images, chunk,
                                                    float(os.environ.get("MLES_DAVIDSON_PREVIOUS_MIN", "0.1")) ** 2,
                                                    absolute=True)
                if prev.shape[0]:
                    block, images = torch.cat((block, prev)), torch.cat((images, prev_images))
                del prev, prev_images, overlap
            vectors, applied = block.to(storage), images.to(storage)
            projected = _stored_gram(block, images, chunk)
            projected = 0.5 * (projected + projected.mT)
            del block, images
            restarts += 1
            history[-1]["restart"] = True
            previous_rows = None
        else:
            previous_rows = current
        current = None
        # the corrections orthogonal to the basis (two block passes) and among themselves
        for _ in range(2):
            new = new - _stored_combine(_stored_gram(new, vectors, chunk), vectors, chunk)
        new = _orthonormalize(new, threshold=orthogonalization_threshold)
        if new.shape[0] == 0:
            stalled = True                       # no new direction: one more Ritz step of this space, then stop
            continue
        new_images = apply(new)
        action_sizes.append(int(new.shape[0]))
        # the projected matrix extended by the new rows and columns (symmetrized as the full form)
        upper = _stored_gram(vectors, new_images, chunk)                        # V (A new)^T [m, b]
        lower = _stored_gram(new, applied, chunk)                               # new (A V)^T [b, m]
        corner = new @ new_images.mT
        side = 0.5 * (upper + lower.mT)
        projected = torch.cat((torch.cat((projected, side), 1),
                               torch.cat((side.mT, 0.5 * (corner + corner.mT)), 1)), 0)
        vectors = torch.cat((vectors, new.to(storage)))
        applied = torch.cat((applied, new_images.to(storage)))
        del new, new_images, upper, lower
    diagnostics = {"action_block_sizes": action_sizes, "restarts": int(restarts), "iteration_history": history,
                   "stopped_at_checkpoint": bool(stopped),
                   "guard_roots": int(tracked - roots), "olsen": bool(olsen), "lowmem": True,
                   "storage": str(storage), "maximum_subspace": int(maximum_subspace)}
    if return_ritz_block > 0:
        block = min(int(return_ritz_block), int(x.shape[0]))
        diagnostics["ritz_block"] = x[:block].to(flat.dtype).reshape(block, *shape)
    final = torch.linalg.vector_norm(residual[:roots], dim=1)
    return DavidsonResult(
        eigenvalues=values[:roots].to(flat.dtype),
        eigenvectors=x[:roots].to(flat.dtype).reshape(roots, *shape),
        residual_norms=final.to(flat.dtype),
        converged=final <= residual_tolerance,
        iterations=len(history),
        action_calls=len(action_sizes),
        subspace_dimension=int(vectors.shape[0]),
        diagnostics=diagnostics,
    )


def block_davidson(
    action: LinearAction,
    diagonal: Tensor,
    *,
    roots: int,
    initial_vectors: Tensor | None = None,
    initial_dimension: int | None = None,
    maximum_iterations: int = 80,
    maximum_subspace: int | None = None,
    residual_tolerance: float = 1.0e-7,
    denominator_floor: float = 1.0e-4,
    orthogonalization_threshold: float = 1.0e-10,
    profile_timing: bool = False,
    return_ritz_block: int = 0,
    guard_roots: int | None = None,
    olsen: bool | None = None,
    restart_keep: int | None = None,
) -> DavidsonResult:
    """Solve the lowest roots of a real symmetric matrix-free operator.

    ``action`` accepts and returns a row-major block with the same trailing
    shape as ``diagonal``.  Only newly added basis vectors are evaluated.
    ``return_ritz_block`` > 0 also returns the lowest that many Ritz vectors of
    the final subspace as ``diagnostics["ritz_block"]`` (a guess space for the
    next, nearby problem, e.g. the next molecular-dynamics step).

    ``guard_roots`` (default MLES_DAVIDSON_GUARD, 0): that many Ritz pairs above
    the requested roots are tracked and expanded with their own corrections while
    unconverged; only the requested roots must converge (the guards speed up the
    last requested root when the next ones lie close above it, and find a root
    the start space missed earlier).  ``olsen`` (default MLES_DAVIDSON_OLSEN, 0):
    the Olsen correction d^-1 (r - eps x), eps = x.d^-1 r / x.d^-1 x, orthogonal
    to the Ritz vector, instead of the plain diagonal correction d^-1 r.
    ``restart_keep`` (default MLES_DAVIDSON_RESTART_KEEP, 0 = max(tracked + 4,
    2 tracked)): Ritz vectors kept by a thick restart.  The converged roots are
    the same eigenpairs to the residual tolerance with any of them.
    """

    if diagonal.ndim < 1:
        raise ValueError("Davidson diagonal must have at least one dimension")
    if roots < 1 or roots > diagonal.numel():
        raise ValueError("invalid number of Davidson roots")
    if maximum_iterations < 1:
        raise ValueError("maximum Davidson iterations must be positive")
    if residual_tolerance <= 0.0 or denominator_floor <= 0.0:
        raise ValueError("Davidson tolerances must be positive")

    shape = tuple(diagonal.shape)
    flat_diagonal = diagonal.reshape(-1)
    precond_shift = _davidson_precond_shift(0.0)
    dimension = flat_diagonal.numel()
    if guard_roots is None:
        guard_roots = int(os.environ.get("MLES_DAVIDSON_GUARD", "0") or 0)
    if olsen is None:
        olsen = os.environ.get("MLES_DAVIDSON_OLSEN", "0") == "1"
    if restart_keep is None:
        restart_keep = int(os.environ.get("MLES_DAVIDSON_RESTART_KEEP", "0") or 0)
    requested = roots
    tracked = min(dimension, roots + max(0, int(guard_roots)))
    start_dimension = min(
        dimension,
        max(tracked, initial_dimension or max(2 * roots, roots + 4)),
    )
    if maximum_subspace is None:
        maximum_subspace = min(dimension, max(8 * roots, 48))
    if maximum_subspace < roots:
        raise ValueError("maximum Davidson subspace is smaller than root count")
    # the guards never crowd the subspace below the requested roots plus a full block of corrections
    tracked = max(requested, min(tracked, (maximum_subspace - requested) // 2))
    roots = tracked

    stage_seconds = {
        "initialization": 0.0,
        "action": 0.0,
        "ritz": 0.0,
        "preconditioner": 0.0,
        "orthogonalization": 0.0,
        "restart": 0.0,
    }
    stage_calls = {name: 0 for name in stage_seconds}
    action_block_sizes: list[int] = []
    iteration_history: list[dict[str, object]] = []
    restart_count = 0
    expansion_count = 0

    def measured(name: str, function):
        if not profile_timing:
            return function()
        if diagonal.device.type == "cuda":
            torch.cuda.synchronize(diagonal.device)
        started = time.perf_counter()
        result = function()
        if diagonal.device.type == "cuda":
            torch.cuda.synchronize(diagonal.device)
        stage_seconds[name] += time.perf_counter() - started
        stage_calls[name] += 1
        return result

    if initial_vectors is None:
        indices = torch.argsort(flat_diagonal)[:start_dimension]
        basis = torch.zeros(
            start_dimension,
            dimension,
            dtype=diagonal.dtype,
            device=diagonal.device,
        )
        basis[torch.arange(start_dimension, device=diagonal.device), indices] = 1.0
    else:
        if tuple(initial_vectors.shape[1:]) != shape:
            raise ValueError("initial Davidson vectors do not match diagonal shape")
        basis = measured(
            "orthogonalization",
            lambda: _orthonormalize(
                initial_vectors.reshape(initial_vectors.shape[0], dimension),
                threshold=orthogonalization_threshold,
            ),
        )
        target_start_dimension = min(start_dimension, maximum_subspace)
        if basis.shape[0] < target_start_dimension:
            indices = torch.argsort(flat_diagonal)
            supplements = torch.zeros(
                min(dimension, target_start_dimension + roots),
                dimension,
                dtype=diagonal.dtype,
                device=diagonal.device,
            )
            supplements[
                torch.arange(supplements.shape[0], device=diagonal.device),
                indices[: supplements.shape[0]],
            ] = 1.0
            supplements = measured(
                "orthogonalization",
                lambda: _orthonormalize(
                    supplements,
                    basis,
                    threshold=orthogonalization_threshold,
                ),
            )
            basis = torch.cat((basis, supplements[: target_start_dimension - basis.shape[0]]))
    if basis.shape[0] < roots:
        raise RuntimeError("could not construct a full-rank Davidson start space")

    action_block_sizes.append(int(basis.shape[0]))
    applied = measured(
        "action",
        lambda: action(basis.reshape(basis.shape[0], *shape)).reshape(basis.shape),
    )
    action_calls = 1
    last_values = flat_diagonal.new_empty((roots,))
    last_vectors = basis[:roots]
    last_residuals = flat_diagonal.new_full((roots,), float("inf"))
    converged = torch.zeros(roots, dtype=torch.bool, device=diagonal.device)
    # MLES_DAVIDSON_ONE_SYNC (default 1): the per-iteration convergence bookkeeping from one read-back
    one_sync = os.environ.get("MLES_DAVIDSON_ONE_SYNC", "1") != "0"

    for iteration in range(1, maximum_iterations + 1):

        def ritz_step():
            projected = basis @ applied.mT
            projected = 0.5 * (projected + projected.mT)
            values, coefficients = _projected_eigh(projected)
            order = torch.argsort(values)[:roots]
            selected_values = values[order]
            weights = coefficients[:, order].mT
            selected_vectors = weights @ basis
            ritz_applied = weights @ applied
            residual = ritz_applied - selected_values[:, None] * selected_vectors
            residual_norms = torch.linalg.vector_norm(residual, dim=1)
            return (
                values,
                coefficients,
                selected_values,
                selected_vectors,
                residual,
                residual_norms,
            )

        (
            values,
            coefficients,
            last_values,
            last_vectors,
            residual,
            last_residuals,
        ) = measured("ritz", ritz_step)
        converged = last_residuals <= residual_tolerance
        if one_sync:
            # residual norms and eigenvalues read back together (one host synchronization per iteration instead of
            # ~10); the convergence test on the host against the tolerance rounded to the residual dtype is the
            # device comparison above, exactly
            tolerance_cast = float(torch.tensor(residual_tolerance, dtype=last_residuals.dtype))
            host = torch.cat((last_residuals.double(), last_values.double())).tolist()
            host_residuals, host_values = host[:roots], host[roots:]
            host_converged = [value <= tolerance_cast for value in host_residuals]
        else:
            host_residuals = [float(value) for value in last_residuals]
            host_values = [float(value) for value in last_values]
            host_converged = converged.tolist()
        history_row: dict[str, object] = {
            "iteration": int(iteration),
            "subspace_dimension": int(basis.shape[0]),
            "converged_roots": int(sum(host_converged)),
            "residual_norms": host_residuals,
            "eigenvalues": host_values,
            "restart": False,
        }
        iteration_history.append(history_row)
        if all(host_converged[:requested]):
            ritz_diagnostics = {}
            if return_ritz_block > 0:
                block = min(int(return_ritz_block), int(values.shape[0]))
                keep = torch.argsort(values)[:block]
                ritz_diagnostics["ritz_block"] = (coefficients[:, keep].mT @ basis).reshape(block, *shape)
            return DavidsonResult(
                eigenvalues=last_values[:requested],
                eigenvectors=last_vectors[:requested].reshape(requested, *shape),
                residual_norms=last_residuals[:requested],
                converged=converged[:requested],
                iterations=iteration,
                action_calls=action_calls,
                subspace_dimension=basis.shape[0],
                diagnostics={
                    **ritz_diagnostics,
                    "profile_timing": bool(profile_timing),
                    "stage_seconds": dict(stage_seconds),
                    "stage_calls": dict(stage_calls),
                    "action_block_sizes": action_block_sizes,
                    "expansions": int(expansion_count),
                    "restarts": int(restart_count),
                    "root_locking": False,
                    "maximum_locked_roots": 0,
                    "maximum_converged_roots": int(
                        max(row["converged_roots"] for row in iteration_history)
                    ),
                    "guard_roots": int(roots - requested),
                    "olsen": bool(olsen),
                    "iteration_history": iteration_history,
                },
            )

        unconverged = [root for root, done in enumerate(host_converged) if not done]

        def precondition():
            corrections = []
            for root in unconverged:
                denominator = _davidson_denominator(flat_diagonal, last_values[root], denominator_floor,
                                                    precond_shift)
                correction = residual[root] / denominator
                if olsen:
                    # Olsen: d^-1 (r - eps x) with x . d^-1 (r - eps x) = 0 (no host synchronization)
                    shifted = last_vectors[root] / denominator
                    scale = last_vectors[root] @ shifted
                    eps = torch.where(scale.abs() > 1e-300, (last_vectors[root] @ correction)
                                      / torch.where(scale.abs() > 1e-300, scale, torch.ones_like(scale)),
                                      torch.zeros_like(scale))
                    correction = correction - eps * shifted
                corrections.append(correction)
            return torch.stack(corrections)

        corrections = measured("preconditioner", precondition)
        new = measured(
            "orthogonalization",
            lambda: _orthonormalize(
                corrections,
                basis,
                threshold=orthogonalization_threshold,
            ),
        )
        if new.shape[0] == 0:
            break
        expansion_count += int(new.shape[0])
        history_row["accepted_corrections"] = int(new.shape[0])

        if basis.shape[0] + new.shape[0] > maximum_subspace:
            # Thick restart from the current Ritz block.  Its A images are
            # already available exactly as the same linear combination.
            retained = min(restart_keep if restart_keep > 0 else max(roots + 4, 2 * roots),
                           maximum_subspace - new.shape[0])
            retained = max(roots, retained)
            keep_order = torch.argsort(values)[:retained]
            keep_weights = coefficients[:, keep_order].mT

            def restart_basis():
                retained_basis = keep_weights @ basis
                retained_basis = _orthonormalize(
                    retained_basis,
                    threshold=orthogonalization_threshold,
                )
                return retained_basis

            basis = measured("restart", restart_basis)
            applied = keep_weights @ applied
            restart_count += 1
            history_row["restart"] = True
            # Numerical orthogonalization changes the retained vectors.  A
            # fresh block action is safer than assuming the old combination.
            action_block_sizes.append(int(basis.shape[0]))
            applied = measured(
                "action",
                lambda: action(basis.reshape(basis.shape[0], *shape)).reshape(basis.shape),
            )
            action_calls += 1
            new = measured(
                "orthogonalization",
                lambda: _orthonormalize(
                    new,
                    basis,
                    threshold=orthogonalization_threshold,
                ),
            )
            if new.shape[0] == 0:
                continue

        action_block_sizes.append(int(new.shape[0]))
        new_applied = measured(
            "action",
            lambda: action(new.reshape(new.shape[0], *shape)).reshape(new.shape),
        )
        action_calls += 1
        basis = torch.cat((basis, new))
        applied = torch.cat((applied, new_applied))

    return DavidsonResult(
        eigenvalues=last_values[:requested],
        eigenvectors=last_vectors[:requested].reshape(requested, *shape),
        residual_norms=last_residuals[:requested],
        converged=converged[:requested],
        iterations=iteration,
        action_calls=action_calls,
        subspace_dimension=basis.shape[0],
        diagnostics={
            "guard_roots": int(roots - requested),
            "olsen": bool(olsen),
            "profile_timing": bool(profile_timing),
            "stage_seconds": dict(stage_seconds),
            "stage_calls": dict(stage_calls),
            "action_block_sizes": action_block_sizes,
            "expansions": int(expansion_count),
            "restarts": int(restart_count),
            "root_locking": False,
            "maximum_locked_roots": 0,
            "maximum_converged_roots": int(
                max(
                    (row["converged_roots"] for row in iteration_history),
                    default=0,
                )
            ),
            "iteration_history": iteration_history,
        },
    )


def natural_transition_orbitals(amplitude: Tensor) -> NTOResult:
    """Return hole/particle NTO rotations for ``[occupied, virtual]`` X."""

    if amplitude.ndim != 2:
        raise ValueError("an NTO amplitude must have shape [occupied, virtual]")
    hole, singular, particle_h = torch.linalg.svd(amplitude, full_matrices=False)
    return NTOResult(
        singular_values=singular,
        hole_coefficients=hole,
        particle_coefficients=particle_h.mT,
    )


def transition_observables(
    amplitudes: Tensor,
    excitation_energies_ha: Tensor,
    dipole_ov_au: Tensor,
    *,
    closed_shell_factor: float = math.sqrt(2.0),
) -> tuple[Tensor, Tensor]:
    """Return transition dipoles and length-gauge oscillator strengths.

    ``dipole_ov_au`` has shape ``[3, occupied, virtual]``.  The default
    ``sqrt(2)`` factor is the normalized restricted singlet spin sum.
    """

    if amplitudes.ndim != 3:
        raise ValueError("amplitudes must have shape [root, occupied, virtual]")
    if dipole_ov_au.shape != (3, *amplitudes.shape[1:]):
        raise ValueError("dipole OV blocks do not match excitation amplitudes")
    if excitation_energies_ha.shape != (amplitudes.shape[0],):
        raise ValueError("one excitation energy is required per amplitude")
    transition_dipoles = float(closed_shell_factor) * torch.einsum(
        "ria,xia->rx", amplitudes, dipole_ov_au
    )
    oscillator_strengths = (
        (2.0 / 3.0) * excitation_energies_ha * transition_dipoles.square().sum(dim=-1)
    )
    return transition_dipoles, oscillator_strengths


def solve_tda(
    gaps: Tensor,
    kernel_action: KernelAction,
    *,
    roots: int = 5,
    channel: str = "singlet",
    dipole_ov_au: Tensor | None = None,
    **davidson_options,
) -> TDDFTResult:
    """Solve spin-adapted matrix-free TDA."""

    if channel not in {"singlet", "triplet"}:
        raise ValueError("TDA channel must be 'singlet' or 'triplet'")
    solved = block_davidson(
        tda_action(gaps, kernel_action),
        gaps,
        roots=roots,
        **davidson_options,
    )
    dipoles = strengths = None
    if dipole_ov_au is not None:
        dipoles, strengths = transition_observables(
            solved.eigenvectors,
            solved.eigenvalues,
            dipole_ov_au,
        )
        if channel == "triplet":
            # Spin-free electric dipole transitions from a singlet reference
            # to a pure triplet vanish.  Keep the diagnostic dipole private.
            dipoles = torch.zeros_like(dipoles)
            strengths = torch.zeros_like(strengths)
    return TDDFTResult(
        method="TDA",
        channel=channel,
        excitation_energies_ha=solved.eigenvalues,
        amplitudes=solved.eigenvectors,
        residual_norms=solved.residual_norms,
        converged=solved.converged,
        iterations=solved.iterations,
        action_calls=solved.action_calls,
        transition_dipoles_au=dipoles,
        oscillator_strengths=strengths,
        ntos=tuple(natural_transition_orbitals(value) for value in solved.eigenvectors),
        solver_diagnostics=solved.diagnostics,
    )


def solve_tddft(
    gaps: Tensor,
    kernel_action: KernelAction,
    *,
    roots: int = 5,
    channel: str = "singlet",
    dipole_ov_au: Tensor | None = None,
    instability_tolerance_ha2: float = 1.0e-10,
    **davidson_options,
) -> TDDFTResult:
    """Solve full adiabatic TDDFT in the Hermitian squared Casida form."""

    if channel not in {"singlet", "triplet"}:
        raise ValueError("TDDFT channel must be 'singlet' or 'triplet'")
    solved = block_davidson(
        casida_squared_action(gaps, kernel_action),
        gaps.square(),
        roots=roots,
        **davidson_options,
    )
    if bool(torch.any(solved.eigenvalues < -instability_tolerance_ha2)):
        minimum = float(solved.eigenvalues.min())
        raise RuntimeError(f"{channel} TDDFT instability: minimum omega^2={minimum}")
    omega = solved.eigenvalues.clamp_min(0.0).sqrt()
    # For normalized squared-Casida eigenvectors Z, the physical transition
    # coordinate is X+Y = D^(1/2) Z / omega^(1/2).  Its absolute scale is
    # required for oscillator strengths.  NTOs are normalized separately
    # below because their singular values describe orbital composition rather
    # than transition strength.
    amplitudes = (
        gaps.sqrt()[None]
        * solved.eigenvectors
        / omega.clamp_min(torch.finfo(omega.dtype).tiny).sqrt()[:, None, None]
    )
    dipoles = strengths = None
    if dipole_ov_au is not None:
        dipoles, strengths = transition_observables(
            amplitudes,
            omega,
            dipole_ov_au,
        )
        if channel == "triplet":
            dipoles = torch.zeros_like(dipoles)
            strengths = torch.zeros_like(strengths)
    return TDDFTResult(
        method="TDDFT",
        channel=channel,
        excitation_energies_ha=omega,
        amplitudes=amplitudes,
        residual_norms=solved.residual_norms,
        converged=solved.converged,
        iterations=solved.iterations,
        action_calls=solved.action_calls,
        transition_dipoles_au=dipoles,
        oscillator_strengths=strengths,
        ntos=tuple(
            natural_transition_orbitals(
                value / torch.linalg.vector_norm(value).clamp_min(torch.finfo(value.dtype).tiny)
            )
            for value in amplitudes
        ),
        squared_eigenvalues_ha2=solved.eigenvalues,
        solver_diagnostics=solved.diagnostics,
    )
