"""Differentiable, fixed-history CDIIS for training and deployment.

The implementation follows PySCF's conventional CDIIS equations but keeps the
coefficient solve in Torch.  A small declared diagonal regularizer makes the
same state machine usable in both the differentiated training unroll and the
deployment solver.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = [
    "DifferentiableDIISConfig",
    "DifferentiableDIISResult",
    "cdiis_error_vector",
    "differentiable_cdiis",
    "small_history_error_gram",
]


# DIIS histories are deliberately tiny.  Expressing their error Gram as a
# GEMM gives a pathological m x N^2 by N^2 x m aspect ratio (m <= 8 in the
# production SCF).  CUDA 12.8 selects an extremely slow FP64 GEMM algorithm
# for that shape on Blackwell server GPUs.  Keep the exact reduction outside
# compiled graphs so Inductor cannot canonicalize it back to matrix multiply.
@torch.compiler.disable
def small_history_error_gram(flattened: torch.Tensor) -> torch.Tensor:
    """Return the Hermitian error Gram using explicit reduction kernels.

    ``flattened`` has shape ``[..., history, features]``.  Only the upper
    triangle is evaluated, so a six-vector production history requires 21
    reductions rather than a catastrophically shaped GEMM.  The construction
    remains differentiable and supports arbitrary leading batch dimensions.
    """

    if flattened.ndim < 2:
        raise ValueError(
            "flattened DIIS errors require history and feature axes"
        )
    count = int(flattened.shape[-2])
    if count < 1:
        raise ValueError("DIIS error history cannot be empty")
    upper: dict[tuple[int, int], torch.Tensor] = {}
    for left in range(count):
        for right in range(left, count):
            if flattened.ndim == 2:
                product = torch.vdot(flattened[left], flattened[right]).real
            else:
                product = (
                    flattened[..., left, :].conj()
                    * flattened[..., right, :]
                ).sum(dim=-1).real
            upper[left, right] = product
    return torch.stack(
        [
            torch.stack(
                [
                    upper[(min(left, right), max(left, right))]
                    for right in range(count)
                ],
                dim=-1,
            )
            for left in range(count)
        ],
        dim=-2,
    )


@dataclass(frozen=True)
class DifferentiableDIISConfig:
    """Numerical contract for one CDIIS extrapolation."""

    history: int = 8
    regularization: float = 1.0e-12
    coefficient_clip: float | None = None
    compute_condition: bool = True

    def __post_init__(self) -> None:
        if self.history < 1:
            raise ValueError("DIIS history must be positive")
        if self.regularization < 0.0:
            raise ValueError("DIIS regularization cannot be negative")
        if self.coefficient_clip is not None and self.coefficient_clip <= 0:
            raise ValueError("DIIS coefficient clip must be positive")


@dataclass(frozen=True)
class DifferentiableDIISResult:
    """Extrapolated operator and solve diagnostics."""

    value: torch.Tensor
    coefficients: torch.Tensor
    error_gram: torch.Tensor
    condition_number: torch.Tensor
    fallback: torch.Tensor


def cdiis_error_vector(
    overlap: torch.Tensor,
    density: torch.Tensor,
    fock: torch.Tensor,
) -> torch.Tensor:
    """Return PySCF's ``S D F - F D S`` CDIIS error matrix.

    PySCF uses the opposite sign in its flattened storage.  The CDIIS Gram
    matrix, coefficients, and extrapolated Fock are invariant to that global
    sign.
    """

    sdf = overlap @ density @ fock
    return sdf - sdf.transpose(-1, -2).conj()


def differentiable_cdiis(
    values: list[torch.Tensor] | tuple[torch.Tensor, ...],
    errors: list[torch.Tensor] | tuple[torch.Tensor, ...],
    config: DifferentiableDIISConfig | None = None,
) -> DifferentiableDIISResult:
    """Extrapolate the latest fixed-history operator sequence.

    Leading batch dimensions are supported.  A failed/non-finite solve falls
    back independently for each batch member to the newest operator.
    """

    config = config or DifferentiableDIISConfig()
    if len(values) != len(errors) or not values:
        raise ValueError("DIIS values and errors must be equally nonempty")
    values = list(values[-config.history :])
    errors = list(errors[-config.history :])
    reference_shape = values[0].shape
    if any(value.shape != reference_shape for value in values):
        raise ValueError("DIIS operator shapes disagree")
    if any(error.shape != reference_shape for error in errors):
        raise ValueError("DIIS error shapes disagree")

    value_stack = torch.stack(values, dim=-3)
    error_stack = torch.stack(errors, dim=-3)
    count = len(values)
    flattened = error_stack.flatten(start_dim=-2)
    gram = small_history_error_gram(flattened)
    if config.regularization:
        identity = torch.eye(
            count, dtype=gram.dtype, device=gram.device
        )
        gram_solve = gram + float(config.regularization) * identity
    else:
        gram_solve = gram

    augmented = gram.new_zeros(*gram.shape[:-2], count + 1, count + 1)
    augmented[..., 0, 1:] = 1.0
    augmented[..., 1:, 0] = 1.0
    augmented[..., 1:, 1:] = gram_solve
    right = gram.new_zeros(*gram.shape[:-2], count + 1)
    right[..., 0] = 1.0
    solution, info = torch.linalg.solve_ex(
        augmented, right.unsqueeze(-1), check_errors=False
    )
    coefficients = solution[..., 1:, 0]
    finite = torch.isfinite(coefficients).all(dim=-1)
    successful = (info == 0) & finite
    fallback_coefficients = torch.zeros_like(coefficients)
    fallback_coefficients[..., -1] = 1.0
    coefficients = torch.where(
        successful.unsqueeze(-1),
        coefficients,
        fallback_coefficients,
    )
    if config.coefficient_clip is not None:
        coefficients = coefficients.clamp(
            -float(config.coefficient_clip),
            float(config.coefficient_clip),
        )
        total = coefficients.sum(dim=-1, keepdim=True)
        safe = total.abs() > torch.finfo(total.dtype).eps
        coefficients = torch.where(
            safe,
            coefficients / total,
            fallback_coefficients,
        )

    extrapolated = torch.einsum(
        "...i,...imn->...mn", coefficients, value_stack
    )
    if config.compute_condition:
        eigenvalues = torch.linalg.eigvalsh(gram_solve)
        condition = (
            eigenvalues[..., -1].abs()
            / eigenvalues[..., 0].abs().clamp_min(
                torch.finfo(eigenvalues.dtype).tiny
            )
        )
    else:
        # Production SCF never consumes this diagnostic.  Avoid launching an
        # additional eigensolver for every tiny CDIIS system in the MD loop.
        condition = gram.new_full(gram.shape[:-2], float("nan"))
    return DifferentiableDIISResult(
        value=extrapolated,
        coefficients=coefficients,
        error_gram=gram,
        condition_number=condition,
        fallback=~successful,
    )
