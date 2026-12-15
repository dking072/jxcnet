"""Block-diagonal AO matrices for disconnected compact-support systems.

The block layout is topology driven.  It carries arbitrary global AO index
sets and arbitrary local dimensions; no molecule size or element pattern is
encoded here.  Dense materialization is intentionally explicit and is used
only at compatibility boundaries after an SCF fixed point has converged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

__all__ = [
    "BlockDiagonalAOMatrix",
    "BlockDIISResult",
    "block_cdiis_error",
    "block_differentiable_cdiis",
    "block_matrix_rms_difference",
]


@dataclass(frozen=True)
class BlockDiagonalAOMatrix:
    """One square AO matrix stored as independent diagonal blocks.

    ``indices[k]`` maps the rows and columns of ``blocks[k]`` into the global
    AO numbering.  The index sets must form an exact partition, but they need
    not be contiguous or equally sized.
    """

    blocks: tuple[torch.Tensor, ...]
    indices: tuple[torch.Tensor, ...]
    dimension: int
    block_of_ao: torch.Tensor
    local_of_ao: torch.Tensor

    def __post_init__(self) -> None:
        if not self.blocks or len(self.blocks) != len(self.indices):
            raise ValueError("block matrices need aligned nonempty blocks/indices")
        exemplar = self.blocks[0]
        if self.dimension <= 0:
            raise ValueError("global AO dimension must be positive")
        if self.block_of_ao.shape != (self.dimension,):
            raise ValueError("block_of_ao has the wrong shape")
        if self.local_of_ao.shape != (self.dimension,):
            raise ValueError("local_of_ao has the wrong shape")
        if self.block_of_ao.device != exemplar.device:
            raise ValueError("block lookup and matrix payload devices disagree")
        for block, index in zip(self.blocks, self.indices, strict=True):
            if block.ndim != 2 or block.shape[0] != block.shape[1]:
                raise ValueError("AO blocks must be square matrices")
            if index.ndim != 1 or len(index) != block.shape[0]:
                raise ValueError("AO block index length disagrees with its matrix")
            if block.device != exemplar.device or block.dtype != exemplar.dtype:
                raise ValueError("AO blocks must share device and dtype")
            if index.device != exemplar.device or index.dtype != torch.long:
                raise ValueError("AO block indices must be device-local int64")
        # The global partition is validated once by ``from_dense``.  Derived
        # matrices reuse the identical immutable index/lookup tensors through
        # ``with_blocks``; repeating a GPU ``unique/min/max`` here would add
        # several host synchronizations to every SCF algebra operation.

    @classmethod
    def from_dense(
        cls,
        matrix: torch.Tensor,
        indices: Sequence[torch.Tensor],
        *,
        check_cross_blocks: bool = False,
        cross_tolerance: float = 1.0e-12,
    ) -> "BlockDiagonalAOMatrix":
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("dense AO matrix must be square")
        normalized = tuple(
            torch.as_tensor(index, dtype=torch.long, device=matrix.device)
            for index in indices
        )
        if not normalized:
            raise ValueError("AO partition cannot be empty")
        dimension = int(matrix.shape[0])
        joined = torch.cat(normalized)
        if (
            joined.numel() != dimension
            or torch.unique(joined).numel() != dimension
            or int(joined.min()) < 0
            or int(joined.max()) >= dimension
        ):
            raise ValueError("AO block indices must partition the global space")
        block_of_ao = torch.empty(
            dimension, dtype=torch.long, device=matrix.device
        )
        local_of_ao = torch.empty_like(block_of_ao)
        for block_id, index in enumerate(normalized):
            block_of_ao[index] = block_id
            local_of_ao[index] = torch.arange(
                len(index), dtype=torch.long, device=matrix.device
            )
        result = cls(
            blocks=tuple(
                matrix.index_select(0, index).index_select(1, index)
                for index in normalized
            ),
            indices=normalized,
            dimension=dimension,
            block_of_ao=block_of_ao,
            local_of_ao=local_of_ao,
        )
        if check_cross_blocks:
            labels = block_of_ao
            cross = matrix[labels[:, None] != labels[None, :]]
            maximum = (
                cross.abs().max() if cross.numel() else matrix.new_zeros(())
            )
            scale = torch.clamp_min(matrix.diagonal().abs().max(), 1.0)
            if bool(maximum > float(cross_tolerance) * scale):
                raise ValueError(
                    "AO partition is not block diagonal; maximum relative "
                    f"cross-block entry is {float(maximum / scale):.3e}"
                )
        return result

    @property
    def shape(self) -> tuple[int, int]:
        return (self.dimension, self.dimension)

    @property
    def device(self) -> torch.device:
        return self.blocks[0].device

    @property
    def dtype(self) -> torch.dtype:
        return self.blocks[0].dtype

    @property
    def is_cuda(self) -> bool:
        return self.blocks[0].is_cuda

    @property
    def mT(self) -> "BlockDiagonalAOMatrix":
        return self.with_blocks(tuple(block.mT for block in self.blocks))

    def with_blocks(
        self, blocks: Sequence[torch.Tensor]
    ) -> "BlockDiagonalAOMatrix":
        return BlockDiagonalAOMatrix(
            blocks=tuple(blocks),
            indices=self.indices,
            dimension=self.dimension,
            block_of_ao=self.block_of_ao,
            local_of_ao=self.local_of_ao,
        )

    def zeros_like(self) -> "BlockDiagonalAOMatrix":
        return self.with_blocks(tuple(torch.zeros_like(v) for v in self.blocks))

    def detach(self) -> "BlockDiagonalAOMatrix":
        return self.with_blocks(tuple(value.detach() for value in self.blocks))

    def clone(self) -> "BlockDiagonalAOMatrix":
        return self.with_blocks(tuple(value.clone() for value in self.blocks))

    def square(self) -> "BlockDiagonalAOMatrix":
        return self.with_blocks(tuple(value.square() for value in self.blocks))

    def sum(self) -> torch.Tensor:
        return sum(
            (value.sum() for value in self.blocks),
            self.blocks[0].new_zeros(()),
        )

    def numel(self) -> int:
        return sum(value.numel() for value in self.blocks)

    def to_dense(self) -> torch.Tensor:
        matrix = self.blocks[0].new_zeros(self.dimension, self.dimension)
        for block, index in zip(self.blocks, self.indices, strict=True):
            matrix[index[:, None], index[None, :]] = block
        return matrix

    def __add__(self, other):
        if isinstance(other, BlockDiagonalAOMatrix):
            self._require_same_partition(other)
            return self.with_blocks(
                tuple(a + b for a, b in zip(self.blocks, other.blocks, strict=True))
            )
        return self.with_blocks(tuple(value + other for value in self.blocks))

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        if isinstance(other, BlockDiagonalAOMatrix):
            self._require_same_partition(other)
            return self.with_blocks(
                tuple(a - b for a, b in zip(self.blocks, other.blocks, strict=True))
            )
        return self.with_blocks(tuple(value - other for value in self.blocks))

    def __mul__(self, scalar):
        return self.with_blocks(tuple(value * scalar for value in self.blocks))

    def __rmul__(self, scalar):
        return self * scalar

    def _require_same_partition(self, other: "BlockDiagonalAOMatrix") -> None:
        if self.dimension != other.dimension or len(self.blocks) != len(other.blocks):
            raise ValueError("block matrix partitions disagree")
        if any(
            not torch.equal(left, right)
            for left, right in zip(self.indices, other.indices, strict=True)
        ):
            raise ValueError("block matrix AO indices disagree")


def block_matrix_rms_difference(
    candidate: BlockDiagonalAOMatrix,
    reference: BlockDiagonalAOMatrix,
) -> torch.Tensor:
    candidate._require_same_partition(reference)
    square_sum = candidate.blocks[0].new_zeros(())
    count = 0
    for left, right in zip(candidate.blocks, reference.blocks, strict=True):
        square_sum = square_sum + (left - right).square().sum()
        count += left.numel()
    return (square_sum / count).sqrt()


def block_cdiis_error(
    overlap: BlockDiagonalAOMatrix,
    density: BlockDiagonalAOMatrix,
    fock: BlockDiagonalAOMatrix,
) -> BlockDiagonalAOMatrix:
    overlap._require_same_partition(density)
    overlap._require_same_partition(fock)
    errors = []
    for local_s, local_p, local_f in zip(
        overlap.blocks, density.blocks, fock.blocks, strict=True
    ):
        sdf = local_s @ local_p @ local_f
        errors.append(sdf - sdf.mT.conj())
    return overlap.with_blocks(tuple(errors))


@dataclass(frozen=True)
class BlockDIISResult:
    value: BlockDiagonalAOMatrix
    coefficients: torch.Tensor
    error_gram: torch.Tensor
    condition_number: torch.Tensor
    fallback: torch.Tensor


def block_differentiable_cdiis(
    values: Sequence[BlockDiagonalAOMatrix],
    errors: Sequence[BlockDiagonalAOMatrix],
    *,
    history: int = 8,
    regularization: float = 1.0e-12,
    coefficient_clip: float | None = None,
    compute_condition: bool = True,
) -> BlockDIISResult:
    """Global CDIIS coefficients from a sum of component Gram products."""

    from model.pbe_operator.differentiable_diis import (
        small_history_error_gram,
    )

    if len(values) != len(errors) or not values:
        raise ValueError("DIIS values and errors must be equally nonempty")
    values = tuple(values[-history:])
    errors = tuple(errors[-history:])
    template = values[0]
    for value, error in zip(values, errors, strict=True):
        template._require_same_partition(value)
        template._require_same_partition(error)
    count = len(values)
    gram = template.blocks[0].new_zeros(count, count)
    for block_id in range(len(template.blocks)):
        stacked = torch.stack(
            [error.blocks[block_id].reshape(-1) for error in errors]
        )
        gram = gram + small_history_error_gram(stacked)
    gram_solve = gram
    if regularization:
        gram_solve = gram + float(regularization) * torch.eye(
            count, dtype=gram.dtype, device=gram.device
        )
    augmented = gram.new_zeros(count + 1, count + 1)
    augmented[0, 1:] = 1.0
    augmented[1:, 0] = 1.0
    augmented[1:, 1:] = gram_solve
    right = gram.new_zeros(count + 1)
    right[0] = 1.0
    solution, info = torch.linalg.solve_ex(
        augmented, right[:, None], check_errors=False
    )
    coefficients = solution[1:, 0]
    successful = (info == 0) & torch.isfinite(coefficients).all()
    fallback_coefficients = torch.zeros_like(coefficients)
    fallback_coefficients[-1] = 1.0
    coefficients = torch.where(
        successful, coefficients, fallback_coefficients
    )
    if coefficient_clip is not None:
        coefficients = coefficients.clamp(
            -float(coefficient_clip), float(coefficient_clip)
        )
        total = coefficients.sum()
        coefficients = torch.where(
            total.abs() > torch.finfo(total.dtype).eps,
            coefficients / total,
            fallback_coefficients,
        )
    output_blocks = []
    for block_id in range(len(template.blocks)):
        stacked = torch.stack([value.blocks[block_id] for value in values])
        output_blocks.append(torch.einsum("i,imn->mn", coefficients, stacked))
    if compute_condition:
        eigenvalues = torch.linalg.eigvalsh(gram_solve)
        condition = eigenvalues[-1].abs() / eigenvalues[0].abs().clamp_min(
            torch.finfo(eigenvalues.dtype).tiny
        )
    else:
        condition = gram.new_tensor(float("nan"))
    return BlockDIISResult(
        value=template.with_blocks(tuple(output_blocks)),
        coefficients=coefficients,
        error_gram=gram,
        condition_number=condition,
        fallback=~successful,
    )
