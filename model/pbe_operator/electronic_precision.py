"""Explicit precision modes for differentiable electronic structure.

TF32 is disabled in every mode.  As of 2026-07-26, true FP32 is the
authoritative joint-training/deployment campaign mode.  ``mixed`` remains an
available later fine-tuning option and ``full-float64`` remains a numerical
qualification/reference option.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import torch

NEURAL_DTYPE = torch.float32
PHYSICAL_DTYPE = torch.float64
ElectronicPrecisionMode = Literal["full-float64", "mixed", "float32"]


@dataclass(frozen=True)
class ElectronicPrecisionPolicy:
    mode: ElectronicPrecisionMode
    neural_dtype: torch.dtype
    physical_dtype: torch.dtype
    authoritative: bool


_POLICIES = {
    "full-float64": ElectronicPrecisionPolicy(
        mode="full-float64",
        neural_dtype=torch.float64,
        physical_dtype=torch.float64,
        authoritative=True,
    ),
    "mixed": ElectronicPrecisionPolicy(
        mode="mixed",
        neural_dtype=torch.float32,
        physical_dtype=torch.float64,
        authoritative=False,
    ),
    "float32": ElectronicPrecisionPolicy(
        mode="float32",
        neural_dtype=torch.float32,
        physical_dtype=torch.float32,
        authoritative=True,
    ),
}

__all__ = [
    "ElectronicPrecisionMode",
    "ElectronicPrecisionPolicy",
    "NEURAL_DTYPE",
    "PHYSICAL_DTYPE",
    "configure_electronic_precision",
    "module_floating_dtype",
    "physical_mean",
    "physical_mean_fp64",
    "physical_sum",
    "physical_sum_fp64",
    "precision_policy",
    "require_physical_dtype",
    "require_physical_float64",
    "weighted_point_sum",
    "weighted_point_sum_fp64",
    "weighted_segment_sum",
    "weighted_segment_sum_fp64",
]


def precision_policy(
    mode: ElectronicPrecisionMode | str,
) -> ElectronicPrecisionPolicy:
    try:
        return _POLICIES[str(mode)]
    except KeyError as error:
        raise ValueError(
            f"unknown electronic precision mode {mode!r}; expected one of {tuple(_POLICIES)}"
        ) from error


def configure_electronic_precision(
    mode: ElectronicPrecisionMode | str = "mixed",
) -> ElectronicPrecisionPolicy:
    """Disable TF32 and return the selected explicit dtype policy."""

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return precision_policy(mode)


def module_floating_dtype(
    module: torch.nn.Module,
    *,
    default: torch.dtype = NEURAL_DTYPE,
) -> torch.dtype:
    """Return the first floating parameter/buffer dtype of ``module``."""

    for values in (module.parameters(), module.buffers()):
        for value in values:
            if value.is_floating_point():
                return value.dtype
    return default


def require_physical_dtype(
    name: str,
    *values: torch.Tensor,
    dtype: torch.dtype | None = None,
) -> torch.dtype:
    """Require one declared FP32 or FP64 dtype across physical tensors."""

    expected = values[0].dtype if dtype is None and values else dtype
    if expected not in {torch.float32, torch.float64}:
        raise TypeError(f"{name} must use float32 or float64")
    for value in values:
        if value.dtype != expected:
            raise TypeError(f"{name} must consistently use {expected}; received {value.dtype}")
    return expected


def require_physical_float64(
    name: str,
    *values: torch.Tensor,
) -> None:
    """Fail fast when a mixed/reference physical tensor is not FP64."""

    require_physical_dtype(name, *values, dtype=PHYSICAL_DTYPE)


def physical_sum(
    values: torch.Tensor,
    *,
    dtype: torch.dtype,
    dim=None,
) -> torch.Tensor:
    return values.to(dtype=dtype).sum(dim=dim, dtype=dtype)


def physical_mean(
    values: torch.Tensor,
    *,
    dtype: torch.dtype,
    dim=None,
) -> torch.Tensor:
    return values.to(dtype=dtype).mean(dim=dim, dtype=dtype)


def physical_sum_fp64(values: torch.Tensor, *, dim=None) -> torch.Tensor:
    """Cast before a cancellation-sensitive authoritative/mixed sum."""

    return physical_sum(values, dtype=PHYSICAL_DTYPE, dim=dim)


def physical_mean_fp64(values: torch.Tensor, *, dim=None) -> torch.Tensor:
    """Cast before an authoritative/mixed physical mean."""

    return physical_mean(values, dtype=PHYSICAL_DTYPE, dim=dim)


def weighted_point_sum(
    values: torch.Tensor,
    weights: torch.Tensor,
    *,
    dtype: torch.dtype,
    dim: int = -1,
) -> torch.Tensor:
    return (values.to(dtype=dtype) * weights.to(dtype=dtype)).sum(dim=dim, dtype=dtype)


def weighted_point_sum_fp64(
    values: torch.Tensor,
    weights: torch.Tensor,
    *,
    dim: int = -1,
) -> torch.Tensor:
    """Accumulate pointwise neural output with FP64 physical weights."""

    return weighted_point_sum(values, weights, dtype=PHYSICAL_DTYPE, dim=dim)


def weighted_segment_sum(
    values: torch.Tensor,
    weights: torch.Tensor,
    counts: Iterable[int],
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    point_values = values.reshape(-1).to(dtype=dtype) * weights.reshape(-1).to(dtype=dtype)
    counts_tensor = torch.as_tensor(
        tuple(int(count) for count in counts),
        dtype=torch.long,
        device=point_values.device,
    )
    molecule_index = torch.repeat_interleave(
        torch.arange(
            len(counts_tensor),
            dtype=torch.long,
            device=point_values.device,
        ),
        counts_tensor,
    )
    result = point_values.new_zeros(len(counts_tensor))
    return result.index_add(0, molecule_index, point_values)


def weighted_segment_sum_fp64(
    values: torch.Tensor,
    weights: torch.Tensor,
    counts: Iterable[int],
) -> torch.Tensor:
    """Accumulate a packed molecular point batch in FP64."""

    return weighted_segment_sum(values, weights, counts, dtype=PHYSICAL_DTYPE)
