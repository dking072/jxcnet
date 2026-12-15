"""Small higher-order-safe segmented primitives for local operator kernels."""

from __future__ import annotations

import torch


class _ContiguousSegmentSum(torch.autograd.Function):
    """Linear contiguous segment sum with explicit JVP and transpose.

    PyTorch's native ``segment_reduce(sum)`` is fast but currently lacks a
    double backward.  Local force training differentiates through the gather
    transpose, so expose the exact linear derivative explicitly.
    """

    @staticmethod
    def forward(values: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if values.is_cuda and torch.cuda.is_current_stream_capturing():
            # ``segment_reduce`` is not CUDA-graph capturable.  A prefix-sum
            # difference is the identical contiguous reduction and uses only
            # fixed-shape graph-safe primitives.  Keep the native kernel on
            # ordinary eager paths, where it is faster.
            ends = torch.cumsum(lengths, dim=0)
            safe_end = (ends - 1).clamp_min(0)
            starts = ends - lengths
            prefix = torch.cumsum(values, dim=0)
            end_values = prefix.index_select(0, safe_end)
            safe_start = (starts - 1).clamp_min(0)
            start_values = prefix.index_select(0, safe_start)
            view = (lengths.shape[0],) + (1,) * (values.ndim - 1)
            start_values = torch.where(
                (starts > 0).reshape(view), start_values, torch.zeros_like(start_values)
            )
            result = end_values - start_values
            return torch.where(
                (lengths > 0).reshape(view), result, torch.zeros_like(result)
            )
        return torch.segment_reduce(values, "sum", lengths=lengths)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        del output
        _values, lengths = inputs
        ctx.values_count = _values.shape[0]
        ctx.save_for_backward(lengths)
        ctx.save_for_forward(lengths)

    @staticmethod
    def jvp(ctx, values_tangent, _lengths_tangent):
        if values_tangent is None:
            return None
        (lengths,) = ctx.saved_tensors
        return _ContiguousSegmentSum.apply(values_tangent, lengths)

    @staticmethod
    def backward(ctx, output_bar):
        (lengths,) = ctx.saved_tensors
        return torch.repeat_interleave(
            output_bar, lengths, dim=0, output_size=ctx.values_count
        ), None


def contiguous_segment_sum(
    values: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    return _ContiguousSegmentSum.apply(values, lengths)
