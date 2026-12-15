"""Memory-bounded exact derivative rule for row-batched linear maps.

PyTorch's higher-order/forward-AD rule for a multidimensional ``Linear`` can
materialize a batched outer-product workspace.  Equiformer geometry-force
training makes that workspace hundreds of MiB for WC30 even though the final
weight gradient is small.  This module flattens all sample rows and accumulates
the exact GEMM weight VJP in bounded chunks.
"""

from __future__ import annotations

import atexit
import json
import os

import torch
from torch import nn
from torch.autograd import forward_ad as _forward_ad
from torch.nn import functional as F


_PROFILE_LINEAR_VJP = os.environ.get("NAO_PROFILE_LINEAR_VJP", "0") == "1"
_LINEAR_VJP_COUNTS = {
    "terminal_gemm_calls": 0,
    "terminal_gemm_rows": 0,
    "terminal_triton_calls": 0,
    "terminal_triton_rows": 0,
    "higher_order_chunked_calls": 0,
    "higher_order_chunked_rows": 0,
    "higher_order_explicit_calls": 0,
    "higher_order_explicit_rows": 0,
}


def _record_linear_vjp(mode: str, rows: int) -> None:
    if not _PROFILE_LINEAR_VJP:
        return
    _LINEAR_VJP_COUNTS[f"{mode}_calls"] += 1
    _LINEAR_VJP_COUNTS[f"{mode}_rows"] += int(rows)


if _PROFILE_LINEAR_VJP:
    atexit.register(
        lambda: print(
            "NAO_LINEAR_VJP_PROFILE " + json.dumps(_LINEAR_VJP_COUNTS, sort_keys=True),
            flush=True,
        )
    )

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU/reference environments
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _bounded_linear_weight_vjp_kernel(
        output_bar,
        input,
        weight_bar,
        row_count: tl.constexpr,
        output_count: tl.constexpr,
        input_count: tl.constexpr,
        output_row_stride: tl.constexpr,
        output_channel_stride: tl.constexpr,
        input_row_stride: tl.constexpr,
        input_channel_stride: tl.constexpr,
        weight_row_stride: tl.constexpr,
        weight_channel_stride: tl.constexpr,
        block_output: tl.constexpr,
        block_input: tl.constexpr,
        block_rows: tl.constexpr,
    ):
        output_offsets = tl.program_id(0) * block_output + tl.arange(
            0, block_output
        )
        input_offsets = tl.program_id(1) * block_input + tl.arange(
            0, block_input
        )
        accumulator = tl.zeros((block_output, block_input), tl.float32)
        for row_start in range(0, row_count, block_rows):
            row_offsets = row_start + tl.arange(0, block_rows)
            output_tile = tl.load(
                output_bar
                + row_offsets[:, None] * output_row_stride
                + output_offsets[None, :] * output_channel_stride,
                mask=(row_offsets[:, None] < row_count)
                & (output_offsets[None, :] < output_count),
                other=0.0,
            )
            input_tile = tl.load(
                input
                + row_offsets[:, None] * input_row_stride
                + input_offsets[None, :] * input_channel_stride,
                mask=(row_offsets[:, None] < row_count)
                & (input_offsets[None, :] < input_count),
                other=0.0,
            )
            accumulator += tl.dot(
                tl.trans(output_tile), input_tile, input_precision="ieee"
            )
        tl.store(
            weight_bar
            + output_offsets[:, None] * weight_row_stride
            + input_offsets[None, :] * weight_channel_stride,
            accumulator,
            mask=(output_offsets[:, None] < output_count)
            & (input_offsets[None, :] < input_count),
        )


def _bounded_linear_weight_vjp(
    output_rows: torch.Tensor, input_rows: torch.Tensor
) -> torch.Tensor | None:
    """Single-launch bounded-workspace ``G.T @ X`` for terminal FP32 VJPs."""

    if (
        triton is None
        or not output_rows.is_cuda
        or output_rows.dtype != torch.float32
        or input_rows.dtype != torch.float32
    ):
        return None
    rows, output_count = output_rows.shape
    input_count = input_rows.shape[1]
    result = torch.empty(
        (output_count, input_count),
        dtype=input_rows.dtype,
        device=input_rows.device,
    )
    block_output = 16
    block_input = 16
    block_rows = 32
    _bounded_linear_weight_vjp_kernel[
        (triton.cdiv(output_count, block_output), triton.cdiv(input_count, block_input))
    ](
        output_rows,
        input_rows,
        result,
        int(rows),
        int(output_count),
        int(input_count),
        int(output_rows.stride(0)),
        int(output_rows.stride(1)),
        int(input_rows.stride(0)),
        int(input_rows.stride(1)),
        int(result.stride(0)),
        int(result.stride(1)),
        block_output=block_output,
        block_input=block_input,
        block_rows=block_rows,
        num_warps=4,
    )
    return result


class _LinearVJPFunction(torch.autograd.Function):
    """Exact, workspace-bounded VJP of a row-batched linear operation.

    Making the VJP itself an autograd boundary is important: differentiating
    ``G.T @ X`` generically can materialize a row-batched outer product during
    the force-loss mixed reverse.  Its explicit reverse consists only of GEMMs
    whose outputs have the same size as the original operands.
    """

    @staticmethod
    def forward(
        input: torch.Tensor,
        weight: torch.Tensor,
        output_bar: torch.Tensor,
        has_bias: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        input_rows = input.reshape(-1, input.shape[-1])
        output_rows = output_bar.reshape(-1, output_bar.shape[-1])
        input_bar = (output_rows @ weight).reshape(input.shape)
        weight_bar = output_rows.mT @ input_rows
        bias_bar = (
            output_rows.sum(dim=0)
            if has_bias
            else output_rows.new_empty(0)
        )
        return input_bar, weight_bar, bias_bar

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        input, weight, output_bar, has_bias = inputs
        ctx.save_for_backward(input, weight, output_bar)
        ctx.save_for_forward(input, weight, output_bar)
        ctx.has_bias = bool(has_bias)

    @staticmethod
    def backward(ctx, input_bar_bar, weight_bar_bar, bias_bar_bar):
        input, weight, output_bar = ctx.saved_tensors
        input_rows = input.reshape(-1, input.shape[-1])
        output_rows = output_bar.reshape(-1, output_bar.shape[-1])

        input_cotangent = None
        if weight_bar_bar is not None:
            input_cotangent = (
                output_rows @ weight_bar_bar
            ).reshape(input.shape)

        weight_cotangent = None
        if input_bar_bar is not None:
            weight_cotangent = (
                output_rows.mT
                @ input_bar_bar.reshape(-1, input_bar_bar.shape[-1])
            )

        output_cotangent = None
        if input_bar_bar is not None:
            output_cotangent = (
                input_bar_bar.reshape(-1, input_bar_bar.shape[-1]) @ weight.mT
            )
        if weight_bar_bar is not None:
            contribution = input_rows @ weight_bar_bar.mT
            output_cotangent = (
                contribution
                if output_cotangent is None
                else output_cotangent + contribution
            )
        if ctx.has_bias and bias_bar_bar is not None:
            contribution = bias_bar_bar.unsqueeze(0).expand(
                len(output_rows), -1
            )
            output_cotangent = (
                contribution
                if output_cotangent is None
                else output_cotangent + contribution
            )
        if output_cotangent is not None:
            output_cotangent = output_cotangent.reshape(output_bar.shape)
        return input_cotangent, weight_cotangent, output_cotangent, None

    @staticmethod
    def jvp(
        ctx,
        input_tangent,
        weight_tangent,
        output_bar_tangent,
        _has_bias_tangent,
    ):
        input, weight, output_bar = ctx.saved_tensors
        input_rows = input.reshape(-1, input.shape[-1])
        output_rows = output_bar.reshape(-1, output_bar.shape[-1])
        output_dot_rows = (
            None
            if output_bar_tangent is None
            else output_bar_tangent.reshape(-1, output_bar.shape[-1])
        )

        input_bar_tangent = None
        if output_dot_rows is not None:
            input_bar_tangent = output_dot_rows @ weight
        if weight_tangent is not None:
            contribution = output_rows @ weight_tangent
            input_bar_tangent = (
                contribution
                if input_bar_tangent is None
                else input_bar_tangent + contribution
            )
        if input_bar_tangent is None:
            input_bar_tangent = torch.zeros_like(input)
        else:
            input_bar_tangent = input_bar_tangent.reshape(input.shape)

        weight_bar_tangent = torch.zeros_like(weight)
        if output_dot_rows is not None:
            weight_bar_tangent = weight_bar_tangent + output_dot_rows.mT @ input_rows
        if input_tangent is not None:
            weight_bar_tangent = weight_bar_tangent + output_rows.mT @ input_tangent.reshape(
                -1, input_tangent.shape[-1]
            )
        bias_bar_tangent = (
            output_dot_rows.sum(dim=0)
            if ctx.has_bias and output_dot_rows is not None
            else output_bar.new_zeros(output_bar.shape[-1])
            if ctx.has_bias
            else output_bar.new_empty(0)
        )
        return input_bar_tangent, weight_bar_tangent, bias_bar_tangent


class _ChunkedLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        return F.linear(input, weight, bias)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        input, weight, bias = inputs
        ctx.save_for_backward(input, weight)
        ctx.save_for_forward(input, weight)
        ctx.has_bias = bias is not None

    @staticmethod
    def backward(ctx, output_bar: torch.Tensor):
        input, weight = ctx.saved_tensors
        input_rows = input.reshape(-1, input.shape[-1])
        output_rows = output_bar.reshape(-1, output_bar.shape[-1])
        need_input, need_weight, need_bias = ctx.needs_input_grad
        chunk_rows = int(
            # B3 aspirin profiling on the 5090 finds 256 rows to be the
            # latency optimum for the exact l=6 force/Fock backward.  Larger
            # chunks create costly higher-order workspaces; smaller chunks
            # add launch/accumulation overhead.
            os.environ.get("NAO_EQUIFORMER_LINEAR_VJP_CHUNK_ROWS", "256")
        )
        if chunk_rows < 1:
            raise ValueError("linear VJP chunk size must be positive")
        higher_order_mode = os.environ.get(
            "NAO_EQUIFORMER_LINEAR_HIGHER_ORDER_MODE", "chunked"
        ).lower()
        if higher_order_mode not in {"explicit", "chunked"}:
            raise ValueError(
                "NAO_EQUIFORMER_LINEAR_HIGHER_ORDER_MODE must be explicit or "
                "chunked"
            )
        if torch.is_grad_enabled() and higher_order_mode == "explicit":
            _record_linear_vjp("higher_order_explicit", len(input_rows))
            input_bar, weight_bar, bias_bar_tensor = _LinearVJPFunction.apply(
                input, weight, output_bar, ctx.has_bias
            )
            bias_bar = bias_bar_tensor if ctx.has_bias and need_bias else None
            return (
                input_bar if need_input else None,
                weight_bar if need_weight else None,
                bias_bar,
            )

        input_bar = (
            (output_rows @ weight).reshape(input.shape)
            if need_input
            else None
        )
        # Deployment freezes every Equiformer parameter.  Respecting the
        # engine's requested-input mask avoids a full output^T@input GEMM (or
        # its chunked equivalent) for every linear solely to return a gradient
        # that autograd immediately discards.  Training and mixed derivatives
        # still take the unchanged parameter-gradient path below.
        if not need_weight and not need_bias:
            return input_bar, None, None
        terminal_mode = os.environ.get(
            "NAO_EQUIFORMER_LINEAR_TERMINAL_MODE", "gemm"
        ).lower()
        if terminal_mode not in {"gemm", "triton", "chunked"}:
            raise ValueError(
                "NAO_EQUIFORMER_LINEAR_TERMINAL_MODE must be gemm, triton, "
                "or chunked"
            )
        terminal_weight_bar = None
        if not torch.is_grad_enabled() and need_weight:
            if terminal_mode == "gemm":
                _record_linear_vjp("terminal_gemm", len(input_rows))
                terminal_weight_bar = output_rows.mT @ input_rows
            elif terminal_mode == "triton":
                _record_linear_vjp("terminal_triton", len(input_rows))
                terminal_weight_bar = _bounded_linear_weight_vjp(
                    output_rows, input_rows
                )
        if terminal_weight_bar is not None:
            # Final controller parameter backward: no derivative graph is
            # requested for this VJP.  The default flattened cuBLAS GEMM has
            # no row-batched outer-product live range; a bounded Triton mode is
            # retained for devices/shapes where its inclusive benchmark wins.
            weight_bar = terminal_weight_bar
            bias_bar = (
                output_rows.sum(dim=0)
                if ctx.has_bias and need_bias
                else None
            )
        else:
            _record_linear_vjp("higher_order_chunked", len(input_rows))
            # Higher-order audits and nested differentiation retain bounded
            # chunks so no row-batched outer-product workspace can become live.
            weight_bar = None
            bias_bar = None
            for start in range(0, len(input_rows), chunk_rows):
                stop = min(len(input_rows), start + chunk_rows)
                if need_weight:
                    contribution = (
                        output_rows[start:stop].mT @ input_rows[start:stop]
                    )
                    weight_bar = (
                        contribution
                        if weight_bar is None
                        else weight_bar + contribution
                    )
                if ctx.has_bias and need_bias:
                    contribution = output_rows[start:stop].sum(dim=0)
                    bias_bar = (
                        contribution
                        if bias_bar is None
                        else bias_bar + contribution
                    )
        if need_weight and weight_bar is None:
            weight_bar = torch.zeros_like(weight)
        if ctx.has_bias and need_bias and bias_bar is None:
            bias_bar = output_rows.new_zeros(output_rows.shape[-1])
        return (
            input_bar,
            weight_bar if need_weight else None,
            bias_bar if need_bias else None,
        )

    @staticmethod
    def jvp(ctx, input_tangent, weight_tangent, bias_tangent):
        input, weight = ctx.saved_tensors
        result = None
        if input_tangent is not None:
            result = F.linear(input_tangent, weight, None)
        if weight_tangent is not None:
            parameter_term = F.linear(input, weight_tangent, bias_tangent)
            result = parameter_term if result is None else result + parameter_term
        elif bias_tangent is not None:
            result = bias_tangent if result is None else result + bias_tangent
        if result is None:
            result = torch.zeros(
                (*input.shape[:-1], weight.shape[0]),
                dtype=input.dtype,
                device=input.device,
            )
        return result


class ChunkedDerivativeLinear(nn.Linear):
    """``nn.Linear`` with an exact, row-chunked higher-order derivative.

    MLES_TRUNK_PLAIN_LINEAR=1 (scripts/runtime_model.py: the M1 runtime on data-centre GPUs; code default 0): frozen
    weights outside forward-mode AD take the plain ``F.linear`` (the same forward GEMM; its first-order input VJP is
    the same GEMM as this rule's), without the Python autograd Function: ~60-80 us of host time per call on the H200
    node's host, ~200 calls per M1 force frame.  The chunked rule only bounds the workspace of training's higher-order
    derivatives."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if (os.environ.get("MLES_TRUNK_PLAIN_LINEAR", "0") == "1" and not self.weight.requires_grad
                and _forward_ad._current_level < 0):
            return F.linear(input, self.weight, self.bias)
        return _ChunkedLinearFunction.apply(input, self.weight, self.bias)


class _ComposableLayerNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        input: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        normalized_shape: tuple[int, ...],
        eps: float,
    ) -> torch.Tensor:
        return F.layer_norm(input, normalized_shape, weight, bias, eps)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        input, weight, bias, normalized_shape, eps = inputs
        saved_weight = input.new_empty(0) if weight is None else weight
        ctx.save_for_backward(input, saved_weight)
        ctx.save_for_forward(input, saved_weight)
        ctx.has_weight = weight is not None
        ctx.has_bias = bias is not None
        ctx.normalized_shape = normalized_shape
        ctx.eps = float(eps)

    @staticmethod
    def _statistics(ctx, input: torch.Tensor):
        dimensions = tuple(
            range(input.ndim - len(ctx.normalized_shape), input.ndim)
        )
        mean = input.mean(dim=dimensions, keepdim=True)
        centered = input - mean
        inverse_std = torch.rsqrt(
            centered.square().mean(dim=dimensions, keepdim=True) + ctx.eps
        )
        return dimensions, centered, inverse_std

    @staticmethod
    def backward(ctx, output_bar: torch.Tensor):
        input, saved_weight = ctx.saved_tensors
        need_input, need_weight, need_bias, _need_shape, _need_eps = (
            ctx.needs_input_grad
        )
        dimensions, centered, inverse_std = (
            _ComposableLayerNormFunction._statistics(ctx, input)
        )
        normalized = centered * inverse_std
        scaled_bar = (
            output_bar * saved_weight if ctx.has_weight else output_bar
        )
        input_bar = (
            inverse_std
            * (
                scaled_bar
                - scaled_bar.mean(dim=dimensions, keepdim=True)
                - normalized
                * (scaled_bar * normalized).mean(
                    dim=dimensions, keepdim=True
                )
            )
            if need_input
            else None
        )
        reduction = tuple(range(input.ndim - len(ctx.normalized_shape)))
        weight_bar = (
            (output_bar * normalized).sum(dim=reduction)
            if ctx.has_weight and need_weight
            else None
        )
        bias_bar = (
            output_bar.sum(dim=reduction)
            if ctx.has_bias and need_bias
            else None
        )
        return input_bar, weight_bar, bias_bar, None, None

    @staticmethod
    def jvp(
        ctx,
        input_tangent,
        weight_tangent,
        bias_tangent,
        _shape_tangent,
        _eps_tangent,
    ):
        input, saved_weight = ctx.saved_tensors
        dimensions, centered, inverse_std = (
            _ComposableLayerNormFunction._statistics(ctx, input)
        )
        normalized = centered * inverse_std
        if input_tangent is None:
            normalized_tangent = torch.zeros_like(input)
        else:
            centered_tangent = input_tangent - input_tangent.mean(
                dim=dimensions, keepdim=True
            )
            normalized_tangent = inverse_std * (
                centered_tangent
                - normalized
                * (normalized * centered_tangent).mean(
                    dim=dimensions, keepdim=True
                )
            )
        result = (
            normalized_tangent * saved_weight
            if ctx.has_weight
            else normalized_tangent
        )
        if weight_tangent is not None:
            result = result + normalized * weight_tangent
        if bias_tangent is not None:
            result = result + bias_tangent
        return result


class ComposableLayerNorm(nn.LayerNorm):
    """Fused-forward LayerNorm with an exact composable first jet."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return _ComposableLayerNormFunction.apply(
            input,
            self.weight if self.elementwise_affine else None,
            self.bias if self.elementwise_affine else None,
            tuple(self.normalized_shape),
            self.eps,
        )


def install_chunked_derivative_linears(module: nn.Module) -> int:
    """Replace ``nn.Linear`` execution rules in-place, preserving parameters."""

    count = 0
    for child in module.modules():
        if type(child) is nn.Linear:
            child.__class__ = ChunkedDerivativeLinear
            count += 1
    return count


def install_composable_layer_norms(module: nn.Module) -> int:
    """Replace fused LayerNorm execution while preserving its parameters."""

    count = 0
    for child in module.modules():
        if type(child) is nn.LayerNorm:
            child.__class__ = ComposableLayerNorm
            count += 1
    return count


__all__ = [
    "ChunkedDerivativeLinear",
    "ComposableLayerNorm",
    "install_chunked_derivative_linears",
    "install_composable_layer_norms",
]
