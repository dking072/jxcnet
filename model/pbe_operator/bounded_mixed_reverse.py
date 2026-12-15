"""Deterministic rematerialization of BOTH reverses of a force objective.

Ordinary forward checkpointing can retain every recomputed layer's tape when
the first reverse uses create_graph=True. Here the VJP is itself a checkpoint:
its reverse recomputes only one operator. No forward-mode AD is used. Tensor
inputs must include all differentiable state (including weights and rotations).
This boundary supports second derivatives, not third derivatives or stress
through state hidden in the callable. The callable must not mutate state or
use random numbers, and returns a Tensor or a tuple of Tensors.
"""
from __future__ import annotations

import torch


def _tuple(value):
    return (value,) if isinstance(value, torch.Tensor) else tuple(value)


def _leaves(inputs, active):
    return tuple(value.detach().requires_grad_(i in active)
                 for i, value in enumerate(inputs))


def _vjp(function, inputs, active, seeds, create_graph):
    outputs = _tuple(function(*inputs))
    pairs = [(value, seed) for value, seed in zip(outputs, seeds, strict=True)
             if value.requires_grad]
    if pairs:
        result = torch.autograd.grad(
            tuple(p[0] for p in pairs), tuple(inputs[i] for i in active),
            tuple(p[1] for p in pairs), create_graph=create_graph, allow_unused=True)
    else:
        result = (None,) * len(active)
    return tuple(torch.zeros_like(inputs[i]) if g is None else g
                 for i, g in zip(active, result, strict=True))


class _MixedVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, function, active, count, *values):
        ctx.function, ctx.active, ctx.count = function, active, count
        ctx.save_for_backward(*values)
        inputs, seeds = values[:count], values[count:]
        with torch.enable_grad():
            return _vjp(function, _leaves(inputs, active), active,
                        tuple(s.detach() for s in seeds), False)

    @staticmethod
    def backward(ctx, *bars):
        if torch.is_grad_enabled():
            raise RuntimeError('bounded mixed reverse supports second, not third derivatives')
        values = ctx.saved_tensors
        with torch.enable_grad():
            inputs = _leaves(values[:ctx.count], ctx.active)
            seeds = tuple(s.detach().requires_grad_(True) for s in values[ctx.count:])
            first = _vjp(ctx.function, inputs, ctx.active, seeds, True)
            pairs = [(v, b) for v, b in zip(first, bars, strict=True)
                     if v.requires_grad and b is not None]
            targets = tuple(inputs[i] for i in ctx.active) + seeds
            result = (torch.autograd.grad(
                tuple(p[0] for p in pairs), targets, tuple(p[1] for p in pairs),
                allow_unused=True) if pairs else (None,) * len(targets))
        input_bars = [None] * ctx.count
        for i, bar in zip(ctx.active, result[:len(ctx.active)], strict=True):
            input_bars[i] = bar
        # The seed transpose is essential: it carries the other half of the
        # mixed force derivative through the upstream scalar/physical graph.
        return (None, None, None, *input_bars, *result[len(ctx.active):])


class _MixedCheckpoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, function, *inputs):
        ctx.function = function
        ctx.active = tuple(i for i, value in enumerate(inputs) if value.requires_grad)
        ctx.save_for_backward(*inputs)
        outputs = function(*inputs)
        ctx.single = isinstance(outputs, torch.Tensor)
        ctx.output_spec = tuple((v.shape, v.dtype, v.device) for v in _tuple(outputs))
        ctx.set_materialize_grads(False)
        return outputs

    @staticmethod
    def backward(ctx, *seeds):
        inputs = ctx.saved_tensors
        seeds = tuple(torch.zeros(shape, dtype=dtype, device=device) if seed is None else seed
                      for seed, (shape, dtype, device) in zip(seeds, ctx.output_spec, strict=True))
        if torch.is_grad_enabled():
            gradients = _MixedVJP.apply(ctx.function, ctx.active, len(inputs), *inputs, *seeds)
        else:
            with torch.enable_grad():
                gradients = _vjp(ctx.function, _leaves(inputs, ctx.active), ctx.active, seeds, False)
        result = [None] * len(inputs)
        for i, gradient in zip(ctx.active, gradients, strict=True):
            result[i] = gradient
        return None, *result


def bounded_mixed_checkpoint(function, *inputs):
    """Exact reverse-over-reverse checkpoint for an explicit tensor boundary."""
    if not all(isinstance(value, torch.Tensor) for value in inputs):
        raise TypeError('All bounded mixed checkpoint inputs must be tensors')
    if not torch.is_grad_enabled() or not any(value.requires_grad for value in inputs):
        return function(*inputs)
    return _MixedCheckpoint.apply(function, *inputs)
