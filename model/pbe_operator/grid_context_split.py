"""Explicit context/integration point-set contracts for sparse grid plans.

A nonlocal integrand may depend on points it does not integrate: removing points can change its context.  These
utilities keep quadrature sparsity (Q1), context anchors (Q2), and fully sparse context (Q3) distinct.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

import torch

__all__ = [
    "ContextIntegrationMode",
    "ContextIntegrationPlan",
    "topk_plan_per_atom",
    "topk_shell_plan",
]


class ContextIntegrationMode(str, Enum):
    Q1_FULL_CONTEXT = "q1-full-context"
    Q2_CONTEXT_ANCHORS = "q2-context-anchors"
    Q3_FULLY_SPARSE = "q3-fully-sparse"


@dataclass(frozen=True)
class ContextIntegrationPlan:
    mode: ContextIntegrationMode
    integration_gates: torch.Tensor
    context_gates: torch.Tensor

    def validate(self, sizes: torch.Tensor) -> None:
        points = int(sizes.sum())
        for name, value in (
            ("integration_gates", self.integration_gates),
            ("context_gates", self.context_gates),
        ):
            if value.shape != (points,):
                raise ValueError(f"{name} must have shape {(points,)}")
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"{name} contains non-finite values")
            if bool((value < 0).any()):
                raise ValueError(f"{name} must be nonnegative")
        start = 0
        for size_tensor in sizes:
            stop = start + int(size_tensor)
            if not bool((self.integration_gates[start:stop] > 0).any()):
                raise ValueError("every atom needs an integration point")
            if not bool((self.context_gates[start:stop] > 0).any()):
                raise ValueError("every atom needs a context point")
            start = stop
        if self.mode is ContextIntegrationMode.Q1_FULL_CONTEXT and not bool(
            torch.all(self.context_gates > 0)
        ):
            raise ValueError("Q1 requires full context")
        if self.mode is ContextIntegrationMode.Q3_FULLY_SPARSE:
            if not torch.equal(
                self.integration_gates > 0, self.context_gates > 0
            ):
                raise ValueError("Q3 context and integration masks must match")

    def diagnostics(self) -> dict[str, float | int | str]:
        integration = self.integration_gates > 0
        context = self.context_gates > 0
        union = integration | context
        return {
            "mode": self.mode.value,
            "parent_points": int(integration.numel()),
            "integration_points": int(integration.sum()),
            "context_points": int(context.sum()),
            "evaluated_points": int(union.sum()),
            "integration_fraction": float(
                integration.to(torch.float64).mean()
            ),
            "context_fraction": float(context.to(torch.float64).mean()),
        }


def _topk_mask(
    scores: torch.Tensor, sizes: torch.Tensor, fraction: float
) -> torch.Tensor:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fractions must lie in (0, 1]")
    mask = torch.zeros_like(scores, dtype=torch.bool)
    start = 0
    for size_tensor in sizes:
        size = int(size_tensor)
        stop = start + size
        keep = max(1, min(size, int(math.ceil(fraction * size))))
        indices = torch.topk(scores[start:stop], keep).indices + start
        mask[indices] = True
        start = stop
    return mask


def topk_plan_per_atom(
    integration_scores: torch.Tensor,
    context_scores: torch.Tensor,
    sizes: torch.Tensor,
    *,
    mode: ContextIntegrationMode,
    integration_fraction: float,
    context_fraction: float = 1.0,
) -> ContextIntegrationPlan:
    """Build a deterministic hard point plan with per-atom coverage."""

    integration = _topk_mask(
        integration_scores, sizes, integration_fraction
    )
    if mode is ContextIntegrationMode.Q1_FULL_CONTEXT:
        context = torch.ones_like(integration)
    elif mode is ContextIntegrationMode.Q3_FULLY_SPARSE:
        context = integration.clone()
    else:
        context = _topk_mask(context_scores, sizes, context_fraction)
    plan = ContextIntegrationPlan(
        mode=mode,
        integration_gates=integration.to(integration_scores.dtype),
        context_gates=context.to(context_scores.dtype),
    )
    plan.validate(sizes)
    return plan


def _topk_complete_shell_mask(
    scores: torch.Tensor,
    parent_atoms: torch.Tensor,
    point_blocks: torch.Tensor,
    block_atoms: torch.Tensor,
    *,
    fraction: float,
    minimum_shells_per_atom: int,
) -> torch.Tensor:
    """Select whole radial shells while meeting an approximate point budget."""

    if not 0.0 < fraction <= 1.0:
        raise ValueError("fractions must lie in (0, 1]")
    if minimum_shells_per_atom < 1:
        raise ValueError("minimum_shells_per_atom must be positive")
    points = int(scores.numel())
    if parent_atoms.shape != (points,) or point_blocks.shape != (points,):
        raise ValueError("point topology does not match score count")
    blocks = int(block_atoms.numel())
    block_score = scores.new_zeros(blocks)
    block_score.index_add_(0, point_blocks, scores)
    block_size = torch.bincount(
        point_blocks, minlength=blocks
    ).to(device=scores.device)
    selected_blocks = torch.zeros(
        blocks, dtype=torch.bool, device=scores.device
    )
    atoms = int(parent_atoms.max()) + 1
    for atom in range(atoms):
        local = torch.where(block_atoms == atom)[0]
        if not len(local):
            raise ValueError("every atom must own at least one radial shell")
        target_points = max(
            1,
            int(math.ceil(fraction * int((parent_atoms == atom).sum()))),
        )
        order = local[torch.argsort(block_score[local], descending=True)]
        retained = 0
        retained_shells = 0
        for block in order:
            if (
                retained >= target_points
                and retained_shells >= minimum_shells_per_atom
            ):
                break
            selected_blocks[block] = True
            retained += int(block_size[block])
            retained_shells += 1
    return selected_blocks[point_blocks]


def topk_shell_plan(
    integration_scores: torch.Tensor,
    context_scores: torch.Tensor,
    sizes: torch.Tensor,
    *,
    parent_atoms: torch.Tensor,
    point_blocks: torch.Tensor,
    block_atoms: torch.Tensor,
    mode: ContextIntegrationMode,
    integration_fraction: float,
    context_fraction: float = 1.0,
    minimum_shells_per_atom: int = 1,
) -> ContextIntegrationPlan:
    """Build a hard budget plan that never breaks an angular shell.

    Whole-shell selection is the conservative default: it retains
    the declared angular rule at every kept radius and avoids injecting an
    arbitrary laboratory-frame angular asymmetry.
    """

    integration = _topk_complete_shell_mask(
        integration_scores,
        parent_atoms,
        point_blocks,
        block_atoms,
        fraction=integration_fraction,
        minimum_shells_per_atom=minimum_shells_per_atom,
    )
    if mode is ContextIntegrationMode.Q1_FULL_CONTEXT:
        context = torch.ones_like(integration)
    elif mode is ContextIntegrationMode.Q3_FULLY_SPARSE:
        context = integration.clone()
    else:
        context = _topk_complete_shell_mask(
            context_scores,
            parent_atoms,
            point_blocks,
            block_atoms,
            fraction=context_fraction,
            minimum_shells_per_atom=minimum_shells_per_atom,
        )
    plan = ContextIntegrationPlan(
        mode=mode,
        integration_gates=integration.to(integration_scores.dtype),
        context_gates=context.to(context_scores.dtype),
    )
    plan.validate(sizes)
    return plan


