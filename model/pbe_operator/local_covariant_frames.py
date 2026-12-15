"""Deterministic atom-local frames for later transferable quadrature rules.

The isolated-ethanol program uses a global labelled Kabsch frame.  This module
provides the downstream local-frame primitive without silently claiming that
degenerate environments have a unique orientation: every frame carries a
confidence and may be rejected in favour of an isotropic representation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = [
    "LocalCovariantFrame",
    "local_frame_from_vectors",
    "rank2_from_local",
    "rank2_to_local",
    "vector_from_local",
    "vector_to_local",
]


@dataclass(frozen=True)
class LocalCovariantFrame:
    """Right-handed frame whose columns are local axes in lab coordinates."""

    rotation: torch.Tensor
    confidence: torch.Tensor


def local_frame_from_vectors(
    primary: torch.Tensor,
    secondary: torch.Tensor,
    *,
    epsilon: float = 1e-10,
) -> LocalCovariantFrame:
    """Construct a smooth non-degenerate frame from two covariant vectors.

    ``confidence`` approaches zero for a vanishing primary direction or
    collinear secondary direction.  Callers should use invariant features or
    a multi-frame average below their declared confidence threshold.
    """

    if primary.shape != (3,) or secondary.shape != (3,):
        raise ValueError("primary and secondary must each have shape [3]")
    primary_norm = torch.linalg.vector_norm(primary)
    first = primary / primary_norm.clamp_min(epsilon)
    transverse = secondary - torch.dot(secondary, first) * first
    transverse_norm = torch.linalg.vector_norm(transverse)
    second = transverse / transverse_norm.clamp_min(epsilon)
    third = torch.linalg.cross(first, second)
    rotation = torch.stack((first, second, third), dim=-1)
    scale = torch.linalg.vector_norm(secondary).clamp_min(epsilon)
    angular_confidence = transverse_norm / scale
    magnitude_confidence = primary_norm / (primary_norm + epsilon)
    confidence = (angular_confidence * magnitude_confidence).clamp(0.0, 1.0)
    return LocalCovariantFrame(rotation=rotation, confidence=confidence)


def vector_to_local(vector: torch.Tensor, frame: LocalCovariantFrame) -> torch.Tensor:
    return vector @ frame.rotation


def vector_from_local(vector: torch.Tensor, frame: LocalCovariantFrame) -> torch.Tensor:
    return vector @ frame.rotation.mT


def rank2_to_local(tensor: torch.Tensor, frame: LocalCovariantFrame) -> torch.Tensor:
    return frame.rotation.mT @ tensor @ frame.rotation


def rank2_from_local(tensor: torch.Tensor, frame: LocalCovariantFrame) -> torch.Tensor:
    return frame.rotation @ tensor @ frame.rotation.mT
