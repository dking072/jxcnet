"""Charge-conserving atom-centred multipoles from equivariant atom states."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from e3nn import o3
from e3nn.io import CartesianTensor
from torch import nn

__all__ = ["AtomicMultipoles", "MultipoleHead", "MultipoleHeadConfig"]


@dataclass(frozen=True)
class MultipoleHeadConfig:
    epsilon_charge: float = 1e-6
    default_dipole_bound_bohr: float = 6.0
    default_quadrupole_bound_bohr2: float = 18.0
    maximum_atomic_number: int = 118


@dataclass(frozen=True)
class AtomicMultipoles:
    populations: torch.Tensor
    dipoles: torch.Tensor
    quadrupoles: torch.Tensor
    raw_population_logits: torch.Tensor
    dipole_bound_fraction: torch.Tensor
    quadrupole_bound_fraction: torch.Tensor
    higher_moments: tuple[torch.Tensor, ...] = ()

    def cartesian_moments(self) -> tuple[torch.Tensor, ...]:
        """Return Cartesian STF moments ordered by angular degree."""

        return (
            self.populations,
            self.dipoles,
            self.quadrupoles,
            *self.higher_moments,
        )


def _tanh_norm(
    value: torch.Tensor,
    bound: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    norm = torch.linalg.vector_norm(
        value.reshape(*value.shape[:-2], -1)
        if value.ndim >= 4
        else value,
        dim=-1,
        keepdim=True,
    )
    ratio = norm / bound.unsqueeze(-1)
    scale = torch.tanh(ratio) / ratio.clamp_min(1e-12)
    while scale.ndim < value.ndim:
        scale = scale.unsqueeze(-1)
    return value * scale, ratio.squeeze(-1)


class MultipoleHead(nn.Module):
    """Predict positive normalized populations and bounded ``l=1,2`` moments."""

    def __init__(
        self,
        input_irreps,
        scalar_slice: slice,
        config: MultipoleHeadConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or MultipoleHeadConfig()
        self.input_irreps = o3.Irreps(input_irreps)
        self.scalar_slice = scalar_slice
        scalar_channels = scalar_slice.stop - scalar_slice.start
        self.population_head = nn.Linear(scalar_channels, 1)
        self.dipole_head = o3.Linear(
            self.input_irreps, o3.Irreps("1x1o")
        )
        self.quadrupole_head = o3.Linear(
            self.input_irreps, o3.Irreps("1x2e")
        )
        dipole_bounds = torch.full(
            (self.config.maximum_atomic_number + 1,),
            self.config.default_dipole_bound_bohr,
        )
        quadrupole_bounds = torch.full(
            (self.config.maximum_atomic_number + 1,),
            self.config.default_quadrupole_bound_bohr2,
        )
        self.register_buffer("dipole_bounds", dipole_bounds)
        self.register_buffer("quadrupole_bounds", quadrupole_bounds)
        symmetric_tensor = CartesianTensor("ij=ji")
        spherical_basis = torch.eye(5)
        cartesian_basis = symmetric_tensor.to_cartesian(
            torch.cat([torch.zeros(5, 1), spherical_basis], dim=-1)
        )
        self.register_buffer(
            "quadrupole_to_cartesian",
            cartesian_basis.reshape(5, 9),
        )

    def forward(
        self,
        state: torch.Tensor,
        atomic_numbers: torch.Tensor,
        electron_count: torch.Tensor | float,
    ) -> AtomicMultipoles:
        if state.ndim != 3:
            raise ValueError("multipole state must be [batch,atoms,channels]")
        batch, atoms = state.shape[:2]
        numbers = torch.as_tensor(
            atomic_numbers, dtype=torch.long, device=state.device
        )
        if numbers.ndim == 1:
            numbers = numbers.unsqueeze(0).expand(batch, -1)
        if numbers.shape != (batch, atoms):
            raise ValueError("multipole atomic numbers have wrong shape")
        raw_population = self.population_head(
            state[..., self.scalar_slice]
        ).squeeze(-1)
        positive = torch.nn.functional.softplus(raw_population)
        positive = positive + self.config.epsilon_charge
        count = torch.as_tensor(
            electron_count, dtype=state.dtype, device=state.device
        )
        if count.ndim == 0:
            count = count.expand(batch)
        if count.shape != (batch,):
            raise ValueError("electron count must be scalar or [batch]")
        populations = (
            count[:, None] * positive / positive.sum(dim=-1, keepdim=True)
        )

        raw_dipoles = self.dipole_head(state)
        dipole_bound = self.dipole_bounds[numbers].to(state.dtype)
        dipoles, dipole_fraction = _tanh_norm(
            raw_dipoles, dipole_bound
        )

        spherical_q = self.quadrupole_head(state)
        # ``CartesianTensor.to_cartesian`` invokes a generic sparse tensor
        # product that costs about 10 ms even for nine ethanol atoms.  The
        # l=2 -> symmetric-traceless Cartesian map is a fixed 5x9 linear
        # transform, so use one tiny GEMM instead.
        quadrupoles = (
            spherical_q @ self.quadrupole_to_cartesian.to(spherical_q)
        ).reshape(*spherical_q.shape[:-1], 3, 3)
        quadrupole_bound = self.quadrupole_bounds[numbers].to(state.dtype)
        quadrupoles, quadrupole_fraction = _tanh_norm(
            quadrupoles, quadrupole_bound
        )
        return AtomicMultipoles(
            populations=populations,
            dipoles=dipoles,
            quadrupoles=quadrupoles,
            raw_population_logits=raw_population,
            dipole_bound_fraction=dipole_fraction,
            quadrupole_bound_fraction=quadrupole_fraction,
        )
