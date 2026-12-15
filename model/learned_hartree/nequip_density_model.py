"""Compact NequIP-style atom graph for pooled density irreps."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from e3nn import o3
from torch import nn

__all__ = ["DensityNequIP", "DensityNequIPConfig"]


@dataclass(frozen=True)
class DensityNequIPConfig:
    interaction_blocks: int = 3
    maximum_angular_order: int = 3
    scalar_channels: int = 64
    tensor_channels: int = 32
    element_channels: int = 16
    radial_channels: int = 8
    radial_hidden_channels: int = 64
    cutoff_bohr: float = 9.448630623
    maximum_atomic_number: int = 118

    def __post_init__(self) -> None:
        if self.interaction_blocks < 1:
            raise ValueError("at least one interaction block is required")
        if not 0 <= self.maximum_angular_order <= 4:
            raise ValueError(
                "density-NequIP angular order must lie between zero and four"
            )
        if min(
            self.scalar_channels,
            self.tensor_channels,
            self.element_channels,
            self.radial_channels,
            self.radial_hidden_channels,
        ) < 1:
            raise ValueError("density-NequIP widths must be positive")
        if self.cutoff_bohr <= 0:
            raise ValueError("density-NequIP cutoff must be positive")


class _IrrepNormActivation(nn.Module):
    """SiLU scalars and equivariant norm activations for higher irreps."""

    def __init__(self, irreps: o3.Irreps) -> None:
        super().__init__()
        self.irreps = o3.Irreps(irreps)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        pieces: list[torch.Tensor] = []
        offset = 0
        for multiplicity, irrep in self.irreps:
            width = int(multiplicity) * int(irrep.dim)
            block = value[..., offset : offset + width].reshape(
                *value.shape[:-1],
                int(multiplicity),
                int(irrep.dim),
            )
            if int(irrep.l) == 0:
                block = torch.nn.functional.silu(block)
            else:
                norm = torch.sqrt(
                    block.square().sum(dim=-1, keepdim=True) + 1e-12
                )
                block = block * (
                    torch.nn.functional.silu(norm) / norm
                )
            pieces.append(block.reshape(*value.shape[:-1], width))
            offset += width
        return torch.cat(pieces, dim=-1)


class _DensityInteractionBlock(nn.Module):
    def __init__(
        self,
        irreps: o3.Irreps,
        config: DensityNequIPConfig,
    ) -> None:
        super().__init__()
        self.irreps = o3.Irreps(irreps)
        self.config = config
        self.edge_irreps = o3.Irreps.spherical_harmonics(
            self.config.maximum_angular_order
        )
        self.tensor_product = o3.FullyConnectedTensorProduct(
            self.irreps,
            self.edge_irreps,
            self.irreps,
            shared_weights=False,
        )
        self.radial = nn.Sequential(
            nn.Linear(
                config.radial_channels,
                config.radial_hidden_channels,
            ),
            nn.SiLU(),
            nn.Linear(
                config.radial_hidden_channels,
                self.tensor_product.weight_numel,
            ),
        )
        self.linear = o3.Linear(self.irreps, self.irreps)
        self.activation = _IrrepNormActivation(self.irreps)

    def forward(
        self,
        state: torch.Tensor,
        positions_bohr: torch.Tensor,
    ) -> torch.Tensor:
        batch, atoms, _ = state.shape
        if atoms < 2:
            return self.activation(self.linear(state))
        source, target = torch.where(
            ~torch.eye(atoms, dtype=torch.bool, device=state.device)
        )
        batch_index = torch.arange(
            batch, device=state.device
        )[:, None].expand(batch, len(source))
        source = source[None].expand(batch, -1)
        target = target[None].expand(batch, -1)
        displacement = (
            positions_bohr[batch_index, target]
            - positions_bohr[batch_index, source]
        )
        distance = torch.linalg.vector_norm(
            displacement, dim=-1
        ).clamp_min(1e-12)
        scaled = distance / self.config.cutoff_bohr
        active = scaled < 1.0
        direction = displacement / distance[..., None]
        edge = o3.spherical_harmonics(
            list(range(self.config.maximum_angular_order + 1)),
            direction.reshape(-1, 3),
            normalize=True,
            normalization="component",
        ).to(state.dtype)
        frequencies = torch.arange(
            1,
            self.config.radial_channels + 1,
            dtype=scaled.dtype,
            device=scaled.device,
        )
        radial = torch.sin(
            torch.pi * scaled[..., None] * frequencies
        )
        cutoff = (
            0.5 * (torch.cos(torch.pi * scaled.clamp_max(1.0)) + 1.0)
        ) * active
        weights = self.radial(radial.to(state.dtype))
        weights = weights * cutoff.to(state.dtype)[..., None]
        flattened_state = state.reshape(batch * atoms, -1)
        global_source = (
            batch_index * atoms + source
        ).reshape(-1)
        global_target = (
            batch_index * atoms + target
        ).reshape(-1)
        message = self.tensor_product(
            flattened_state[global_source],
            edge,
            weights.reshape(-1, weights.shape[-1]),
        )
        aggregate = torch.zeros_like(flattened_state)
        aggregate.index_add_(0, global_target, message)
        degree = torch.zeros(
            batch * atoms,
            dtype=state.dtype,
            device=state.device,
        )
        degree.index_add_(
            0,
            global_target,
            active.reshape(-1).to(state.dtype),
        )
        aggregate = aggregate / degree.clamp_min(1.0).sqrt()[:, None]
        update = self.linear(aggregate).reshape_as(state)
        return self.activation(state + update)


class DensityNequIP(nn.Module):
    """Three-block, ``l<=2`` equivariant graph over density-bearing atoms."""

    def __init__(
        self,
        input_irreps,
        config: DensityNequIPConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or DensityNequIPConfig()
        # ``Irreps`` may come from another e3nn package instance; their string
        # declaration is the stable interchange format between instances.
        self.input_irreps = o3.Irreps(str(input_irreps))
        hidden_declarations = [
            f"{self.config.scalar_channels}x0e"
        ] + [
            (
                f"{self.config.tensor_channels}x{angular_order}"
                f"{'e' if angular_order % 2 == 0 else 'o'}"
            )
            for angular_order in range(
                1, self.config.maximum_angular_order + 1
            )
        ]
        self.hidden_irreps = o3.Irreps(
            " + ".join(hidden_declarations)
        )
        self.element_embedding = nn.Embedding(
            self.config.maximum_atomic_number + 1,
            self.config.element_channels,
        )
        combined = self.input_irreps + o3.Irreps(
            f"{self.config.element_channels}x0e"
        )
        self.input_projection = o3.Linear(
            combined, self.hidden_irreps
        )
        self.activation = _IrrepNormActivation(self.hidden_irreps)
        self.interactions = nn.ModuleList(
            [
                _DensityInteractionBlock(
                    self.hidden_irreps, self.config
                )
                for _ in range(self.config.interaction_blocks)
            ]
        )

    @property
    def scalar_slice(self) -> slice:
        return self.hidden_irreps.slices()[0]

    def forward(
        self,
        density_irreps: torch.Tensor,
        positions_bohr: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> torch.Tensor:
        if density_irreps.ndim != 3:
            raise ValueError(
                "density atom irreps need shape [batch,atoms,channels]"
            )
        if positions_bohr.shape != (*density_irreps.shape[:2], 3):
            raise ValueError("atom positions do not match density irreps")
        batch, atoms = density_irreps.shape[:2]
        numbers = torch.as_tensor(
            atomic_numbers,
            dtype=torch.long,
            device=density_irreps.device,
        )
        if numbers.ndim == 1:
            numbers = numbers.unsqueeze(0).expand(batch, -1)
        if numbers.shape != (batch, atoms):
            raise ValueError("atomic-number batch has the wrong shape")
        if bool(torch.any(numbers < 1)) or bool(
            torch.any(numbers > self.config.maximum_atomic_number)
        ):
            raise ValueError("atomic number exceeds embedding range")
        element = self.element_embedding(numbers).to(
            density_irreps.dtype
        )
        state = self.activation(
            self.input_projection(
                torch.cat([density_irreps, element], dim=-1)
            )
        )
        for interaction in self.interactions:
            state = interaction(state, positions_bohr)
        return state
